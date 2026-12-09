#!/usr/bin/env python3
"""T0093 precision-error localization worker.

Runs a BF16-reference trajectory and packed candidate arms on the same model,
weights, input IDs and chunk partition, then localizes the error across the six
logical GQA invocations, the recurrent/GDN blocks, the MoE router (route flips,
margins, weights) and the final logits.  Diagnostic forced-routing arms are
explicitly labelled and never qualify a codec.

This is an evidence tool.  It does not change the default model path.
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
import uuid
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot import DenseConfig, RecurrentConfig  # noqa: E402
from splot.dense import _accum  # noqa: E402
from splot.long_context import (E4M3Codebook, LongContextRunner,  # noqa: E402
                                dequantize_kv, quantize_kv)
from splot.moe import Route, _dense_dispatch  # noqa: E402
from splot.sparse import SPLOTLM  # noqa: E402
from t0093_fidelity import (ARM_SPECS, _attention_metrics,  # noqa: E402
                            _logit_metrics, _paired_attention_and_codec)
from t0093_low_footprint import (install_bounded_gdn_conv,  # noqa: E402
                                 split_embedding_)
from t0093_progress import ProgressWriter  # noqa: E402

CONFIG = "configs/experiments/splot-nano-v16384-fp32-chunk64.json"
GIB = 1024 ** 3
HIDDEN_KINDS = ("block_in", "mixer_out", "ffn_out", "block_out")


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _parse_key(key):
    if isinstance(key, tuple):
        return key
    text = str(key)
    if text.startswith("("):
        return tuple(ast.literal_eval(text))
    return tuple(int(part) if part.isdigit() else part
                 for part in text.replace("/", ":").split(":"))


def _state_digest(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_model(device, split_embedding=False):
    config = json.loads((ROOT / CONFIG).read_text())
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    torch.manual_seed(42)
    model = SPLOTLM(recurrence,
                    expert_intermediate=config["expert_intermediate"])
    model.eval()
    digest = _state_digest(model)
    split_info = None
    if split_embedding:
        split_info = split_embedding_(model)
    return model, config, digest, split_info


def _workload(name, length, vocab, seed):
    generator = torch.Generator().manual_seed(seed)
    if name == "uniform":
        return torch.randint(8, vocab, (1, length), generator=generator)
    if name == "mixed":
        base = torch.randint(8, vocab, (1, 64), generator=generator)
        pieces = []
        total = 0
        index = 0
        while total < length:
            piece = (base if index % 3 == 0 else
                     torch.randint(8, vocab, (1, 256),
                                   generator=generator))
            pieces.append(piece)
            total += piece.shape[1]
            index += 1
        return torch.cat(pieces, dim=1)[:, :length]
    base = torch.randint(8, vocab, (1, 128), generator=generator)
    ids = base.repeat(1, length // 128 + 1)[:, :length].clone()
    ids[0, torch.arange(7, length, 97)] = vocab - 1
    return ids


def _token_digest(ids):
    return hashlib.sha256(
        ids.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _capture_positions(length, chunk_size):
    positions = {0, length - 1, length // 2, length // 4,
                 3 * length // 4}
    for boundary in range(chunk_size, length, chunk_size):
        positions.add(boundary - 1)
        positions.add(boundary)
    for index in range(1, 8):
        positions.add(index * length // 8)
    return sorted(value for value in positions if 0 <= value < length)


def rec(tag, **payload):
    print(json.dumps({"t": time.time(), "tag": tag, **payload}), flush=True)


class Recorder:
    """Selective CPU trace of hidden states, router data and GDN states."""

    def __init__(self, positions, full_hidden=False, route_tokens=True):
        self.positions = tuple(sorted(set(positions)))
        self.position_set = set(self.positions)
        self.full_hidden = bool(full_hidden)
        self.route_tokens = bool(route_tokens)
        self.want = torch.tensor(self.positions, dtype=torch.long)
        self.hidden = {}
        self.routes = {}
        self.gdn = {}

    def _key(self, key):
        return "/".join(map(str, key))

    def __call__(self, kind, key, payload, positions, documents):
        name = self._key(key)
        if kind in HIDDEN_KINDS:
            if positions is None:
                return
            if payload.ndim == 3 and payload.shape[0] == 1:
                payload = payload[0]
            pos_cpu = positions.detach().cpu()
            if self.full_hidden and kind == "block_out":
                item = self.hidden.setdefault(name, {})
                item.setdefault(kind, []).append(
                    payload.detach().to(torch.float16).cpu())
                item.setdefault(kind + "_positions", []).append(pos_cpu)
                return
            mask = torch.isin(pos_cpu, self.want)
            rows = mask.nonzero().flatten()
            if rows.numel() == 0:
                return
            block = payload.detach().index_select(
                0, rows.to(payload.device)).to(torch.float16).cpu()
            item = self.hidden.setdefault(name, {})
            item.setdefault(kind, []).append(block)
            item.setdefault(kind + "_positions", []).append(pos_cpu[rows])
        elif kind == "route" and self.route_tokens:
            item = self.routes.setdefault(name, {})
            index = payload.indices.detach().cpu()
            pos = positions.detach().cpu().index_select(0, index)
            item.setdefault("positions", []).append(pos)
            item.setdefault("probabilities", []).append(
                payload.probabilities.detach().float().cpu())
            item.setdefault("selected", []).append(
                payload.selected.detach().to(torch.int16).cpu())
            item.setdefault("weights", []).append(
                payload.weights.detach().float().cpu())
            item.setdefault("chunks", []).append({
                "positions": pos,
                "selected": payload.selected.detach().to(torch.int16).cpu(),
                "weights": payload.weights.detach().float().cpu(),
            })
        elif kind == "gdn_state":
            item = self.gdn.setdefault(name, [])
            if payload is None:
                item.append(None)
            else:
                state, history = payload
                item.append({
                    "state": state.detach().float().cpu(),
                    "history": history.detach().float().cpu(),
                })

    def finalize(self):
        for name, item in self.hidden.items():
            for kind in HIDDEN_KINDS:
                if isinstance(item.get(kind), list):
                    item[kind] = (torch.cat(item[kind], 0)
                                  if item[kind] else None)
                positions_key = kind + "_positions"
                if isinstance(item.get(positions_key), list):
                    item[positions_key] = (
                        torch.cat(item[positions_key], 0)
                        if item[positions_key] else None)
        for name, item in self.routes.items():
            for key in ("positions", "probabilities", "selected", "weights"):
                if isinstance(item.get(key), list):
                    item[key] = (torch.cat(item[key], 0)
                                 if item[key] else None)


def _tensor_metrics(reference, candidate):
    if reference is None or candidate is None:
        return {"available": False}
    reference = reference.float()
    candidate = candidate.float()
    if reference.shape != candidate.shape:
        return {"available": False, "shape_mismatch": True,
                "reference_shape": list(reference.shape),
                "candidate_shape": list(candidate.shape)}
    difference = candidate - reference
    denominator = reference.square().mean().sqrt().item()
    numerator = difference.square().mean().sqrt().item()
    return {
        "available": True,
        "normalized_rmse": numerator / (denominator + 1e-12),
        "max_abs": difference.abs().max().item(),
        "reference_rms": denominator,
        "candidate_rms": candidate.square().mean().sqrt().item(),
        "finite": bool(torch.isfinite(candidate).all()),
    }


def _route_metrics(reference, candidate):
    if reference is None or candidate is None:
        return {"available": False}
    ref_sel = reference["selected"].long()
    cand_sel = candidate["selected"].long()
    if ref_sel.shape != cand_sel.shape:
        return {"available": False, "shape_mismatch": True}
    equal = (ref_sel == cand_sel).all(-1)
    top1 = (ref_sel[:, 0] == cand_sel[:, 0])
    overlap = torch.zeros(ref_sel.shape[0], dtype=torch.float32)
    for i in range(ref_sel.shape[0]):
        overlap[i] = len(set(ref_sel[i].tolist())
                         & set(cand_sel[i].tolist())) / ref_sel.shape[1]
    ref_p = reference["probabilities"].float()
    cand_p = candidate["probabilities"].float()
    diff = cand_p - ref_p
    prob_nrmse = diff.square().mean().sqrt().item() / (
        ref_p.square().mean().sqrt().item() + 1e-12)
    ref_top2 = ref_p.topk(2, dim=-1).values
    cand_top2 = cand_p.topk(2, dim=-1).values
    ref_margin = (ref_top2[:, 0] - ref_top2[:, 1])
    cand_margin = (cand_top2[:, 0] - cand_top2[:, 1])
    # Weight difference on shared selected experts, averaged over slots.
    shared = torch.zeros(ref_sel.shape[0], dtype=torch.float32)
    weight_diff = torch.zeros(ref_sel.shape[0], dtype=torch.float32)
    for i in range(ref_sel.shape[0]):
        ref_map = {int(e): float(w) for e, w in
                   zip(ref_sel[i].tolist(),
                       reference["weights"][i].tolist())}
        cand_map = {int(e): float(w) for e, w in
                    zip(cand_sel[i].tolist(),
                        candidate["weights"][i].tolist())}
        keys = set(ref_map) & set(cand_map)
        if keys:
            shared[i] = len(keys) / len(ref_map)
            weight_diff[i] = max(abs(ref_map[k] - cand_map[k])
                                 for k in keys)
    return {
        "available": True,
        "tokens": int(ref_sel.shape[0]),
        "route_exact_fraction": float(equal.float().mean()),
        "top1_fraction": float(top1.float().mean()),
        "selected_overlap_mean": float(overlap.mean()),
        "flip_fraction": float((~equal).float().mean()),
        "probability_nrmse": prob_nrmse,
        "reference_margin_mean": float(ref_margin.mean()),
        "candidate_margin_mean": float(cand_margin.mean()),
        "margin_delta_mean": float((cand_margin - ref_margin).mean()),
        "margin_delta_max_abs": float(
            (cand_margin - ref_margin).abs().max()),
        "shared_selected_fraction_mean": float(shared.mean()),
        "shared_weight_max_abs_mean": float(weight_diff.mean()),
        "flip_tokens": int((~equal).sum()),
    }


def _gdn_metrics(reference, candidate):
    if reference is None or candidate is None:
        return {"available": False}
    metrics = {}
    for name in reference:
        ref_states = reference[name]
        cand_states = candidate.get(name)
        if cand_states is None or len(ref_states) != len(cand_states):
            metrics[name] = {"available": False}
            continue
        per_step = []
        for ref, cand in zip(ref_states, cand_states):
            if ref is None or cand is None:
                per_step.append({"available": False})
                continue
            per_step.append({
                "state": _tensor_metrics(ref["state"], cand["state"]),
                "history": _tensor_metrics(ref["history"], cand["history"]),
            })
        metrics[name] = {"available": True, "steps": per_step}
    return metrics


def _moe_forward_override(module, x, valid, pass_id, override):
    """Diagnostic copy of SparseFFN.forward with optional forced routes.

    Identical arithmetic to the reference/dense dispatch for the selected
    experts; only ``chosen``/``weights`` are replaced.  This stays in the
    evidence tool so the protected architecture module is untouched.
    """
    if x.ndim != 3 or valid.shape != x.shape[:2] or             valid.dtype != torch.bool:
        raise ValueError("expected [B,T,d] and bool valid [B,T]")
    if pass_id == 2 and module.pass_router is None:
        raise ValueError("logical pass 2 requires a pass router")
    router = module.router if pass_id == 1 else module.pass_router
    flat = x.reshape(-1, x.shape[-1])
    ix = valid.reshape(-1).nonzero().flatten()
    h = flat.index_select(0, ix)
    with torch.autocast(device_type=x.device.type, enabled=False):
        logits = torch.nn.functional.linear(_accum(h), _accum(router.weight))
        p = logits.softmax(-1)
        chosen = p.argsort(dim=-1, descending=True, stable=True)[
            :, :module.topk]
        w = p.gather(1, chosen)
        w = w / w.sum(-1, keepdim=True)
    if override is not None:
        chosen = override["selected"].to(device=chosen.device,
                                         dtype=chosen.dtype)
        if chosen.shape != (h.shape[0], module.topk):
            raise ValueError("forced route shape mismatch")
        if override.get("weights") is None:
            w = p.gather(1, chosen)
            w = w / w.sum(-1, keepdim=True)
        else:
            w = override["weights"].to(device=w.device, dtype=w.dtype)
            if w.shape != chosen.shape:
                raise ValueError("forced weight shape mismatch")
    route = Route(ix, p, chosen, w)
    if not ix.numel():
        return torch.zeros_like(x), route
    y = _accum(module.shared(h))
    if _dense_dispatch():
        for expert_index, expert in enumerate(module.experts):
            weight = (w * (chosen == expert_index)).sum(-1)
            y = y + _accum(expert(h)) * weight[:, None]
    else:
        for expert_index, expert in enumerate(module.experts):
            rows, slots = (chosen == expert_index).nonzero(as_tuple=True)
            if rows.numel():
                contribution = _accum(
                    expert(h.index_select(0, rows))) * w[rows, slots, None]
                y = y.index_add(0, rows, contribution)
    return torch.zeros_like(flat).index_copy(
        0, ix, y.to(flat.dtype)).reshape_as(x), route


def _install_forced_routing(model, routes, force_weights):
    """Install per-block forced-route closures; return a restore function."""
    originals = []
    chunks = len(routes["C/1/0"]["chunks"])
    for index, block in enumerate(model.core):
        module = block.moe
        sequence = []
        for chunk_index in range(chunks):
            for loop in (1, 2):
                name = f"C/{loop}/{index}"
                item = routes[name]["chunks"][chunk_index]
                sequence.append({
                    "selected": item["selected"],
                    "weights": item["weights"] if force_weights else None,
                })
        state = {"cursor": 0}

        def forced_forward(x, valid, *, pass_id=1, _module=module,
                           _sequence=sequence, _state=state):
            position = _state["cursor"]
            if position >= len(_sequence):
                raise RuntimeError("forced route sequence exhausted")
            _state["cursor"] += 1
            return _moe_forward_override(
                _module, x, valid, pass_id, _sequence[position])

        originals.append((module, module.forward))
        module.forward = forced_forward
    def restore():
        for module, original in originals:
            module.forward = original
    return restore


def _build_overrides(routes, force_weights):
    overrides = {}
    for name, item in routes.items():
        key = _parse_key(name)
        for chunk in item.get("chunks", []):
            start = int(chunk["positions"][0])
            overrides[(key, start)] = {
                "selected": chunk["selected"],
                "weights": (chunk["weights"] if force_weights else None),
            }
    return overrides


def _spec(name, policy):
    spec = dict(ARM_SPECS.get(name, {}))
    spec.update(policy.get("arms", {}).get(name, {}))
    return spec


def run_arm(model, spec, ids, documents, positions, valid, args, trace):
    runner = LongContextRunner(
        model, dtype=spec["dtype"], page_size=args.page_size,
        query_tile=args.query_tile, key_tile=args.key_tile,
        device=args.device, capacity=args.length,
        group_size=spec["group_size"], scale_dtype=spec["scale_dtype"],
        k_dtype=spec.get("k_dtype"), v_dtype=spec.get("v_dtype"),
        layer_kv_dtypes=spec.get("layer_kv_dtypes"),
        implicit_positions=args.implicit_positions,
        inplace_softmax=args.inplace_softmax, trace=trace)
    capture = {
        "layers": set(str(key) for key in runner.caches),
        "positions": set(args.capture_positions),
        "data": {},
    }
    started = time.monotonic()
    with torch.inference_mode():
        logits = runner.prefill(
            ids, documents, positions, valid, chunk_size=args.chunk_size,
            project_all=False, capture=capture)
        if args.device == "mps":
            torch.mps.synchronize()
    seconds = time.monotonic() - started
    trace.finalize()
    record = {
        "seconds": seconds,
        "cache_bytes": runner.cache_bytes(),
        "cache_breakdown": runner.cache_breakdown(),
        "counters": dict(runner.counters),
        "finite": bool(torch.isfinite(logits).all()),
        "logits": logits.detach().float().cpu(),
        "capture": capture,
        "trace": trace,
        "runner": runner,
    }
    return record


def compare_arm(reference, candidate, args, codebook):
    record = {
        "logit": _logit_metrics(reference["logits"], candidate["logits"]),
        "cache_ratio_to_bf16": (
            candidate["cache_bytes"]
            / max(reference["cache_bytes"], 1)),
        "cache_breakdown": candidate["cache_breakdown"],
        "finite": candidate["finite"],
        "seconds": candidate["seconds"],
    }
    actual_attention = {}
    for key in sorted(reference["capture"]["data"]):
        q_ref, y_ref, pos_ref, idx_ref, doc_ref = (
            torch.cat(reference["capture"]["data"][key][field], 0)
            for field in ("q", "y", "positions", "indices", "documents"))
        y_cand = torch.cat(candidate["capture"]["data"][key]["y"], 0)
        actual_attention[key] = _attention_metrics(y_ref, y_cand)
    record["actual_attention"] = actual_attention
    codec = {}
    paired_attention = {}
    for key in sorted(reference["capture"]["data"]):
        q_ref, y_ref, pos_ref, idx_ref, doc_ref = (
            torch.cat(reference["capture"]["data"][key][field], 0)
            for field in ("q", "y", "positions", "indices", "documents"))
        cache = reference["runner"].caches[_parse_key(key)]
        paired, codec_metrics = _paired_attention_and_codec(
            cache, q_ref, pos_ref, idx_ref, doc_ref,
            candidate["spec"], codebook, args.key_tile)
        paired_attention[key] = _attention_metrics(y_ref, paired)
        codec[key] = codec_metrics
    record["paired_attention"] = paired_attention
    record["codec"] = codec
    hidden = {}
    for key in sorted(reference["trace"].hidden):
        ref = reference["trace"].hidden[key]
        cand = candidate["trace"].hidden.get(key)
        item = {}
        for kind in HIDDEN_KINDS:
            if kind in ref:
                item[kind] = _tensor_metrics(
                    ref[kind], None if cand is None else cand.get(kind))
        hidden[key] = item
    record["hidden"] = hidden
    routes = {}
    for key in sorted(reference["trace"].routes):
        routes[key] = _route_metrics(
            reference["trace"].routes[key],
            candidate["trace"].routes.get(key))
    record["routes"] = routes
    record["gdn"] = _gdn_metrics(reference["trace"].gdn,
                                 candidate["trace"].gdn)
    return record


def route_flip_error(reference, candidate):
    """Per-token block error grouped by router flip for the same core block."""
    result = {}
    skipped = []
    for name, route in reference["trace"].routes.items():
        key = _parse_key(name)
        if key[0] != "C":
            continue
        ref_hidden = reference["trace"].hidden.get(name, {}).get("block_out")
        cand_hidden = candidate["trace"].hidden.get(name, {}).get("block_out")
        if ref_hidden is None or cand_hidden is None:
            skipped.append([name, "missing_hidden"])
            continue
        if ref_hidden.shape != cand_hidden.shape:
            skipped.append([name, "shape", list(ref_hidden.shape),
                            list(cand_hidden.shape)])
            continue
        ref = ref_hidden.float()
        cand = cand_hidden.float()
        error = (cand - ref).square().mean(-1).sqrt()
        denom = ref.square().mean(-1).sqrt().clamp_min(1e-8)
        rel = error / denom
        sel_ref = route["selected"].long()
        sel_cand = candidate["trace"].routes[name]["selected"].long()
        flip = ~(sel_ref == sel_cand).all(-1)
        if flip.numel() != rel.numel():
            skipped.append([name, "tokens", int(flip.numel()),
                            int(rel.numel())])
            continue
        result[name] = {
            "tokens": int(rel.numel()),
            "flip_tokens": int(flip.sum()),
            "error_all_mean": float(rel.mean()),
            "error_flip_mean": float(rel[flip].mean()) if flip.any() else None,
            "error_noflip_mean": float(rel[~flip].mean())
            if (~flip).any() else None,
            "error_flip_max": float(rel[flip].max()) if flip.any() else None,
            "error_noflip_max": float(rel[~flip].max())
            if (~flip).any() else None,
        }
    if skipped:
        result["_skipped"] = skipped
    return result


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or uuid.uuid4().hex
    writer = ProgressWriter(args.progress, run_id)
    if args.device == "mps":
        fallback = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
        if fallback != "0":
            raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK must be 0")
        if not (torch.backends.mps.is_built()
                and torch.backends.mps.is_available()):
            raise RuntimeError("MPS unavailable")
        recommended = int(torch.mps.recommended_max_memory())
        if args.mps_fraction is not None:
            fraction = args.mps_fraction
        elif args.mps_cap_gb:
            fraction = args.mps_cap_gb * GIB / recommended
        else:
            raise RuntimeError("an explicit MPS fraction or cap is required")
        if not 0 < fraction < 1:
            raise ValueError("invalid MPS fraction")
        torch.mps.set_per_process_memory_fraction(fraction)
        mps_cap_bytes = int(fraction * recommended)
    else:
        recommended = fraction = mps_cap_bytes = None
    if args.moe_dispatch == "dense":
        os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "1"
    else:
        os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
    os.environ.pop("SPLOT_MOE_GROUPED_DISPATCH", None)
    policy = json.loads(Path(args.policy).read_text()) if args.policy else {}
    if args.bounded_gdn_conv:
        install_bounded_gdn_conv()
    model, config, weight_digest, split_info = _build_model(
        args.device, split_embedding=args.split_embedding)
    model.to(args.device)
    vocab = config["dense"]["vocab_size"]
    ids = _workload(args.workload, args.length, vocab, args.seed).to(args.device)
    documents = torch.zeros_like(ids)
    positions = torch.arange(args.length, device=args.device)[None, :]
    valid = torch.ones_like(ids, dtype=torch.bool)
    digest = _token_digest(ids)
    capture_positions = (sorted(int(value) for value in
                                args.capture_positions.split(","))
                         if args.capture_positions
                         else _capture_positions(args.length, args.chunk_size))
    args.capture_positions = capture_positions
    arms = [value for value in args.arms.split(",") if value]
    result = {
        "schema": "splot-T0093-precision-v1",
        "run_id": run_id,
        "length": args.length,
        "workload": args.workload,
        "seed": args.seed,
        "device": args.device,
        "config": CONFIG,
        "config_sha256": hashlib.sha256(
            (ROOT / CONFIG).read_bytes()).hexdigest(),
        "weight_digest": weight_digest,
        "split_embedding": (None if split_info is None else
                            split_info.__dict__),
        "token_digest": digest,
        "chunk_size": args.chunk_size,
        "page_size": args.page_size,
        "query_tile": args.query_tile,
        "key_tile": args.key_tile,
        "capture_positions": capture_positions,
        "full_hidden": bool(args.full_hidden),
        "moe_dispatch": args.moe_dispatch,
        "implicit_positions": bool(args.implicit_positions),
        "inplace_softmax": bool(args.inplace_softmax),
        "policy": policy,
        "policy_sha256": (hashlib.sha256(Path(args.policy).read_bytes())
                          .hexdigest() if args.policy else None),
        "arms": {},
        "comparisons": {},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "failed",
    }
    codebook = E4M3Codebook(args.device)
    reference = None
    try:
        reference_spec = _spec("bf16", policy)
        trace = Recorder(capture_positions, full_hidden=args.full_hidden)
        rec("reference-start")
        reference = run_arm(model, reference_spec, ids, documents, positions,
                            valid, args, trace)
        reference["spec"] = reference_spec
        rec("reference-done", seconds=reference["seconds"])
        result["arms"]["bf16"] = {
            "seconds": reference["seconds"],
            "cache_bytes": reference["cache_bytes"],
            "cache_breakdown": reference["cache_breakdown"],
            "finite": reference["finite"],
            "logit_rms": float(reference["logits"].square().mean().sqrt()),
        }
        writer.write("reference-done", 1, 2, rung=args.length,
                     mps_current=0, mps_driver=0, rss_bytes=0)
        for index, arm in enumerate(arms):
            if arm == "bf16":
                continue
            spec = _spec(arm, policy)
            trace = Recorder(capture_positions, full_hidden=args.full_hidden)
            rec(f"arm-start:{arm}")
            candidate = run_arm(model, spec, ids, documents, positions,
                                valid, args, trace)
            candidate["spec"] = spec
            comparison = compare_arm(reference, candidate, args, codebook)
            comparison["route_flip_error"] = route_flip_error(
                reference, candidate)
            result["arms"][arm] = {
                "seconds": candidate["seconds"],
                "cache_bytes": candidate["cache_bytes"],
                "cache_breakdown": candidate["cache_breakdown"],
                "finite": candidate["finite"],
                "spec": spec,
            }
            result["comparisons"][arm] = comparison
            rec(f"arm-done:{arm}", logit=comparison["logit"]["normalized_rmse"],
                worst_hidden=max(
                    (item.get("block_out", {}).get("normalized_rmse", 0.0)
                     for item in comparison["hidden"].values()), default=0.0))
            writer.write(f"arm-done:{arm}", index + 1, max(len(arms), 1),
                         rung=args.length, arm=arm,
                         mps_current=int(torch.mps.current_allocated_memory())
                         if args.device == "mps" else 0,
                         mps_driver=int(torch.mps.driver_allocated_memory())
                         if args.device == "mps" else 0, rss_bytes=0)
            del candidate
            gc.collect()
            if args.device == "mps":
                torch.mps.empty_cache()
        # Forced-routing diagnostics: same candidate cache, reference routes.
        for arm in [value for value in args.forced_arms.split(",") if value]:
            spec = _spec(arm, policy)
            for force_weights in (False, True):
                trace = Recorder(capture_positions,
                                 full_hidden=args.full_hidden)
                label = f"{arm}:forced-{'routes' if force_weights else 'indices'}"
                rec(f"arm-start:{label}")
                restore = _install_forced_routing(
                    model, reference["trace"].routes, force_weights)
                try:
                    candidate = run_arm(model, spec, ids, documents,
                                        positions, valid, args, trace)
                finally:
                    restore()
                candidate["spec"] = spec
                comparison = compare_arm(reference, candidate, args, codebook)
                comparison["route_flip_error"] = route_flip_error(
                    reference, candidate)
                comparison["forced"] = True
                comparison["forced_weights"] = force_weights
                result["comparisons"][label] = comparison
                result["arms"][label] = {
                    "seconds": candidate["seconds"],
                    "cache_bytes": candidate["cache_bytes"],
                    "finite": candidate["finite"],
                    "spec": spec,
                }
                rec(f"arm-done:{label}",
                    logit=comparison["logit"]["normalized_rmse"])
                del candidate
                gc.collect()
                if args.device == "mps":
                    torch.mps.empty_cache()
        # K-only / V-only and per-layer cumulative diagnostics.
        for arm in [value for value in args.single_arms.split(",") if value]:
            if arm in ARM_SPECS:
                specs = {arm: _spec(arm, policy)}
            else:
                specs = {arm: json.loads(arm)}
            for name, spec in specs.items():
                trace = Recorder(capture_positions,
                                 full_hidden=args.full_hidden)
                rec(f"arm-start:{name}")
                candidate = run_arm(model, spec, ids, documents, positions,
                                    valid, args, trace)
                candidate["spec"] = spec
                comparison = compare_arm(reference, candidate, args, codebook)
                result["comparisons"][name] = comparison
                result["arms"][name] = {
                    "seconds": candidate["seconds"],
                    "cache_bytes": candidate["cache_bytes"],
                    "finite": candidate["finite"],
                    "spec": spec,
                }
                rec(f"arm-done:{name}",
                    logit=comparison["logit"]["normalized_rmse"])
                del candidate
                gc.collect()
                if args.device == "mps":
                    torch.mps.empty_cache()
        if args.per_layer:
            keys = sorted(reference["runner"].caches,
                          key=lambda key: "/".join(map(str, key)))
            singles = {}
            cumulative = {}
            for key in keys:
                name = "/".join(map(str, key))
                singles[name] = {
                    "dtype": "bf16", "group_size": 16,
                    "scale_dtype": "float16",
                    "layer_kv_dtypes": {name: ("fp8", "fp8")},
                }
            accumulated = {}
            for key in keys:
                name = "/".join(map(str, key))
                accumulated[name] = ("fp8", "fp8")
                cumulative[name] = {
                    "dtype": "bf16", "group_size": 16,
                    "scale_dtype": "float16",
                    "layer_kv_dtypes": dict(accumulated),
                }
            for group_name, specs in (("single-layer", singles),
                                      ("cumulative-layer", cumulative)):
                for name, spec in specs.items():
                    trace = Recorder(capture_positions,
                                     full_hidden=args.full_hidden)
                    label = f"{group_name}:{name}"
                    rec(f"arm-start:{label}")
                    candidate = run_arm(model, spec, ids, documents,
                                        positions, valid, args, trace)
                    candidate["spec"] = spec
                    comparison = compare_arm(reference, candidate, args,
                                             codebook)
                    result["comparisons"][label] = comparison
                    result["arms"][label] = {
                        "seconds": candidate["seconds"],
                        "cache_bytes": candidate["cache_bytes"],
                        "finite": candidate["finite"],
                        "spec": spec,
                    }
                    rec(f"arm-done:{label}",
                        logit=comparison["logit"]["normalized_rmse"])
                    del candidate
                    gc.collect()
                    if args.device == "mps":
                        torch.mps.empty_cache()
        result["status"] = "passed"
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
        rec("failed", error=result["error"])
    finally:
        result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                time.gmtime())
        _write(out / f"precision-{args.length}-{args.workload}-s{args.seed}.json",
               result)
        writer.write("completed" if result["status"] == "passed" else "failed",
                     1, 1, rung=args.length, mps_current=0, mps_driver=0,
                     rss_bytes=0)
    return 0 if result["status"] == "passed" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--workload", default="mixed",
                        choices=("uniform", "mixed", "outlier"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", default="fp8g64,int8g64,fp8g16,int8g16,mixed16")
    parser.add_argument("--forced-arms", default="fp8g64,int8g64")
    parser.add_argument("--single-arms", default="fp8k_only,fp8v_only")
    parser.add_argument("--per-layer", action="store_true")
    parser.add_argument("--full-hidden", action="store_true")
    parser.add_argument("--policy", default=None)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--page-size", type=int, default=2048)
    parser.add_argument("--query-tile", type=int, default=2048)
    parser.add_argument("--key-tile", type=int, default=2048)
    parser.add_argument("--capture-positions", default=None)
    parser.add_argument("--moe-dispatch", default="dense",
                        choices=("reference", "dense"))
    parser.add_argument("--implicit-positions", action="store_true")
    parser.add_argument("--inplace-softmax", action="store_true")
    parser.add_argument("--split-embedding", action="store_true")
    parser.add_argument("--bounded-gdn-conv", action="store_true")
    parser.add_argument("--mps-fraction", type=float, default=None)
    parser.add_argument("--mps-cap-gb", type=float, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--progress", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
