#!/usr/bin/env python3
"""T0093 paired BF16-reference quantisation fidelity worker.

One fresh process runs one (length, workload, seed, repeat) trajectory:
a physical BF16 KV reference, then the requested packed arms sequentially on
the same input IDs, model weights, device, chunk partition and tile schedule.
The worker captures actual per-head attention outputs at predeclared query
positions, computes paired codec-induced attention error from the BF16 cache,
and compares full final logits.  It never pools a failing workload away.
"""
from __future__ import annotations

import argparse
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
from splot.long_context import (E4M3Codebook, LongContextRunner,  # noqa: E402
                                dequantize_kv, quantize_kv)
from splot.sparse import SPLOTLM  # noqa: E402
from t0093_low_footprint import (install_bounded_gdn_conv,  # noqa: E402
                                 split_embedding_)
from t0093_policy import QUALIFIED_ARM, QUALIFIED_SPEC  # noqa: E402
from t0093_progress import ProgressWriter  # noqa: E402
from t0093_stored_oracle import run_capture_oracle  # noqa: E402

CONFIG = "configs/experiments/splot-nano-v16384-fp32-chunk64.json"
GIB = 1024 ** 3
ARM_SPECS = {
    "bf16": {"dtype": "bf16", "group_size": 64, "scale_dtype": "float32"},
    "fp8g64": {"dtype": "fp8", "group_size": 64, "scale_dtype": "float32"},
    "fp8g32": {"dtype": "fp8", "group_size": 32, "scale_dtype": "bfloat16"},
    "fp8g16": {"dtype": "fp8", "group_size": 16, "scale_dtype": "bfloat16"},
    "int8g64": {"dtype": "int8", "group_size": 64, "scale_dtype": "float32"},
    "int8g32": {"dtype": "int8", "group_size": 32, "scale_dtype": "bfloat16"},
    "int8g16": {"dtype": "int8", "group_size": 16, "scale_dtype": "bfloat16"},
    "int4g64": {"dtype": "int4", "group_size": 64, "scale_dtype": "float32"},
    "fp8g16": {"dtype": "fp8", "group_size": 16, "scale_dtype": "float16"},
    "int8g16": {"dtype": "int8", "group_size": 16, "scale_dtype": "float16"},
    "mixed16": {"dtype": "fp8", "group_size": 16, "scale_dtype": "float16",
                "k_dtype": "fp8", "v_dtype": "int8"},
    "fp8k_only": {"dtype": "bf16", "group_size": 16,
                  "scale_dtype": "float16", "k_dtype": "fp8",
                  "v_dtype": "bf16"},
    "fp8v_only": {"dtype": "bf16", "group_size": 16,
                  "scale_dtype": "float16", "k_dtype": "bf16",
                  "v_dtype": "fp8"},
    QUALIFIED_ARM: {key: value for key, value in QUALIFIED_SPEC.items()},
}


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _state_digest(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_model(device, split_embedding=False, model_seed=42):
    config = json.loads((ROOT / CONFIG).read_text())
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    torch.manual_seed(model_seed)
    model = SPLOTLM(recurrence,
                    expert_intermediate=config["expert_intermediate"])
    model.eval()
    digest = _state_digest(model)
    split_info = None
    if split_embedding:
        split_info = split_embedding_(model)
    model.to(device)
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


def _logit_metrics(reference, candidate):
    difference = candidate - reference
    nrmse = difference.square().mean().sqrt().item() / (
        reference.square().mean().sqrt().item() + 1e-8)
    max_abs = difference.abs().max().item()
    ref_prob = torch.softmax(reference.float(), dim=-1)
    cand_prob = torch.softmax(candidate.float(), dim=-1)
    kl = float((ref_prob * (torch.log(ref_prob + 1e-12)
                            - torch.log(cand_prob + 1e-12))).sum(-1).mean())
    top1 = float((reference.argmax(-1) == candidate.argmax(-1)).float().mean())
    ref_top = reference.topk(10, dim=-1).indices.reshape(-1, 10)
    cand_top = candidate.topk(10, dim=-1).indices.reshape(-1, 10)
    overlap = float(sum(len(set(a.tolist()) & set(b.tolist()))
                        for a, b in zip(ref_top, cand_top))
                    / (10 * ref_top.shape[0]))
    return {"max_abs": max_abs, "normalized_rmse": nrmse, "kl": kl,
            "top1": top1, "top10_overlap": overlap}


def _attention_metrics(reference, candidate):
    difference = candidate - reference
    nrmse = difference.square().mean().sqrt().item() / (
        reference.square().mean().sqrt().item() + 1e-8)
    per_head = []
    for head in range(reference.shape[1]):
        left = reference[:, head, :].flatten()
        right = candidate[:, head, :].flatten()
        left_norm = left.square().sum().sqrt().item()
        right_norm = right.square().sum().sqrt().item()
        if left_norm == 0.0 or right_norm == 0.0:
            per_head.append(None)
        else:
            per_head.append(float(torch.dot(left, right).item()
                                  / (left_norm * right_norm)))
    nonzero = [value for value in per_head if value is not None]
    position_metrics = []
    for index in range(reference.shape[0]):
        left = reference[index].float()
        right = candidate[index].float()
        difference_row = right - left
        denominator = left.square().mean().sqrt().item()
        row_nrmse = difference_row.square().mean().sqrt().item() / (
            denominator + 1e-8)
        row_cosines = []
        for head in range(left.shape[0]):
            a = left[head]
            b = right[head]
            an = a.square().sum().sqrt().item()
            bn = b.square().sum().sqrt().item()
            if an == 0.0 and bn == 0.0:
                row_cosines.append(1.0)
            elif an == 0.0 or bn == 0.0:
                row_cosines.append(0.0)
            else:
                row_cosines.append(float(torch.dot(a, b).item()
                                         / (an * bn)))
        position_metrics.append({
            "position_index": index,
            "normalized_rmse": row_nrmse,
            "min_cosine": min(row_cosines),
            "per_head_cosine": row_cosines,
        })
    return {
        "normalized_rmse": nrmse,
        "max_abs": difference.abs().max().item(),
        "min_cosine": min(nonzero) if nonzero else None,
        "mean_cosine": (sum(nonzero) / len(nonzero)) if nonzero else None,
        "per_head_cosine": per_head,
        "zero_heads": len(per_head) - len(nonzero),
        "heads": len(per_head),
        "positions": position_metrics,
        "position_worst_nrmse": max(
            (item["normalized_rmse"] for item in position_metrics),
            default=None),
        "position_min_cosine": min(
            (item["min_cosine"] for item in position_metrics),
            default=None),
    }


def _concat_capture(capture, key):
    item = capture["data"][key]
    return (torch.cat(item["q"], 0), torch.cat(item["y"], 0),
            torch.cat(item["positions"], 0), torch.cat(item["indices"], 0),
            torch.cat(item["documents"], 0))


def _paired_attention_and_codec(cache, q_rows, query_positions,
                                query_indices, query_documents, spec,
                                codebook, key_tile):
    """Quantise only the BF16 reference cache and attend with the same q.

    Keys are read in bounded chunks, so no whole-cache copy is materialised.
    """
    dtype = spec["dtype"]
    group_size = spec["group_size"]
    scale_dtype = spec["scale_dtype"]
    k_dtype = spec.get("k_dtype", dtype)
    v_dtype = spec.get("v_dtype", dtype)
    device = cache.device
    q = q_rows.to(device).float()
    q_pos = query_positions.to(device)
    q_idx = query_indices.to(device)
    q_doc = query_documents.to(device)
    samples, q_heads, dim = q.shape
    kv_heads = cache.kv_heads
    group = q_heads // kv_heads
    m = torch.full((samples, q_heads), -1e30, dtype=torch.float32,
                   device=device)
    l = torch.zeros_like(m)
    acc = torch.zeros((samples, q_heads, dim), dtype=torch.float32,
                      device=device)
    numerator = denominator = dot = norm_a = norm_b = 0.0
    saturation = 0
    values = 0
    for start in range(0, cache.length, key_tile):
        stop = min(start + key_tile, cache.length)
        k, v, k_pos, k_doc = cache.read(start, stop)
        k_codes, v_codes, k_scale, v_scale = quantize_kv(
            k, v, dtype, codebook, group_size=group_size,
            scale_dtype=scale_dtype, k_dtype=k_dtype, v_dtype=v_dtype)
        k_dec, v_dec = dequantize_kv(
            k_codes, v_codes, k_scale, v_scale, dtype, codebook, dim,
            group_size=group_size, k_dtype=k_dtype, v_dtype=v_dtype)
        for decoded, original in ((k_dec, k), (v_dec, v)):
            difference = decoded - original
            numerator += difference.square().sum().item()
            denominator += original.square().sum().item()
            dot += (decoded * original).sum().item()
            norm_a += decoded.square().sum().item()
            norm_b += original.square().sum().item()
            values += original.numel()
        if k_dtype == "fp8" or v_dtype == "fp8":
            saturation += int((k_codes == 126).sum() + (k_codes == 254).sum()
                              + (v_codes == 126).sum()
                              + (v_codes == 254).sum())
        elif k_dtype == "int8" or v_dtype == "int8":
            saturation += int((k_codes.abs() == 127).sum()
                              + (v_codes.abs() == 127).sum())
        k_heads = k_dec.transpose(0, 1).repeat_interleave(group, dim=0)
        v_heads = v_dec.transpose(0, 1).repeat_interleave(group, dim=0)
        scores = torch.einsum("shd,hcd->shc", q, k_heads) / math.sqrt(dim)
        allowed = ((k_pos[None, :] <= q_pos[:, None])
                   & (k_doc[None, :] == q_doc[:, None]))
        scores = scores.masked_fill(~allowed[:, None, :], -1e30)
        tile_max = scores.amax(-1)
        probs = torch.softmax(scores, dim=-1)
        probs = probs * allowed[:, None, :].to(probs.dtype)
        tile_sum = torch.exp(torch.logsumexp(scores, dim=-1) - tile_max)
        tile_sum = tile_sum * allowed.any(-1)[:, None].to(tile_sum.dtype)
        new_max = torch.maximum(m, tile_max)
        alpha = torch.exp(m - new_max)
        beta = torch.exp(tile_max - new_max)
        contribution = torch.einsum("shc,hcd->shd", probs, v_heads)
        acc = acc * alpha.unsqueeze(-1) \
            + contribution * (beta * tile_sum).unsqueeze(-1)
        l = l * alpha + tile_sum * beta
        m = new_max
    result = acc / l.clamp_min(1e-30).unsqueeze(-1)
    result = torch.where(l.unsqueeze(-1) > 0, result,
                         torch.zeros_like(result))
    codec = {
        "normalized_rmse": math.sqrt(numerator / (denominator + 1e-8)),
        "cosine": dot / (math.sqrt(norm_a * norm_b) + 1e-8),
        "saturation_fraction": saturation / max(values, 1),
        "values": values,
    }
    return result.detach().float().cpu(), codec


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
            raise RuntimeError("an explicit MPS memory fraction or cap is required")
        if not 0 < fraction < 1:
            raise ValueError("invalid MPS fraction")
        torch.mps.set_per_process_memory_fraction(fraction)
        mps_cap_bytes = int(fraction * recommended)
    else:
        recommended = None
        fraction = None
        mps_cap_bytes = None
    if args.moe_dispatch == "dense":
        os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "1"
    else:
        os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
    os.environ.pop("SPLOT_MOE_GROUPED_DISPATCH", None)
    policy = json.loads(Path(args.policy).read_text()) if args.policy else {}
    arm_specs = {name: dict(spec) for name, spec in ARM_SPECS.items()}
    for name, override in policy.get("arms", {}).items():
        if name not in arm_specs:
            arm_specs[name] = {}
        arm_specs[name].update(override)
    if args.bounded_gdn_conv:
        install_bounded_gdn_conv()
    model, config, weight_digest, split_info = _build_model(
        args.device, split_embedding=args.split_embedding,
        model_seed=args.model_seed)
    vocab = config["dense"]["vocab_size"]
    ids = _workload(args.workload, args.length, vocab, args.seed).to(args.device)
    documents = torch.zeros_like(ids)
    positions = torch.arange(args.length, device=args.device)[None, :]
    valid = torch.ones_like(ids, dtype=torch.bool)
    digest = _token_digest(ids)
    arms = [value for value in args.dtypes.split(",") if value]
    if not arms or arms[0] != "bf16":
        raise ValueError("BF16 must be the first paired reference arm")
    if any(value not in arm_specs for value in arms):
        raise ValueError("unknown fidelity arm")
    capture_positions = (sorted(int(value) for value in
                                args.capture_positions.split(","))
                         if args.capture_positions
                         else _capture_positions(args.length,
                                                 args.chunk_size))
    result = {
        "schema": "splot-T0093-fidelity-v2",
        "run_id": run_id,
        "length": args.length,
        "workload": args.workload,
        "seed": args.seed,
        "model_seed": args.model_seed,
        "repeat": args.repeat,
        "repeat_kind": "cold" if args.repeat == 0 else "steady",
        "device": args.device,
        "model_device": str(next(model.parameters()).device),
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
        "moe_dispatch": args.moe_dispatch,
        "implicit_positions": bool(args.implicit_positions),
        "inplace_softmax": bool(args.inplace_softmax),
        "policy": policy,
        "policy_sha256": (hashlib.sha256(Path(args.policy).read_bytes())
                          .hexdigest() if args.policy else None),
        "arm_specs": arm_specs,
        "mps_recommended_bytes": recommended,
        "mps_fraction": fraction,
        "mps_cap_bytes": mps_cap_bytes,
        "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "arms": {},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "failed",
    }
    codebook = E4M3Codebook(args.device)
    reference = None
    try:
        for arm in arms:
            spec = arm_specs[arm]
            writer.write(f"arm-start:{arm}", 0, 1, rung=args.length,
                         arm=arm, dtype=spec["dtype"],
                         token_digest=digest,
                         mps_current=int(torch.mps.current_allocated_memory())
                         if args.device == "mps" else 0,
                         mps_driver=int(torch.mps.driver_allocated_memory())
                         if args.device == "mps" else 0,
                         rss_bytes=0)
            runner = LongContextRunner(
                model, dtype=spec["dtype"], page_size=args.page_size,
                query_tile=args.query_tile, key_tile=args.key_tile,
                device=args.device, capacity=args.length,
                group_size=spec["group_size"],
                scale_dtype=spec["scale_dtype"],
                k_dtype=spec.get("k_dtype"),
                v_dtype=spec.get("v_dtype"),
                layer_kv_dtypes=spec.get("layer_kv_dtypes"),
                implicit_positions=args.implicit_positions,
                inplace_softmax=args.inplace_softmax)
            capture = {
                "layers": set(str(key) for key in runner.caches),
                "positions": set(capture_positions),
                "data": {},
            }
            started = time.monotonic()

            def progress(done, total, active, arm=arm):
                writer.write(
                    f"arm-prefill:{arm}", done, total, rung=args.length,
                    arm=arm, token_digest=digest,
                    cache_bytes=active.cache_bytes(),
                    counters=dict(active.counters),
                    mps_current=int(torch.mps.current_allocated_memory())
                    if args.device == "mps" else 0,
                    mps_driver=int(torch.mps.driver_allocated_memory())
                    if args.device == "mps" else 0,
                    rss_bytes=0)

            with torch.inference_mode():
                logits = runner.prefill(
                    ids, documents, positions, valid,
                    chunk_size=args.chunk_size, project_all=False,
                    progress=progress, capture=capture)
                if args.device == "mps":
                    torch.mps.synchronize()
            seconds = time.monotonic() - started
            logits_cpu = logits.detach().float().cpu()
            record = {
                "arm": arm,
                "spec": spec,
                "seconds": seconds,
                "cache_bytes": runner.cache_bytes(),
                "cache_breakdown": runner.cache_breakdown(),
                "cache_inventory": {
                    str(key): cache.inventory()
                    for key, cache in runner.caches.items()},
                "counters": dict(runner.counters),
                "finite": bool(torch.isfinite(logits).all()),
                "mps_current_bytes": int(torch.mps.current_allocated_memory())
                if args.device == "mps" else None,
                "mps_driver_bytes": int(torch.mps.driver_allocated_memory())
                if args.device == "mps" else None,
                "logits": logits_cpu,
            }
            if arm == "bf16":
                cache_map = {str(key): key for key in runner.caches}
                paired_reference = {}
                candidates = arms[1:]
                for index, candidate in enumerate(candidates):
                    candidate_spec = arm_specs[candidate]
                    writer.write(f"paired-reference:{candidate}", index,
                                 max(len(candidates), 1), rung=args.length,
                                 arm="bf16", token_digest=digest,
                                 cache_bytes=runner.cache_bytes(),
                                 counters=dict(runner.counters),
                                 mps_current=int(
                                     torch.mps.current_allocated_memory())
                                 if args.device == "mps" else 0,
                                 mps_driver=int(
                                     torch.mps.driver_allocated_memory())
                                 if args.device == "mps" else 0,
                                 rss_bytes=0)
                    paired_attention = {}
                    codec_metrics = {}
                    for key in sorted(capture["data"]):
                        q_ref, y_ref, pos_ref, idx_ref, doc_ref = \
                            _concat_capture(capture, key)
                        paired_out, codec = _paired_attention_and_codec(
                            runner.caches[cache_map[key]], q_ref, pos_ref,
                            idx_ref, doc_ref, candidate_spec, codebook,
                            args.key_tile)
                        paired_attention[key] = _attention_metrics(
                            y_ref, paired_out)
                        codec_metrics[key] = codec
                    paired_reference[candidate] = {
                        "attention": paired_attention,
                        "codec": codec_metrics,
                    }
                reference = {
                    "capture": capture, "logits": logits_cpu,
                    "record": record, "paired": paired_reference,
                }
                record["role"] = "reference"
                del runner
                if args.device == "mps":
                    torch.mps.empty_cache()
            else:
                if reference is None:
                    raise RuntimeError("missing BF16 reference")
                record["role"] = "candidate"
                record["logit"] = _logit_metrics(
                    reference["logits"], logits_cpu)
                actual = {}
                for key in sorted(capture["data"]):
                    _, y_ref, _, _, _ = _concat_capture(
                        reference["capture"], key)
                    _, y_target, _, _, _ = _concat_capture(capture, key)
                    actual[key] = _attention_metrics(y_ref, y_target)
                record["actual_attention"] = actual
                if args.stored_oracle:
                    record["stored_oracle"] = run_capture_oracle(
                        runner, capture)
                record["cache_bytes_ratio_to_bf16"] = (
                    record["cache_bytes"]
                    / max(reference["record"]["cache_bytes"], 1))
                record["paired_attention"] = reference["paired"][arm][
                    "attention"]
                record["codec"] = reference["paired"][arm]["codec"]
                del runner
                if args.device == "mps":
                    torch.mps.empty_cache()
                worst_actual = max(
                    (item["normalized_rmse"] for item in actual.values()),
                    default=float("inf"))
                worst_position = max(
                    (item["position_worst_nrmse"] for item in actual.values()
                     if item["position_worst_nrmse"] is not None),
                    default=float("inf"))
                min_cosine = min(
                    (item["min_cosine"] for item in actual.values()
                     if item["min_cosine"] is not None),
                    default=None)
                min_position_cosine = min(
                    (item["position_min_cosine"] for item in actual.values()
                     if item["position_min_cosine"] is not None),
                    default=None)
                gate = {
                    "attention_nrmse_max": 0.10,
                    "attention_cosine_min": 0.99,
                    "logit_nrmse_max": 0.10,
                    "storage_ratio_max": 0.60,
                    "attention_nrmse": worst_actual,
                    "attention_position_nrmse": worst_position,
                    "attention_min_cosine": min_cosine,
                    "attention_position_min_cosine": min_position_cosine,
                    "logit_nrmse": record["logit"]["normalized_rmse"],
                    "storage_ratio": record["cache_bytes_ratio_to_bf16"],
                    "finite": record["finite"],
                    "passed": (
                        worst_actual <= 0.10
                        and worst_position <= 0.10
                        and min_cosine is not None and min_cosine >= 0.99
                        and min_position_cosine is not None
                        and min_position_cosine >= 0.99
                        and record["logit"]["normalized_rmse"] <= 0.10
                        and record["finite"]
                        and record["cache_bytes_ratio_to_bf16"] <= 0.60),
                }
                record["gate"] = gate
            result["arms"][arm] = {
                key: value for key, value in record.items()
                if key != "logits"}
            _write(out / f"fidelity-{args.length}-{args.workload}"
                  f"-s{args.seed}-r{args.repeat}.json", result)
            writer.write(f"arm-done:{arm}", 1, 1, rung=args.length,
                         arm=arm, cache_bytes=record["cache_bytes"],
                         mps_current=record["mps_current_bytes"] or 0,
                         mps_driver=record["mps_driver_bytes"] or 0,
                         rss_bytes=0)
            if args.device == "mps":
                torch.mps.empty_cache()
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
        _write(out / f"fidelity-{args.length}-{args.workload}"
              f"-s{args.seed}-r{args.repeat}.json", result)
        writer.write("failed", 0, 1, rung=args.length,
                     error=result["error"],
                     mps_current=int(torch.mps.current_allocated_memory())
                     if args.device == "mps" else 0,
                     mps_driver=int(torch.mps.driver_allocated_memory())
                     if args.device == "mps" else 0,
                     rss_bytes=0)
        return 1
    result["status"] = "passed"
    result["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime())
    _write(out / f"fidelity-{args.length}-{args.workload}"
          f"-s{args.seed}-r{args.repeat}.json", result)
    writer.write("completed", 1, 1, rung=args.length,
                 mps_current=int(torch.mps.current_allocated_memory())
                 if args.device == "mps" else 0,
                 mps_driver=int(torch.mps.driver_allocated_memory())
                 if args.device == "mps" else 0,
                 rss_bytes=0)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--workload", default="uniform",
                        choices=("uniform", "mixed", "outlier"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--dtypes", default="bf16,fp8g64,int8g64,fp8g32,int8g32")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu"))
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--page-size", type=int, default=2048)
    parser.add_argument("--query-tile", type=int, default=2048)
    parser.add_argument("--key-tile", type=int, default=2048)
    parser.add_argument("--capture-positions", default=None)
    parser.add_argument("--moe-dispatch", default="reference",
                        choices=("reference", "dense"))
    parser.add_argument("--implicit-positions", action="store_true")
    parser.add_argument("--inplace-softmax", action="store_true")
    parser.add_argument("--split-embedding", action="store_true")
    parser.add_argument("--bounded-gdn-conv", action="store_true")
    parser.add_argument("--stored-oracle", action="store_true")
    parser.add_argument("--policy", default=None)
    parser.add_argument("--mps-fraction", type=float, default=None)
    parser.add_argument("--mps-cap-gb", type=float, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--progress", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
