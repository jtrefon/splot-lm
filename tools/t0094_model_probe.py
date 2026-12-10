#!/usr/bin/env python3
"""T0094 actual SPLOT Nano R2 paired short-cell probe.

Runs the exact qualified-policy T0093 runner and the isolated retention runner
on the same random-weight model, token IDs, chunk partition and capture rows.
Zero-eviction retention must reproduce the exact logits and attention outputs;
the candidate arm is measured against the same exact reference.

Random weights are engineering evidence only, never learned capability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot.dense import GQA  # noqa: E402
from splot.long_context import LongContextRunner  # noqa: E402
from splot.retention import RetentionRunner  # noqa: E402
from t0093_fidelity import (_build_model, _state_digest,  # noqa: E402
                            _token_digest, _workload)
from t0093_policy import QUALIFIED_SPEC, runner_kwargs  # noqa: E402
from t0093_progress import ProgressWriter  # noqa: E402
from t0094_policy import UACRConfig, apply_budget  # noqa: E402


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _metric(reference, candidate):
    reference = reference.float()
    candidate = candidate.float()
    diff = (candidate - reference).norm().item()
    nrmse = diff / max(reference.norm().item(), 1e-12)
    cosine = float(torch.nn.functional.cosine_similarity(
        candidate.flatten(), reference.flatten(), dim=0, eps=1e-8))
    return nrmse, cosine


def _collect_trace(kind, key, payload, positions, documents):
    return kind, key, payload


def _gdn_metric(exact, candidate):
    if exact is None or candidate is None:
        return None
    exact = [item.float().flatten() for item in exact]
    candidate = [item.float().flatten() for item in candidate]
    diff = sum((a - b).pow(2).sum().item() for a, b in zip(exact, candidate))
    norm = sum(a.pow(2).sum().item() for a in exact)
    numerator = sum((a * b).sum().item() for a, b in zip(exact, candidate))
    denominator = math.sqrt(sum(a.pow(2).sum().item() for a in exact)
                            * sum(b.pow(2).sum().item() for b in candidate))
    return {"relative_l2": math.sqrt(diff / max(norm, 1e-12)),
            "cosine": numerator / max(denominator, 1e-12)}


def _cache_token_bytes(cache):
    itemsize = {"int8": 1, "bf16": 2, "fp32": 4, "fp8": 1, "int4": 1}

    def side(dtype, width):
        if dtype in ("bf16", "fp32"):
            return width * itemsize[dtype]
        return width * 1 + 2
    return (side(cache.k_dtype, cache.head_dim)
            + side(cache.v_dtype, cache.head_dim)) * cache.kv_heads + 16


def _capture_positions(length, chunk_size):
    values = {max(0, length // 4), max(0, length // 2),
              max(0, 3 * length // 4), length - 1}
    return sorted(set(values))


def run(args):
    torch.set_num_threads(max(1, args.threads))
    run_id = args.run_id or "t0094-probe"
    writer = ProgressWriter(args.progress, run_id) if args.progress else None
    if args.device == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
            raise RuntimeError("PYTORCH_ENABLE_MPS_FALLBACK must be 0")
        if not (torch.backends.mps.is_built()
                and torch.backends.mps.is_available()):
            raise RuntimeError("MPS unavailable")
        if args.mps_cap_gb:
            recommended = int(torch.mps.recommended_max_memory())
            torch.mps.set_per_process_memory_fraction(
                args.mps_cap_gb * 1024 ** 3 / recommended)
    started = time.perf_counter()
    model, config, weight_digest, _ = _build_model(
        args.device, split_embedding=False, model_seed=args.model_seed)
    vocab = config["dense"]["vocab_size"]
    ids = _workload(args.workload, args.length, vocab, args.seed).to(
        args.device)
    document_ids = torch.zeros_like(ids)
    valid = torch.ones_like(ids, dtype=torch.bool)
    positions = torch.arange(args.length, device=ids.device)[None, :]
    chunk_size = args.chunk_size
    capture_rows = _capture_positions(args.length, chunk_size)
    layers = [("P", 0, i) for i in range(2)] \
        + [("C", r, i) for r in range(1, 3) for i in range(4)] \
        + [("Q", 2, i) for i in range(2)]
    gqa_layers = set()
    for key in layers:
        stage, _, index = key
        block = (model.prelude[index] if stage == "P" else
                 model.core[index] if stage == "C" else model.coda[index])
        if isinstance(block.attn, GQA):
            gqa_layers.add(str(key))
    capture = {"layers": gqa_layers, "positions": set(capture_rows),
               "data": {}}
    routes = {}
    gdn = {}

    def trace(kind, key, payload, trace_positions, documents):
        label = str(key)
        if kind == "route":
            routes.setdefault(label, []).append(
                payload.selected.detach().cpu().clone())
        elif kind == "gdn_state":
            gdn[label] = None if payload is None else tuple(
                item.detach().clone() for item in payload)

    kwargs = runner_kwargs(QUALIFIED_SPEC)
    exact = LongContextRunner(
        model, device=args.device, page_size=2048, query_tile=1024,
        key_tile=2048, implicit_positions=False, inplace_softmax=False,
        full_coda=True, trace=trace, **kwargs)
    def exact_progress(done, total, active):
        if writer is not None:
            writer.write("exact", done, 3 * total)

    exact_logits = exact.prefill(
        ids, document_ids, positions, valid, chunk_size=chunk_size,
        capture=capture, project_all=False, progress=exact_progress)
    exact_seconds = time.perf_counter() - started
    exact_capture = capture["data"]

    parity_capture = {"layers": gqa_layers, "positions": set(capture_rows),
                      "data": {}}
    parity_routes, parity_gdn = {}, {}

    def parity_trace(kind, key, payload, trace_positions, documents):
        label = str(key)
        if kind == "route":
            parity_routes.setdefault(label, []).append(
                payload.selected.detach().cpu().clone())
        elif kind == "gdn_state":
            parity_gdn[label] = None if payload is None else tuple(
                item.detach().clone() for item in payload)

    parity = RetentionRunner(
        model, retention_page_size=args.retention_page_size,
        device=args.device, page_size=args.retention_page_size,
        query_tile=1024, key_tile=2048, implicit_positions=False,
        inplace_softmax=True, full_coda=True, trace=parity_trace, **kwargs)
    def parity_progress(done, total, active):
        if writer is not None:
            writer.write("parity", total + done, 3 * total)

    parity_logits = parity.prefill(
        ids, document_ids, positions, valid, chunk_size=chunk_size,
        capture=parity_capture, project_all=False, progress=parity_progress)
    parity_seconds = time.perf_counter() - started - exact_seconds
    parity_nrmse, parity_cosine = _metric(exact_logits, parity_logits)
    parity_attention = []
    for key, item in exact_capture.items():
        candidate = parity_capture["data"].get(key)
        if candidate is None:
            continue
        for block_index in range(len(item["y"])):
            nrmse, cosine = _metric(item["y"][block_index],
                                    candidate["y"][block_index])
            parity_attention.append({"layer": key,
                                     "block": block_index,
                                     "nrmse": nrmse, "cosine": cosine})
    parity_route = []
    for key, chosen in routes.items():
        other = parity_routes.get(key, [])
        for index, item in enumerate(chosen):
            if index >= len(other):
                continue
            left = set(item[0].tolist())
            right = set(other[index][0].tolist())
            parity_route.append(1.0 - len(left & right) / max(len(left), 1))
    parity_gdn_metric = {key: _gdn_metric(value, parity_gdn.get(key))
                         for key, value in gdn.items()}

    candidate_logits = None
    candidate_capture = None
    candidate_metrics = {"status": "not_run"}
    candidate_seconds = 0.0
    if args.budget is not None:
        candidate_started = time.perf_counter()
        candidate_capture = {"layers": gqa_layers,
                             "positions": set(capture_rows), "data": {}}
        candidate_routes, candidate_gdn = {}, {}
        def candidate_trace(kind, key, payload, trace_positions, documents):
            label = str(key)
            if kind == "route":
                candidate_routes.setdefault(label, []).append(
                    payload.selected.detach().cpu().clone())
            elif kind == "gdn_state":
                candidate_gdn[label] = None if payload is None else tuple(
                    item.detach().clone() for item in payload)

        runner = RetentionRunner(
            model, retention_page_size=args.retention_page_size,
            device=args.device, page_size=args.retention_page_size,
            query_tile=1024, key_tile=2048, implicit_positions=False,
            inplace_softmax=True, full_coda=True, trace=candidate_trace,
            **kwargs)
        config_uacr = UACRConfig(a_value=0.0, b_uncertainty=0.0,
                                 c_recent=0.5, d_recurrence=0.0,
                                 e_salience=1.0, half_life=512.0)

        def hook(runner, end):
            keys = list(runner.caches)
            for key in keys:
                cache = runner.caches[key]
                for page in cache.pages:
                    if page.evicted:
                        continue
                    exposures = max(float(page.stats.get("exposures", 0.0)),
                                    1e-9)
                    if float(page.stats.get("mass", 0.0)) / exposures > \
                            2.0 / max(runner.length, 1):
                        runner.registry_add("/".join(map(str, key)), page)
                cap = int(args.budget * _cache_token_bytes(cache)
                          * args.length)
                apply_budget(
                    cache, cap, args.policy.replace("_token", "").replace(
                        "_demote", ""), stream_seed=args.seed,
                    decision=end, cache_key="/".join(map(str, key)),
                    config=config_uacr,
                    recurrence_fn=lambda page, k=key: runner.recurrence_for(
                        "/".join(map(str, k)), page, len(keys)),
                    routing_interval=chunk_size,
                    token_fallback=args.policy.endswith("_token"))

        def candidate_progress(done, total, active):
            if writer is not None:
                writer.write("candidate", 2 * total + done, 3 * total)

        candidate_logits = runner.prefill(
            ids, document_ids, positions, valid, chunk_size=chunk_size,
            capture=candidate_capture, project_all=False,
            retention_hook=hook, progress=candidate_progress)
        candidate_seconds = time.perf_counter() - candidate_started
        nrmse, cosine = _metric(exact_logits, candidate_logits)
        attention = []
        head_cosines = []
        for key, item in exact_capture.items():
            other = candidate_capture["data"].get(key)
            if other is None:
                continue
            for block_index in range(len(item["y"])):
                block_nrmse, block_cosine = _metric(
                    item["y"][block_index], other["y"][block_index])
                attention.append({"layer": key, "block": block_index,
                                  "nrmse": block_nrmse,
                                  "cosine": block_cosine})
                reference = item["y"][block_index].float()
                candidate_y = other["y"][block_index].float()
                for head in range(reference.shape[-1]):
                    head_cosine = float(torch.nn.functional.cosine_similarity(
                        candidate_y[..., head].flatten(),
                        reference[..., head].flatten(), dim=0, eps=1e-8))
                    head_cosines.append(head_cosine)
        route = []
        for key, chosen in routes.items():
            other = candidate_routes.get(key, [])
            for index, item in enumerate(chosen):
                if index >= len(other):
                    continue
                left = set(item[0].tolist())
                right = set(other[index][0].tolist())
                route.append(1.0 - len(left & right) / max(len(left), 1))
        candidate_metrics = {
            "status": "completed", "budget": args.budget,
            "policy": args.policy,
            "logit_nrmse": nrmse, "logit_cosine": cosine,
            "attention_nrmse_mean": sum(item["nrmse"] for item in attention)
            / max(len(attention), 1),
            "attention_nrmse_worst": max(
                (item["nrmse"] for item in attention), default=None),
            "attention_cosine_min": min(
                (item["cosine"] for item in attention), default=None),
            "sampled_head_cosine_min": min(head_cosines) if head_cosines
            else None,
            "route_flip_mean": sum(route) / max(len(route), 1)
            if route else None,
            "gdn_drift": {key: _gdn_metric(value, candidate_gdn.get(key))
                          for key, value in gdn.items()},
            "cache_bytes": runner.cache_bytes(),
            "cache_breakdown": runner.cache_breakdown(),
            "inventory": runner.inventory(),
            "seconds": candidate_seconds,
            "counters": dict(runner.counters),
        }
        cap_total = sum(int(args.budget * _cache_token_bytes(cache)
                            * args.length) for cache in runner.caches.values())
        candidate_metrics["cap_bytes"] = cap_total
        candidate_metrics["within_cap"] = runner.cache_bytes() <= cap_total
        candidate_metrics["retained_tokens"] = sum(
            cache.retained_tokens() for cache in runner.caches.values())

    payload = {
        "schema": "splot-T0094-model-probe-v1",
        "device": args.device, "length": args.length, "seed": args.seed,
        "model_seed": args.model_seed, "workload": args.workload,
        "chunk_size": chunk_size, "retention_page_size": args.retention_page_size,
        "capture_positions": capture_rows,
        "weight_digest": weight_digest,
        "token_digest": _token_digest(ids),
        "exact": {
            "logits_shape": list(exact_logits.shape),
            "cache_bytes": exact.cache_bytes(),
            "cache_breakdown": exact.cache_breakdown(),
            "inventory": exact.inventory(),
            "seconds": exact_seconds,
            "counters": dict(exact.counters),
        },
        "zero_eviction_parity": {
            "logit_nrmse": parity_nrmse,
            "logit_cosine": parity_cosine,
            "bitwise_equal": bool(torch.equal(exact_logits, parity_logits)),
            "attention": parity_attention,
            "attention_worst_nrmse": max(
                (item["nrmse"] for item in parity_attention), default=None),
            "route_flip_mean": sum(parity_route) / max(len(parity_route), 1)
            if parity_route else None,
            "gdn_drift": parity_gdn_metric,
            "cache_bytes": parity.cache_bytes(),
            "seconds": parity_seconds,
        },
        "candidate": candidate_metrics,
        "total_seconds": time.perf_counter() - started,
        "torch": torch.__version__,
    }
    if writer is not None:
        writer.write("completed", 3 * args.length, 3 * args.length)
    _write(Path(args.out), payload)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--workload", default="uniform")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--retention-page-size", type=int, default=128)
    parser.add_argument("--policy", default="uacr_token")
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--progress", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--mps-cap-gb", type=float, default=0.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with torch.inference_mode():
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
