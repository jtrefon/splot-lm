#!/usr/bin/env python3
"""T0096 bounded actual-model parity and precision-arm probe.

One fresh process runs one model/device/length cell.  It checks that
zero-eviction retention is bitwise equal to the exact T0093 runner for both
BF16 and the qualified mixed INT8/BF16 layout, then measures the precision
arms against the full BF16 reference at matched physical budgets.

A random fixture is correctness evidence only.  A trained checkpoint is never
substituted by random weights, and no learned claim is made here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot.long_context import LongContextRunner  # noqa: E402
from splot.retention import RetentionRunner  # noqa: E402
from t0093_fidelity import _state_digest, _token_digest, _workload  # noqa: E402
from t0093_policy import QUALIFIED_SPEC, runner_kwargs  # noqa: E402
from t0093_progress import ProgressWriter  # noqa: E402
from t0094_policy import UACRConfig  # noqa: E402
from t0096_checkpoint import admit, build_fixture, build_model  # noqa: E402
from t0096_policy import ARMS, apply_precision_budget  # noqa: E402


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
    return {"nrmse": diff / max(reference.norm().item(), 1e-12),
            "cosine": float(torch.nn.functional.cosine_similarity(
                candidate.flatten(), reference.flatten(), dim=0, eps=1e-8))}


def _peak_rss_mb():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 ** 2 if sys.platform == "darwin" else 1024
    return value / divisor


def _group_size(model):
    return max(1, min(64, int(model.config.dense.head_dim)))


def _options(model, tier):
    group = _group_size(model)
    if tier == "bf16":
        return {"dtype": "bf16", "group_size": group,
                "scale_dtype": "float32"}
    options = runner_kwargs(QUALIFIED_SPEC)
    options["group_size"] = group
    return options


def _mps_driver_bytes():
    if torch.backends.mps.is_available() and torch.device("mps").type == "mps":
        try:
            return int(torch.mps.driver_allocated_memory())
        except Exception:
            return None
    return None


def _capture_positions(length):
    return sorted({max(0, length // 4), max(0, length // 2),
                   max(0, 3 * length // 4), length - 1})


def _cache_token_bytes(cache):
    """Per-token physical layout bytes, matching the trace lane accounting."""
    itemsize = {"int8": 1, "bf16": 2, "fp32": 4, "fp8": 1, "int4": 1}

    def side(dtype, width):
        if dtype in ("bf16", "fp32"):
            return width * itemsize[dtype]
        return width * 1 + 2
    return (side(cache.k_dtype, cache.head_dim)
            + side(cache.v_dtype, cache.head_dim)) * cache.kv_heads + 16


def run(args):
    torch.set_num_threads(max(1, args.threads))
    writer = ProgressWriter(args.progress, args.run_id) if args.progress else None
    latest = {"cache_bytes": 0}

    def progress(stage, done, total):
        if writer is not None:
            writer.write(stage, done, total,
                         mps_driver=(_mps_driver_bytes()
                                     if args.device == "mps" else None),
                         cache_bytes=latest["cache_bytes"])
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
    fixture = not args.manifest
    if fixture:
        root = Path(args.fixture_root or Path(args.out).parent / "fixture")
        info = build_fixture(root)
        config = json.loads(Path(info["config"]).read_text())
        model, _ = build_model(config, args.device)
        state = torch.load(info["checkpoint"], map_location="cpu",
                           weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        admission = admit(info["manifest"], device=args.device,
                          allow_fixture=True)
        mode = "fixture"
    else:
        admission = admit(args.manifest, device=args.device)
        if admission["status"] != "admitted":
            payload = {"schema": "splot-T0096-model-probe-v1",
                       "status": "blocked", "admission": admission}
            _write(Path(args.out), payload)
            return 0
        manifest = json.loads(Path(args.manifest).read_text())
        base = Path(args.manifest).parent
        config = json.loads((base / manifest["config"]["path"]).read_text())
        model, _ = build_model(config, args.device)
        state = torch.load((base / manifest["checkpoint"]["path"]),
                           map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        mode = "trained"
    model.eval()
    weight_digest = _state_digest(model)
    vocab = int(config["dense"]["vocab_size"])
    ids = _workload(args.workload, args.length, vocab, args.seed).to(args.device)
    document_ids = torch.zeros_like(ids)
    valid = torch.ones_like(ids, dtype=torch.bool)
    positions = torch.arange(args.length, device=args.device)[None, :]
    capture_rows = _capture_positions(args.length)
    layers = [("P", 0, i) for i in range(2)] \
        + [("C", r, i) for r in range(1, 3) for i in range(4)] \
        + [("Q", 2, i) for i in range(2)]

    def capture_map():
        from splot.dense import GQA
        keys = set()
        for key in layers:
            stage, _, index = key
            block = (model.prelude[index] if stage == "P" else
                     model.core[index] if stage == "C" else model.coda[index])
            if isinstance(block.attn, GQA):
                keys.add(str(key))
        return keys

    gqa_layers = capture_map()

    def run_exact(tier):
        capture = {"layers": gqa_layers, "positions": set(capture_rows),
                   "data": {}}
        options = _options(model, tier)
        runner = LongContextRunner(
            model, device=args.device, page_size=2048, query_tile=1024,
            key_tile=2048, implicit_positions=False, inplace_softmax=False,
            full_coda=True, **options)
        started_run = time.perf_counter()
        logits = runner.prefill(
            ids, document_ids, positions, valid, chunk_size=args.chunk_size,
            capture=capture, project_all=False)
        return {"logits": logits, "capture": capture["data"],
                "seconds": time.perf_counter() - started_run,
                "cache_bytes": runner.cache_bytes(),
                "inventory": runner.inventory(),
                "cache_token_bytes": {"/".join(map(str, key)):
                                      int(_cache_token_bytes(cache))
                                      for key, cache in runner.caches.items()},
                "breakdown": runner.cache_breakdown()}

    def run_retention(tier, arm_name=None, fraction=None, full_bytes=None):
        capture = {"layers": gqa_layers, "positions": set(capture_rows),
                   "data": {}}
        options = _options(model, tier)
        runner = RetentionRunner(
            model, retention_page_size=args.retention_page_size,
            device=args.device, page_size=args.retention_page_size,
            query_tile=1024, key_tile=2048, implicit_positions=False,
            inplace_softmax=True, full_coda=True, **options)
        caps = {}
        counters = {"demoted": 0, "evicted": 0, "compacted": 0}
        if arm_name is not None:
            arm = ARMS[arm_name]

            def hook(active_runner, _end):
                for key in list(active_runner.caches):
                    cache = active_runner.caches[key]
                    label = "/".join(map(str, key))
                    if full_bytes is None or label not in full_bytes:
                        continue
                    cap = int(fraction * full_bytes[label])
                    caps[label] = cap
                    record = apply_precision_budget(
                        cache, cap, arm, config=UACRConfig(
                            a_value=0.0, b_uncertainty=0.0, c_recent=0.5,
                            d_recurrence=0.0, e_salience=1.0),
                        stream_seed=args.seed, decision=_end,
                        cache_key=label)
                    counters["demoted"] += len(record.get("demoted_pages", []))
                    counters["evicted"] += len(record.get("evicted_pages", []))
                    counters["compacted"] += len(
                        record.get("token_compacted_pages", []))
            hook_fn = hook
        else:
            hook_fn = None
        started_run = time.perf_counter()
        logits = runner.prefill(
            ids, document_ids, positions, valid, chunk_size=args.chunk_size,
            capture=capture, project_all=False, retention_hook=hook_fn)
        return {"logits": logits, "capture": capture["data"],
                "seconds": time.perf_counter() - started_run,
                "cache_bytes": runner.cache_bytes(),
                "inventory": runner.inventory(),
                "breakdown": runner.cache_breakdown(),
                "caps": caps, "counters": counters,
                "within_cap": runner.cache_bytes() <= sum(caps.values())
                if caps else None}

    exact_bf16 = run_exact("bf16")
    latest["cache_bytes"] = exact_bf16["cache_bytes"]
    progress("exact_bf16", 1, 5)
    zero_bf16 = run_retention("bf16")
    latest["cache_bytes"] = zero_bf16["cache_bytes"]
    progress("zero_bf16", 2, 5)
    exact_mixed = run_exact("mixed")
    latest["cache_bytes"] = exact_mixed["cache_bytes"]
    progress("exact_mixed", 3, 5)
    zero_mixed = run_retention("mixed")
    latest["cache_bytes"] = zero_mixed["cache_bytes"]
    progress("zero_mixed", 4, 5)
    full_mixed = {label: int(per_token * args.length)
                  for label, per_token in
                  exact_mixed["cache_token_bytes"].items()}
    candidates = {}
    for arm_name in args.arms:
        for fraction in args.fractions:
            candidate = run_retention("mixed", arm_name=arm_name,
                                      fraction=fraction,
                                      full_bytes=full_mixed)
            candidates[f"{arm_name}@{fraction}"] = {
                **{key: candidate[key] for key in
                   ("seconds", "cache_bytes", "breakdown", "caps",
                    "counters", "within_cap")},
                "logit_metrics_vs_bf16": _metric(
                    exact_bf16["logits"], candidate["logits"]),
                "cache_keys": list(candidate["caps"]),
            }
    latest["cache_bytes"] = exact_mixed["cache_bytes"]
    progress("candidates", 5, 5)
    payload = {
        "schema": "splot-T0096-model-probe-v1",
        "mode": mode, "status": "completed", "device": args.device,
        "length": args.length, "seed": args.seed, "workload": args.workload,
        "chunk_size": args.chunk_size,
        "retention_page_size": args.retention_page_size,
        "weight_digest": weight_digest,
        "token_digest": _token_digest(ids),
        "admission_status": admission["status"],
        "admission_reasons": admission["reasons"],
        "gqa_layers": sorted(gqa_layers),
        "exact_bf16": {key: exact_bf16[key] for key in
                       ("seconds", "cache_bytes", "breakdown")},
        "exact_mixed": {key: exact_mixed[key] for key in
                        ("seconds", "cache_bytes", "breakdown")},
        "zero_eviction_bf16": {
            "bitwise_equal": bool(torch.equal(exact_bf16["logits"],
                                              zero_bf16["logits"])),
            "logit_metrics": _metric(exact_bf16["logits"],
                                     zero_bf16["logits"]),
            "cache_bytes": zero_bf16["cache_bytes"]},
        "zero_eviction_mixed": {
            "bitwise_equal": bool(torch.equal(exact_mixed["logits"],
                                              zero_mixed["logits"])),
            "logit_metrics": _metric(exact_mixed["logits"],
                                     zero_mixed["logits"]),
            "cache_bytes": zero_mixed["cache_bytes"]},
        "mixed_full_metrics_vs_bf16": _metric(exact_bf16["logits"],
                                              exact_mixed["logits"]),
        "full_mixed_cache_bytes": sum(full_mixed.values()),
        "candidates": candidates,
        "peak_rss_mb": _peak_rss_mb(),
        "mps_allocated_bytes": (int(torch.mps.current_allocated_memory())
                                if args.device == "mps" else None),
        "mps_driver_bytes": (_mps_driver_bytes()
                             if args.device == "mps" else None),
        "total_seconds": time.perf_counter() - started,
        "torch": torch.__version__,
        "device_name": (torch.backends.mps.is_available() and "mps"
                        if args.device == "mps" else platform.machine()),
    }
    progress("completed", 5, 5)
    _write(Path(args.out), payload)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--fixture-root", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--workload", default="mixed")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--retention-page-size", type=int, default=128)
    parser.add_argument("--fractions", default="0.5,0.25")
    parser.add_argument("--arms", default="demote_evict,demote_token")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--mps-cap-gb", type=float, default=0.0)
    parser.add_argument("--progress", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    args.fractions = tuple(float(item) for item in args.fractions.split(",")
                           if item)
    args.arms = tuple(item for item in args.arms.split(",") if item)
    with torch.inference_mode():
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
