#!/usr/bin/env python3
"""T0080 bounded CPU/MPS phase characterization for GDN vs stable mixer."""
from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import time
from pathlib import Path

import torch

from splot.mtp import training_objective
from t0080_common import TINY_CONFIG, build_baseline, build_stable, make_batch


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _state_inventory(config: dict, algorithm: str) -> dict:
    dense = config["dense"]
    heads = dense["q_heads"]
    dim = dense["head_dim"]
    width = heads * dim
    model_dim = dense["width"]
    layers = 3
    state_bytes = layers * heads * dim * dim * 4
    history_bytes = layers * 3 * 3 * width * 4
    baseline_params = 4 * model_dim * width + 2 * model_dim * heads \
        + width * model_dim + 4 * 3 * width + 3 * heads * dim * dim
    stable_params = 7 * model_dim * width + width * model_dim \
        + 4 * 3 * width + 3 * heads * dim * dim
    # Projection + convolution + one recurrent read/write/output pass.
    baseline_macs = (4 * model_dim * width + 2 * model_dim * heads
                     + width * model_dim + 4 * 3 * width
                     + 4 * heads * dim * dim)
    stable_macs = (7 * model_dim * width + width * model_dim
                   + 4 * 3 * width + 4 * heads * dim * dim)
    return {
        "algorithm": algorithm,
        "layers": layers,
        "heads": heads,
        "key_dim": dim,
        "value_dim": dim,
        "recurrent_state_bytes": state_bytes,
        "convolution_history_bytes": history_bytes,
        "recurrent_state_bytes_total": state_bytes + history_bytes,
        "estimated_mixer_parameters_baseline": baseline_params,
        "estimated_mixer_parameters_stable": stable_params,
        "estimated_mixer_macs_per_token_baseline": baseline_macs,
        "estimated_mixer_macs_per_token_stable": stable_macs,
        "note": ("Analytical mixer inventory only; model parameter_count is "
                 "measured separately."),
    }


def _measure_training(model, config, device: str, repeats: int = 3) -> dict:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    inputs, labels = make_batch(0, config)
    inputs = tuple(tensor.to(device) for tensor in inputs)
    labels = {key: value.to(device) for key, value in labels.items()}
    rows = []
    for _ in range(repeats):
        optimizer.zero_grad(set_to_none=True)
        _sync(device)
        start = time.perf_counter()
        objective = training_objective(model, inputs, labels, mode="A2",
                                       loops=2)
        _sync(device)
        forward = time.perf_counter() - start
        start = time.perf_counter()
        objective.total.backward()
        _sync(device)
        backward = time.perf_counter() - start
        start = time.perf_counter()
        optimizer.step()
        _sync(device)
        step = time.perf_counter() - start
        rows.append({"forward": forward, "backward": backward, "step": step,
                     "total": forward + backward + step,
                     "loss": float(objective.total.detach())})
    return {
        "repeats": repeats,
        "rows": rows,
        "median_forward_seconds": statistics.median(row["forward"]
                                                     for row in rows),
        "median_backward_seconds": statistics.median(row["backward"]
                                                      for row in rows),
        "median_step_seconds": statistics.median(row["step"] for row in rows),
        "median_total_seconds": statistics.median(row["total"] for row in rows),
        "last_loss": rows[-1]["loss"],
    }


def _measure_prefill(model, config, device: str, repeats: int = 3) -> dict:
    model.eval()
    (input_ids, document_ids, positions, valid), _ = make_batch(0, config)
    input_ids = input_ids[:1, :32] if input_ids.shape[1] >= 32 else input_ids[:1]
    document_ids = document_ids[:1, :input_ids.shape[1]]
    positions = positions[:1, :input_ids.shape[1]]
    valid = valid[:1, :input_ids.shape[1]]
    input_ids = input_ids.to(device)
    document_ids = document_ids.to(device)
    positions = positions.to(device)
    valid = valid.to(device)
    rows = []
    # Untimed MPS/CPU warmup so the first kernel compilation is not a phase
    # measurement; the cache is discarded.
    with torch.no_grad():
        warm = model(input_ids, document_ids, positions, valid, loops=2,
                     readouts=(2,), use_cache=True)
        model(input_ids[:, :1], document_ids[:, -1:], positions[:, -1:] + 1,
              torch.ones((input_ids.shape[0], 1), dtype=torch.bool,
                         device=device), loops=2, readouts=(2,),
              cache=warm.cache, use_cache=True)
    for _ in range(repeats):
        with torch.no_grad():
            _sync(device)
            start = time.perf_counter()
            prefill = model(input_ids, document_ids, positions, valid,
                            loops=2, readouts=(2,), use_cache=True)
            _sync(device)
            prefill_time = time.perf_counter() - start
            cache = prefill.cache
            start = time.perf_counter()
            # One continuation token carries the same document/position.
            last_doc = document_ids[:, -1:]
            last_pos = positions[:, -1:] + 1
            token = input_ids[:, :1].clone()
            model(token, last_doc, last_pos, torch.ones_like(token,
                                                             dtype=torch.bool),
                  loops=2, readouts=(2,), cache=cache, use_cache=True)
            _sync(device)
            continuation_time = time.perf_counter() - start
        rows.append({"prefill": prefill_time,
                     "continuation": continuation_time})
    return {
        "repeats": repeats,
        "rows": rows,
        "sequence_length": int(input_ids.shape[1]),
        "median_prefill_seconds": statistics.median(
            row["prefill"] for row in rows),
        "median_continuation_seconds": statistics.median(
            row["continuation"] for row in rows),
    }


def _measure_model(model, config, device: str, repeats: int) -> dict:
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    training = _measure_training(model, config, device, repeats)
    prefill = _measure_prefill(model, config, device, repeats)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "parameter_count": sum(parameter.numel()
                               for parameter in model.parameters()),
        "active_parameter_count": sum(parameter.numel()
                                      for parameter in model.parameters()),
        "training": training,
        "prefill": prefill,
        "process_max_rss": max(before, after),
        "process_max_rss_units": ("bytes" if platform.system() == "Darwin"
                                  else "kilobytes"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.device == "mps":
        if not (torch.backends.mps.is_built()
                and torch.backends.mps.is_available()):
            print(json.dumps({"status": "blocked",
                              "reason": "MPS unavailable; no fallback"}))
            return 3
        torch.mps.empty_cache()
    torch.set_num_threads(1)
    baseline = build_baseline(TINY_CONFIG, seed=0, device=args.device)
    stable = build_stable(TINY_CONFIG, seed=0, algorithm="scan",
                          device=args.device)
    measurements = {}
    errors = []
    for name, model in (("baseline_gdn", baseline),
                        ("stable_kda_plus", stable)):
        try:
            measurements[name] = _measure_model(
                model, TINY_CONFIG, args.device, args.repeats)
        except Exception as exc:  # report the exact device/backend failure
            measurements[name] = {
                "error": {"type": type(exc).__name__, "message": str(exc)}
            }
            errors.append({"arm": name, "type": type(exc).__name__,
                           "message": str(exc)})
    result = {
        "schema": "splot-T0080-phase-characterization-v1",
        "status": "passed" if not errors else "blocked",
        "device": args.device,
        "backend": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
            "silent_fallback": False,
        },
        "config": TINY_CONFIG,
        "inventory": {
            "gdn": _state_inventory(TINY_CONFIG, "scan"),
            "stable": _state_inventory(TINY_CONFIG, "kda_plus"),
        },
        "baseline_gdn": measurements["baseline_gdn"],
        "stable_kda_plus": measurements["stable_kda_plus"],
        "errors": errors,
        "limitations": [
            "Tiny synthetic shape; not a 30M-100M training or quality result.",
            "No extrapolated CUDA speed claim.",
            "CPU timings are single-threaded and descriptive only.",
            "MPS memory counters are not a full process RSS measurement.",
        ],
    }
    if args.device == "mps":
        result["mps_memory"] = {
            "current_allocated": torch.mps.current_allocated_memory(),
            "driver_allocated": torch.mps.driver_allocated_memory(),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n", encoding="utf-8")
    if errors:
        print(json.dumps({"status": "blocked", "errors": errors},
                         indent=2, sort_keys=True))
        return 3
    print(json.dumps({
        "device": args.device,
        "baseline_total": result["baseline_gdn"]["training"]["median_total_seconds"],
        "stable_total": result["stable_kda_plus"]["training"]["median_total_seconds"],
        "parameter_counts": {
            "baseline": result["baseline_gdn"]["parameter_count"],
            "stable": result["stable_kda_plus"]["parameter_count"],
        },
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
