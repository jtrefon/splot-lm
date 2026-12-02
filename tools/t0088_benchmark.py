#!/usr/bin/env python3
"""T0088 actual-Nano CPU/MPS native-optimizer phase characterization."""
from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import time
from pathlib import Path

import torch

from optimizers import build_optimizer, optimizer_state_inventory
from splot.mtp import training_objective
from t0080_benchmark import _measure_prefill, _state_inventory
from t0080_common import make_batch
from t0088_common import build_baseline, build_stable, load_config


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _measure_training(model, config: dict, device: str,
                      repeats: int = 3) -> dict:
    model.train()
    optimizer, policy = build_optimizer(model, config["training"])
    inputs, labels = make_batch(0, config)
    inputs = tuple(tensor.to(device) for tensor in inputs)
    labels = {key: value.to(device) for key, value in labels.items()}
    rows = []
    for _ in range(repeats):
        optimizer.zero_grad(set_to_none=True)
        _sync(device)
        start = time.perf_counter()
        objective = training_objective(model, inputs, labels, mode="A2",
                                       loops=config["training"]["loops"])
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
        "median_forward_seconds": statistics.median(
            row["forward"] for row in rows),
        "median_backward_seconds": statistics.median(
            row["backward"] for row in rows),
        "median_step_seconds": statistics.median(
            row["step"] for row in rows),
        "median_total_seconds": statistics.median(
            row["total"] for row in rows),
        "optimizer_policy": policy,
        "optimizer_state": optimizer_state_inventory(optimizer),
    }


def _measure_model(model, config: dict, device: str, repeats: int) -> dict:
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
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.sequence_length < 1 or args.batch_size < 1:
        parser.error("positive repeats/sequence length/batch size required")
    if args.device == "mps":
        if not (torch.backends.mps.is_built()
                and torch.backends.mps.is_available()):
            print(json.dumps({"status": "blocked",
                              "reason": "MPS unavailable; no fallback"}))
            return 3
        torch.mps.empty_cache()
    torch.set_num_threads(1)
    config = load_config(args.config)
    config["training"]["sequence_length"] = args.sequence_length
    config["training"]["batch_size"] = args.batch_size
    baseline = build_baseline(config, seed=0, device=args.device)
    stable = build_stable(config, seed=0, device=args.device)
    rows = {}
    errors = []
    for name, model in (("baseline_gdn", baseline),
                        ("stable_kda_plus", stable)):
        try:
            rows[name] = _measure_model(model, config, args.device,
                                        args.repeats)
        except Exception as exc:
            rows[name] = {"error": {"type": type(exc).__name__,
                                    "message": str(exc)}}
            errors.append({"arm": name, "type": type(exc).__name__,
                           "message": str(exc)})
    result = {
        "schema": "splot-T0088-phase-characterization-v1",
        "status": "passed" if not errors else "blocked",
        "device": args.device,
        "backend": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
            "silent_fallback": False,
        },
        "config": config,
        "inventory": {
            "baseline_gdn": _state_inventory(config, "chunk64"),
            "stable_kda_plus": _state_inventory(config, "kda_plus"),
        },
        "baseline_gdn": rows["baseline_gdn"],
        "stable_kda_plus": rows["stable_kda_plus"],
        "errors": errors,
        "limitations": [
            "Synthetic packed batches; not corpus training or quality.",
            "Sequence/batch are deliberately small overrides on the actual Nano shape.",
            "No CUDA extrapolation; device timings are descriptive.",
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
    print(json.dumps({
        "status": result["status"],
        "device": args.device,
        "baseline_params": result["baseline_gdn"].get("parameter_count"),
        "stable_params": result["stable_kda_plus"].get("parameter_count"),
        "errors": errors,
    }, indent=2, sort_keys=True))
    return 0 if not errors else 3


if __name__ == "__main__":
    raise SystemExit(main())
