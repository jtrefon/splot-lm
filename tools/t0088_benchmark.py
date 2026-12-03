#!/usr/bin/env python3
"""T0088 attempt-002 resource-gated actual Nano phase characterization.

One process measures one arm at one shape so allocator/process peaks are not
shared with another arm.  A prospective envelope uses physical parameters,
gradients, optimizer state, recurrent state and an explicit C x C x D chunk
activation estimate before any heavy allocation.  MPS is attested; there is no
silent fallback.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

from optimizers import (assert_optimizer_state_finite, build_optimizer,
                        optimizer_state_inventory)
from splot.mtp import training_objective
from t0080_common import make_batch
from t0088_common import build_baseline, build_stable, load_config
from t0088_representative import _mixer_inventory

GIB = 1024 ** 3


def _host_memory() -> dict:
    if sys.platform == "darwin":
        total = int(subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"], text=True).strip())
        level = int(subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_level"], text=True).strip())
        return {
            "source": "kern.memorystatus_level",
            "total_bytes": total,
            "available_fraction": level / 100.0,
            "available_bytes": int(total * level / 100.0),
        }
    available = None
    total = None
    with open("/proc/meminfo", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
            elif line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
    if available is None or total is None:
        raise RuntimeError("host memory telemetry unavailable")
    return {"source": "MemAvailable", "total_bytes": total,
            "available_fraction": available / total,
            "available_bytes": available}


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def estimate_envelope(config: dict, arm: str, length: int, batch: int,
                      *, activation_growth: float = 1.2) -> dict:
    dense = config["dense"]
    recurrence = config["recurrence"]
    width = dense["width"]
    heads = dense["q_heads"]
    dim = dense["head_dim"]
    vocab = dense["vocab_size"]
    layers = dense["layers"]
    intermediate = dense["intermediate"]
    expert = config["expert_intermediate"]
    loops = recurrence["default_loops"]
    core = recurrence["core"]
    # Physical parameter count from the actual model formulas.
    dense_params = (vocab * width
                    + layers * (width * (2 * heads * dim + 2 * dense["kv_heads"] * dim)
                                + 3 * width * intermediate + 2 * width)
                    + width)
    recurrent_params = dense_params
    mtp_params = recurrent_params + width * width + width
    sparse_extra = 4 * (9 * 3 * width * expert + 8 * width
                        - 3 * width * intermediate)
    hybrid_extra = 3 * ((width * (5 * heads * dim + 2 * heads)
                         + 12 * heads * dim + 2 * heads + dim)
                        - (width * (2 * heads * dim
                                    + 2 * dense["kv_heads"] * dim))) + width * heads * dim
    if arm == "baseline":
        params = mtp_params + sparse_extra + hybrid_extra
    else:
        params = mtp_params + sparse_extra + hybrid_extra
        # Stable mixer replaces three GDN mixers; use the measured delta.
        params += 3 * (3 * width * width - 2 * width * heads) \
            + 3 * (heads * dim - heads)
    chunk = 64
    pair_bytes = (3 * loops * batch * _ceil_div(length, chunk) * heads
                  * chunk * chunk * dim * 4 * 2)
    hidden_bytes = (layers * loops * batch * length * width * 4 * 4)
    moe_bytes = (core * loops * batch * length * expert * 4 * 4)
    state_bytes = 3 * heads * dim * dim * 4 + 3 * 9 * (3 * width) * 4
    parameter_bytes = params * 4
    gradient_bytes = params * 4
    optimizer_bytes = params * 4 * 2
    activation = (pair_bytes + hidden_bytes + moe_bytes) * activation_growth
    total = (parameter_bytes + gradient_bytes + optimizer_bytes
             + state_bytes + activation)
    return {
        "arm": arm,
        "length": length,
        "batch": batch,
        "parameter_count_estimate": params,
        "parameter_bytes": parameter_bytes,
        "gradient_bytes": gradient_bytes,
        "optimizer_state_bytes_upper_bound": optimizer_bytes,
        "recurrent_state_bytes": state_bytes,
        "chunk_pair_bytes": pair_bytes,
        "hidden_activation_bytes": hidden_bytes,
        "moe_activation_bytes": moe_bytes,
        "activation_bytes_with_growth": int(activation),
        "estimated_peak_bytes": int(total),
        "estimated_peak_gib": total / GIB,
        "note": "Analytical upper-bound envelope, not a measured peak.",
    }


def envelope_gate(estimate: dict, *, memory_cap_bytes: int,
                  max_available_fraction: float,
                  reserve_bytes: int, device: str) -> dict:
    host = _host_memory()
    reasons = []
    if estimate["estimated_peak_bytes"] > memory_cap_bytes:
        reasons.append("memory_cap")
    spendable = int(host["available_bytes"] * max_available_fraction)
    if estimate["estimated_peak_bytes"] > spendable:
        reasons.append("available_fraction")
    if host["available_bytes"] - estimate["estimated_peak_bytes"] < reserve_bytes:
        reasons.append("owner_reserve")
    mps = None
    if device == "mps":
        if not (torch.backends.mps.is_built()
                and torch.backends.mps.is_available()):
            reasons.append("mps_unavailable")
        else:
            mps = {
                "recommended_max_bytes": torch.mps.recommended_max_memory(),
                "driver_allocated_bytes_at_gate":
                    torch.mps.driver_allocated_memory(),
            }
            if estimate["estimated_peak_bytes"] > 0.6 * mps[
                    "recommended_max_bytes"]:
                reasons.append("mps_recommended_fraction")
    return {
        "host": host,
        "memory_cap_bytes": memory_cap_bytes,
        "max_available_fraction": max_available_fraction,
        "owner_reserve_bytes": reserve_bytes,
        "spendable_bytes": spendable,
        "mps": mps,
        "allowed": not reasons,
        "reasons": reasons,
    }


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def _rss_bytes() -> tuple[int, str]:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return int(value), "bytes"
    return int(value) * 1024, "bytes_converted_from_kib"


def _measure_training(model, config: dict, device: str, inputs, labels,
                      *, repeats: int, warmup: int) -> dict:
    model.train()
    optimizer, policy = build_optimizer(model, config["training"])
    inputs = tuple(tensor.to(device) for tensor in inputs)
    labels = {key: value.to(device) for key, value in labels.items()}
    for _ in range(warmup):
        optimizer.zero_grad(set_to_none=True)
        objective = training_objective(model, inputs, labels, mode="A2",
                                       loops=config["training"]["loops"])
        objective.total.backward()
        optimizer.step()
        _sync(device)
    if device == "mps":
        torch.mps.empty_cache()
    rows = []
    gradient_finite = None
    mps_peak_current = 0
    mps_peak_driver = 0

    def sample_mps():
        nonlocal mps_peak_current, mps_peak_driver
        if device == "mps":
            mps_peak_current = max(mps_peak_current,
                                   torch.mps.current_allocated_memory())
            mps_peak_driver = max(mps_peak_driver,
                                  torch.mps.driver_allocated_memory())
    for _ in range(repeats):
        optimizer.zero_grad(set_to_none=True)
        _sync(device)
        start = time.perf_counter()
        objective = training_objective(model, inputs, labels, mode="A2",
                                       loops=config["training"]["loops"])
        if not bool(torch.isfinite(objective.total)):
            raise FloatingPointError("non-finite objective")
        _sync(device)
        forward = time.perf_counter() - start
        sample_mps()
        start = time.perf_counter()
        objective.total.backward()
        _sync(device)
        backward = time.perf_counter() - start
        sample_mps()
        if gradient_finite is None:
            gradient_finite = all(
                parameter.grad is None
                or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters())
        start = time.perf_counter()
        optimizer.step()
        _sync(device)
        step = time.perf_counter() - start
        sample_mps()
        assert_optimizer_state_finite(optimizer, stage="benchmark")
        rows.append({
            "forward": forward,
            "backward": backward,
            "native_step": step,
            "total": forward + backward + step,
            "loss": float(objective.total.detach()),
        })
    inventory = optimizer_state_inventory(optimizer)
    return {
        "repeats": repeats,
        "warmup": warmup,
        "rows": rows,
        "median_forward_seconds": statistics.median(
            row["forward"] for row in rows),
        "median_backward_seconds": statistics.median(
            row["backward"] for row in rows),
        "median_native_step_seconds": statistics.median(
            row["native_step"] for row in rows),
        "median_total_seconds": statistics.median(
            row["total"] for row in rows),
        "loss": rows[-1]["loss"],
        "gradient_finite": gradient_finite,
        "optimizer_policy": policy,
        "optimizer_inventory": inventory,
        "mps_phase_peak_current_bytes": (mps_peak_current
                                         if device == "mps" else None),
        "mps_phase_peak_driver_bytes": (mps_peak_driver
                                        if device == "mps" else None),
    }


def _measure_prefill(model, config: dict, device: str, inputs,
                     *, repeats: int, warmup: int) -> dict:
    model.eval()
    length = inputs[0].shape[1]
    row = tuple(tensor[:1, :length] for tensor in inputs)
    row = tuple(tensor.to(device) for tensor in row)
    with torch.no_grad():
        for _ in range(warmup):
            prefill = model(*row, loops=2, readouts=(2,), use_cache=True)
            model(row[0][:, -1:], row[1][:, -1:], row[2][:, -1:] + 1,
                  torch.ones((1, 1), dtype=torch.bool, device=device),
                  loops=2, readouts=(2,), cache=prefill.cache,
                  use_cache=True)
            _sync(device)
        rows = []
        for _ in range(repeats):
            _sync(device)
            start = time.perf_counter()
            prefill = model(*row, loops=2, readouts=(2,), use_cache=True)
            _sync(device)
            prefill_time = time.perf_counter() - start
            start = time.perf_counter()
            model(row[0][:, -1:], row[1][:, -1:], row[2][:, -1:] + 1,
                  torch.ones((1, 1), dtype=torch.bool, device=device),
                  loops=2, readouts=(2,), cache=prefill.cache,
                  use_cache=True)
            _sync(device)
            continuation = time.perf_counter() - start
            rows.append({"prefill": prefill_time,
                         "continuation": continuation})
    return {
        "repeats": repeats,
        "warmup": warmup,
        "length": length,
        "batch": 1,
        "rows": rows,
        "median_prefill_seconds": statistics.median(
            row["prefill"] for row in rows),
        "median_continuation_seconds": statistics.median(
            row["continuation"] for row in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--arm", choices=("baseline", "stable"),
                        required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--memory-cap-gb", type=float, default=4.0)
    parser.add_argument("--max-available-fraction", type=float, default=0.5)
    parser.add_argument("--reserve-gb", type=float, default=1.5)
    args = parser.parse_args(argv)
    if args.length < 1 or args.batch < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("positive shape/repeats and nonnegative warmup required")
    if args.device == "mps" and not (
            torch.backends.mps.is_built()
            and torch.backends.mps.is_available()):
        print(json.dumps({"status": "blocked",
                          "reason": "MPS unavailable; no fallback"}))
        return 3
    torch.set_num_threads(1)
    config = load_config(args.config)
    config["training"]["sequence_length"] = args.length
    config["training"]["batch_size"] = args.batch
    estimate = estimate_envelope(config, args.arm, args.length, args.batch)
    gate = envelope_gate(
        estimate, memory_cap_bytes=int(args.memory_cap_gb * GIB),
        max_available_fraction=args.max_available_fraction,
        reserve_bytes=int(args.reserve_gb * GIB), device=args.device)
    result = {
        "schema": "splot-T0088-phase-v2",
        "device": args.device,
        "arm": args.arm,
        "length": args.length,
        "batch": args.batch,
        "backend": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "mps_built": torch.backends.mps.is_built(),
            "mps_available": torch.backends.mps.is_available(),
            "silent_fallback": False,
        },
        "envelope": {"estimate": estimate, "gate": gate},
        "status": "blocked" if not gate["allowed"] else "running",
    }
    if not gate["allowed"]:
        result["reason"] = "prospective envelope gate"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                       allow_nan=False) + "\n",
                            encoding="utf-8")
        print(json.dumps({"status": "blocked", "reasons": gate["reasons"],
                          "estimate_gib": estimate["estimated_peak_gib"]},
                         indent=2))
        return 3

    build = build_baseline if args.arm == "baseline" else build_stable
    model = build(config, seed=0, device=args.device)
    parameter_count = sum(parameter.numel()
                          for parameter in model.parameters())
    mixer = _mixer_inventory(model)
    inputs, labels = make_batch(0, config)
    try:
        rss_before, rss_units = _rss_bytes()
        training = _measure_training(
            model, config, args.device, inputs, labels,
            repeats=args.repeats, warmup=args.warmup)
        prefill = _measure_prefill(
            model, config, args.device, inputs,
            repeats=args.repeats, warmup=args.warmup)
        rss_after, _ = _rss_bytes()
        mps_memory = None
        if args.device == "mps":
            mps_memory = {
                "current_allocated": torch.mps.current_allocated_memory(),
                "driver_allocated": torch.mps.driver_allocated_memory(),
                "recommended_max": torch.mps.recommended_max_memory(),
                "phase_peak_current":
                    training["mps_phase_peak_current_bytes"],
                "phase_peak_driver":
                    training["mps_phase_peak_driver_bytes"],
            }
        checks = {
            "backend_device": str(next(model.parameters()).device).startswith(
                args.device),
            "no_silent_fallback": True,
            "parameter_count_matches_estimate":
                parameter_count == estimate["parameter_count_estimate"],
            "loss_finite": math.isfinite(training["loss"]),
            "gradient_finite": bool(training["gradient_finite"]),
            "optimizer_state_finite":
                training["optimizer_inventory"]["total"]["finite"],
            "phases_positive": all(
                row["forward"] > 0 and row["backward"] > 0
                and row["native_step"] > 0 for row in training["rows"]),
            "within_envelope_estimate":
                training["optimizer_inventory"]["total"]["bytes"]
                <= estimate["optimizer_state_bytes_upper_bound"],
        }
        result.update({
            "status": "passed" if all(checks.values()) else "failed",
            "parameter_count": parameter_count,
            "mixer": mixer,
            "checks": checks,
            "training": training,
            "prefill": prefill,
            "memory": {
                "process_max_rss_bytes": max(rss_before, rss_after),
                "process_max_rss_units": rss_units,
                "mps": mps_memory,
                "logical_unique_estimate_bytes": (
                    parameter_count * 4 * 2
                    + training["optimizer_inventory"]["total"]["bytes"]
                    + mixer["recurrent_state_bytes"]
                    + mixer["convolution_history_bytes"]),
            },
            "limitations": [
                "One process per arm/shape; synthetic packed batches.",
                "MPS peaks are sampled after forward/backward/native step, "
                "not an OS-wide guarantee.",
                "One CPU thread; no CUDA extrapolation or universal speed "
                "claim.",
                "Native step includes torch.optim.Muon Newton-Schulz cost.",
            ],
        })
    except Exception as exc:
        result["status"] = "blocked"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                       allow_nan=False) + "\n",
                            encoding="utf-8")
        print(json.dumps({"status": "blocked", "error": result["error"]},
                         indent=2))
        return 3
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "device": args.device,
        "arm": args.arm,
        "length": args.length,
        "batch": args.batch,
        "parameter_count": parameter_count,
        "forward_s": training["median_forward_seconds"],
        "backward_s": training["median_backward_seconds"],
        "native_step_s": training["median_native_step_seconds"],
        "total_s": training["median_total_seconds"],
        "prefill_s": prefill["median_prefill_seconds"],
        "continuation_s": prefill["median_continuation_seconds"],
        "max_rss": result["memory"]["process_max_rss_bytes"],
        "mps": mps_memory,
    }, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
