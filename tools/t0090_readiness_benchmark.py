#!/usr/bin/env python3
"""T0090 attempt-003 resource-gated actual M0 accumulation benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch

from optimizers import optimizer_state_inventory
from t0090_benchmark import GIB, _rss, _sample_mps, _sync, gate
from t0090_readiness_common import (ARMS, arm_memory, baseline_step,
                                    build_arm, build_trainer,
                                    make_microbatches)
from splot.mtp import training_objective
from t0091_benchmark import estimate as _base_estimate


def estimate(config, arm, length, batch):
    value = _base_estimate(config, arm, length, batch)
    if arm == "c0":
        extra = 1147649
        value["parameter_count_estimate"] += extra
        value["parameter_bytes"] += extra * 4
        value["gradient_bytes"] += extra * 4
        value["optimizer_state_bytes_upper_bound"] += extra * 4 * 2
        value["control_parameter_extra"] = extra
        value["estimated_peak_bytes"] += extra * 4 * 4
        value["estimated_peak_gib"] = value["estimated_peak_bytes"] / GIB
        value["note"] = (
            "I0 analytical bound plus the exact C0 dense adapter parameter, "
            "gradient and optimizer-state budget.")
    return value


def _digest_tensor(value) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(tensor.shape)).encode())
    digest.update(str(tensor.dtype).encode())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _digest_parameters(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _digest_sparse(sparse):
    if sparse is None:
        return None
    groups = sparse.state_dict()["groups"]
    if not groups:
        return None
    digest = hashlib.sha256()
    for key in sorted(groups):
        digest.update(key.encode())
        for name in ("ids", "m", "v", "step"):
            tensor = groups[key][name].detach().cpu().contiguous()
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _measure(config, arm, device, length, batch, accumulation, repeats,
             warmup, window=None):
    model, base, sparse, policy = build_arm(
        config, arm, seed=0, device=device)
    window = accumulation if window is None else window
    if type(window) is not int or not 1 <= window <= accumulation:
        raise ValueError("window must be in 1..accumulation")
    batches = make_microbatches(
        config, step=0, seed=9, accumulation=window, device=device,
        length=length, batch=batch)
    trainer = build_trainer(model, base, sparse, config, accumulation)
    # Independent label/window oracle; no optimizer or trainer state is used.
    expected_ntp = sum(int(labels[1].ne(-100).sum()) for _, labels in batches)
    expected_offset = sum(int(labels[2].ne(-100).sum()) for _, labels in batches)
    model.eval()
    reference_losses = []
    with torch.no_grad():
        for inputs, labels in batches:
            objective = training_objective(
                model, inputs, labels, mode=config["training"]["mode"],
                loops=config["training"]["loops"],
                depth_weight=config["training"]["depth_weight"],
                offset_weight=config["training"]["offset_weight"],
                balance_weight=config["training"]["balance_weight"])
            reference_losses.append(float(objective.total))
    model.train()
    rows = []
    sample_max_current = sample_max_driver = 0

    def one_step():
        timings = {}
        _sync(device)
        start = time.perf_counter()
        result = trainer.step(
            batches, timings=timings,
            final_window=window < accumulation).__dict__
        _sync(device)
        total = time.perf_counter() - start
        return result, timings, total

    for _ in range(warmup):
        one_step()
        _sync(device)
    if device == "mps":
        torch.mps.empty_cache()
    for _ in range(repeats):
        result, timings, total = one_step()
        if device == "mps":
            sample = _sample_mps()
            sample_max_current = max(sample_max_current, sample["current"])
            sample_max_driver = max(sample_max_driver, sample["driver"])
        rows.append({"timings": timings, "total": total,
                     "loss": result["loss"],
                     "selected_rows": result["selected_rows"],
                     "window_microbatches":
                         result["window_microbatches"],
                     "partial_window": result["partial_window"],
                     "ntp_count": result["ntp_count"],
                     "offset2_count": result["offset2_count"],
                     "count_weighted_final_ntp":
                         result["count_weighted_final_ntp"],
                     "table_update_norm": result["table_update_norm"],
                     "table_update_max_abs":
                         result["table_update_max_abs"]})
    medians = {
        name: statistics.median(row["timings"].get(name, 0.0)
                                for row in rows)
        for name in ("forward", "backward", "gradient_extract",
                     "sparse_prepare", "clip", "base_step", "sparse_apply")}
    medians["total"] = statistics.median(row["total"] for row in rows)
    medians["optimizer_update"] = medians["total"]
    return {
        "repeats": repeats, "warmup": warmup, "rows": rows,
        "parameter_count": sum(parameter.numel()
                               for parameter in model.parameters()),
        "window_microbatches": window,
        "expected_ntp_count": expected_ntp,
        "expected_offset2_count": expected_offset,
        "reference_micro_losses": reference_losses,
        "reference_mean_loss": sum(reference_losses) / len(reference_losses),
        "trainer_policy": trainer.policy(),
        "trainer_topology": trainer.topology_identity(),
        "median_forward_seconds": medians["forward"],
        "median_backward_seconds": medians["backward"],
        "median_gradient_extract_seconds": medians["gradient_extract"],
        "median_sparse_prepare_seconds": medians["sparse_prepare"],
        "median_clip_seconds": medians["clip"],
        "median_base_step_seconds": medians["base_step"],
        "median_sparse_apply_seconds": medians["sparse_apply"],
        "median_total_seconds": medians["total"],
        "median_optimizer_update_seconds": medians["optimizer_update"],
        "loss": rows[-1]["loss"],
        "selected_rows": rows[-1]["selected_rows"],
        "window_microbatches": rows[-1]["window_microbatches"],
        "partial_window": rows[-1]["partial_window"],
        "ntp_count": rows[-1]["ntp_count"],
        "offset2_count": rows[-1]["offset2_count"],
        "count_weighted_final_ntp":
            rows[-1]["count_weighted_final_ntp"],
        "table_update_norm": rows[-1]["table_update_norm"],
        "table_update_max_abs": rows[-1]["table_update_max_abs"],
        "optimizer_policy": policy,
        "optimizer_inventory": optimizer_state_inventory(base),
        "sparse_optimizer_inventory": (sparse.inventory()
                                       if sparse is not None else None),
        "digests": {
            "model": _digest_parameters(model),
            "table": (_digest_tensor(model.memory.table)
                      if arm_memory(arm) else None),
            "sparse_state": _digest_sparse(sparse),
        },
        "mps_sample_max_current_bytes": sample_max_current or None,
        "mps_sample_max_driver_bytes": sample_max_driver or None,
        "mps_allocator_sampling_scope":
            "post-optimizer-update samples; not true device peaks",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accumulation", type=int, required=True)
    parser.add_argument("--window", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--memory-cap-gb", type=float, default=4.0)
    parser.add_argument("--max-available-fraction", type=float, default=0.5)
    parser.add_argument("--reserve-gb", type=float, default=1.5)
    parser.add_argument("--label")
    args = parser.parse_args(argv)
    if args.length < 1 or args.batch < 1 or args.repeats < 1 \
            or args.warmup < 0 or args.accumulation < 1:
        parser.error("positive shape/repeats/accumulation required")
    if args.device == "mps" and not (
            torch.backends.mps.is_built()
            and torch.backends.mps.is_available()):
        print(json.dumps({"status": "blocked",
                          "reason": "MPS unavailable; no fallback"}))
        return 3
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    config["training"]["sequence_length"] = args.length
    config["training"]["batch_size"] = args.batch
    window = args.accumulation if args.window is None else args.window
    if type(window) is not int or not 1 <= window <= args.accumulation:
        parser.error("window must be in 1..accumulation")
    estimate_value = estimate(config, args.arm, args.length, args.batch)
    gate_value = gate(estimate_value, cap=int(args.memory_cap_gb * GIB),
                      fraction=args.max_available_fraction,
                      reserve=int(args.reserve_gb * GIB), device=args.device)
    result = {"schema": "splot-T0090-readiness-phase-v1",
              "label": args.label, "device": args.device, "arm": args.arm,
              "length": args.length, "batch": args.batch,
              "accumulation": args.accumulation,
              "window": window,
              "backend": {"torch": torch.__version__,
                          "cuda": torch.version.cuda,
                          "mps_built": torch.backends.mps.is_built(),
                          "mps_available": torch.backends.mps.is_available(),
                          "silent_fallback": False},
              "envelope": {"estimate": estimate_value, "gate": gate_value},
              "status": "blocked" if not gate_value["allowed"] else "running"}
    if not gate_value["allowed"]:
        result["reason"] = "prospective envelope gate"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                       allow_nan=False) + "\n")
        return 3
    start_wall = time.perf_counter()
    rss_before = _rss()
    try:
        training = _measure(config, args.arm, args.device, args.length,
                            args.batch, args.accumulation, args.repeats,
                            args.warmup, args.window)
        rss_after = _rss()
        mps = None
        if args.device == "mps":
            mps = {"current_allocated": torch.mps.current_allocated_memory(),
                   "driver_allocated": torch.mps.driver_allocated_memory(),
                   "recommended_max": torch.mps.recommended_max_memory(),
                   "sample_max_current":
                   training["mps_sample_max_current_bytes"],
                   "sample_max_driver":
                   training["mps_sample_max_driver_bytes"],
                   "sampling_scope":
                   training["mps_allocator_sampling_scope"]}
        checks = {
            "backend_device": args.device in ("cpu", "mps"),
            "loss_finite": math.isfinite(training["loss"]),
            "optimizer_state_finite":
                training["optimizer_inventory"]["total"]["finite"],
            "phases_positive": all(
                training[name] > 0 for name in
                ("median_forward_seconds", "median_backward_seconds",
                 "median_total_seconds", "median_base_step_seconds")),
            "accumulation_matches": (
                training["window_microbatches"] == window
                and training["ntp_count"] == training["expected_ntp_count"]
                and training["offset2_count"]
                == training["expected_offset2_count"]),
            "partial_window_matches":
                training["partial_window"] == (window < args.accumulation),
            "table_update_finite": math.isfinite(
                training["table_update_norm"])
            and math.isfinite(training["table_update_max_abs"]),
            "sparse_rows_present": (
                not arm_memory(args.arm)
                or (training["sparse_optimizer_inventory"] is not None
                    and training["sparse_optimizer_inventory"]["rows"] > 0)),
            "one_transaction_per_step": (
                not arm_memory(args.arm)
                or training["sparse_optimizer_inventory"]["transactions"]
                == args.repeats + args.warmup),
        }
        result.update({
            "status": "passed" if all(checks.values()) else "failed",
            "parameter_count": training["parameter_count"],
            "checks": checks, "training": training,
            "wall_seconds": time.perf_counter() - start_wall,
            "memory": {"process_max_rss_bytes": max(rss_before, rss_after),
                       "mps": mps}})
    except Exception as exc:
        result["status"] = "blocked"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "device": args.device,
                      "arm": args.arm, "length": args.length,
                      "accumulation": args.accumulation,
              "window": window,
                      "total_s": (result.get("training") or {}).get(
                          "median_total_seconds")}, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
