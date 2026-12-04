#!/usr/bin/env python3
"""T0091 resource-gated actual SPLOT I0/router/M0/router phase benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch

from optimizers import (assert_optimizer_state_finite, build_optimizer,
                        optimizer_state_inventory)
from splot.moe import routing_summary
from t0090_benchmark import GIB, _host_memory, _rss, _sample_mps, _sync, gate
from t0091_common import (build_baseline, build_m0, build_optimizers,
                          load_config, make_bilingual_packed_batch,
                          pass_router_parameters, route_report)

ARMS = ("i0", "i0_router", "m0", "m0_router")


def _memory_arm(arm: str) -> bool:
    return arm.startswith("m0")


def _router_arm(arm: str) -> bool:
    return arm.endswith("router")


def estimate(config: dict, arm: str, length: int, batch: int) -> dict:
    dense = config["dense"]
    width, heads, dim = dense["width"], dense["q_heads"], dense["head_dim"]
    vocab, layers = dense["vocab_size"], dense["layers"]
    intermediate = dense["intermediate"]
    expert = config["expert_intermediate"]
    loops, core = config["recurrence"]["default_loops"], config["recurrence"]["core"]
    dense_params = (vocab * width
                    + layers * (width * (2 * heads * dim
                                         + 2 * dense["kv_heads"] * dim)
                                + 3 * width * intermediate + 2 * width)
                    + width)
    sparse_extra = 4 * (9 * 3 * width * expert + 8 * width
                        - 3 * width * intermediate)
    hybrid_extra = 3 * ((width * (5 * heads * dim + 2 * heads)
                         + 12 * heads * dim + 2 * heads + dim)
                        - (width * (2 * heads * dim
                                    + 2 * dense["kv_heads"] * dim))) + width * heads * dim
    params = dense_params + width * width + width + sparse_extra + hybrid_extra
    router_extra = 4 * width * 8 if _router_arm(arm) else 0
    params += router_extra
    memory_extra = 0
    table_bytes = 0
    if _memory_arm(arm):
        memory = config["memory"]
        k_width = (len(memory["orders"]) * memory["heads"]
                   * memory["row_dim"])
        memory_extra = (len(memory["orders"]) * memory["heads"] * memory["rows"]
                        * memory["row_dim"]
                        + k_width * width + 2 * width + 1)
        table_bytes = (len(memory["orders"]) * memory["heads"]
                       * memory["rows"] * memory["row_dim"] * 4)
    params += memory_extra
    chunk = 64
    pair_bytes = (3 * loops * batch * ((length + chunk - 1) // chunk)
                  * heads * chunk * chunk * dim * 4 * 2)
    hidden_bytes = layers * loops * batch * length * width * 4 * 4
    moe_bytes = core * loops * batch * length * expert * 4 * 4
    address_rows = (len(config["memory"]["orders"]) * config["memory"]["heads"]
                    if _memory_arm(arm) else 0)
    address_bytes = batch * length * (address_rows * 9 + 25) \
        if _memory_arm(arm) else 0
    state_bytes = 3 * heads * dim * dim * 4 + 3 * 9 * 3 * width * 4
    parameter_bytes = params * 4
    gradient_bytes = params * 4
    optimizer_bytes = params * 4 * 2
    sparse_upper = table_bytes * 2
    activation = (pair_bytes + hidden_bytes + moe_bytes + address_bytes) * 1.2
    total = (parameter_bytes + gradient_bytes + optimizer_bytes
             + sparse_upper + state_bytes + activation)
    return {
        "arm": arm, "length": length, "batch": batch,
        "parameter_count_estimate": params,
        "router_parameter_extra": router_extra,
        "parameter_bytes": parameter_bytes,
        "gradient_bytes": gradient_bytes,
        "optimizer_state_bytes_upper_bound": optimizer_bytes,
        "sparse_table_state_upper_bound": sparse_upper,
        "table_bytes": table_bytes,
        "recurrent_state_bytes": state_bytes,
        "chunk_pair_bytes": pair_bytes,
        "hidden_activation_bytes": hidden_bytes,
        "moe_activation_bytes": moe_bytes,
        "address_activation_bytes": address_bytes,
        "activation_bytes_with_growth": int(activation),
        "estimated_peak_bytes": int(total),
        "estimated_peak_gib": total / GIB,
        "note": "Analytical upper bound; not a measured peak.",
    }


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


def _route_characterization(model, inputs, config):
    model.eval()
    with torch.no_grad():
        out = model(*inputs, loops=2, readouts=(1, 2))
    summary = routing_summary(out.routing, inputs[1], inputs[2])
    width = config["dense"]["width"]
    expert_width = config["expert_intermediate"]
    active = 0
    per_pass = {}
    for key, route in out.routing:
        tokens = int(route.probabilities.shape[0])
        if key[0] == "C":
            active += int(route.selected.numel()) * 3 * width * expert_width
            active += tokens * 3 * width * expert_width
            active += tokens * width * 8
            entry = per_pass.setdefault(str(key[1]), {
                "assignments": 0, "tokens": 0, "entropy_sum": 0.0,
                "time_overlap_sum": 0.0, "time_overlap_count": 0,
                "depth_overlap_sum": 0.0, "depth_overlap_count": 0,
                "load": [0] * 8})
            entry["assignments"] += int(route.selected.numel())
            entry["tokens"] += tokens
            entry["entropy_sum"] += float(
                (-torch.special.xlogy(route.probabilities,
                                      route.probabilities).sum(-1).sum()))
            value = summary[key]
            if value["time_overlap"] is not None:
                entry["time_overlap_sum"] += value["time_overlap"]
                entry["time_overlap_count"] += 1
            if value["depth_overlap"] is not None:
                entry["depth_overlap_sum"] += value["depth_overlap"]
                entry["depth_overlap_count"] += 1
            entry["load"] = [left + right for left, right in
                             zip(entry["load"], value["assignments"])]
    for entry in per_pass.values():
        entry["entropy"] = entry.pop("entropy_sum") / max(1, entry["tokens"])
        entry["time_overlap"] = (entry.pop("time_overlap_sum")
                                 / max(1, entry.pop("time_overlap_count")))
        entry["depth_overlap"] = (entry.pop("depth_overlap_sum")
                                  / max(1, entry.pop("depth_overlap_count")))
    return {"per_pass": per_pass, "active_macs": active,
            "physical_balance": route_report(out.routing)["physical_balance"],
            "blocks": len([key for key, _ in out.routing if key[0] == "C"])}


def _measure_address_plan(model, inputs, repeats):
    rows = []
    for _ in range(repeats):
        start = time.perf_counter()
        plan = model.build_memory_address_plan(*inputs)
        rows.append(time.perf_counter() - start)
    return plan, {"median_seconds": statistics.median(rows),
                  "repeats": repeats,
                  "metadata_bytes": plan.metadata_bytes,
                  "transfer_bytes": plan.transfer_bytes,
                  "lookups": plan.stats["lookups"],
                  "rows_used": plan.stats["rows_used"],
                  "collisions": plan.stats["collisions"]}


def _measure_training(model, arm, config, device, inputs, labels, plan,
                      repeats, warmup):
    model.train()
    if _memory_arm(arm):
        base, sparse, policy = build_optimizers(model, config)
    else:
        base, policy = build_optimizer(model, config["training"])
        sparse = None
    inputs = tuple(tensor.to(device) for tensor in inputs)
    labels = {key: value.to(device) for key, value in labels.items()}

    def build_objective():
        from t0090_common import objective_with_plan
        return objective_with_plan(model, inputs, labels, config,
                                   address_plan=plan if _memory_arm(arm)
                                   else None)

    def one_step():
        base.zero_grad(set_to_none=True)
        _sync(device)
        start = time.perf_counter()
        objective = build_objective()
        _sync(device)
        forward = time.perf_counter() - start
        start = time.perf_counter()
        objective.total.backward()
        _sync(device)
        backward = time.perf_counter() - start
        router_norms = {name: float(parameter.grad.norm())
                        for name, parameter in
                        pass_router_parameters(model).items()
                        if parameter.grad is not None}
        if _memory_arm(arm):
            start = time.perf_counter()
            handle = model.memory.pending_handle
            grads = model.memory.compact_row_grads(handle)
            _sync(device)
            extract = time.perf_counter() - start
            start = time.perf_counter()
            prepared = sparse.prepare(grads)
            _sync(device)
            sparse_prepare = time.perf_counter() - start
            start = time.perf_counter()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            _sync(device)
            clip = time.perf_counter() - start
            start = time.perf_counter()
            base.step()
            _sync(device)
            base_step = time.perf_counter() - start
            start = time.perf_counter()
            sparse.apply(prepared)
            _sync(device)
            sparse_apply = time.perf_counter() - start
            model.memory.clear_compact_grads(handle)
            sparse_step = extract + sparse_prepare + clip + base_step + sparse_apply
            selected = prepared.selected_rows
            zero = prepared.zero_rows
        else:
            start = time.perf_counter()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            _sync(device)
            clip = time.perf_counter() - start
            start = time.perf_counter()
            base.step()
            _sync(device)
            base_step = time.perf_counter() - start
            extract = sparse_prepare = sparse_apply = 0.0
            sparse_step = clip + base_step
            selected = zero = 0
        return {"forward": forward, "backward": backward,
                "gradient_extract": extract, "sparse_prepare": sparse_prepare,
                "clip": clip, "base_step": base_step,
                "sparse_apply": sparse_apply, "sparse_step": sparse_step,
                "native_step": sparse_step,
                "total": forward + backward + sparse_step,
                "loss": float(objective.total.detach()),
                "grad_norm": float(norm),
                "selected_rows": selected, "zero_rows": zero,
                "router_grad_norms": router_norms}

    for _ in range(warmup):
        one_step()
        _sync(device)
    if device == "mps":
        torch.mps.empty_cache()
    rows = []
    peak_current = peak_driver = 0
    gradient_finite = None
    for _ in range(repeats):
        _sync(device)
        row = one_step()
        if device == "mps":
            sample = _sample_mps()
            peak_current = max(peak_current, sample["current"])
            peak_driver = max(peak_driver, sample["driver"])
        if gradient_finite is None:
            gradient_finite = all(
                parameter.grad is None
                or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters())
        assert_optimizer_state_finite(base, "benchmark")
        rows.append(row)
    memory = optimizer_state_inventory(base)
    sparse_stats = sparse.inventory() if sparse is not None else None
    medians = {name: statistics.median(row[name] for row in rows)
               for name in ("forward", "backward", "gradient_extract",
                            "sparse_prepare", "clip", "base_step",
                            "sparse_apply", "sparse_step", "native_step",
                            "total")}
    return {"repeats": repeats, "warmup": warmup, "rows": rows,
            "median_forward_seconds": medians["forward"],
            "median_backward_seconds": medians["backward"],
            "median_gradient_extract_seconds": medians["gradient_extract"],
            "median_sparse_prepare_seconds": medians["sparse_prepare"],
            "median_clip_seconds": medians["clip"],
            "median_base_step_seconds": medians["base_step"],
            "median_sparse_apply_seconds": medians["sparse_apply"],
            "median_sparse_step_seconds": medians["sparse_step"],
            "median_native_step_seconds": medians["native_step"],
            "median_total_seconds": medians["total"],
            "loss": rows[-1]["loss"], "gradient_finite": gradient_finite,
            "optimizer_policy": policy,
            "optimizer_inventory": memory,
            "sparse_optimizer_inventory": sparse_stats,
            "digests": {
                "model": _digest_parameters(model),
                "table": (_digest_tensor(model.memory.table)
                          if _memory_arm(arm) else None),
                "sparse_state": _digest_sparse(sparse),
            },
            "mps_phase_peak_current_bytes": peak_current or None,
            "mps_phase_peak_driver_bytes": peak_driver or None}


def _measure_prefill(model, config, device, inputs, repeats, warmup):
    model.eval()
    length = inputs[0].shape[1]
    prefix_length = max(1, length - 1)
    row = tuple(tensor[:1, :prefix_length].to(device) for tensor in inputs)
    continuation = tuple(tensor[:1, prefix_length:length].to(device)
                         for tensor in inputs)
    rows = []
    with torch.no_grad():
        for _ in range(warmup):
            prefill = model(*row, loops=2, readouts=(2,), use_cache=True)
            model(continuation[0], continuation[1], continuation[2],
                  continuation[3], loops=2, readouts=(2,),
                  cache=prefill.cache, use_cache=True)
            _sync(device)
        for _ in range(repeats):
            _sync(device)
            start = time.perf_counter()
            prefill = model(*row, loops=2, readouts=(2,), use_cache=True)
            _sync(device)
            prefill_time = time.perf_counter() - start
            start = time.perf_counter()
            model(continuation[0], continuation[1], continuation[2],
                  continuation[3], loops=2, readouts=(2,),
                  cache=prefill.cache, use_cache=True)
            _sync(device)
            continuation_time = time.perf_counter() - start
            rows.append({"prefill": prefill_time,
                         "continuation": continuation_time})
    return {"repeats": repeats, "warmup": warmup, "length": prefix_length,
            "batch": 1, "rows": rows,
            "median_prefill_seconds": statistics.median(
                row["prefill"] for row in rows),
            "median_continuation_seconds": statistics.median(
                row["continuation"] for row in rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--address-repeats", type=int, default=5)
    parser.add_argument("--memory-cap-gb", type=float, default=4.0)
    parser.add_argument("--max-available-fraction", type=float, default=0.5)
    parser.add_argument("--reserve-gb", type=float, default=1.5)
    parser.add_argument("--label")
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
    estimate_value = estimate(config, args.arm, args.length, args.batch)
    gate_value = gate(estimate_value, cap=int(args.memory_cap_gb * GIB),
                      fraction=args.max_available_fraction,
                      reserve=int(args.reserve_gb * GIB), device=args.device)
    result = {"schema": "splot-T0091-phase-v1", "label": args.label,
              "device": args.device, "arm": args.arm, "length": args.length,
              "batch": args.batch,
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
        print(json.dumps({"status": "blocked",
                          "reasons": gate_value["reasons"],
                          "estimate_gib": estimate_value["estimated_peak_gib"]},
                         indent=2))
        return 3
    start_wall = time.perf_counter()
    pass_routers = 2 if _router_arm(args.arm) else 1
    builder = build_m0 if _memory_arm(args.arm) else build_baseline
    model = builder(config, seed=0, device=args.device,
                    pass_routers=pass_routers)
    parameter_count = sum(parameter.numel()
                          for parameter in model.parameters())
    inputs, labels = make_bilingual_packed_batch(
        args.length, args.batch, vocab=config["dense"]["vocab_size"], seed=9)
    try:
        rss_before = _rss()
        plan = None
        address_stats = None
        if _memory_arm(args.arm):
            inputs_device = tuple(tensor.to(args.device) for tensor in inputs)
            plan, address_stats = _measure_address_plan(
                model, inputs_device, args.address_repeats)
        training = _measure_training(model, args.arm, config, args.device,
                                     inputs, labels, plan, args.repeats,
                                     args.warmup)
        routes = _route_characterization(
            model, tuple(tensor.to(args.device) for tensor in inputs), config)
        prefill = _measure_prefill(model, config, args.device, inputs,
                                   args.repeats, args.warmup)
        rss_after = _rss()
        mps = None
        if args.device == "mps":
            mps = {"current_allocated": torch.mps.current_allocated_memory(),
                   "driver_allocated": torch.mps.driver_allocated_memory(),
                   "recommended_max": torch.mps.recommended_max_memory(),
                   "phase_peak_current":
                   training["mps_phase_peak_current_bytes"],
                   "phase_peak_driver":
                   training["mps_phase_peak_driver_bytes"]}
        memory_stats = (model.memory_stats()
                        if _memory_arm(args.arm) else None)
        checks = {
            "backend_device": str(next(model.parameters()).device).startswith(
                args.device),
            "parameter_count_matches_estimate":
                parameter_count == estimate_value["parameter_count_estimate"],
            "loss_finite": math.isfinite(training["loss"]),
            "gradient_finite": bool(training["gradient_finite"]),
            "optimizer_state_finite":
                training["optimizer_inventory"]["total"]["finite"],
            "phases_positive": all(
                row["forward"] > 0 and row["backward"] > 0
                and row["native_step"] > 0 for row in training["rows"]),
            "address_plan_verified": (
                not _memory_arm(args.arm)
                or (address_stats is not None
                    and address_stats["lookups"] > 0
                    and address_stats["transfer_bytes"] > 0)),
            "router_gradients_present": (
                not _router_arm(args.arm)
                or all(value > 0 for value in training["rows"][-1]
                       ["router_grad_norms"].values())),
            "sparse_transaction_present": (
                not _memory_arm(args.arm)
                or (training["sparse_optimizer_inventory"] is not None
                    and training["sparse_optimizer_inventory"]["rows"] > 0)),
            "route_blocks_present": routes["blocks"] == 8,
        }
        result.update({
            "status": "passed" if all(checks.values()) else "failed",
            "parameter_count": parameter_count,
            "pass_routers": pass_routers,
            "memory_stats": memory_stats,
            "address": address_stats,
            "routes": routes,
            "checks": checks, "training": training,
            "prefill": prefill,
            "wall_seconds": time.perf_counter() - start_wall,
            "memory": {"process_max_rss_bytes": max(rss_before, rss_after),
                       "mps": mps,
                       "logical_unique_estimate_bytes":
                       parameter_count * 4 * 2
                       + training["optimizer_inventory"]["total"]["bytes"]}})
    except Exception as exc:
        result["status"] = "blocked"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "device": args.device,
                      "arm": args.arm, "length": args.length,
                      "batch": args.batch,
                      "parameter_count": result.get("parameter_count"),
                      "total_s": (result.get("training") or {}).get(
                          "median_total_seconds"),
                      "wall_s": result.get("wall_seconds")}, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
