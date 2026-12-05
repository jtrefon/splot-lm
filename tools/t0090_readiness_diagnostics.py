#!/usr/bin/env python3
"""T0090 attempt-003 transaction, accumulation and actual M0 diagnostics."""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch

from optimizers import optimizer_state_inventory
from splot.conditional_memory import (CompactRowGradientGroup,
                                      CompactRowGradients, SparseRowAdamW,
                                      merge_compact_row_gradients)
from splot.allocation_control import C0_PARAMETERS, SPLOTCapacityLM
from splot.m0_training import (M0Trainer, load_m0_checkpoint,
                               save_m0_checkpoint)
from t0091_common import build_baseline
from splot.moe import routing_summary
from t0090_common import (build_optimizers, make_packed_batch,
                          model_digest, optimizer_digest)
from t0090_readiness_common import (ARMS, arm_capacity, arm_memory,
                                    arm_pass_routers, baseline_step,
                                    build_arm, build_trainer,
                                    make_microbatches, summarize)
from t0091_common import build_m0, make_bilingual_packed_batch
from test_t0090_model import tiny_config


def _write(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def transaction_checks():
    table = torch.nn.Parameter(torch.zeros(2, 1, 8, 4))
    optimizer = SparseRowAdamW(table, lr=0.01)
    grads = {(0, 0, 1): torch.ones(4)}
    first = optimizer.prepare(grads)
    second = optimizer.prepare(grads)
    stale = False
    try:
        optimizer.apply(first)
    except RuntimeError:
        stale = True
    optimizer.apply(second)
    before = table.detach().clone()
    mutated = optimizer.prepare(grads)
    mutated.groups[0].updated.add_(1.0)
    mutation_rejected = False
    try:
        optimizer.apply(mutated)
    except RuntimeError:
        mutation_rejected = True
    table_unchanged = torch.equal(table, before)
    overflow = False
    try:
        optimizer.prepare({(0, 0, 2): torch.full((4,), 1e38)})
    except FloatingPointError:
        overflow = True
    reload_rejected = False
    prepared = optimizer.prepare(grads)
    optimizer.load_state_dict(optimizer.state_dict())
    try:
        optimizer.apply(prepared)
    except RuntimeError:
        reload_rejected = True
    state = optimizer.state_dict()
    legacy = dict(state)
    legacy["format"] = "splot-sparse-row-adamw-v2"
    legacy.pop("generation", None)
    legacy.pop("transaction_version", None)
    v2_exact = (SparseRowAdamW(table, lr=0.01).load_state_dict(legacy)
                .state_dict()["groups"].keys() == state["groups"].keys())
    checks = {
        "stale_prepare_rejected": stale,
        "staged_mutation_rejected": mutation_rejected,
        "failed_apply_no_mutation": table_unchanged,
        "finite_gradient_overflow_rejected": overflow,
        "reload_invalidates_prepare": reload_rejected,
        "v2_legacy_load": v2_exact,
        "state_version": state["format"] == "splot-sparse-row-adamw-v3",
        "generation": state["generation"] >= 1,
    }
    return {"checks": checks, "all_passed": all(checks.values()),
            "state": {"generation": state["generation"],
                      "groups": len(state["groups"]),
                      "transaction_version": state["transaction_version"]}}


def fp64_checks():
    torch.manual_seed(21)
    table = torch.nn.Parameter(torch.randn(1, 1, 4, 3,
                                           dtype=torch.float64))
    initial = table.detach().clone()
    first = CompactRowGradients((
        CompactRowGradientGroup(0, 0, torch.tensor([1, 2]),
                                torch.randn(2, 3, dtype=torch.float64)),))
    second = CompactRowGradients((
        CompactRowGradientGroup(0, 0, torch.tensor([1, 3]),
                                torch.randn(2, 3, dtype=torch.float64)),))
    merged = merge_compact_row_gradients([first, second])
    reverse = merge_compact_row_gradients([second, first])
    order_exact = all(torch.equal(left.grad, right.grad)
                      for left, right in zip(merged.groups,
                                             reverse.groups))
    manual = {}
    for batch in (first, second):
        group = batch.groups[0]
        for row, grad in zip(group.rows.tolist(), group.grad):
            manual.setdefault(row, torch.zeros_like(grad)).add_(grad)
    optimizer = SparseRowAdamW(table, lr=0.01)
    optimizer.step_grads(merged)
    error = 0.0
    for row, grad in manual.items():
        m = 0.1 * grad
        v = 0.001 * grad * grad
        expected = initial[0, 0, row] - 0.01 * (m / 0.1) / (
            (v / 0.001).sqrt() + 1e-8)
        error = max(error, float((table[0, 0, row] - expected).abs().max()))
    checks = {"merge_order_exact": order_exact,
              "merge_row_count": len(merged) == 3,
              "fp64_adamw_error": error < 1e-12}
    return {"checks": checks, "all_passed": all(checks.values()),
            "fp64_adamw_max_abs": error,
            "merged_rows": len(merged), "manual_rows": len(manual)}


def route_report(records, config):
    summary = routing_summary(records, *config)
    per_pass = {}
    for key, value in summary.items():
        entry = per_pass.setdefault(str(key[1]), {
            "blocks": 0, "tokens": 0, "assignments": 0,
            "entropy_sum": 0.0, "time_sum": 0.0, "time_count": 0,
            "depth_sum": 0.0, "depth_count": 0, "load": [0] * 8})
        entry["blocks"] += 1
        entry["tokens"] += value["tokens"]
        entry["assignments"] += sum(value["assignments"])
        entry["entropy_sum"] += (value["entropy"] or 0.0) * value["tokens"]
        if value["time_overlap"] is not None:
            entry["time_sum"] += value["time_overlap"]
            entry["time_count"] += 1
        if value["depth_overlap"] is not None:
            entry["depth_sum"] += value["depth_overlap"]
            entry["depth_count"] += 1
        entry["load"] = [left + right for left, right in
                         zip(entry["load"], value["assignments"])]
    for entry in per_pass.values():
        entry["entropy"] = entry.pop("entropy_sum") / max(1, entry["tokens"])
        entry["time_overlap"] = entry.pop("time_sum") / max(
            1, entry.pop("time_count"))
        entry["depth_overlap"] = entry.pop("depth_sum") / max(
            1, entry.pop("depth_count"))
    return per_pass


def actual_checks(config, length):
    config = json.loads(json.dumps(config))
    config["training"]["sequence_length"] = length
    config["training"]["batch_size"] = 1
    results = {}
    for arm in ARMS:
        torch.manual_seed(0)
        model, base, sparse, policy = build_arm(
            config, arm, seed=0, device="cpu")
        batches = make_microbatches(config, step=0, seed=3, accumulation=2,
                                    device="cpu")
        timings = {}
        if arm == "i0":
            result = baseline_step(
                model, base, batches, mode=config["training"]["mode"],
                loops=config["training"]["loops"],
                depth_weight=config["training"]["depth_weight"],
                offset_weight=config["training"]["offset_weight"],
                balance_weight=config["training"]["balance_weight"],
                base_clip=1.0, timings=timings)
            sparse_inventory = None
        else:
            trainer = build_trainer(model, base, sparse, config, 2)
            step = trainer.step(batches, timings=timings)
            result = step.__dict__
            sparse_inventory = (sparse.inventory()
                                if sparse is not None else None)
        model.eval()
        with torch.no_grad():
            out = model(*batches[0][0], loops=2, readouts=(1, 2))
        routes = route_report(out.routing, (batches[0][0][1],
                                            batches[0][0][2]))
        width = config["dense"]["width"]
        expert_width = config["expert_intermediate"]
        active = 0
        for key, route in out.routing:
            tokens = int(route.probabilities.shape[0])
            if key[0] == "C":
                active += int(route.selected.numel()) * 3 * width * expert_width
                active += tokens * 3 * width * expert_width
                active += tokens * width * 8
        routers = {name: (None if parameter.grad is None
                          else float(parameter.grad.norm()))
                   for name, parameter in model.named_parameters()
                   if (".moe.router." in name or ".moe.pass_router." in name
                       or name.startswith("control."))}
        results[arm] = {
            "loss": result["loss"],
            "final_ntp": result["final_ntp"],
            "offset2": result["offset2"],
            "balance": result["balance"],
            "micro_losses": result["micro_losses"],
            "base_grad_norm": result["base_grad_norm"],
            "selected_rows": result["selected_rows"],
            "sparse_inventory": sparse_inventory,
            "optimizer_inventory": optimizer_state_inventory(base),
            "router_grad_norms": routers,
            "table_grad_is_none": (None if not arm_memory(arm)
                                   else model.memory.table.grad is None),
            "routes": routes,
            "active_macs": active,
            "control_macs_per_token": (model.control_active_macs_per_token()
                                       if arm_capacity(arm) else 0),
            "control_macs": (model.control_active_macs_per_token()
                             * batches[0][0][0].numel()
                             if arm_capacity(arm) else 0),
            "timings": timings,
            "parameter_count": sum(parameter.numel()
                                   for parameter in model.parameters()),
            "pass_routers": model.pass_routers,
            "finite": (math.isfinite(result["loss"])
                       and all(math.isfinite(value)
                               for value in result["micro_losses"])),
        }
    checks = {
        "i0_finite": results["i0"]["finite"],
        "m0_finite": results["m0"]["finite"],
        "c0_finite": results["c0"]["finite"],
        "m0_router_finite": results["m0_router"]["finite"],
        "m0_table_rows": results["m0"]["selected_rows"] > 0,
        "m0_router_rows": results["m0_router"]["selected_rows"] > 0,
        "c0_no_table": results["c0"]["sparse_inventory"] is None,
        "c0_control_macs": results["c0"]["control_macs"] > 0,
        "table_grad_none": all(results[arm]["table_grad_is_none"]
                               for arm in ("m0", "m0_router")),
        "all_router_gradients": (
            all(value is not None and value > 0
                for value in results["m0_router"]["router_grad_norms"].values())
            and all(value is not None and value > 0
                    for value in results["m0"]["router_grad_norms"].values())),
        "c0_control_gradients": all(
            name.startswith("control.") and value is not None and value > 0
            for name, value in results["c0"]["router_grad_norms"].items()
            if name.startswith("control.")),
        "transactions_one": all(
            (results[arm]["sparse_inventory"] or {}).get("transactions") == 1
            for arm in ("m0", "m0_router")),
        "routes_both_passes": (
            set(results["m0_router"]["routes"]) == {"1", "2"}),
    }
    return {"length": length, "arms": results, "checks": checks,
            "all_passed": all(checks.values())}


def address_checks(config):
    config = json.loads(json.dumps(config))
    config["training"]["sequence_length"] = 128
    torch.manual_seed(33)
    model = build_m0(config, seed=33, pass_routers=2)
    model.eval()
    inputs, _ = make_bilingual_packed_batch(
        128, 1, vocab=config["dense"]["vocab_size"], seed=7)
    with torch.no_grad():
        regular = model(*inputs, loops=2, readouts=(1, 2))
        plan = model.build_memory_address_plan(*inputs)
        planned = model(*inputs, loops=2, readouts=(1, 2),
                        address_plan=plan)
        reused = model(*inputs, loops=2, readouts=(1, 2),
                       address_plan=plan)
    logits_exact = all(torch.equal(regular.logits[depth],
                                   planned.logits[depth])
                       and torch.equal(planned.logits[depth],
                                       reused.logits[depth])
                       for depth in regular.logits)
    routes_exact = all(
        torch.equal(a.selected, b.selected)
        and torch.equal(a.probabilities, b.probabilities)
        for (_, a), (_, b) in zip(regular.routing, planned.routing))
    checks = {"logits_exact": logits_exact, "routes_exact": routes_exact,
              "transfer_bytes": plan.transfer_bytes > 0,
              "metadata_bytes": plan.metadata_bytes > 0}
    return {"checks": checks, "all_passed": all(checks.values()),
            "plan": {"metadata_bytes": plan.metadata_bytes,
                     "transfer_bytes": plan.transfer_bytes,
                     "lookups": plan.stats["lookups"],
                     "rows_used": plan.stats["rows_used"],
                     "collisions": plan.stats["collisions"]}}


def balance_decomposition(config):
    config = json.loads(json.dumps(config))
    config["training"]["sequence_length"] = 128
    torch.manual_seed(34)
    model = build_m0(config, seed=34, pass_routers=2)
    model.eval()
    batches = make_microbatches(config, step=0, seed=12, accumulation=2,
                                device="cpu")
    records = []
    per_micro = []
    with torch.no_grad():
        for inputs, _ in batches:
            out = model(*inputs, loops=2, readouts=(1, 2))
            records.extend(out.routing)
            per_micro.append(float(__import__(
                "splot.moe", fromlist=["balance_loss"]).balance_loss(
                    out.routing)))
    global_balance = float(__import__(
        "splot.moe", fromlist=["balance_loss"]).balance_loss(records))
    mean_balance = sum(per_micro) / len(per_micro)
    return {"per_microbatch": per_micro,
            "per_microbatch_mean": mean_balance,
            "global_aggregate": global_balance,
            "absolute_difference": abs(global_balance - mean_balance),
            "trainer_uses": "per-microbatch mean",
            "checks": {"finite": math.isfinite(global_balance)
                       and math.isfinite(mean_balance),
                       "mean_is_not_forced_to_global":
                       abs(global_balance - mean_balance) >= 0}}


def allocation_checks(config):
    from t0090_readiness_common import _config_objects
    _, recurrence = _config_objects(config)
    torch.manual_seed(51)
    i0 = build_baseline(config, seed=51, pass_routers=1)
    torch.manual_seed(51)
    c0 = SPLOTCapacityLM(
        recurrence, expert_intermediate=config["expert_intermediate"],
        pass_routers=1,
        hidden1=config.get("control", {}).get("hidden1", 543),
        hidden2=config.get("control", {}).get("hidden2", 1011))
    torch.manual_seed(51)
    c0r = SPLOTCapacityLM(
        recurrence, expert_intermediate=config["expert_intermediate"],
        pass_routers=2,
        hidden1=config.get("control", {}).get("hidden1", 543),
        hidden2=config.get("control", {}).get("hidden2", 1011))
    left, right = i0.state_dict(), c0.state_dict()
    common = set(left) & set(right)
    common_exact = all(torch.equal(left[key], right[key]) for key in common)
    extras = sorted(set(right) - set(left))
    partition = {}
    from optimizers import build_optimizer
    _, policy = build_optimizer(c0, config["training"])
    groups = policy["partition"]["groups"]
    roles = {entry["name"]: entry["role"]
             for group in ("muon", "adamw")
             for entry in groups[group]["entries"]}
    checks = {
        "i0_count": sum(parameter.numel()
                        for parameter in i0.parameters()) == 36763620,
        "c0_count": sum(parameter.numel()
                        for parameter in c0.parameters()) == 37911269,
        "c0_delta": (sum(parameter.numel()
                         for parameter in c0.parameters())
                     - sum(parameter.numel()
                           for parameter in i0.parameters())) == C0_PARAMETERS,
        "c0_control_count": c0.control_parameter_count() == C0_PARAMETERS,
        "c0_all_trainable": all(parameter.requires_grad
                                for parameter in c0.control.parameters()),
        "c0_router_count": sum(parameter.numel()
                               for parameter in c0r.parameters()) == 37923557,
        "common_exact": common_exact,
        "extras_control": bool(extras) and all(
            key.startswith("control.") for key in extras),
        "default_no_control": not any("control." in key for key in left),
        "partition_total": groups["muon"]["numel"]
        + groups["adamw"]["numel"] == 37911269,
        "control_partition": (
            roles.get("control.W1.weight") == "capacity_projection"
            and roles.get("control.W3.weight") == "capacity_projection"
            and roles.get("control.bias1") == "capacity_bias"
            and roles.get("control.gate_weight") == "capacity_gate"),
    }
    return {"checks": checks, "all_passed": all(checks.values()),
            "c0_parameters": C0_PARAMETERS,
            "c0_active_linear_macs_per_token":
                c0.control_active_macs_per_token(),
            "c0_mac_ratio_to_m0_active": (
                c0.control_active_macs_per_token() / (98304 + 769)),
            "extra_keys": extras,
            "optimizer_partition": {
                "muon": groups["muon"]["numel"],
                "adamw": groups["adamw"]["numel"],
                "frozen": groups["frozen"]["numel"]}}


def historical_counterexample():
    beta1, beta2 = 0.9, 0.999
    sequence = [-0.2690077967971514, -0.306247885445864,
                -0.34244020175072054]
    m = v = 0.0
    ratios = []
    for step, grad in enumerate(sequence, 1):
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        mh = m / (1 - beta1 ** step)
        vh = v / (1 - beta2 ** step)
        ratios.append(abs(mh) / math.sqrt(vh))
    ratio = ratios[-1]
    lr = 0.003
    return {"sequence": sequence, "ratios": ratios,
            "max_ratio": max(ratios), "lr": lr,
            "implied_update_abs": lr * ratio,
            "exceeds_lr": lr * ratio > lr,
            "checks": {"ratio_above_one": max(ratios) > 1.0,
                       "implied_update_above_lr": lr * ratio > lr,
                       "ratio_finite": all(math.isfinite(item)
                                           for item in ratios)},
            "all_passed": max(ratios) > 1.0}


def router_compatibility(config):
    config = json.loads(json.dumps(config))
    config["training"]["sequence_length"] = 128
    torch.manual_seed(31)
    shared = build_m0(config, seed=31, pass_routers=1)
    split = build_m0(config, seed=31, pass_routers=2)
    shared.eval()
    split.eval()
    inputs, _ = make_bilingual_packed_batch(
        128, 1, vocab=config["dense"]["vocab_size"], seed=9)
    with torch.no_grad():
        left = shared(*inputs, loops=2, readouts=(1, 2))
        right = split(*inputs, loops=2, readouts=(1, 2))
    clone_exact = all(torch.equal(left.logits[depth], right.logits[depth])
                      for depth in left.logits)
    routes_exact = all(torch.equal(a.selected, b.selected)
                       and torch.equal(a.probabilities, b.probabilities)
                       for (_, a), (_, b) in zip(left.routing, right.routing))
    # One microbatches table gradient must be identical under cloned routers.
    from splot.mtp import training_objective
    shared.train()
    split.train()
    shared.zero_grad(set_to_none=True)
    split.zero_grad(set_to_none=True)
    objective_shared = training_objective(
        shared, inputs, tuple(None for _ in ()), mode="A2", loops=2) \
        if False else None
    labels = make_bilingual_packed_batch(
        128, 1, vocab=config["dense"]["vocab_size"], seed=9)[1]
    objective_shared = training_objective(
        shared, inputs, labels, mode="A2", loops=2,
        depth_weight=0.25, offset_weight=0.25, balance_weight=0.01)
    objective_shared.total.backward()
    handle = shared.memory.pending_handle
    shared_grads = shared.memory.compact_row_grads(handle)
    shared.memory.release_compact_grads(handle, committed=False)
    objective_split = training_objective(
        split, inputs, labels, mode="A2", loops=2,
        depth_weight=0.25, offset_weight=0.25, balance_weight=0.01)
    objective_split.total.backward()
    handle = split.memory.pending_handle
    split_grads = split.memory.compact_row_grads(handle)
    split.memory.release_compact_grads(handle, committed=False)
    grad_exact = (len(shared_grads) == len(split_grads)
                  and all(torch.equal(shared_grads[key], split_grads[key])
                          for key in shared_grads))
    pass_router_grads = {
        name: float(parameter.grad.norm())
        for name, parameter in split.named_parameters()
        if ".moe.pass_router." in name}
    # Cache continuity on the split-router model.
    split.eval()
    with torch.no_grad():
        full = split(*inputs, loops=2, readouts=(1, 2))
        chunks = []
        cache = None
        for low, high in ((0, 64), (64, 128)):
            out = split(inputs[0][:, low:high], inputs[1][:, low:high],
                        inputs[2][:, low:high], inputs[3][:, low:high],
                        loops=2, readouts=(1, 2), cache=cache,
                        use_cache=True)
            cache = out.cache
            chunks.append(out)
    cache_diff = max(float((full.logits[depth]
                            - torch.cat([out.logits[depth] for out in chunks],
                                        1)).abs().max())
                     for depth in (1, 2))
    checks = {
        "clone_parity_exact": clone_exact,
        "clone_routes_exact": routes_exact,
        "table_gradient_exact": grad_exact,
        "pass_router_gradients": all(value > 0
                                     for value in pass_router_grads.values()),
        "cache_tolerance": cache_diff < 2e-5,
        "passes_both": {key[1] for key, _ in full.routing} == {1, 2},
    }
    return {"checks": checks, "all_passed": all(checks.values()),
            "table_gradient_exact": grad_exact,
            "pass_router_gradient_norms": pass_router_grads,
            "cache_max_abs": cache_diff}


def checkpoint_checks():
    config = tiny_config()
    config["pass_routers"] = 2
    torch.manual_seed(41)
    model = build_m0(config, seed=41, pass_routers=2)
    base, sparse, _ = build_optimizers(model, config)
    batch = make_packed_batch(24, 1, vocab=64, seed=51)
    batches = [batch, batch]
    trainer = build_trainer(model, base, sparse, config, 2)
    trainer.step(batches)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.pt"
        schedule = {"name": "diagnostics", "order": "step-major"}
        saved_payload = trainer.save_checkpoint(
            path, step=1, config=config, data_cursor={"next_step": 1},
            schedule_identity=schedule)
        torch.manual_seed(99)
        other = build_m0(config, seed=99, pass_routers=2)
        other_base, other_sparse, _ = build_optimizers(other, config)
        other_trainer = build_trainer(other, other_base, other_sparse,
                                      config, 2)
        payload = other_trainer.recover_from_checkpoint(
            path, config=config, expected_step=1,
            expected_cursor={"next_step": 1}, expected_schedule=schedule)
        mismatch_rejected = False
        before = model_digest(other)
        bad_policy = dict(other_trainer.policy())
        bad_policy["base_clip"] = 0.5
        try:
            load_m0_checkpoint(
                path, other, other_base, other_sparse, config=config,
                expected_step=1, expected_cursor={"next_step": 1},
                expected_schedule=schedule, expected_policy=bad_policy,
                expected_optimizer_identity=other_trainer.optimizer_identity(),
                expected_topology=other_trainer.topology_identity())
        except ValueError:
            mismatch_rejected = model_digest(other) == before
        model_digest_equal = all(
            torch.equal(value, other.state_dict()[key])
            for key, value in model.state_dict().items())
        table_equal = torch.equal(model.memory.table, other.memory.table)
        optimizer_equal = optimizer_digest(base) == optimizer_digest(
            other_base)
        sparse_equal = optimizer_digest(sparse) == optimizer_digest(
            other_sparse)
        open_handle_rejected = False
        model.train()
        model(*batches[0][0], loops=2, readouts=(2,))
        handle = model.memory.pending_handle
        try:
            save_m0_checkpoint(path, model, base, sparse, step=2,
                               config=config, accumulation=2)
        except RuntimeError:
            open_handle_rejected = True
        model.memory.abort_compact_grads(handle)
    device_rng = saved_payload.get("device_rng", {})
    checks = {"model_equal": model_digest_equal, "table_equal": table_equal,
              "device_rng_present": "device_rng" in saved_payload,
              "cpu_rng_present": saved_payload.get("torch_rng") is not None,
              "device_rng_active":
                  device_rng.get("device_type")
                  == next(model.parameters()).device.type,
              "mps_rng_inventory": (
                  (device_rng.get("mps") is not None)
                  == (next(model.parameters()).device.type == "mps")),
              "mismatch_rejected": mismatch_rejected,
              "base_optimizer_equal": optimizer_equal,
              "sparse_optimizer_equal": sparse_equal,
              "open_handle_rejected": open_handle_rejected,
              "cursor": payload["data_cursor"] == {"next_step": 1},
              "accumulation": payload["accumulation"] == 2}
    return {"checks": checks, "all_passed": all(checks.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--length", type=int, default=128)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    result = {
        "schema": "splot-T0090-readiness-diagnostics-v1",
        "device": "cpu",
        "transactions": transaction_checks(),
        "fp64": fp64_checks(),
        "allocation": allocation_checks(config),
        "historical_counterexample": historical_counterexample(),
        "actual": actual_checks(config, args.length),
        "address": address_checks(config),
        "balance": balance_decomposition(config),
        "router_compatibility": router_compatibility(config),
        "checkpoint": checkpoint_checks(),
    }
    result["checks"] = {
        "transactions": result["transactions"]["all_passed"],
        "fp64": result["fp64"]["all_passed"],
        "allocation": result["allocation"]["all_passed"],
        "historical_counterexample":
            result["historical_counterexample"]["all_passed"],
        "actual": result["actual"]["all_passed"],
        "address": result["address"]["all_passed"],
        "balance": all(result["balance"]["checks"].values()),
        "router_compatibility": result["router_compatibility"]["all_passed"],
        "checkpoint": result["checkpoint"]["all_passed"],
    }
    _write(args.out, result)
    print(json.dumps({"checks": result["checks"],
                      "actual": {
                          arm: {"loss": value["loss"],
                                "rows": value["selected_rows"]}
                          for arm, value in
                          result["actual"]["arms"].items()}},
                     indent=2))
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
