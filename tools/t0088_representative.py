#!/usr/bin/env python3
"""T0088 attempt-002 actual V16k Nano representative qualification.

Sections: common initialization identity, physical/active inventory and gate
costs, packed mixed-document/padding forward/backward, scan/chunk output/state/
gradient/native-update parity, independent cache transaction checks, and one
actual native R2 A2 optimizer step.  No corpus, checkpoint or T0089 path.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import replace
from pathlib import Path

import torch

from optimizers import build_optimizer, optimizer_state_inventory
from splot.dense import RowState
from splot.mtp import training_objective
from splot.recurrent import RecurrentCache
from splot.speculative import ModelRunner, generate
from t0088_common import (build_baseline, build_stable, common_state_identity,
                          load_config, make_packed_batch, train_step)


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _stats(actual, reference):
    delta = (actual.detach().double() - reference.detach().double()).abs()
    ref = reference.detach().double()
    return {
        "max_abs": float(delta.max()) if delta.numel() else 0.0,
        "rel_l2": float(delta.norm() / ref.norm().clamp_min(1e-30))
        if delta.numel() else 0.0,
    }


def _tree_stats(actual, reference, path="") -> list[dict]:
    rows = []
    if isinstance(actual, tuple):
        if not isinstance(reference, tuple) or len(actual) != len(reference):
            return [{"path": path, "kind": "structure_mismatch"}]
        for index, (a, b) in enumerate(zip(actual, reference)):
            rows += _tree_stats(a, b, f"{path}/{index}")
        return rows
    if actual is None or reference is None:
        return [] if actual is reference else [{"path": path,
                                                "kind": "none_mismatch"}]
    if torch.is_tensor(actual):
        value = _stats(actual, reference)
        value["path"] = path
        return [value]
    return []


def _mixer_inventory(model) -> dict:
    dense = model.config.dense
    heads, dim, width = dense.q_heads, dense.head_dim, dense.q_heads * dense.head_dim
    d = dense.width
    roles = {}
    for name, parameter in model.named_parameters():
        if not any(name.startswith(f"core.{index}.attn.")
                   for index in range(3)):
            continue
        local = name.split("attn.", 1)[1]
        roles.setdefault(local, 0)
        roles[local] += parameter.numel()
    baseline_projection = 4 * d * width + 2 * d * heads + width * d
    stable_projection = 7 * d * width + width * d
    baseline_state = 6 * heads * dim * dim
    stable_state = 6 * heads * dim * dim + 2 * heads * dim
    gate_delta = 3 * d * width - 2 * d * heads
    dt_bias_delta = heads * dim - heads
    return {
        "heads": heads,
        "head_dim": dim,
        "mixer_width": width,
        "layers": 3,
        "parameter_roles": dict(sorted(roles.items())),
        "per_layer_projection_macs_baseline": baseline_projection,
        "per_layer_projection_macs_stable": stable_projection,
        "per_layer_state_macs_baseline": baseline_state,
        "per_layer_state_macs_stable": stable_state,
        "per_layer_gate_macs_delta": gate_delta,
        "per_layer_gate_parameters_delta": gate_delta,
        "per_layer_dt_bias_parameters_delta": dt_bias_delta,
        "total_gate_parameters_delta": 3 * gate_delta,
        "total_dt_bias_parameters_delta": 3 * dt_bias_delta,
        "recurrent_state_bytes": 3 * heads * dim * dim * 4,
        "convolution_history_bytes": 3 * 3 * 3 * width * 4,
        "chunk_pair_intermediate_bytes_per_chunk": (
            heads * 64 * 64 * dim * 4),
        "note": "Mixer-only analytical MACs; no full-model speed claim.",
    }


def _active_expert_inventory(model) -> dict:
    physical = sum(parameter.numel() for parameter in model.parameters())
    expert_numel = 0
    shared_numel = 0
    router_numel = 0
    active_expert_numel = 0
    for block in model.core:
        moe = block.moe
        per_expert = sum(parameter.numel()
                         for parameter in moe.experts[0].parameters())
        expert_numel += sum(parameter.numel()
                            for parameter in moe.experts.parameters())
        shared_numel += sum(parameter.numel()
                           for parameter in moe.shared.parameters())
        router_numel += sum(parameter.numel()
                           for parameter in moe.router.parameters())
        active_expert_numel += moe.topk * per_expert
    inactive = expert_numel - active_expert_numel
    return {
        "physical_parameters": physical,
        "moe_layers": len(model.core),
        "experts_per_layer": len(model.core[0].moe.experts),
        "topk": model.core[0].moe.topk,
        "expert_physical_parameters": expert_numel,
        "expert_active_parameters": active_expert_numel,
        "inactive_expert_parameters": inactive,
        "shared_expert_parameters": shared_numel,
        "router_parameters": router_numel,
        "active_parameters": physical - inactive,
        "active_moe_macs_per_token": (
            router_numel + active_expert_numel + shared_numel),
        "note": "Selected top-k expert parameters are active per token; all "
                "physical expert parameters still require storage.",
    }


def inventory(config: dict, *, out: Path) -> dict:
    baseline = build_baseline(config, seed=0)
    stable = build_stable(config, seed=0)
    identity = common_state_identity(baseline, stable)
    base_params = sum(parameter.numel() for parameter in baseline.parameters())
    stable_params = sum(parameter.numel() for parameter in stable.parameters())
    result = {
        "schema": "splot-T0088-actual-inventory-v2",
        "config": config,
        "common_initialization": identity,
        "parameter_counts": {
            "baseline_i0": base_params,
            "stable_kda_plus": stable_params,
            "candidate_extra": stable_params - base_params,
            "candidate_extra_fraction": (stable_params - base_params)
            / base_params,
        },
        "stable_mixer": _mixer_inventory(stable),
        "active_experts": _active_expert_inventory(stable),
        "checks": {
            "common_tensors_exact": identity["status"] == "passed",
            "baseline_shape_matches_t0082": base_params == 36763620,
            "candidate_shape_matches_t0088": stable_params == 38078034,
            "candidate_extra_decomposes": (
                (stable_params - base_params)
                == 3 * (3 * config["dense"]["width"] ** 2
                        - 2 * config["dense"]["width"]
                        * config["dense"]["q_heads"])
                + 3 * (config["dense"]["q_heads"]
                       * config["dense"]["head_dim"]
                       - config["dense"]["q_heads"])),
        },
        "limitations": [
            "Physical parameter counts are exact; active MoE parameters use "
            "the configured top-k, not a measured token route histogram.",
            "Mixer MACs are analytical per token and do not include attention "
            "context or full-model routing/latency.",
        ],
    }
    result["status"] = ("passed" if all(result["checks"].values())
                        else "failed")
    _write(out / "inventory.json", result)
    return result


def packed_forward_backward(config: dict, *, length: int, batch: int,
                            out: Path) -> dict:
    model = build_stable(config, seed=2)
    model.eval()
    inputs, labels = make_packed_batch(length, batch, seed=3,
                                       vocab=config["dense"]["vocab_size"])
    with torch.no_grad():
        full = model(*inputs, loops=2, readouts=(1, 2),
                     offset2_depths=(1, 2))
        isolated_rows = []
        for row in range(batch):
            isolated = model(*(tensor[row:row + 1] for tensor in inputs),
                             loops=2, readouts=(1, 2),
                             offset2_depths=(1, 2))
            isolated_rows.append({
                "row": row,
                "logits2": _stats(full.logits[2][row:row + 1],
                                  isolated.logits[2]),
                "offset2": _stats(full.offset2[2][row:row + 1],
                                  isolated.offset2[2]),
            })
    model.train()
    objective = training_objective(model, inputs, labels, mode="A2", loops=2,
                                   depth_weight=config["training"]
                                   ["depth_weight"],
                                   offset_weight=config["training"]
                                   ["offset_weight"],
                                   balance_weight=config["training"]
                                   ["balance_weight"])
    objective.total.backward()
    stable_names = [name for name, _ in model.named_parameters()
                    if any(name.startswith(f"core.{index}.attn.")
                           for index in range(3))]
    gradient_rows = {}
    for name in stable_names:
        parameter = dict(model.named_parameters())[name]
        gradient = parameter.grad
        gradient_rows[name] = {
            "present": gradient is not None,
            "finite": gradient is not None
            and bool(torch.isfinite(gradient).all()),
            "max_abs": float(gradient.abs().max()) if gradient is not None else 0.0,
        }
    required = ("q.weight", "k.weight", "v.weight", "z.weight",
                "f.weight", "b_gate.weight", "w_gate.weight", "o.weight",
                "conv", "log_A", "dt_bias", "norm.weight")
    checks = {
        "packed_matches_isolated": all(
            row["logits2"]["max_abs"] <= 2e-5
            and row["offset2"]["max_abs"] <= 2e-5 for row in isolated_rows),
        "outputs_finite": bool(torch.isfinite(full.logits[2]).all()
                               and torch.isfinite(full.offset2[2]).all()),
        "objective_finite": bool(torch.isfinite(objective.total)),
        "balance_finite": bool(torch.isfinite(objective.balance)),
        "all_stable_gradients_present": all(
            gradient_rows[name]["present"] for name in stable_names),
        "all_stable_gradients_finite": all(
            gradient_rows[name]["finite"] for name in stable_names),
        "intended_roles_nonzero": all(
            gradient_rows[f"core.{layer}.attn.{role}"]["max_abs"] > 0
            for layer in range(3) for role in required),
    }
    result = {
        "schema": "splot-T0088-packed-forward-backward-v2",
        "length": length,
        "batch": batch,
        "parameter_count": sum(parameter.numel()
                               for parameter in model.parameters()),
        "objective": {
            "total": float(objective.total.detach()),
            "final_ntp": float(objective.final_ntp.detach()),
            "early_ntp": float(objective.early_ntp.detach()),
            "offset2": float(objective.offset2.detach()),
            "balance": float(objective.balance.detach()),
        },
        "isolated_rows": isolated_rows,
        "stable_gradients": gradient_rows,
        "checks": checks,
        "limitations": [
            "Authored synthetic packed fixture; no raw text or corpus.",
            "Gradient presence/finiteness is numerical, not a quality claim.",
        ],
    }
    result["status"] = ("passed" if all(checks.values()) else "failed")
    _write(out / "packed.json", result)
    return result


def _config_with_algorithm(config: dict, algorithm: str) -> dict:
    value = copy.deepcopy(config)
    value["recurrence"]["gdn_algorithm"] = algorithm
    return value


def parity(config: dict, *, length: int, out: Path) -> dict:
    scan = build_stable(_config_with_algorithm(config, "scan"), seed=4)
    chunk = build_stable(_config_with_algorithm(config, "chunk64"), seed=4)
    chunk.load_state_dict(scan.state_dict())
    scan.eval()
    chunk.eval()
    inputs, labels = make_packed_batch(length, 1, seed=5,
                                       vocab=config["dense"]["vocab_size"])
    with torch.no_grad():
        left = scan(*inputs, loops=2, readouts=(1, 2),
                    offset2_depths=(1, 2), use_cache=True)
        right = chunk(*inputs, loops=2, readouts=(1, 2),
                      offset2_depths=(1, 2), use_cache=True)
        cache_rows = _tree_stats(left.cache.states, right.cache.states)
    scan.train()
    chunk.train()
    scan.zero_grad(set_to_none=True)
    chunk.zero_grad(set_to_none=True)
    objective_scan = training_objective(
        scan, inputs, labels, mode="A2", loops=2,
        depth_weight=config["training"]["depth_weight"],
        offset_weight=config["training"]["offset_weight"],
        balance_weight=config["training"]["balance_weight"])
    objective_chunk = training_objective(
        chunk, inputs, labels, mode="A2", loops=2,
        depth_weight=config["training"]["depth_weight"],
        offset_weight=config["training"]["offset_weight"],
        balance_weight=config["training"]["balance_weight"])
    objective_scan.total.backward()
    objective_chunk.total.backward()
    scan_params = dict(scan.named_parameters())
    chunk_params = dict(chunk.named_parameters())
    gradient_rows = {}
    for name in scan_params:
        if name not in chunk_params:
            continue
        left_grad = scan_params[name].grad
        right_grad = chunk_params[name].grad
        if left_grad is None or right_grad is None:
            continue
        gradient_rows[name] = _stats(right_grad, left_grad)
    # Native optimizer update parity on the same gradient partition.
    scan_training = copy.deepcopy(config["training"])
    chunk_training = copy.deepcopy(config["training"])
    scan_optimizer, scan_policy = build_optimizer(scan, scan_training)
    chunk_optimizer, chunk_policy = build_optimizer(chunk, chunk_training)
    before_scan = {name: value.detach().clone()
                   for name, value in scan.named_parameters()}
    before_chunk = {name: value.detach().clone()
                    for name, value in chunk.named_parameters()}
    scan_optimizer.step()
    chunk_optimizer.step()
    update_rows = {}
    for name in before_scan:
        if name not in before_chunk:
            continue
        delta_scan = scan_params[name].detach() - before_scan[name]
        delta_chunk = chunk_params[name].detach() - before_chunk[name]
        update_rows[name] = _stats(delta_chunk, delta_scan)
    stable_prefix = tuple(f"core.{index}.attn." for index in range(3))
    stable_updates = {name: row for name, row in update_rows.items()
                      if any(name.startswith(prefix)
                             for prefix in stable_prefix)}
    checks = {
        "logits_match": _stats(right.logits[2], left.logits[2])["max_abs"]
        <= 2e-4,
        "offset2_match": _stats(right.offset2[2],
                                left.offset2[2])["max_abs"] <= 2e-4,
        "cache_states_match": all(
            row.get("max_abs", 0.0) <= 2e-4 for row in cache_rows),
        "losses_match": abs(float(objective_chunk.total.detach())
                            - float(objective_scan.total.detach())) <= 2e-4,
        "stable_gradients_match": all(
            row["max_abs"] <= 2e-4 for name, row in gradient_rows.items()
            if any(name.startswith(prefix) for prefix in stable_prefix)),
        "stable_updates_match": all(
            row["max_abs"] <= 5e-4 for row in stable_updates.values()),
        "partition_identical": scan_policy["partition"]
        == chunk_policy["partition"],
        "optimizer_state_finite": bool(
            optimizer_state_inventory(chunk_optimizer)["total"]["finite"]),
    }
    result = {
        "schema": "splot-T0088-scan-chunk-parity-v2",
        "length": length,
        "batch": 1,
        "objective": {
            "scan": float(objective_scan.total.detach()),
            "chunk64": float(objective_chunk.total.detach()),
        },
        "logits": _stats(right.logits[2], left.logits[2]),
        "offset2": _stats(right.offset2[2], left.offset2[2]),
        "cache_states": cache_rows,
        "gradients": gradient_rows,
        "updates": update_rows,
        "checks": checks,
        "optimizer_policy": chunk_policy,
        "limitations": [
            "Scan is a slow reference and uses the same autograd graph; the "
            "independent oracles are in t0088_numerics.py.",
            "FP32 tolerances are prospective and reported in the summary.",
            "One packed synthetic batch; no learned quality claim.",
        ],
    }
    result["status"] = ("passed" if all(checks.values()) else "failed")
    _write(out / "parity.json", result)
    return result


def native_step(config: dict, *, length: int, out: Path) -> dict:
    value = copy.deepcopy(config)
    value["training"]["sequence_length"] = length
    value["training"]["batch_size"] = 1
    model = build_stable(value, seed=6)
    optimizer, policy = build_optimizer(model, value["training"])
    before = {name: parameter.detach().clone()
              for name, parameter in model.named_parameters()}
    row = train_step(model, optimizer, 0, value, seed=7)
    after = dict(model.named_parameters())
    stable_names = [name for name in after
                    if any(name.startswith(f"core.{index}.attn.")
                           for index in range(3))]
    changed = {name: not torch.equal(before[name], after[name].detach())
               for name in stable_names}
    inventory = optimizer_state_inventory(optimizer)
    checks = {
        "loss_finite": math.isfinite(row["loss"]),
        "balance_finite": math.isfinite(row["balance"]),
        "optimizer_partition_muon": policy["name"] == "muon",
        "all_stable_parameters_changed": all(changed.values()),
        "optimizer_state_finite": inventory["total"]["finite"],
        "optimizer_state_positive": inventory["total"]["bytes"] > 0,
    }
    result = {
        "schema": "splot-T0088-native-step-v2",
        "length": length,
        "batch": 1,
        "step": row,
        "parameter_count": sum(parameter.numel()
                               for parameter in model.parameters()),
        "stable_changed": changed,
        "optimizer_policy": policy,
        "optimizer_inventory": inventory,
        "checks": checks,
        "limitations": [
            "One synthetic A2 step at actual Nano shape; not corpus "
            "training, convergence or quality.",
        ],
    }
    result["status"] = ("passed" if all(checks.values()) else "failed")
    _write(out / "native-step.json", result)
    return result


def _snapshot(cache):
    return tuple((key, tuple(
        None if state is None else
        tuple(value.detach().clone() if torch.is_tensor(value) else value
              for value in state)
        for state in states))
        for key, states in cache.states)


def _snapshot_equal(left, right):
    if len(left) != len(right):
        return False
    for (key, a), (key2, b) in zip(left, right):
        if key != key2 or len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if x is None or y is None:
                if x is not y:
                    return False
                continue
            if len(x) != len(y):
                return False
            for u, v in zip(x, y):
                if not torch.equal(u, v):
                    return False
    return True


def _replace_stable_row(cache, row: int, transform,
                        key=("C", 1, 0)):
    """Replace one row of one stable-mixer state without touching GQA states."""
    states = []
    for name, rows in cache.states:
        if name == key:
            rows = tuple(transform(value) if index == row else value
                         for index, value in enumerate(rows))
        states.append((name, rows))
    return replace(cache, states=tuple(states))


def _model_prefix(model, inputs):
    prefix = tuple(tensor[:, :-1] for tensor in inputs)
    with torch.no_grad():
        out = model(*prefix, loops=2, readouts=(2,), use_cache=True)
    return inputs, out


def _two_valid_rows(config: dict):
    full, _ = make_packed_batch(40, 1, seed=8,
                                vocab=config["dense"]["vocab_size"])
    input_ids, document_ids, positions, valid = full
    return (torch.cat((input_ids, input_ids), 0),
            torch.cat((document_ids, document_ids + 10), 0),
            torch.cat((positions, positions), 0),
            torch.cat((valid, valid), 0))


def cache_transactions(config: dict, *, out: Path) -> dict:
    model = build_stable(config, seed=9)
    other = build_stable(config, seed=10)
    model.eval()
    other.eval()
    full_inputs, _ = make_packed_batch(40, 1, seed=8,
                                       vocab=config["dense"]["vocab_size"])
    inputs, prefix = _model_prefix(model, full_inputs)
    input_ids, document_ids, positions, valid = inputs
    common = dict(loops=2, readouts=(2,))
    checks = {}

    # Continuation equals a full forward, and the old cache is not mutated.
    snapshot = _snapshot(prefix.cache)
    with torch.no_grad():
        full = model(input_ids, document_ids, positions, valid, **common)
        final = model(input_ids[:, -1:], document_ids[:, -1:],
                      positions[:, -1:], valid[:, -1:],
                      cache=prefix.cache, use_cache=True, **common)
    checks["continuation_logits"] = (
        _stats(final.logits[2][:, 0], full.logits[2][:, -1])["max_abs"]
        <= 2e-5)
    checks["cache_not_mutated"] = _snapshot_equal(
        snapshot, _snapshot(prefix.cache))

    # Document reset: a new document starts from a clean state and matches a
    # fresh isolated forward.
    with torch.no_grad():
        reset = model(input_ids[:1, -9:],
                      torch.full((1, 9), 99, dtype=torch.long),
                      torch.arange(9).unsqueeze(0),
                      torch.ones((1, 9), dtype=torch.bool),
                      cache=prefix.cache, use_cache=True, **common)
        fresh = model(input_ids[:1, -9:],
                      torch.full((1, 9), 99, dtype=torch.long),
                      torch.arange(9).unsqueeze(0),
                      torch.ones((1, 9), dtype=torch.bool),
                      use_cache=True, **common)
    checks["document_reset"] = (
        _stats(reset.logits[2], fresh.logits[2])["max_abs"] <= 2e-5
        and all(row.get("max_abs", 0.0) <= 2e-5
                for row in _tree_stats(reset.cache.states,
                                       fresh.cache.states)))

    # Future perturbation leaves the cached prefix unchanged.
    mutated = input_ids.clone()
    mutated[:, -1] = (mutated[:, -1] + 1) % config["dense"]["vocab_size"]
    with torch.no_grad():
        left = model(input_ids, document_ids, positions, valid, **common)
        right = model(mutated, document_ids, positions, valid, **common)
    checks["future_perturbation"] = (
        _stats(left.logits[2][:, :-1],
               right.logits[2][:, :-1])["max_abs"] <= 1e-6)

    # Owner, algorithm, dtype, device, layout, NaN and stale-cache rejection.
    def expect_error(label, call, fragment):
        try:
            with torch.no_grad():
                call()
        except (ValueError, RuntimeError) as exc:
            checks[label] = fragment in str(exc)
        else:
            checks[label] = False

    expect_error(
        "owner_rejected",
        lambda: other(input_ids[:, -1:], document_ids[:, -1:],
                      positions[:, -1:], valid[:, -1:],
                      cache=prefix.cache, use_cache=True, **common),
        "cache ownership")
    expect_error(
        "algorithm_rejected",
        lambda: model(input_ids[:, -1:], document_ids[:, -1:],
                      positions[:, -1:], valid[:, -1:],
                      cache=replace(prefix.cache, algorithm="scan"),
                      use_cache=True, **common),
        "algorithm")

    bad_shape = _replace_stable_row(
        prefix.cache, 0,
        lambda value: (torch.zeros((1, 1, 1)), value[1]))
    expect_error(
        "layout_rejected",
        lambda: model(input_ids[:1, -1:], document_ids[:1, -1:],
                      positions[:1, -1:], valid[:1, -1:],
                      cache=bad_shape, use_cache=True, **common),
        "shape mismatch")
    bad_dtype = _replace_stable_row(
        prefix.cache, 0,
        lambda value: (value[0].double(), value[1].double()))
    expect_error(
        "dtype_rejected",
        lambda: model(input_ids[:1, -1:], document_ids[:1, -1:],
                      positions[:1, -1:], valid[:1, -1:],
                      cache=bad_dtype, use_cache=True, **common),
        "dtype mismatch")
    bad_device = _replace_stable_row(
        prefix.cache, 0,
        lambda value: (value[0].to("meta"), value[1].to("meta")))
    expect_error(
        "device_rejected",
        lambda: model(input_ids[:1, -1:], document_ids[:1, -1:],
                      positions[:1, -1:], valid[:1, -1:],
                      cache=bad_device, use_cache=True, **common),
        "device mismatch")
    bad_nan = _replace_stable_row(
        prefix.cache, 0,
        lambda value: (value[0].detach().clone().fill_(float("nan")),
                       value[1].detach().clone()))
    expect_error(
        "nan_rejected",
        lambda: model(input_ids[:1, -1:], document_ids[:1, -1:],
                      positions[:1, -1:], valid[:1, -1:],
                      cache=bad_nan, use_cache=True, **common),
        "finite")
    stale = replace(prefix.cache, rows=(RowState(0, 39),))
    expect_error(
        "stale_position_rejected",
        lambda: model(input_ids[:1, -1:], document_ids[:1, -1:],
                      positions[:1, -1:], valid[:1, -1:],
                      cache=stale, use_cache=True, **common),
        "positions must advance")

    # A failure after an earlier row has been evaluated must not mutate the
    # original cache.  Use a two-row cache with one corrupted row.
    inputs2, prefix2 = _model_prefix(model, _two_valid_rows(config))
    snapshot2 = _snapshot(prefix2.cache)
    corrupted = _replace_stable_row(
        prefix2.cache, 1,
        lambda value: (torch.zeros((1, 1, 1)), value[1]))
    try:
        with torch.no_grad():
            model(*(tensor[:, -1:] for tensor in inputs2),
                  cache=corrupted, use_cache=True, **common)
    except ValueError:
        pass
    checks["no_partial_mutation"] = _snapshot_equal(
        snapshot2, _snapshot(prefix2.cache))

    # Greedy speculative rejection: final target cache equals a fresh forward
    # over prompt plus committed tokens (rollback, not draft retention).
    target = build_stable(config, seed=11)
    shallow = build_stable(config, seed=12)
    target.eval()
    shallow.eval()
    prompt = [8, 9, 10, 11, 12]
    result = generate(ModelRunner(target, 2), ModelRunner(shallow, 2),
                      prompt, 3, strategy="D1", draft_length=2,
                      greedy=True, eos=None)
    committed = prompt + list(result.tokens)
    with torch.no_grad():
        tokens = torch.tensor([committed])
        docs = torch.zeros_like(tokens)
        pos = torch.arange(len(committed)).unsqueeze(0)
        fresh = target(tokens, docs, pos, torch.ones_like(tokens,
                                                          dtype=torch.bool),
                       loops=2, readouts=(2,), use_cache=True)
    checks["speculative_rejected"] = result.rejected >= 1
    checks["speculative_rollback"] = (
        result.target.length == len(committed)
        and all(row.get("max_abs", 0.0) <= 2e-5
                for row in _tree_stats(result.target.cache.states,
                                       fresh.cache.states)))
    checks["speculative_logits"] = (
        _stats(result.target.next_logits,
               fresh.logits[2][0, -1].detach().cpu().double())["max_abs"]
        <= 2e-5)

    # EOS commits exactly the emitted prefix and no extra tokens.
    target_same = build_stable(config, seed=13)
    target_same.eval()
    probe = generate(ModelRunner(target_same, 2),
                     ModelRunner(target_same, 2), prompt, 3,
                     strategy="D1", draft_length=1, greedy=True, eos=None)
    eos_token = int(probe.tokens[0]) if probe.tokens else None
    eos_result = generate(ModelRunner(target_same, 2),
                          ModelRunner(target_same, 2), prompt, 3,
                          strategy="D1", draft_length=1, greedy=True,
                          eos=eos_token)
    eos_committed = prompt + list(eos_result.tokens)
    with torch.no_grad():
        tokens = torch.tensor([eos_committed])
        fresh_eos = target_same(
            tokens, torch.zeros_like(tokens),
            torch.arange(len(eos_committed)).unsqueeze(0),
            torch.ones_like(tokens, dtype=torch.bool), loops=2,
            readouts=(2,), use_cache=True)
    checks["eos_committed"] = (
        bool(eos_result.tokens) and eos_result.tokens[-1] == eos_token)
    checks["eos_cache"] = (
        eos_result.target.length == len(eos_committed)
        and all(row.get("max_abs", 0.0) <= 2e-5
                for row in _tree_stats(eos_result.target.cache.states,
                                       fresh_eos.cache.states)))

    result_json = {
        "schema": "splot-T0088-cache-transactions-v2",
        "parameter_count": sum(parameter.numel()
                               for parameter in model.parameters()),
        "checks": checks,
        "speculative": {
            "proposed": result.proposed,
            "accepted": result.accepted,
            "rejected": result.rejected,
            "rounds": result.rounds,
            "tokens": list(result.tokens),
        },
        "eos": {
            "token": eos_token,
            "length": len(eos_result.tokens),
            "target_length": eos_result.target.length,
        },
        "limitations": [
            "Single-row evaluation model; invalid-cache checks use actual "
            "Nano shapes.",
            "Speculative check uses authored token IDs, not text.",
            "No MTP correctness claim beyond the existing objective path.",
        ],
    }
    result_json["status"] = ("passed" if all(checks.values()) else "failed")
    _write(out / "cache.json", result_json)
    return result_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--parity-length", type=int, default=130)
    parser.add_argument("--only", default=None,
                        help="comma list: inventory,packed,parity,native,cache")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.config)
    config["training"]["sequence_length"] = args.length
    config["training"]["batch_size"] = args.batch
    args.out.mkdir(parents=True, exist_ok=True)
    selected = ({item.strip() for item in args.only.split(",")}
                if args.only else {"inventory", "packed", "parity", "native",
                                   "cache"})
    if "inventory" in selected:
        inventory(config, out=args.out)
    if "packed" in selected:
        packed_forward_backward(config, length=args.length, batch=args.batch,
                                out=args.out)
    if "parity" in selected:
        parity(config, length=args.parity_length, out=args.out)
    if "native" in selected:
        native_step(config, length=args.length, out=args.out)
    if "cache" in selected:
        cache_transactions(config, out=args.out)
    summary = {
        "status": "completed",
        "files": sorted(path.name for path in args.out.glob("*.json")),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
