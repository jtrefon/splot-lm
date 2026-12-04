#!/usr/bin/env python3
"""T0091 independent router, model, optimizer and M0 compatibility diagnostics."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from optimizers import build_optimizer, optimizer_state_inventory
from splot.moe import SparseFFN, balance_loss, routing_summary
from splot.mtp import training_objective
from t0091_common import (assert_pass_router_structure, build_baseline,
                          build_m0, build_optimizers,
                          make_bilingual_packed_batch, pass_router_parameters,
                          train_step)
from t0091_oracle import reference_forward, route_oracle, untied_weights
from test_t0090_model import tiny_config


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _expert_shared_totals(model):
    expert = shared = routers = 0
    for module in model.modules():
        if isinstance(module, SparseFFN):
            expert += sum(parameter.numel() for item in module.experts
                          for parameter in item.parameters())
            shared += sum(parameter.numel()
                          for parameter in module.shared.parameters())
            routers += module.router.weight.numel()
            if module.pass_router is not None:
                routers += module.pass_router.weight.numel()
    return {"routed_expert_parameters": expert,
            "shared_expert_parameters": shared,
            "router_parameters": routers}


def _parameter_counts(model):
    parameters = list(model.parameters())
    return {
        "physical": sum(parameter.numel() for parameter in parameters),
        "autograd_trainable": sum(parameter.numel() for parameter in parameters
                                  if parameter.requires_grad),
        "tensors": len(parameters),
        "state_dict_keys": len(model.state_dict()),
    }


def parameter_identity(config):
    i0 = build_baseline(config, seed=0, pass_routers=1)
    i0r = build_baseline(config, seed=0, pass_routers=2)
    m0 = build_m0(config, seed=0, pass_routers=1)
    m0r = build_m0(config, seed=0, pass_routers=2)
    structure = assert_pass_router_structure(m0r)
    left = i0.state_dict()
    right = i0r.state_dict()
    extras = sorted(set(right) - set(left))
    common = set(left) & set(right)
    common_exact = all(torch.equal(left[key], right[key]) for key in common)
    clones = {}
    for index, block in enumerate(i0r.core):
        clones[str(index)] = bool(torch.equal(
            block.moe.router.weight, block.moe.pass_router.weight))
    totals = {
        "i0": _expert_shared_totals(i0),
        "i0_router": _expert_shared_totals(i0r),
        "m0": _expert_shared_totals(m0),
        "m0_router": _expert_shared_totals(m0r),
    }
    counts = {
        "i0": _parameter_counts(i0),
        "i0_router": _parameter_counts(i0r),
        "m0": _parameter_counts(m0),
        "m0_router": _parameter_counts(m0r),
    }
    partition = {}
    for name, model in (("i0_router", i0r), ("m0_router", m0r)):
        optimizer, policy = build_optimizer(model, config["training"])
        groups = policy["partition"]["groups"]
        entries = {entry["name"]: entry for entry in groups["adamw"]["entries"]}
        pass_entries = {key: value for key, value in entries.items()
                        if key.endswith(".moe.pass_router.weight")}
        router_entries = {key: value for key, value in entries.items()
                          if key.endswith(".moe.router.weight")}
        partition[name] = {
            "policy_plan_sha256": policy["partition"]["plan_sha256"],
            "muon_numel": groups["muon"]["numel"],
            "adamw_numel": groups["adamw"]["numel"],
            "frozen_numel": groups["frozen"]["numel"],
            "pass_router_entries": pass_entries,
            "router_entries": router_entries,
            "unique_parameter_ids": len({id(parameter)
                                         for parameter in model.parameters()
                                         if parameter.requires_grad}),
            "optimizer_parameter_ids": len({id(parameter)
                                            for parameter in optimizer.muon.param_groups[0]["params"]
                                            + optimizer.adamw.param_groups[0]["params"]}),
        }
    checks = {
        "i0_exact": counts["i0"]["physical"] == 36763620,
        "i0_router_exact": counts["i0_router"]["physical"] == 36775908,
        "i0_router_delta_exact":
            counts["i0_router"]["physical"] - counts["i0"]["physical"] == 12288,
        "m0_exact": counts["m0"]["physical"] == 37911269,
        "m0_router_exact": counts["m0_router"]["physical"] == 37923557,
        "m0_router_delta_exact":
            counts["m0_router"]["physical"] - counts["m0"]["physical"] == 12288,
        "four_routers": structure["pass_routers"] == 4,
        "router_parameter_total": structure["pass_router_parameters"] == 12288,
        "router_shapes": structure["shapes"] == [(8, 384)],
        "no_duplicated_experts":
            totals["i0"]["routed_expert_parameters"]
            == totals["i0_router"]["routed_expert_parameters"]
            == totals["m0"]["routed_expert_parameters"]
            == totals["m0_router"]["routed_expert_parameters"],
        "no_duplicated_shared":
            totals["i0"]["shared_expert_parameters"]
            == totals["i0_router"]["shared_expert_parameters"]
            == totals["m0"]["shared_expert_parameters"]
            == totals["m0_router"]["shared_expert_parameters"],
        "common_state_exact": common_exact,
        "extra_keys_exact": extras == [f"core.{index}.moe.pass_router.weight"
                                        for index in range(4)],
        "clones_exact": all(clones.values()),
        "pass_router_adamw": all(
            entry["role"] == "moe_pass_router"
            for entry in partition["m0_router"]["pass_router_entries"].values()),
        "partition_disjoint": all(
            value["unique_parameter_ids"] == value["optimizer_parameter_ids"]
            for value in partition.values()),
    }
    return {"counts": counts, "structure": structure, "totals": totals,
            "clones": clones, "state_dict_extras": extras,
            "partition": partition, "checks": checks}


def oracle_checks():
    torch.manual_seed(91)
    module = SparseFFN(6, 10, experts=8, topk=2, std=0.02).double()
    module.enable_pass_router()
    with torch.no_grad():
        module.pass_router.weight.add_(
            torch.randn_like(module.pass_router.weight))
    x = torch.randn(2, 5, 6, dtype=torch.float64, requires_grad=True)
    valid = torch.tensor([[True, True, False, True, True],
                          [True, False, True, True, True]])
    weights = untied_weights(module)
    y1, r1 = module(x, valid, pass_id=1)
    y2, r2 = module(x, valid, pass_id=2)
    z1, o1 = reference_forward(x, valid, weights, pass_id=1)
    z2, o2 = reference_forward(x, valid, weights, pass_id=2)
    route_oracle_errors = {}
    for pass_id, route in ((1, r1), (2, r2)):
        predicted = route_oracle(
            x[valid], module.router.weight if pass_id == 1
            else module.pass_router.weight, 2)
        route_oracle_errors[str(pass_id)] = {
            "probabilities_max_abs": float(
                (route.probabilities - predicted["probabilities"]).abs()
                .max().detach()),
            "weights_max_abs": float(
                (route.weights - predicted["weights"]).abs().max().detach()),
            "selected_exact": bool(torch.equal(route.selected,
                                               predicted["selected"])),
        }
    output_errors = {
        "pass1": float((y1 - z1).abs().max().detach()),
        "pass2": float((y2 - z2).abs().max().detach()),
        "pass1_routes": bool(torch.equal(r1.selected, o1["selected"])),
        "pass2_routes": bool(torch.equal(r2.selected, o2["selected"])),
        "r2_diverged": bool(not torch.equal(r1.selected, r2.selected)),
        "no_token_drop": (r1.selected.shape[0] == int(valid.sum())
                          and r2.selected.shape[0] == int(valid.sum())),
    }
    loss = y1.square().sum() + 2.0 * y2.square().sum()
    ref_loss = z1.square().sum() + 2.0 * z2.square().sum()
    parameters = [module.router.weight, module.pass_router.weight,
                  module.shared.gate.weight, module.shared.up.weight,
                  module.shared.down.weight]
    for expert in module.experts:
        parameters.extend((expert.gate.weight, expert.up.weight,
                           expert.down.weight))
    ref_parameters = [weights.router, weights.pass_router, *weights.shared]
    for expert in weights.experts:
        ref_parameters.extend(expert)
    actual = torch.autograd.grad(loss, parameters, allow_unused=True)
    expected = torch.autograd.grad(ref_loss, ref_parameters,
                                   allow_unused=True)
    gradient_errors = {}
    for name, left, right in zip(
            ["router1", "router2", "shared_gate", "shared_up", "shared_down"],
            actual[:5], expected[:5]):
        gradient_errors[name] = (None if left is None else
                                 float((left - right).abs().max()))
    expert_max = 0.0
    expert_absent = 0
    for left, right in zip(actual[5:], expected[5:]):
        if left is None:
            expert_absent += 1
            assert right is None
        else:
            expert_max = max(expert_max, float((left - right).abs().max()))
    gradient_errors["expert_max_abs"] = expert_max
    gradient_errors["expert_absent_count"] = expert_absent
    module.eval()
    shared = SparseFFN(6, 10, experts=8, topk=2, std=0.02).double()
    shared.load_state_dict({key: value for key, value in
                            module.state_dict().items()
                            if "pass_router" not in key})
    with torch.no_grad():
        a, _ = shared(x.detach(), valid, pass_id=1)
        b, _ = module(x.detach(), valid, pass_id=1)
    checks = {
        "route_oracle": all(value["selected_exact"]
                            for value in route_oracle_errors.values()),
        "route_and_weight_tolerance": all(
            value["probabilities_max_abs"] < 1e-15
            and value["weights_max_abs"] < 1e-15
            for value in route_oracle_errors.values()),
        "output_tolerance": max(output_errors["pass1"],
                                output_errors["pass2"]) < 1e-12,
        "route_identity": output_errors["pass1_routes"]
        and output_errors["pass2_routes"],
        "r2_diverged": output_errors["r2_diverged"],
        "no_token_drop": output_errors["no_token_drop"],
        "gradient_tolerance": all(value is None or value < 1e-12
                                  for value in gradient_errors.values()
                                  if isinstance(value, float)),
        "pass1_is_router1": torch.equal(a, b),
    }
    return {"route": route_oracle_errors, "output": output_errors,
            "gradients": gradient_errors, "checks": checks}


def default_parity_checks(config):
    shared = build_baseline(config, seed=3, pass_routers=1)
    candidate = build_baseline(config, seed=3, pass_routers=2)
    shared.eval()
    candidate.eval()
    inputs, _ = make_bilingual_packed_batch(128, 1,
                                            vocab=config["dense"]["vocab_size"],
                                            seed=5)
    with torch.no_grad():
        a = shared(*inputs, loops=2, readouts=(1, 2))
        b = candidate(*inputs, loops=2, readouts=(1, 2))
    logits = {str(depth): float((a.logits[depth] - b.logits[depth]).abs().max())
              for depth in a.logits}
    route_equal = all(torch.equal(left.selected, right.selected)
                      and torch.equal(left.probabilities,
                                      right.probabilities)
                      for (_, left), (_, right) in zip(a.routing, b.routing))
    alt_inputs, _ = make_bilingual_packed_batch(
        96, 2, vocab=config["dense"]["vocab_size"], seed=17)
    alt = [tensor.clone() for tensor in alt_inputs]
    alt[0][1, -10:] = 0
    alt[1][1, -10:] = -1
    alt[2][1, -10:] = 0
    alt[3][1, -10:] = False
    alt_inputs = tuple(alt)
    with torch.no_grad():
        a_alt = shared(*alt_inputs, loops=2, readouts=(1, 2))
        b_alt = candidate(*alt_inputs, loops=2, readouts=(1, 2))
    cross_partition = {
        "valid_tokens": int(alt_inputs[3].sum()),
        "logits_max_abs": float(max(
            (a_alt.logits[depth] - b_alt.logits[depth]).abs().max()
            for depth in a_alt.logits)),
        "routes_exact": all(
            torch.equal(left.selected, right.selected)
            and torch.equal(left.probabilities, right.probabilities)
            for (_, left), (_, right) in zip(a_alt.routing, b_alt.routing)),
        "route_assignments": sum(int(route.selected.numel())
                                 for _, route in b_alt.routing),
        "logits_finite": all(bool(torch.isfinite(value).all())
                             for value in b_alt.logits.values()),
        "padding_zero": bool(torch.equal(
            b_alt.logits[2][1, -10:],
            torch.zeros_like(b_alt.logits[2][1, -10:]))),
    }
    r1_before = {key: route.selected.clone() for key, route in a.routing
                 if key[1] == 1}
    with torch.no_grad():
        for block in candidate.core:
            block.moe.pass_router.weight.copy_(
                torch.roll(block.moe.router.weight, shifts=1, dims=0))
        changed = candidate(*inputs, loops=2, readouts=(1, 2))
    r1_after = {key: route.selected for key, route in changed.routing
                if key[1] == 1}
    r1_same = all(torch.equal(r1_before[key], r1_after[key])
                  for key in r1_before)
    r2_changes = sum(
        int(not torch.equal(dict(a.routing)[key].selected, route.selected))
        for key, route in changed.routing if key[1] == 2)
    rejects = {}
    for loops in (3, 4):
        try:
            candidate(*inputs, loops=loops,
                      readouts=tuple(range(1, loops + 1)))
            rejects[str(loops)] = False
        except ValueError:
            rejects[str(loops)] = True
    try:
        SparseFFN(6, 10, experts=8)(torch.randn(1, 3, 6),
                                    torch.ones(1, 3, dtype=torch.bool),
                                    pass_id=2)
        shared_reject = False
    except ValueError:
        shared_reject = True
    default_keys = set(shared.state_dict())
    candidate_keys = set(candidate.state_dict())
    checks = {
        "clone_logits_exact": all(value == 0 for value in logits.values()),
        "clone_routes_exact": route_equal,
        "r1_unchanged_after_r2_perturbation": r1_same,
        "r2_changed_after_perturbation": r2_changes > 0,
        "r3_rejected": rejects["3"], "r4_rejected": rejects["4"],
        "shared_pass2_rejected": shared_reject,
        "candidate_adds_only_routers":
            sorted(candidate_keys - default_keys)
            == [f"core.{index}.moe.pass_router.weight"
                for index in range(4)],
        "default_unchanged": not any("pass_router" in key
                                     for key in default_keys),
        "cross_partition_exact": cross_partition["logits_max_abs"] == 0
        and cross_partition["routes_exact"],
        "cross_partition_finite": cross_partition["logits_finite"],
        "cross_partition_no_token_drop":
            cross_partition["route_assignments"]
            == 16 * cross_partition["valid_tokens"],
        "padding_zero": cross_partition["padding_zero"],
    }
    return {"logits_max_abs": logits, "r2_changed_routes": r2_changes,
            "cross_partition": cross_partition, "checks": checks}


def native_optimizer_checks(config):
    model = build_m0(config, seed=11, pass_routers=2)
    base, sparse, policy = build_optimizers(model, config)
    inputs, labels = make_bilingual_packed_batch(
        config["training"]["sequence_length"],
        config["training"]["batch_size"], vocab=config["dense"]["vocab_size"],
        seed=13)
    base.zero_grad(set_to_none=True)
    objective = training_objective(
        model, inputs, labels, mode=config["training"]["mode"],
        loops=config["training"]["loops"],
        depth_weight=config["training"]["depth_weight"],
        offset_weight=config["training"]["offset_weight"],
        balance_weight=config["training"]["balance_weight"])
    objective.total.backward()
    routers = pass_router_parameters(model)
    captured = {name: parameter.grad.detach().clone()
                for name, parameter in routers.items()}
    before = {name: parameter.detach().clone()
              for name, parameter in routers.items()}
    handle = model.memory.pending_handle
    grads = model.memory.compact_row_grads(handle)
    prepared = sparse.prepare(grads)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
    base.step()
    sparse.apply(prepared)
    model.memory.clear_compact_grads(handle)
    adamw = config["training"]["optimizer"]["adamw"]
    lr = adamw.get("lr", config["training"]["lr"])
    eps = adamw.get("eps", 1e-8)
    update_errors = {}
    double_errors = {}
    for name, parameter in routers.items():
        grad = captured[name]
        expected = -lr * grad / (grad.abs() + eps)
        actual = parameter.detach() - before[name]
        update_errors[name] = float((actual - expected).abs().max())
        double_errors[name] = float((actual - 2 * expected).abs().max())
    inventory = optimizer_state_inventory(base)
    sparse_inventory = sparse.inventory()
    checks = {
        "gradients_present": all(float(grad.norm()) > 0
                                 for grad in captured.values()),
        "router_gradients_finite": all(bool(torch.isfinite(grad).all())
                                       for grad in captured.values()),
        "single_adamw_update": all(value < 1e-7
                                   for value in update_errors.values()),
        "not_double_updated": all(value > 1e-6
                                  for value in double_errors.values()),
        "moments_present": inventory["total"]["elements"] > 0,
        "sparse_moments_present": sparse_inventory["rows"] > 0,
        "policy_adamw_routers": all(
            entry["role"] == "moe_pass_router"
            for entry in policy["partition"]["groups"]["adamw"]["entries"]
            if "pass_router" in entry["name"]),
        "clip_scale_finite": math.isfinite(float(norm)),
    }
    return {"update_errors": update_errors, "double_errors": double_errors,
            "gradient_norms": {name: float(grad.norm())
                               for name, grad in captured.items()},
            "optimizer_inventory": inventory,
            "sparse_optimizer_inventory": sparse_inventory,
            "checks": checks}


def memory_compatibility_checks(config):
    shared = build_m0(config, seed=21, pass_routers=1)
    candidate = build_m0(config, seed=21, pass_routers=2)
    left_base, left_sparse, _ = build_optimizers(shared, config)
    right_base, right_sparse, _ = build_optimizers(candidate, config)
    left = train_step(shared, left_base, left_sparse, 0, config, seed=21,
                      clip=1e9)
    right = train_step(candidate, right_base, right_sparse, 0, config,
                       seed=21, clip=1e9)
    left_state = shared.state_dict()
    right_state = candidate.state_dict()
    common = {key for key in left_state if ".moe.router." not in key
              and ".moe.pass_router." not in key}
    common_exact = all(torch.equal(left_state[key], right_state[key])
                       for key in common)
    table_exact = torch.equal(shared.memory.table, candidate.memory.table)
    checks = {
        "loss_exact": left["loss"] == right["loss"],
        "table_exact": table_exact,
        "common_state_exact": common_exact,
        "selected_rows_exact": left["selected_rows"] == right["selected_rows"],
        "memory_lookups_exact":
            left["memory_stats"]["lookups"] == right["memory_stats"]["lookups"],
        "sparse_groups_exact":
            (left_sparse.state_dict()["groups"].keys()
             == right_sparse.state_dict()["groups"].keys()),
        "router_gradients_present": all(
            parameter.grad is not None
            for name, parameter in pass_router_parameters(candidate).items()),
    }
    return {"checks": checks, "selected_rows": left["selected_rows"],
            "memory_stats": left["memory_stats"],
            "sparse_inventory": right_sparse.inventory()}


def cache_checks(config):
    model = build_m0(config, seed=31, pass_routers=2)
    model.eval()
    inputs, _ = make_bilingual_packed_batch(24, 1, vocab=64, seed=8)
    input_ids, docs, positions, valid = inputs
    with torch.no_grad():
        for block in model.core:
            block.moe.router.weight.mul_(8)
            block.moe.pass_router.weight.mul_(8)
        full = model(input_ids, docs, positions, valid, loops=2,
                     readouts=(1, 2))
        chunks = []
        cache = None
        for low, high in ((0, 7), (7, 16), (16, 24)):
            out = model(input_ids[:, low:high], docs[:, low:high],
                        positions[:, low:high], valid[:, low:high], loops=2,
                        readouts=(1, 2), cache=cache, use_cache=True)
            cache = out.cache
            chunks.append(out)
        tokens = []
        cache = None
        for index in range(24):
            out = model(input_ids[:, index:index + 1],
                        docs[:, index:index + 1],
                        positions[:, index:index + 1],
                        valid[:, index:index + 1], loops=2,
                        readouts=(1, 2), cache=cache, use_cache=True)
            cache = out.cache
            tokens.append(out)
        fresh = model(input_ids[:, -9:], docs[:, -9:], positions[:, -9:],
                      valid[:, -9:], loops=2, readouts=(2,),
                      use_cache=True)
        prefix = model(input_ids[:, :-1], docs[:, :-1], positions[:, :-1],
                       valid[:, :-1], loops=2, readouts=(2,),
                       use_cache=True)
        final = model(input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
                      valid[:, -1:], loops=2, readouts=(2,),
                      cache=prefix.cache, use_cache=True)
    diffs = {}
    for depth in (1, 2):
        chunked = torch.cat([out.logits[depth] for out in chunks], 1)
        tokenized = torch.cat([out.logits[depth] for out in tokens], 1)
        diffs[str(depth)] = {
            "chunk_max_abs": float((full.logits[depth] - chunked).abs().max()),
            "token_max_abs": float((full.logits[depth] - tokenized).abs().max()),
        }
    route_tables = {}
    for key, route in full.routing:
        table = torch.full((*input_ids.shape, 2), -1, dtype=torch.long)
        table.reshape(-1, 2)[route.indices] = route.selected
        route_tables[key] = table
    chunk_selected = 0
    chunk_total = 0
    for key, route in chunks[1].routing:
        expected = route_tables[key][:, 7:16][valid[:, 7:16]]
        chunk_selected += int(torch.equal(expected, route.selected))
        chunk_total += 1
    checks = {
        "chunk_logits_tolerance": all(
            value["chunk_max_abs"] < 1e-6 for value in diffs.values()),
        "token_logits_tolerance": all(
            value["token_max_abs"] < 1e-6 for value in diffs.values()),
        "chunk_routes_exact": chunk_selected == chunk_total,
        "eos_continuation_tolerance": float(
            (final.logits[2][:, 0] - fresh.logits[2][:, -1]).abs().max()) < 2e-5,
        "cache_cache_type": type(prefix.cache).__name__ == "SPLOTMemoryCache",
        "full_vs_prefix_tail_tolerance": float(
            (final.logits[2][:, 0] - full.logits[2][:, -1]).abs().max()) < 2e-5,
        "pass_both_present": {key[1] for key, _ in full.routing} == {1, 2},
    }
    return {"logits": diffs, "chunk_route_matches": chunk_selected,
            "chunk_route_total": chunk_total, "checks": checks}


def actual_checks(config):
    length = 128
    config = json.loads(json.dumps(config))
    config["training"]["sequence_length"] = length
    config["training"]["batch_size"] = 1
    shared = build_m0(config, seed=0, pass_routers=1)
    candidate = build_m0(config, seed=0, pass_routers=2)
    shared.eval()
    candidate.eval()
    inputs, labels = make_bilingual_packed_batch(
        length, 1, vocab=config["dense"]["vocab_size"], seed=9)
    with torch.no_grad():
        a = shared(*inputs, loops=2, readouts=(1, 2))
        b = candidate(*inputs, loops=2, readouts=(1, 2))
    parity = {
        "logits_max_abs": {str(depth): float(
            (a.logits[depth] - b.logits[depth]).abs().max())
            for depth in a.logits},
        "routes_exact": all(torch.equal(left.selected, right.selected)
                            and torch.equal(left.probabilities,
                                            right.probabilities)
                            for (_, left), (_, right) in zip(a.routing,
                                                             b.routing)),
    }
    saved_routers = {name: parameter.detach().clone()
                     for name, parameter in
                     pass_router_parameters(candidate).items()}
    with torch.no_grad():
        for block in candidate.core:
            block.moe.pass_router.weight.add_(
                torch.roll(block.moe.router.weight, shifts=1, dims=0))
        perturbed = candidate(*inputs, loops=2, readouts=(1, 2))
    base_routes = dict(b.routing)
    perturbed_routes = dict(perturbed.routing)
    r1_same = all(
        torch.equal(base_routes[key].selected, route.selected)
        for key, route in perturbed_routes.items() if key[1] == 1)
    r2_changed = sum(
        int(not torch.equal(base_routes[key].selected, route.selected))
        for key, route in perturbed_routes.items() if key[1] == 2)
    perturbation = {
        "r1_routes_unchanged": r1_same,
        "r2_changed_blocks": r2_changed,
        "finite": all(bool(torch.isfinite(value).all())
                      for value in perturbed.logits.values()),
        "logits_pass1_max_abs": float(
            (perturbed.logits[1] - b.logits[1]).abs().max()),
    }
    with torch.no_grad():
        for block, (name, value) in zip(
                candidate.core, sorted(saved_routers.items())):
            block.moe.pass_router.weight.copy_(value)
    summary = routing_summary(b.routing, inputs[1], inputs[2])
    per_pass = {}
    for key, value in summary.items():
        logical_pass = key[1]
        entry = per_pass.setdefault(str(logical_pass), {
            "blocks": 0, "tokens": 0, "assignments": 0,
            "entropy_sum": 0.0, "overlap_sum": 0.0, "overlap_count": 0,
            "depth_overlap_sum": 0.0, "depth_overlap_count": 0,
            "load": [0] * 8})
        entry["blocks"] += 1
        entry["tokens"] += value["tokens"]
        entry["assignments"] += sum(value["assignments"])
        entry["entropy_sum"] += (value["entropy"] or 0.0) * value["tokens"]
        if value["time_overlap"] is not None:
            entry["overlap_sum"] += value["time_overlap"]
            entry["overlap_count"] += 1
        if value["depth_overlap"] is not None:
            entry["depth_overlap_sum"] += value["depth_overlap"]
            entry["depth_overlap_count"] += 1
        entry["load"] = [left + right for left, right in
                         zip(entry["load"], value["assignments"])]
    for value in per_pass.values():
        value["entropy"] = (value.pop("entropy_sum")
                            / max(1, value["tokens"]))
        value["time_overlap"] = (value.pop("overlap_sum")
                                 / max(1, value.pop("overlap_count")))
        value["depth_overlap"] = (value.pop("depth_overlap_sum")
                                  / max(1, value.pop("depth_overlap_count")))
    records1 = [(key, route) for key, route in b.routing if key[1] == 1]
    records2 = [(key, route) for key, route in b.routing if key[1] == 2]
    width = config["dense"]["width"]
    expert_width = config["expert_intermediate"]
    experts = config["dense"]["layers"]
    per_token_routed = 3 * width * expert_width
    active = 0
    for key, route in b.routing:
        tokens = int(route.probabilities.shape[0])
        if key[0] == "C":
            active += int(route.selected.numel()) * per_token_routed
            active += tokens * per_token_routed  # shared expert
            active += tokens * width * 8  # router
    # Train one actual step on the candidate.
    base, sparse, policy = build_optimizers(candidate, config)
    base.zero_grad(set_to_none=True)
    candidate.train()
    objective = training_objective(
        candidate, inputs, labels, mode="A2", loops=2,
        depth_weight=config["training"]["depth_weight"],
        offset_weight=config["training"]["offset_weight"],
        balance_weight=config["training"]["balance_weight"])
    handle = candidate.memory.pending_handle
    objective.total.backward()
    router_grads = {name: float(parameter.grad.norm())
                    for name, parameter in
                    pass_router_parameters(candidate).items()}
    grads = candidate.memory.compact_row_grads(handle)
    prepared = sparse.prepare(grads)
    norm = torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.0)
    table_before = candidate.memory.table.detach().clone()
    base.step()
    sparse.apply(prepared)
    candidate.memory.clear_compact_grads(handle)
    table_after = candidate.memory.table.detach().clone()
    sparse_inventory = sparse.inventory()
    moments = optimizer_state_inventory(base)
    checks = {
        "clone_parity_exact": all(value == 0
                                  for value in parity["logits_max_abs"].values())
        and parity["routes_exact"],
        "router_gradients_present": all(value > 0
                                        for value in router_grads.values()),
        "perturbed_r1_unchanged": perturbation["r1_routes_unchanged"],
        "perturbed_r2_changed": perturbation["r2_changed_blocks"] > 0,
        "perturbed_finite": perturbation["finite"],
        "perturbed_pass1_exact":
            perturbation["logits_pass1_max_abs"] == 0,
        "table_changed": not torch.equal(table_before, table_after),
        "table_transaction_committed":
            candidate.memory.pending_handle is None,
        "sparse_rows_match": sparse_inventory["rows"] == len(grads),
        "moments_present": moments["total"]["elements"] > 0,
        "finite": bool(torch.isfinite(objective.total))
        and all(torch.isfinite(parameter.grad).all()
                for parameter in candidate.parameters()
                if parameter.grad is not None),
    }
    return {
        "length": length, "parity": parity, "perturbation": perturbation,
        "routes": per_pass,
        "balance_physical": float(balance_loss(b.routing)),
        "balance_pass1": float(balance_loss(records1)),
        "balance_pass2": float(balance_loss(records2)),
        "active_macs": active, "loss": float(objective.total.detach()),
        "final_ntp": float(objective.final_ntp.detach()),
        "offset2": float(objective.offset2.detach()),
        "balance": float(objective.balance.detach()),
        "grad_norm": float(norm), "router_grad_norms": router_grads,
        "selected_rows": len(grads), "sparse_inventory": sparse_inventory,
        "optimizer_inventory": moments,
        "checks": checks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text())
    tiny = tiny_config()
    tiny["pass_routers"] = 2
    result = {
        "schema": "splot-T0091-diagnostics-v1",
        "device": "cpu",
        "parameter_identity": parameter_identity(config),
        "oracle": oracle_checks(),
        "default_parity": default_parity_checks(config),
        "native_optimizer": native_optimizer_checks(tiny),
        "memory_compatibility": memory_compatibility_checks(tiny),
        "cache": cache_checks(tiny),
        "actual": actual_checks(config),
    }
    result["checks"] = {
        "parameter_identity": all(result["parameter_identity"]["checks"].values()),
        "oracle": all(result["oracle"]["checks"].values()),
        "default_parity": all(result["default_parity"]["checks"].values()),
        "native_optimizer": all(result["native_optimizer"]["checks"].values()),
        "memory_compatibility": all(result["memory_compatibility"]["checks"].values()),
        "cache": all(result["cache"]["checks"].values()),
        "actual": all(result["actual"]["checks"].values()),
    }
    _write(args.out, result)
    print(json.dumps({"checks": result["checks"],
                      "parameter_counts": {
                          key: value["physical"] for key, value in
                          result["parameter_identity"]["counts"].items()},
                      "actual_loss": result["actual"]["loss"],
                      "selected_rows": result["actual"]["selected_rows"]},
                     indent=2))
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
