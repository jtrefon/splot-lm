#!/usr/bin/env python3
"""T0090 independent address/optimizer/actual-model M0 diagnostics."""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from optimizers import build_optimizer, optimizer_state_inventory
from splot.conditional_memory import (CausalMemoryAddresser, ConditionalMemory,
                                      MemoryConfig, SparseRowAdamW)
from splot.mtp import training_objective
from t0074_ngram import NgramAddresser, NgramConfig
from t0090_common import (batch_digest, build_baseline, build_m0,
                          build_optimizers, load_config, make_packed_batch,
                          sparse_state_bytes, train_step)


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _oracle_config(cfg: MemoryConfig) -> NgramConfig:
    return NgramConfig(
        tokenizer_sha256="a" * 64, orders=cfg.orders, heads=cfg.heads,
        rows_per_head=cfg.rows, row_dim=cfg.row_dim, seed=cfg.seed,
        vocab_size=cfg.vocab_size, special_ids=cfg.special_ids,
        bos_id=cfg.bos_id, eos_id=cfg.eos_id,
        allow_bos_sentinel=cfg.allow_bos_sentinel)


def address_checks() -> dict:
    cfg = MemoryConfig(d=16, orders=(2, 3), heads=2, rows=64, row_dim=8,
                       vocab_size=64, special_ids=(0, 1, 2, 3, 4, 5, 6, 7),
                       seed=7)
    cases = [
        ("bos_content_eos", [1, 10, 11, 12, 2], [0] * 5, list(range(5)),
         [True] * 5),
        ("two_documents", [1, 10, 11, 2, 1, 20, 21, 22], [0] * 4 + [1] * 4,
         list(range(4)) + list(range(4)), [True] * 8),
        ("trailing_padding", [1, 10, 11, 0, 0], [0, 0, 0, -1, -1],
         [0, 1, 2, 0, 0], [True, True, True, False, False]),
    ]
    rows = []
    mismatches = 0
    for name, tokens, docs, positions, valid in cases:
        expected = NgramAddresser(_oracle_config(cfg)).process_chunk(
            tokens, docs, positions, valid)
        actual, mask, states, stats = CausalMemoryAddresser(cfg).advance(
            tokens, docs, positions, valid, previous=(None,))
        case_mismatch = 0
        for time, item in enumerate(expected):
            for order_index, order in enumerate(cfg.orders):
                values = item[str(order)]
                for head in range(cfg.heads):
                    want = None if values is None else values[head]
                    got = int(actual[0, time, order_index, head]) \
                        if bool(mask[0, time, order_index, head]) else None
                    case_mismatch += int(got != want)
        mismatches += case_mismatch
        rows.append({"case": name, "mismatches": case_mismatch,
                     "stats": stats, "final_state": {
                         "document": states[0].document,
                         "position": states[0].position,
                         "ended": states[0].ended}})
    return {"cases": rows, "mismatches": mismatches,
            "checks": {"oracle_parity": mismatches == 0}}


def compact_checks() -> dict:
    model = ConditionalMemory(MemoryConfig(
        d=8, heads=1, rows=32, row_dim=4, strict_handles=True))
    hidden = torch.randn(1, 4, 8)
    rows = torch.full((1, 4, 2, 1), 3, dtype=torch.long)
    mask = torch.ones_like(rows, dtype=torch.bool)
    out = model(hidden, rows, mask)
    handle = model.pending_handle
    with torch.no_grad():
        model(hidden, rows, mask)
    durable = model.pending_handle is handle
    out.square().mean().backward()
    gathered = handle.gathers[(0, 0)][3]
    saved = gathered.grad.detach().clone()
    gathered.grad = None
    try:
        model.compact_row_grads(handle)
        missing_rejected = False
        missing_unconsumed = False
    except RuntimeError:
        missing_rejected = True
        missing_unconsumed = not handle.consumed
    gathered.grad = torch.full_like(saved, float("nan"))
    try:
        model.compact_row_grads(handle)
        nonfinite_rejected = False
        nonfinite_unconsumed = False
    except FloatingPointError:
        nonfinite_rejected = True
        nonfinite_unconsumed = not handle.consumed
    for item in handle.gathers.values():
        item[3].grad = torch.zeros_like(item[3].grad)
    grads = model.compact_row_grads(handle)
    reduce = set(grads) == {(0, 0, 3), (1, 0, 3)}
    zero_accepted = all(not bool(torch.any(group.grad))
                        for group in grads.groups)
    try:
        model.compact_row_grads(handle)
        reapply = False
    except RuntimeError:
        reapply = True
    model.clear_compact_grads(handle)
    batch_groups = len(grads.groups)
    batch_rows = len(grads)

    torch.manual_seed(4)
    table = torch.nn.Parameter(torch.randn(2, 1, 5, 3, dtype=torch.float64))
    initial = table.detach().clone()
    optimizer = SparseRowAdamW(table, lr=0.01)
    manual_m = {}
    manual_v = {}
    counts = {}
    oracle_error = 0.0
    for step in range(3):
        grads = {(0, 0, 1): torch.randn(3, dtype=torch.float64),
                 (0, 0, 2): torch.zeros(3, dtype=torch.float64),
                 (1, 0, 4): torch.randn(3, dtype=torch.float64)}
        prepared = optimizer.prepare(grads)
        before_apply = table.detach().clone()
        prepared_nonmutating = torch.equal(table, before_apply)
        optimizer.apply(prepared)
        for key, grad in sorted(grads.items()):
            if not bool(torch.any(grad != 0)):
                continue
            m = manual_m.setdefault(key, torch.zeros_like(grad))
            v = manual_v.setdefault(key, torch.zeros_like(grad))
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            manual_m[key], manual_v[key] = m, v
            counts[key] = counts.get(key, 0) + 1
            mh = m / (1 - 0.9 ** counts[key])
            vh = v / (1 - 0.999 ** counts[key])
            expected = initial[key] - 0.01 * mh / (vh.sqrt() + 1e-8)
            initial[key] = expected
    for key in manual_m:
        oracle_error = max(oracle_error, float(
            (table.data[key] - initial[key]).abs().max()))
        oracle_error = max(oracle_error, float(
            (optimizer.state[key]["m"] - manual_m[key]).abs().max()))
        oracle_error = max(oracle_error, float(
            (optimizer.state[key]["v"] - manual_v[key]).abs().max()))
    absent_rows = set(optimizer.state) == set(manual_m)
    zero_absent = (0, 0, 2) not in optimizer.state
    before = table.detach().clone()
    try:
        optimizer.step_grads({(0, 0, 1): torch.full((3,), float("nan"),
                                                    dtype=torch.float64)})
        atomic = False
    except FloatingPointError:
        atomic = torch.equal(table, before)
    state = optimizer.state_dict()
    serialized = state["format"] in ("splot-sparse-row-adamw-v2",
                                          "splot-sparse-row-adamw-v3")
    restored = SparseRowAdamW(table, lr=0.01).load_state_dict(state)
    roundtrip = (restored.inventory()["rows"]
                 == optimizer.inventory()["rows"])
    state["groups"]["0,0"]["v"] = torch.full(
        (state["groups"]["0,0"]["v"].shape), -1.0, dtype=torch.float64)
    try:
        SparseRowAdamW(table, lr=0.01).load_state_dict(state)
        negative_rejected = False
    except FloatingPointError:
        negative_rejected = True
    checks = {"durable_handle": durable, "duplicate_reduction": reduce,
              "missing_gradient_rejected": missing_rejected
              and missing_unconsumed,
              "nonfinite_gradient_rejected": nonfinite_rejected
              and nonfinite_unconsumed,
              "zero_gradient_accepted": zero_accepted,
              "reapply_rejected": reapply, "fp64_oracle": oracle_error < 1e-10,
              "prepare_nonmutating": prepared_nonmutating,
              "absent_rows_absent": absent_rows, "zero_row_absent": zero_absent,
              "atomic_failure": atomic, "state_v2_serialized": serialized,
              "state_roundtrip": roundtrip,
              "negative_variance_rejected": negative_rejected}
    return {"checks": checks, "fp64_oracle_max_abs": oracle_error,
            "selected_rows": len(grads), "batch_groups": batch_groups,
            "batch_rows": batch_rows, "state_rows": optimizer.inventory()["rows"]}


def _tiny_config() -> dict:
    return {
        "dense": {"vocab_size": 64, "width": 16, "layers": 8, "q_heads": 2,
                  "kv_heads": 1, "head_dim": 8, "intermediate": 32,
                  "rope_theta": 1000000, "eps": 1e-5, "init_std": 0.02},
        "recurrence": {"prelude": 2, "core": 4, "coda": 2, "max_loops": 2,
                       "default_loops": 2, "injection": "none",
                       "injection_strength": 0.1, "residual_scale": "unscaled",
                       "depth_embedding": False, "gdn_algorithm": "scan"},
        "expert_intermediate": 16,
        "training": {"mode": "A2", "loops": 2, "depth_weight": 0.25,
                     "offset_weight": 0.25, "balance_weight": 0.01,
                     "sequence_length": 24, "batch_size": 1, "lr": 0.003,
                     "weight_decay": 0.0, "seed": 0, "memory_lr": 0.02,
                     "optimizer": {"name": "muon",
                                   "muon": {"lr": 0.003},
                                   "adamw": {"lr": 0.003}}},
        "memory": {"enabled": True, "d": 16, "orders": [2, 3], "heads": 1,
                   "rows": 64, "row_dim": 8, "init_std": 0.02, "seed": 0,
                   "vocab_size": 64,
                   "special_ids": [0, 1, 2, 3, 4, 5, 6, 7], "bos_id": 1,
                   "eos_id": 2, "allow_bos_sentinel": True,
                   "strict_handles": True},
    }


def transaction_checks() -> dict:
    config = _tiny_config()
    model = build_m0(config, seed=21)
    inputs, _ = make_packed_batch(24, 1, vocab=64, seed=5)
    model.train()
    out = model(*inputs, loops=2, readouts=(2,))
    handle = model.memory.pending_handle
    with torch.no_grad():
        model(*inputs, loops=2, readouts=(2,))
    no_grad_preserved = model.memory.pending_handle is handle
    try:
        model(*inputs, loops=2, readouts=(2,))
        second_rejected = False
    except RuntimeError:
        second_rejected = model.memory.pending_handle is handle
    bad = (inputs[0], inputs[1], inputs[2][:, :-1], inputs[3])
    try:
        model(*bad, loops=2, readouts=(2,))
        malformed_rejected = False
    except ValueError:
        malformed_rejected = model.memory.pending_handle is handle
    real = model.memory.forward
    def fail_after_memory(*values, **kwargs):
        real(*values, **kwargs)
        raise RuntimeError("post-memory failure")
    model.memory.forward = fail_after_memory
    try:
        with torch.no_grad():
            model(*inputs, loops=2, readouts=(2,))
        no_grad_failure_preserved = False
    except RuntimeError:
        no_grad_failure_preserved = model.memory.pending_handle is handle
    model.memory.forward = real
    out.logits[2].sum().backward()
    grads = model.memory.compact_row_grads(handle)
    model.memory.abort_compact_grads(handle)
    abort_releases = model.memory.pending_handle is None
    model(*inputs, loops=2, readouts=(2,))
    new_transaction = model.memory.pending_handle is not None
    model.memory.abort_compact_grads(model.memory.pending_handle)

    model2 = build_m0(config, seed=22)
    base, sparse, _ = build_optimizers(model2, config)
    inputs2, labels2 = make_packed_batch(24, 1, vocab=64, seed=6)
    objective = training_objective(
        model2, inputs2, labels2, mode="A2", loops=2)
    handle2 = model2.memory.pending_handle
    objective.total.backward()
    grads2 = model2.memory.compact_row_grads(handle2)
    table_before = model2.memory.table.detach().clone()
    grads2.groups[0].grad[0] = float("nan")
    try:
        sparse.prepare(grads2)
        optimizer_failure_atomic = False
    except FloatingPointError:
        optimizer_failure_atomic = (
            torch.equal(table_before, model2.memory.table)
            and sparse.inventory()["rows"] == 0
            and model2.memory.pending_handle is handle2)
    model2.memory.abort_compact_grads(handle2)

    model3 = build_m0(config, seed=23)
    model3.train()
    real3 = model3.memory.forward
    def fail3(*values, **kwargs):
        real3(*values, **kwargs)
        raise RuntimeError("post-memory failure")
    model3.memory.forward = fail3
    try:
        model3(*inputs, loops=2, readouts=(2,))
        failed_forward_aborts_own = False
    except RuntimeError:
        failed_forward_aborts_own = model3.memory.pending_handle is None
    checks = {
        "no_grad_success_preserves": no_grad_preserved,
        "second_training_rejection_preserves": second_rejected,
        "malformed_preserves": malformed_rejected,
        "no_grad_failure_preserves": no_grad_failure_preserved,
        "abort_releases": abort_releases,
        "new_transaction_allowed": new_transaction,
        "optimizer_failure_atomic": optimizer_failure_atomic,
        "failed_forward_aborts_own": failed_forward_aborts_own,
    }
    return {"checks": checks, "transaction_stats":
            model.memory.transaction_stats()}


def actual_checks(config: dict, *, out: Path) -> dict:
    baseline = build_baseline(config, seed=0)
    model = build_m0(config, seed=0)
    left = baseline.state_dict()
    right = model.state_dict()
    shared = [key for key in set(left) & set(right)
              if not key.startswith("memory.")]
    exact = sum(1 for key in shared if torch.equal(left[key], right[key]))
    optimizer, policy = build_optimizer(model, config["training"])
    autograd_trainable = sum(p.numel() for p in model.parameters()
                             if p.requires_grad)
    table_parameters = model.memory.table_parameter_count()
    inventory = {
        "baseline_parameters": sum(p.numel() for p in
                                   baseline.parameters()),
        "m0_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": autograd_trainable,
        "autograd_trainable_parameters": autograd_trainable,
        "optimizer_updated_parameters": autograd_trainable + table_parameters,
        "physical_parameters": sum(p.numel() for p in model.parameters()),
        "table_parameters": table_parameters,
        "table_learned_by_sparse_optimizer": True,
        "table_bytes": table_parameters * model.memory.table.element_size(),
        "shared_tensors": len(shared), "shared_exact": exact,
        "partition_counts": {
            group: policy["partition"]["groups"][group]["count"]
            for group in ("muon", "adamw", "frozen")},
        "table_in_muon_or_adamw": any(
            entry["name"] == "memory.table"
            for group in ("muon", "adamw")
            for entry in policy["partition"]["groups"][group]["entries"]),
    }
    inputs, labels = make_packed_batch(
        config["training"]["sequence_length"],
        config["training"]["batch_size"], vocab=config["dense"]["vocab_size"],
        seed=3)
    model.eval()
    with torch.no_grad():
        forward = model(*inputs, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2))
        plan = model.build_memory_address_plan(*inputs)
        planned = model(*inputs, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2), address_plan=plan)
    logits = forward.logits[2]
    plan_equal = torch.equal(forward.logits[2], planned.logits[2])
    plan_tampered = False
    plan.rows[0, 0, 0, 0] = (int(plan.rows[0, 0, 0, 0]) + 1) % config[
        "memory"]["rows"]
    try:
        with torch.no_grad():
            model(*inputs, loops=2, readouts=(1, 2),
                  offset2_depths=(1, 2), address_plan=plan)
    except ValueError:
        plan_tampered = True
    target = labels[1]
    mask = target.ne(-100)
    manual_nll = F.log_softmax(logits.double(), dim=-1).gather(
        -1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)[mask].neg()
    nll_sum = float(manual_nll.sum())
    tokens = int(mask.sum())
    bpb = nll_sum / (tokens * math.log(2))
    stats = model.memory_stats()
    checks = {
        "baseline_shape": inventory["baseline_parameters"] == 36763620,
        "m0_shape": inventory["m0_parameters"] == 37911269,
        "common_exact": exact == len(shared) and len(shared) == 198,
        "table_separate": not inventory["table_in_muon_or_adamw"],
        "forward_finite": bool(torch.isfinite(logits).all()),
        "balance_finite": bool(torch.isfinite(forward.balance_loss)),
        "bpb_oracle": math.isfinite(bpb) and tokens > 0,
        "selected_rows": stats["lookups"] > 0,
        "address_plan_exact": plan_equal,
        "address_plan_tamper_rejected": plan_tampered,
    }
    memory = config["memory"]
    overhead = {
        "table_parameters": inventory["table_parameters"],
        "table_learned_by_sparse_optimizer":
            inventory["table_learned_by_sparse_optimizer"],
        "table_bytes": inventory["table_bytes"],
        "projection_macs_per_token":
            len(memory["orders"]) * memory["heads"] * memory["row_dim"]
            * config["dense"]["width"],
        "gate_macs_per_token": 2 * config["dense"]["width"] + 1,
        "table_values_per_valid_token":
            len(memory["orders"]) * memory["heads"] * memory["row_dim"],
        "address_lookups_per_valid_token":
            len(memory["orders"]) * memory["heads"],
        "physical_parameters": inventory["m0_parameters"],
        "autograd_trainable_parameters":
            inventory["autograd_trainable_parameters"],
        "optimizer_updated_parameters":
            inventory["optimizer_updated_parameters"],
        "frozen_table_parameters": inventory["table_parameters"],
        "active_trainable_fraction": inventory["autograd_trainable_parameters"]
        / inventory["m0_parameters"],
        "optimizer_updated_fraction":
            inventory["optimizer_updated_parameters"]
            / inventory["m0_parameters"],
        "active_table_rows_this_forward": plan.stats["rows_used"],
        "address_metadata_bytes": stats["address_metadata_bytes"],
        "address_transfer_bytes": stats["address_transfer_bytes"],
    }
    return {"inventory": inventory, "overhead": overhead,
            "memory_stats": stats,
            "address_plan": {"equal": plan_equal, "tamper_rejected":
                             plan_tampered, "transfer_bytes":
                             plan.transfer_bytes, "metadata_bytes":
                             plan.metadata_bytes},
            "bpb": {"nll_sum": nll_sum, "scored_tokens": tokens,
                    "synthetic_bytes": tokens,
                    "bpb": bpb,
                    "formula": "NLL / (bytes * ln 2)"},
            "checks": checks, "objective": {
                "balance": float(forward.balance_loss)},
            "labels_digest": batch_digest(inputs, labels)}


def cache_checks(config: dict) -> dict:
    model = build_m0(config, seed=11)
    other = build_m0(config, seed=12)
    model.eval()
    other.eval()
    inputs, _ = make_packed_batch(64, 1, vocab=config["dense"]["vocab_size"],
                                  seed=8)
    input_ids, docs, positions, valid = inputs
    with torch.no_grad():
        full = model(input_ids, docs, positions, valid, loops=2,
                     readouts=(2,))
        prefix = model(input_ids[:, :-1], docs[:, :-1], positions[:, :-1],
                       valid[:, :-1], loops=2, readouts=(2,), use_cache=True)
        plan = model.build_memory_address_plan(
            input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
            valid[:, -1:], previous_rows=prefix.cache.memory.rows)
        final = model(input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
                      valid[:, -1:], loops=2, readouts=(2,),
                      cache=prefix.cache, use_cache=True,
                      address_plan=plan)
        fresh_doc = model(input_ids[:, -9:],
                          torch.full((1, 9), 99, dtype=torch.long),
                          torch.arange(9).unsqueeze(0),
                          torch.ones((1, 9), dtype=torch.bool), loops=2,
                          readouts=(2,), use_cache=True)
        reset = model(input_ids[:, -9:],
                      torch.full((1, 9), 99, dtype=torch.long),
                      torch.arange(9).unsqueeze(0),
                      torch.ones((1, 9), dtype=torch.bool), loops=2,
                      readouts=(2,), cache=prefix.cache, use_cache=True)
    checks = {
        "continuation": float((final.logits[2][:, 0]
                               - full.logits[2][:, -1]).abs().max()) <= 2e-5,
        "document_reset": float((reset.logits[2]
                                 - fresh_doc.logits[2]).abs().max()) <= 2e-5,
    }
    try:
        with torch.no_grad():
            other(input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
                  valid[:, -1:], loops=2, readouts=(2,),
                  cache=prefix.cache, use_cache=True)
        checks["owner_rejected"] = False
    except ValueError:
        checks["owner_rejected"] = True
    try:
        with torch.no_grad():
            model(input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
                  valid[:, -1:], loops=2, readouts=(2,),
                  cache=dataclasses.replace(
                      prefix.cache,
                      memory=dataclasses.replace(prefix.cache.memory,
                                                 config_id="0" * 64)),
                  use_cache=True)
        checks["config_rejected"] = False
    except ValueError:
        checks["config_rejected"] = True
    before = tuple(prefix.cache.memory.rows)
    try:
        with torch.no_grad():
            model(input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
                  valid[:, -1:], loops=2, readouts=(2,),
                  cache=dataclasses.replace(
                      prefix.cache,
                      memory=dataclasses.replace(prefix.cache.memory,
                                                 rows=(object(),))),
                  use_cache=True)
        checks["malformed_rejected"] = False
    except ValueError:
        checks["malformed_rejected"] = True
    checks["no_mutation"] = tuple(prefix.cache.memory.rows) == before
    return {"checks": checks}


def run(config_path: Path, *, with_step: bool) -> dict:
    config = load_config(config_path)
    config["training"]["sequence_length"] = 128
    config["training"]["batch_size"] = 1
    address = address_checks()
    compact = compact_checks()
    transaction = transaction_checks()
    actual = actual_checks(config, out=Path("."))
    cache = cache_checks(config)
    checks = {
        "address": all(address["checks"].values()),
        "compact": all(compact["checks"].values()),
        "transaction": all(transaction["checks"].values()),
        "actual": all(actual["checks"].values()),
        "cache": all(cache["checks"].values()),
    }
    step = None
    if with_step:
        model = build_m0(config, seed=0)
        base, sparse, policy = build_optimizers(model, config)
        step = train_step(model, base, sparse, 0, config, seed=0)
        step["sparse_state"] = sparse_state_bytes(sparse)
        step["base_inventory"] = optimizer_state_inventory(base)
        checks["native_step"] = (math.isfinite(step["loss"])
                                 and step["sparse_state"]["finite"]
                                 and step["base_inventory"]["total"]["finite"])
    return {
        "schema": "splot-T0090-diagnostics-v2",
        "address": address, "compact": compact, "transaction": transaction,
        "actual": actual, "cache": cache, "native_step": step, "checks": checks,
        "limitations": [
            "Synthetic authored tokens only; no corpus or quality claim.",
            "BPB uses one authored byte per scored token.",
            "Actual step is one synthetic A2 update, not convergence.",
        ],
        "status": "passed" if all(checks.values()) else "failed",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--with-step", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    result = run(args.config, with_step=args.with_step)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _write(args.out, result)
    print(json.dumps({"status": result["status"],
                      "checks": result["checks"]}, indent=2,
                     sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
