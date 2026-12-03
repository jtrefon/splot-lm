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
from splot.dense import DenseConfig
from splot.recurrent import RecurrentConfig
from splot.splot_memory import SPLOTMemoryLM
from t0074_ngram import NgramAddresser, NgramConfig
from t0090_common import (batch_digest, build_baseline, build_m0,
                          build_optimizers, load_config, make_packed_batch,
                          memory_config, sparse_state_bytes, train_step)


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
    grads = model.compact_row_grads(handle)
    reduce = set(grads) == {(0, 0, 3), (1, 0, 3)}
    try:
        model.compact_row_grads(handle)
        reapply = False
    except RuntimeError:
        reapply = True
    model.clear_compact_grads(handle)

    torch.manual_seed(4)
    table = torch.nn.Parameter(torch.randn(2, 1, 5, 3, dtype=torch.float64))
    initial = table.detach().clone()
    optimizer = SparseRowAdamW(table, lr=0.01)
    grads = {(0, 0, 1): torch.randn(3, dtype=torch.float64),
             (0, 0, 2): torch.zeros(3, dtype=torch.float64),
             (1, 0, 4): torch.randn(3, dtype=torch.float64)}
    optimizer.step_grads(grads)
    oracle_error = 0.0
    for key, grad in grads.items():
        if not bool(torch.any(grad != 0)):
            continue
        m = 0.1 * grad
        v = 0.001 * grad * grad
        expected = initial[key] - 0.01 * (m / 0.1) / (
            (v / 0.001).sqrt() + 1e-8)
        oracle_error = max(oracle_error, float(
            (table.data[key] - expected).abs().max()))
    before = table.detach().clone()
    try:
        optimizer.step_grads({(0, 0, 1): torch.full((3,), float("nan"),
                                                    dtype=torch.float64)})
        atomic = False
    except FloatingPointError:
        atomic = torch.equal(table, before)
    state = optimizer.state_dict()
    state["rows"]["(0, 0, 1)"] = {
        "m": torch.zeros(3, dtype=torch.float64),
        "v": torch.full((3,), -1.0, dtype=torch.float64), "step": 1}
    try:
        SparseRowAdamW(table, lr=0.01).load_state_dict(state)
        negative_rejected = False
    except FloatingPointError:
        negative_rejected = True
    checks = {"durable_handle": durable, "duplicate_reduction": reduce,
              "reapply_rejected": reapply, "fp64_oracle": oracle_error < 1e-10,
              "atomic_failure": atomic, "negative_variance_rejected":
              negative_rejected}
    return {"checks": checks, "fp64_oracle_max_abs": oracle_error,
            "selected_rows": len(grads)}


def actual_checks(config: dict, *, out: Path) -> dict:
    baseline = build_baseline(config, seed=0)
    model = build_m0(config, seed=0)
    left = baseline.state_dict()
    right = model.state_dict()
    shared = [key for key in set(left) & set(right)
              if not key.startswith("memory.")]
    exact = sum(1 for key in shared if torch.equal(left[key], right[key]))
    optimizer, policy = build_optimizer(model, config["training"])
    inventory = {
        "baseline_parameters": sum(p.numel() for p in
                                   baseline.parameters()),
        "m0_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters()
                                   if p.requires_grad),
        "shared_tensors": len(shared), "shared_exact": exact,
        "table_parameters": model.memory.table_parameter_count(),
        "table_bytes": model.memory.table_parameter_count()
        * model.memory.table.element_size(),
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
    logits = forward.logits[2]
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
    }
    memory = config["memory"]
    overhead = {
        "table_parameters": inventory["table_parameters"],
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
        "trainable_parameters": inventory["trainable_parameters"],
        "frozen_table_parameters": inventory["table_parameters"],
        "active_trainable_fraction": inventory["trainable_parameters"]
        / inventory["m0_parameters"],
    }
    return {"inventory": inventory, "overhead": overhead,
            "memory_stats": stats,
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
        final = model(input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
                      valid[:, -1:], loops=2, readouts=(2,),
                      cache=prefix.cache, use_cache=True)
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
    actual = actual_checks(config, out=Path("."))
    cache = cache_checks(config)
    checks = {
        "address": all(address["checks"].values()),
        "compact": all(compact["checks"].values()),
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
        "schema": "splot-T0090-diagnostics-v1",
        "address": address, "compact": compact, "actual": actual,
        "cache": cache, "native_step": step, "checks": checks,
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
