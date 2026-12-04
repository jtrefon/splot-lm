#!/usr/bin/env python3
"""Neutral T0090 cross-version probe for old/new M0 equivalence and cost.

Run this same file against the attempt-001 source tree and the current tree:
``PYTHONPATH=<tree>/src:<tree>/tools python3 <tree>/tools/t0090_crosscheck.py``.
It uses only APIs present in both revisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from splot.mtp import training_objective
from t0090_common import (build_baseline, build_m0, build_optimizers,
                          load_config, make_packed_batch, sparse_state_bytes)
from t0080_common import model_digest, rng_digest


def _tensor_digest(tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode())
    digest.update(str(value.dtype).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _address_timing(model, inputs, repeats=5):
    tokens = [value.detach().cpu().reshape(-1).tolist() for value in inputs]
    rows = []
    for _ in range(repeats):
        start = time.perf_counter()
        values = model.memory_addresser.advance(
            tokens[0], tokens[1], tokens[2], tokens[3], previous=(None,))
        rows.append(time.perf_counter() - start)
    return {"median_seconds": statistics.median(rows), "repeats": repeats,
            "rows_digest": _tensor_digest(values[0]),
            "mask_digest": _tensor_digest(values[1]),
            "stats": values[3],
            "transfer_bytes": values[0].numel() * values[0].element_size()
            + values[1].numel() * values[1].element_size()}


def run(config_path: Path, *, length: int, batch: int, seed: int,
        device: str = "cpu", plan: bool = False,
        dump: Path | None = None) -> dict:
    config = load_config(config_path)
    config["training"]["sequence_length"] = length
    config["training"]["batch_size"] = batch
    torch.set_num_threads(1)
    baseline = build_baseline(config, seed=seed, device=device)
    model = build_m0(config, seed=seed, device=device)
    baseline.eval()
    model.eval()
    inputs, labels = make_packed_batch(
        length, batch, vocab=config["dense"]["vocab_size"], seed=9)
    inputs = tuple(value.to(device) for value in inputs)
    labels = {key: value.to(device) for key, value in labels.items()}
    with torch.no_grad():
        base_out = baseline(*inputs, loops=config["training"]["loops"],
                            readouts=(config["training"]["loops"],))
        mem_out = model(*inputs, loops=config["training"]["loops"],
                        readouts=(config["training"]["loops"],))
    address = _address_timing(model, inputs)
    model.train()
    base, sparse, policy = build_optimizers(model, config)
    base.zero_grad(set_to_none=True)
    if plan:
        if not hasattr(model, "build_memory_address_plan"):
            raise ValueError("plan path requires the attempt-002 implementation")
        address_plan = model.build_memory_address_plan(*inputs)
        from t0090_common import objective_with_plan
        objective = objective_with_plan(model, inputs, labels, config,
                                        address_plan=address_plan)
    else:
        objective = training_objective(
            model, inputs, labels, mode=config["training"]["mode"],
            loops=config["training"]["loops"],
            depth_weight=config["training"]["depth_weight"],
            offset_weight=config["training"]["offset_weight"],
            balance_weight=config["training"]["balance_weight"])
    handle = model.memory.pending_handle
    objective.total.backward()
    grads = model.memory.compact_row_grads(handle)
    if dump is not None:
        torch.save({
            "grads": {key: value.detach().clone()
                      for key, value in grads.items()},
            "table_before": model.memory.table.detach().clone(),
            "w_mem": model.memory.W_mem.weight.detach().clone(),
            "gate": model.memory.W_gate.weight.detach().clone(),
            "hidden": model.memory._last_gathers.get((0, 0), (None,))[0],
        }, dump)
    table_before = model.memory.table.detach().clone()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    base.step()
    sparse.step_grads(grads)
    model.memory.clear_compact_grads(handle)
    if dump is not None:
        payload = torch.load(dump, weights_only=False)
        payload["table_after"] = model.memory.table.detach().clone()
        torch.save(payload, dump)
    sparse_inventory = sparse_state_bytes(sparse)
    result = {
        "schema": "splot-T0090-crosscheck-v1",
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "config": {"length": length, "batch": batch, "seed": seed,
                   "device": device, "plan": bool(plan)},
        "baseline_logits_digest": _tensor_digest(base_out.logits[2]),
        "m0_logits_digest": _tensor_digest(mem_out.logits[2]),
        "m0_model_digest_before": model_digest(model),
        "loss": float(objective.total.detach()),
        "final_ntp": float(objective.final_ntp.detach()),
        "early_ntp": float(objective.early_ntp.detach()),
        "offset2": float(objective.offset2.detach()),
        "balance": float(objective.balance.detach()),
        "grad_norm": float(norm),
        "table_digest_before": _tensor_digest(table_before),
        "table_digest_after": _tensor_digest(model.memory.table),
        "model_digest_after": model_digest(model),
        "rng_digest": rng_digest(),
        "sparse_rows": sparse_inventory["rows"],
        "sparse_bytes": sparse_inventory["bytes"],
        "selected_rows": len(grads),
        "memory_stats": model.memory_stats(),
        "address": address,
        "policy_partition": policy["partition"]["groups"],
        "limitations": [
            "Synthetic authored packed tokens; one native step only.",
            "Cross-version comparison verifies same-config numerical identity "
            "and address cost, not learning quality.",
        ],
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--dump", type=Path)
    args = parser.parse_args(argv)
    result = run(args.config, length=args.length, batch=args.batch,
                 seed=args.seed, device=args.device, plan=args.plan,
                 dump=args.dump)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps({"loss": result["loss"],
                      "table_digest": result["table_digest_after"],
                      "model_digest": result["model_digest_after"],
                      "address_median_s": result["address"]["median_seconds"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
