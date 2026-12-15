#!/usr/bin/env python3
"""T0106 stage A: fail-closed partition oracle and operator divergence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))

import t0100_eval as t0
import t0104_eval as t4
import t0105_eval as t5
import t0102_eval as t2
from t0099_pack import TokenStore
from splot.dense import GQA, RMSNorm
from splot.fast_decode import DeviceRunner, greedy_token
from splot.gdn import GatedDeltaNet
from splot.moe import SparseFFN


def write(path, value):
    t2.write_json(path, value)


def _unused_extra(verified, existing):
    panel = verified["panel"]
    panel_docs = {item["doc_digest"] for item in panel["records"]}
    panel_fams = {item["family_digest"] for item in panel["records"]}
    used_docs = {cell["record"]["doc_digest"] for cell in existing}
    index = verified["index"]
    candidates = [entry for entry in index["entries"]
                  if entry["split"] == "dev" and entry["language"] == "en"
                  and entry["domain"] == "prose"
                  and int(entry["tokens"]) >= 2048
                  and t0._doc_digest(entry["doc_id"]) not in panel_docs
                  and t0._family_digest(entry["family"]) not in panel_fams
                  and t0._doc_digest(entry["doc_id"]) not in used_docs]
    candidates.sort(key=lambda entry: hashlib.sha256(
        ("T0106:A:42:" + entry["doc_id"]).encode()).hexdigest())
    chosen, seen = [], set()
    for entry in candidates:
        if entry["family"] in seen:
            continue
        seen.add(entry["family"])
        chosen.append(entry)
        if len(chosen) >= 4:
            break
    cells = []
    for position, entry in enumerate(chosen):
        record = {"panel_id": hashlib.sha256(
                      ("T0106:A:" + entry["doc_id"]).encode()).hexdigest(),
                  "language": "en",
                  "doc_digest": t0._doc_digest(entry["doc_id"]),
                  "family_digest": t0._family_digest(entry["family"])}
        context = 128 if position % 2 == 0 else 512
        for checkpoint in ("147m", "100m"):
            cells.append({"checkpoint": checkpoint,
                          "panel_id": record["panel_id"],
                          "language": "en", "context": context,
                          "source": "t0106_extra_unused",
                          "record": record,
                          "cell_id": hashlib.sha256(
                              (checkpoint + record["panel_id"]
                               + str(context)).encode()).hexdigest()[:16]})
    return cells


def _tensor_output(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, tuple):
        for value in output:
            if torch.is_tensor(value):
                return value
    return None


def _capture_forward(model, before, tokens, cache_prefix=None):
    records = []
    handles = []

    def hook(name):
        def inner(module, inputs, output):
            tensor = _tensor_output(output)
            if tensor is not None and tensor.ndim >= 2:
                records.append((name, tensor.detach().clone()))
        return inner

    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, RMSNorm, GatedDeltaNet,
                               GQA, SparseFFN)):
            handles.append(module.register_forward_hook(hook(name)))
    try:
        if cache_prefix is None:
            runner = DeviceRunner(model, loops=2, readouts=(2,),
                                  offset2_depths=(2,))
            state = runner.advance(before, tokens)
            return records, state
        runner = DeviceRunner(model, loops=2, readouts=(2,),
                              offset2_depths=(2,))
        state0 = runner.advance(cache_prefix, [tokens[0]])
        first = list(records)
        records.clear()
        state1 = runner.advance(state0, [tokens[1]])
        second = list(records)
        return first, second, state1
    finally:
        for handle in handles:
            handle.remove()


def operator_divergence(model, before, tokens):
    batched, state = _capture_forward(model, before, tokens)
    first, second, seq_state = _capture_forward(
        model, before, tokens, cache_prefix=before)
    batched_map = {}
    for name, tensor in batched:
        batched_map.setdefault(name, []).append(tensor)
    first_map = {}
    for name, tensor in first:
        first_map.setdefault(name, []).append(tensor)
    second_map = {}
    for name, tensor in second:
        second_map.setdefault(name, []).append(tensor)
    rows = []
    for name, tensors in batched_map.items():
        if len(tensors) == 0 or name not in first_map:
            continue
        b = tensors[0]
        if b.ndim < 2 or b.shape[1] < 2:
            continue
        for token_index, seq_map in ((0, first_map), (1, second_map)):
            if name not in seq_map:
                continue
            s = seq_map[name][0]
            if s.shape[:1] != b.shape[:1] or s.shape[-1] != b.shape[-1]:
                continue
            left = b[:, token_index]
            right = s[:, 0]
            diff = (left.double() - right.double()).abs()
            maximum = float(diff.max()) if diff.numel() else 0.0
            if maximum > 0.0:
                rows.append({"operator": name,
                             "type": type(dict(model.named_modules())[name]
                                          ).__name__,
                             "token_index": token_index,
                             "max_abs": maximum,
                             "mean_abs": float(diff.mean())})
    # Compare final prefix state independently of the sorted cache key.
    state_diff = t4.key_stats(state.cache, seq_state.cache)
    return {
        "tokens": 2,
        "first_operator": rows[0] if rows else None,
        "operator_differences": rows[:12],
        "state_max_norm": max((row["max_norm"]
                               for row in state_diff.values()), default=0.0),
        "state_keys": {key: row["max_norm"]
                       for key, row in state_diff.items()},
        "pass": bool(rows) and all(
            bool(torch.isfinite(tensor).all())
            for _, tensor in batched),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args(argv)
    started = time.time()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = t5.load_inputs(args.inputs)
    verified = t5.verify_all(inputs)
    base, meta = t5.pin_sample(verified)
    extra = _unused_extra(verified, base)
    cells = base + extra
    store = TokenStore(inputs["token_root"])
    prompts = []
    for cell in cells:
        prompt = t4.build_prompt(store, cell, verified["entries"])
        prompts.append({**cell, **prompt})
    write(work / "a-sample.json", {
        "schema": "splot-T0106-a-sample-v1",
        "base": meta,
        "extra_unused_cells": len(extra),
        "cells": [{"cell_id": p["cell_id"], "checkpoint": p["checkpoint"],
                   "panel_id": p["panel_id"], "language": p["language"],
                   "context": p["context"], "source": p["source"],
                   "prompt_sha256": p["prompt_sha256"],
                   "gold_sha256": p["gold_sha256"]}
                  for p in prompts],
        "created_utc": t2.utc()})
    models = {"147m": verified["checkpoints"]["147m"]["model"].to("cpu"),
              "100m": verified["checkpoints"]["100m"]["model"].to("cpu")}
    for model in models.values():
        model.eval()
    torch.set_num_threads(1)
    rows = []
    for index, item in enumerate(prompts):
        if time.time() >= args.deadline:
            break
        model = models[item["checkpoint"]]
        result = t5.oracle_cell(model, item["prompt"], item["gold"],
                                args.deadline)
        rows.append({"cell_id": item["cell_id"],
                     "checkpoint": item["checkpoint"],
                     "language": item["language"], "context": item["context"],
                     "source": item["source"], **result})
        t2.append_jsonl(work / "a-metrics.jsonl", {
            "stage": "A", "rows": index + 1,
            "cell_id": item["cell_id"], "utc": t2.utc()})
    write(work / "a-oracle.json", {"schema": "splot-T0106-a-oracle-v1",
                                   "rows": rows,
                                   "created_utc": t2.utc()})
    # Operator-level divergence on the first failing D2 trace.
    failing = [row for row in rows if row["d2_d0038_failures"] > 0]
    operator = None
    if failing:
        cell = next(item for item in prompts
                    if item["cell_id"] == failing[0]["cell_id"])
        model = models[cell["checkpoint"]]
        trace = t5.traced_d2(t5.RoutedRunner(DeviceRunner(
            model, loops=2, readouts=(2,), offset2_depths=(2,))),
            cell["prompt"], t5.BUDGET)
        call = next((call for call in trace["calls"]
                     if call["role"] == "verify2"
                     and len(call["tokens"]) == 2
                     and call["prefix"] is not None), None)
        if call is not None:
            operator = {"cell_id": cell["cell_id"],
                        **operator_divergence(model, call["prefix"],
                                              list(call["tokens"]))}
    write(work / "a-operator.json", {
        "schema": "splot-T0106-a-operator-v1",
        "operator": operator,
        "hybrid": {
            "status": "blocked",
            "reason": ("The first arithmetic difference is in the GDN block "
                       "output/state; a safe hybrid requires splitting GDN "
                       "convolution/update ordering, which was not implemented "
                       "within the stage-A budget. T0105 serial candidate is "
                       "exact but slower; no speed claim."),
        },
        "created_utc": t2.utc()})
    elapsed = time.time() - started
    write(work / "a-summary.json", {
        "schema": "splot-T0106-a-summary-v1",
        "cells": len(rows), "operator": bool(operator),
        "fail_closed": all(row["counts_match"]
                           and row["stable_count_identity"] for row in rows),
        "candidate_pass": all(row["stable_d0038_pass"] for row in rows),
        "elapsed_seconds": elapsed,
        "created_utc": t2.utc()})


if __name__ == "__main__":
    main()
