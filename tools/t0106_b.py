#!/usr/bin/env python3
"""T0106 stage B: actual T0099 precision-first KV retention.

Uses the qualified T0096 retention policy/codec.  The protocol is frozen before
outcomes.  It measures teacher-forced BPB on the last 128 natural-text tokens,
a delayed natural-token retrieval probe, physical cache bytes/caps, logit
divergence and paired family deltas.  Small predeclared samples are marked
partial rather than presented as learned qualification.
"""
from __future__ import annotations

import argparse
import ast
import resource
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))

import t0096_learned as t96
from t0094_policy import UACRConfig
import t0105_eval as t5
import t0104_eval as t4
import t0102_eval as t2
from t0099_pack import TokenStore

GUARDS = {"bpb_delta_max": 0.01, "retrieval_loss_max": 0.05,
          "catastrophic_bpb_delta": 1.0, "causal_leaks": 0}


def write(path, value):
    t2.write_json(path, value)


def _byte_lengths(store, entry):
    return list(map(int, store.doc_bytes(entry["doc_id"])))


def _bpb(logits, ids, bytes_, target=128):
    lg = logits[0, -target:].float()
    labels = torch.tensor(ids[-target:], dtype=torch.long)
    nll = F.cross_entropy(lg, labels, reduction="sum").item()
    total = sum(bytes_[-target:])
    return nll / (math.log(2.0) * total) if total else None


def _metrics(reference, candidate):
    ref = reference[0, -128:].float()
    cand = candidate[0, -128:].float()
    diff = cand - ref
    return {"nrmse": float(diff.norm() / max(float(ref.norm()), 1e-12)),
            "finite": bool(torch.isfinite(cand).all()),
            "greedy_agreement": float(
                (cand.argmax(-1) == ref.argmax(-1)).float().mean())}


def _full_map(run):
    return {"/".join(map(str, ast.literal_eval(key))):
            int(value["memory_bytes"])
            for key, value in run["caches"].items()}


def _retrieval_sequences(ids, context):
    needle = ids[:16]
    filler = ids[16:context - 12]
    query = needle[:4]
    target = needle[4:12]
    wrong = filler[:8]
    base = needle + filler + query
    return base + target, base + wrong, target


def _mean_logprob(logits, start, tokens):
    values = []
    for index, token in enumerate(tokens):
        lp = torch.log_softmax(logits[0, start + index].float(), dim=-1)
        values.append(float(lp[token]))
    return sum(values) / max(len(values), 1)


def _retrieval(model, ids, context, arms, byte_store):
    correct_seq, wrong_seq, target = _retrieval_sequences(ids, context)
    mixed = t96._reference_run(model, correct_seq, "cpu", context,
                               tier="mixed")
    full = _full_map(mixed)
    mixed_wrong = t96._reference_run(model, wrong_seq, "cpu", context,
                                     tier="mixed")
    full_wrong = _full_map(mixed_wrong)
    start = context - 9
    ref_correct = _mean_logprob(mixed["logits"], start, target)
    ref_wrong = _mean_logprob(mixed_wrong["logits"], start, target)
    rows = {"mixed_full": {"correct": ref_correct, "wrong": ref_wrong,
                           "accuracy": float(ref_correct > ref_wrong)}}
    for name, fraction in arms:
        try:
            rc = t96._candidate_run(
                model, correct_seq, "cpu", context, arm_name=name,
                fraction=fraction, full_mixed_bytes=full,
                config=UACRConfig())
            rw = t96._candidate_run(
                model, wrong_seq, "cpu", context, arm_name=name,
                fraction=fraction, full_mixed_bytes=full_wrong,
                config=UACRConfig())
            c = _mean_logprob(rc["logits"], start, target)
            w = _mean_logprob(rw["logits"], start, target)
            rows[f"{name}@{fraction}"] = {
                "correct": c, "wrong": w,
                "accuracy": float(c > w),
                "accuracy_delta_vs_mixed": float(c > w) - float(
                    ref_correct > ref_wrong),
                "cache_bytes": rc["cache_bytes"], "cap": rc["cap_total"],
                "within_cap": rc["within_cap"]}
        except Exception as exc:
            rows[f"{name}@{fraction}"] = {
                "status": "blocked",
                "reason": f"{type(exc).__name__}: {exc}"[:200]}
    return {"context": context, "correct_target": len(target),
            "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--families", type=int, default=4)
    parser.add_argument("--family-position", type=int, default=-1)
    parser.add_argument("--language", default="en,pl")
    parser.add_argument("--contexts", default="512,1024")
    parser.add_argument("--checkpoints", default="147m,100m")
    parser.add_argument("--arm", default="")
    parser.add_argument("--retrieval", action="store_true")
    args = parser.parse_args(argv)
    started = time.time()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    inputs = t5.load_inputs(args.inputs)
    verified = t5.verify_all(inputs)
    store = TokenStore(inputs["token_root"])
    split = verified["split"]
    contexts = [int(x) for x in args.contexts.split(",") if x]
    checkpoints = [x for x in args.checkpoints.split(",") if x]
    languages = [x for x in args.language.split(",") if x]
    assessment = {lang: split["languages"][lang]["assessment"]
                  for lang in ("en", "pl")}
    records = {r["panel_id"]: r for r in verified["panel"]["records"]}
    cells = []
    for context in contexts:
        for language in languages:
            chosen = assessment[language][:args.families]
            if args.family_position >= 0:
                chosen = assessment[language][
                    args.family_position:args.family_position + 1]
            for panel_id in chosen:
                record = records[panel_id]
                cells.append({"context": context, "language": language,
                              "panel_id": panel_id,
                              "doc_digest": record["doc_digest"],
                              "family_digest": record["family_digest"]})
    protocol = {
        "schema": "splot-T0106-b-protocol-v1",
        "contexts": contexts,
        "families_requested_per_language_context": args.families,
        "arm_budgets": [0.75, 0.50, 0.25],
        "candidate_arms": ["demote_evict", "demote_token"],
        "controls": ["sliding", "random", "evict"],
        "guards": GUARDS,
        "sample_note": ("Small predeclared sample; mark partial if fewer than "
                        "16 independent families per language/context or if "
                        "4096/8192 are skipped."),
        "cells": cells,
        "created_utc": t2.utc()}
    write(work / "b-protocol.json", protocol)
    models = {label: verified["checkpoints"][label]["model"].to("cpu")
              for label in checkpoints}
    for model in models.values():
        model.eval()
    torch.set_num_threads(1)
    bpb_rows = []
    retrieval_rows = []
    for label in checkpoints:
        model = models[label]
        for index, cell in enumerate(cells):
            if time.time() >= args.deadline:
                break
            entry = verified["entries"][cell["doc_digest"]]
            all_ids = list(map(int, store.doc_tokens(entry["doc_id"])))
            bytes_ = _byte_lengths(store, entry)
            context = cell["context"]
            if len(all_ids) < context + 128:
                continue
            ids = all_ids[:context]
            target = ids[-128:]
            ids = ids[:-128] + target
            native = model(
                torch.tensor([ids]), torch.zeros(1, context, dtype=torch.long),
                torch.arange(context)[None, :],
                torch.ones(1, context, dtype=torch.bool),
                loops=2, readouts=(2,)).logits[2]
            native_bpb = _bpb(native, ids, bytes_)
            full = None
            row = {"checkpoint": label, "context": context,
                   "language": cell["language"], "panel_id": cell["panel_id"],
                   "source": "held_assessment",
                   "native_bpb": native_bpb, "arms": {}}
            arm = args.arm
            for tier in (("bf16",) if arm == "packed_bf16_full"
                         else ("mixed",)):
                try:
                    ref = t96._reference_run(model, ids, "cpu", context,
                                             tier=tier)
                    row["arms"][f"packed_{tier}_full"] = {
                        "bpb": _bpb(ref["logits"], ids, bytes_),
                        "delta": _bpb(ref["logits"], ids, bytes_) - native_bpb,
                        "cache_bytes": ref["cache_bytes"],
                        **_metrics(native, ref["logits"])}
                    if tier == "mixed":
                        full = _full_map(ref)
                except Exception as exc:
                    row["arms"][f"packed_{tier}_full"] = {
                        "status": "blocked", "reason": str(exc)[:200]}
            if full is not None:
                if arm and arm not in ("packed_bf16_full",
                                       "packed_mixed_full"):
                    name, _, frac = arm.partition("@")
                    fraction = float(frac) if frac else 0.5
                    try:
                        run = t96._candidate_run(
                            model, ids, "cpu", context, arm_name=name,
                            fraction=fraction, full_mixed_bytes=full,
                            config=UACRConfig())
                        bpb = _bpb(run["logits"], ids, bytes_)
                        row["arms"][arm] = {
                            "bpb": bpb, "delta": bpb - native_bpb,
                            "cache_bytes": run["cache_bytes"],
                            "cap": run["cap_total"],
                            "within_cap": run["within_cap"],
                            "counters": run["counters"],
                            **_metrics(native, run["logits"])}
                    except Exception as exc:
                        row["arms"][arm] = {"status": "blocked",
                                            "reason": str(exc)[:200]}
                elif not arm:
                    for fraction in (0.75, 0.50, 0.25):
                        for name in ("demote_evict", "demote_token"):
                            key = f"{name}@{fraction}"
                            try:
                                run = t96._candidate_run(
                                    model, ids, "cpu", context,
                                    arm_name=name, fraction=fraction,
                                    full_mixed_bytes=full,
                                    config=UACRConfig())
                                bpb = _bpb(run["logits"], ids, bytes_)
                                row["arms"][key] = {
                                    "bpb": bpb, "delta": bpb - native_bpb,
                                    "cache_bytes": run["cache_bytes"],
                                    "cap": run["cap_total"],
                                    "within_cap": run["within_cap"],
                                    "counters": run["counters"],
                                    **_metrics(native, run["logits"])}
                            except Exception as exc:
                                row["arms"][key] = {
                                    "status": "blocked",
                                    "reason": str(exc)[:200]}
                    for name in ("sliding", "random", "evict"):
                        key = f"{name}@0.50"
                        try:
                            run = t96._candidate_run(
                                model, ids, "cpu", context, arm_name=name,
                                fraction=0.50, full_mixed_bytes=full,
                                config=UACRConfig())
                            bpb = _bpb(run["logits"], ids, bytes_)
                            row["arms"][key] = {
                                "bpb": bpb, "delta": bpb - native_bpb,
                                "cache_bytes": run["cache_bytes"],
                                "cap": run["cap_total"],
                                "within_cap": run["within_cap"],
                                "counters": run["counters"],
                                **_metrics(native, run["logits"])}
                        except Exception as exc:
                            row["arms"][key] = {
                                "status": "blocked",
                                "reason": str(exc)[:200]}
                row["peak_rss_bytes"] = int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            bpb_rows.append(row)
            t2.append_jsonl(work / "b-metrics.jsonl", {
                "stage": "B", "rows": len(bpb_rows),
                "checkpoint": label, "context": context,
                "language": cell["language"], "utc": t2.utc()})
            # Delayed retrieval on the same family/context at 512/1024.
            if args.retrieval and context in (512, 1024) \
                    and len(all_ids) >= context + 128:
                try:
                    if args.arm:
                        name, _, frac = args.arm.partition("@")
                        retrieval_arms = [(name, float(frac) if frac else 0.5)]
                    else:
                        retrieval_arms = [("demote_evict", 0.50),
                                          ("demote_evict", 0.25),
                                          ("sliding", 0.50),
                                          ("random", 0.50)]
                    retrieval = _retrieval(
                        model, ids, context, retrieval_arms, store)
                    retrieval_rows.append({"checkpoint": label,
                                           "language": cell["language"],
                                           "panel_id": cell["panel_id"],
                                           **retrieval})
                except Exception as exc:
                    retrieval_rows.append({"checkpoint": label,
                                           "language": cell["language"],
                                           "panel_id": cell["panel_id"],
                                           "context": context,
                                           "status": "blocked",
                                           "reason": str(exc)[:200]})
    write(work / "b-bpb.json", {"schema": "splot-T0106-b-bpb-v1",
                                "rows": bpb_rows, "created_utc": t2.utc()})
    write(work / "b-retrieval.json", {
        "schema": "splot-T0106-b-retrieval-v1", "rows": retrieval_rows,
        "created_utc": t2.utc()})
    # Aggregate guards by checkpoint/context/language.
    summary = {}
    for label in checkpoints:
        for context in contexts:
            for language in ("en", "pl"):
                selected = [row for row in bpb_rows
                            if row["checkpoint"] == label
                            and row["context"] == context
                            and row["language"] == language]
                if not selected:
                    continue
                arms = {}
                for arm in ("demote_evict@0.75", "demote_evict@0.5",
                            "demote_evict@0.25", "demote_token@0.5",
                            "sliding@0.5", "random@0.5", "evict@0.5"):
                    vals = [row["arms"].get(arm, {}).get("delta")
                            for row in selected]
                    vals = [v for v in vals if v is not None]
                    arms[arm] = {"n": len(vals),
                                 "mean_delta": sum(vals) / len(vals)
                                 if vals else None,
                                 "max_delta": max(vals) if vals else None}
                summary[f"{label}:{context}:{language}"] = {
                    "cells": len(selected), "arms": arms}
    write(work / "b-summary.json", {
        "schema": "splot-T0106-b-summary-v1", "summary": summary,
        "elapsed_seconds": time.time() - started,
        "families_per_language_context": args.families,
        "partial": args.families < 16,
        "created_utc": t2.utc()})


if __name__ == "__main__":
    main()
