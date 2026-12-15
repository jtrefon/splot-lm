#!/usr/bin/env python3
"""T0099 final-checkpoint native MTP exactness and paired cost.

Reuses the T0098 exact prefix-reuse verifier and greedy/boundary oracles on an
actual trained checkpoint and actual dev text.  The strict T0098 shallow-state
threshold (1e-6) is reported separately from a declared FP32 reassociation
tolerance; no speed or acceptance extrapolation is made.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0098_mtp as mtp  # noqa: E402
import t0099_eval as ev  # noqa: E402
import t0099_tokenizer as tk  # noqa: E402
import t0099_train as tr  # noqa: E402

REPORT_SCHEMA = "splot-T0099-mtp-v1"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args(argv)
    started = time.time()
    model, config, identity = ev.load_model(args.checkpoint, args.device)
    model.eval()
    artifact, artifact_sha = tk.load_artifact(args.tokenizer)
    tokenizer = tk.ByteBPE(artifact)
    text = ("The archive key is amber. The quiet archive stores maps and "
            "values. Amber opens the north door. Question: what is the "
            "archive key? Answer:") * 3
    prompt = tokenizer.encode(text)[:128]
    exact = mtp.exactness_report(model, prompt,
                                 max_new_tokens=args.max_new_tokens)
    boundary = mtp._document_boundary(model, tokenizer)
    greedy = mtp._greedy_oracle(model, prompt, args.max_new_tokens)
    reference, _, _, reference_elapsed = mtp._run_reference(
        model, prompt, args.max_new_tokens, reuse=False, seed=101)
    improved, _, _, improved_elapsed = mtp._run_reference(
        model, prompt, args.max_new_tokens, reuse=True, seed=101)
    cases = []
    strict = True
    tolerant = True
    tolerance = 1e-5
    for case in exact["cases"]:
        checks = case.get("cache_checks", {})
        tokens_equal = bool(case.get("tokens_equal"))
        counts_equal = bool(case.get("counts_equal"))
        target_equal = bool(checks.get("target_cache_equal"))
        delta = checks.get("improved_shallow_max_abs_delta")
        strict_case = (tokens_equal and counts_equal and target_equal
                       and checks.get("improved_shallow_within_1e_6") is True)
        tolerant_case = (tokens_equal and target_equal
                         and delta is not None and delta <= tolerance)
        strict = strict and strict_case
        tolerant = tolerant and tolerant_case
        cases.append({
            "case": case.get("case"),
            "tokens_equal": tokens_equal,
            "counts_equal": counts_equal,
            "counts_exactness_note": (
                "EOS count differences are reported separately; token and "
                "target-cache exactness are the primary criterion."),
            "target_cache_equal": target_equal,
            "improved_shallow_max_abs_delta": delta,
            "strict_t0098_pass": strict_case,
            "fp32_tolerance_pass": tolerant_case,
            "baseline": {key: case.get("baseline", {}).get(key) for key in
                         ("proposed", "accepted", "rejected", "target_calls",
                          "shallow_calls", "shallow_forwarded_tokens")},
            "improved": {key: case.get("improved", {}).get(key) for key in
                         ("proposed", "accepted", "rejected", "target_calls",
                          "shallow_calls", "shallow_forwarded_tokens",
                          "reused_tokens")},
        })
    payload = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "checkpoint": identity,
        "tokenizer_artifact_sha256": artifact_sha,
        "device": args.device,
        "prompt_tokens": len(prompt),
        "max_new_tokens": args.max_new_tokens,
        "cases": cases,
        "strict_t0098_pass": strict,
        "fp32_tolerance": tolerance,
        "fp32_tolerance_pass": tolerant,
        "greedy_oracle": {
            "tokens": list(greedy),
            "matches_baseline": list(greedy) == list(reference.tokens),
        },
        "document_boundary": boundary,
        "paired_cost": {
            "baseline_seconds": reference_elapsed,
            "improved_seconds": improved_elapsed,
            "speedup": (reference_elapsed / improved_elapsed
                        if improved_elapsed else None),
            "baseline_tokens": list(reference.tokens),
            "improved_tokens": list(improved.tokens),
            "tokens_equal": list(reference.tokens) == list(improved.tokens),
            "trials": 1,
            "note": "one uncontended paired run; no speed extrapolation",
        },
        "elapsed_seconds": time.time() - started,
        "max_rss_bytes": ev.rss_bytes(),
        "device_memory": tr.device_memory(args.device),
        "limitations": [
            "Tiny budget and one prompt; engineering exactness only.",
            "The strict 1e-6 threshold and a declared 1e-5 FP32 tolerance are "
            "reported separately.",
            "No learned acceptance or speed extrapolation.",
        ],
    }
    write_json(args.out, payload)
    print(json.dumps({
        "strict_t0098_pass": strict,
        "fp32_tolerance_pass": tolerant,
        "greedy_matches": payload["greedy_oracle"]["matches_baseline"],
        "boundary_passed": boundary.get("passed"),
        "speedup": payload["paired_cost"]["speedup"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
