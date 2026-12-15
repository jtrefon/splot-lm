#!/usr/bin/env python3
"""Tiny synthetic-weight SPLOT adapter for T0107/002 Stages B/C.

Uses only the existing tiny synthetic-weight SPLOTLM fixture (no checkpoint,
no accelerator, inference mode).  It verifies the corrected shifted next-token
metric against an independent fresh-prefix per-position oracle and validates
actual stable/D2 traces over deterministic frozen partitions.  No performance,
learned-quality or architecture claim is made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))

import t0102_eval as t2  # noqa: E402
import t0107_eval as ev  # noqa: E402
import t0107_mtp as mtp  # noqa: E402
from splot.fast_decode import DeviceRunner  # noqa: E402

SCHEMA = "splot-T0107-splot-adapter-v1"


def utc(epoch=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() if epoch is None else epoch))


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_adapter(seed=42, trace_budget=4):
    started = time.time()
    torch.set_num_threads(1)
    model = t2.tiny_model(seed)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    parameter_count = int(sum(parameter.numel()
                              for parameter in model.parameters()))
    ids = [t2.BOS, 3, 4, 5, 6, 7, 8]
    length = len(ids)
    vocab = int(model.config.dense.vocab_size)
    byte_lengths = {token: 1 for token in range(vocab)}
    for token in range(vocab):
        byte_lengths[token] = ev.TOKEN_BYTES.get(token, 1 + (token % 4))
    with torch.inference_mode():
        tensor = torch.tensor([ids], dtype=torch.long)
        output = model(
            tensor, torch.zeros(1, length, dtype=torch.long),
            torch.arange(length)[None, :],
            torch.ones(1, length, dtype=torch.bool),
            loops=2, readouts=(2,))
        logits = output.logits[2][0].detach().float()
        full_map = {position: logits[position].clone()
                    for position in range(length - 1)}
        oracle_map = {}
        per_position = []
        for target_position in range(1, length):
            runner = DeviceRunner(model, loops=2, readouts=(2,),
                                  offset2_depths=(2,))
            state = runner.advance(None, ids[:target_position])
            source_position = target_position - 1
            oracle_logits = state.next_logits.detach().float().clone()
            oracle_map[source_position] = oracle_logits
            difference = float((oracle_logits - logits[source_position]
                                ).abs().max().item())
            per_position.append({
                "source_position": source_position,
                "target_position": target_position,
                "label": int(ids[target_position]),
                "max_abs_diff_full_vs_fresh_prefix": difference,
            })
        eval_positions = list(range(1, length))
        full_score = ev.score_next_token(
            full_map, ids, byte_lengths, eval_positions=eval_positions)
        oracle_score = ev.score_next_token(
            oracle_map, ids, byte_lengths, eval_positions=eval_positions)
        wrong_shift_map = {position: oracle_map[position]
                           for position in oracle_map}
        wrong_labels = [ids[0]] + ids[:-1]
        wrong_shift = ev.score_next_token(
            oracle_map, wrong_labels, byte_lengths,
            eval_positions=eval_positions)
        metric_delta = abs(full_score["nll_nats_torch_float64"]
                           - oracle_score["nll_nats_torch_float64"])
        # Actual tiny SPLOT stable/D2 traces over deterministic partitions.
        prompt = [t2.BOS, 3, 4, 5]
        stable_a = mtp.repaired_oracle_trace(
            model, prompt, budget=trace_budget, trace_name="stable")
        stable_b = mtp.repaired_oracle_trace(
            model, prompt, budget=trace_budget, trace_name="stable")
        d2_a = mtp.repaired_oracle_trace(
            model, prompt, budget=trace_budget, trace_name="d2")
        d2_b = mtp.repaired_oracle_trace(
            model, prompt, budget=trace_budget, trace_name="d2")
        grad_enabled_inside = torch.is_grad_enabled()
    parameters_require_grad = any(parameter.requires_grad
                                  for parameter in model.parameters())
    checks = {
        "shifted_output_matches_independent_per_position_oracle": bool(
            all(item["max_abs_diff_full_vs_fresh_prefix"] <= 1e-5
                for item in per_position)
            and metric_delta <= 1e-5),
        "shift_is_p_plus_one_and_wrong_shift_differs": bool(
            all(item["target_position"] == item["source_position"] + 1
                for item in per_position)
            and full_score["bpb"] != wrong_shift["bpb"]),
        "exact_byte_denominator_and_independent_scalar": bool(
            full_score["target_bytes"] == sum(
                byte_lengths[ids[position]]
                for position in eval_positions)
            and len(full_score["distinct_byte_lengths"]) >= 2
            and full_score["independent_abs_diff_nats"] <= 1e-9),
        "actual_stable_d2_traces_frozen_partitions": bool(
            stable_a["all_passed"] and stable_b["all_passed"]
            and d2_a["all_passed"] and d2_b["all_passed"]
            and stable_a["partition_signature"]
            == stable_b["partition_signature"]
            and d2_a["partition_signature"] == d2_b["partition_signature"]
            and stable_a["alignment"]["pass"] and d2_a["alignment"]["pass"]),
        "inference_mode_no_saved_gradients": bool(
            not grad_enabled_inside and not parameters_require_grad),
    }
    report = {
        "schema": SCHEMA,
        "mode": "tiny_synthetic_weight_splot_fixture_no_checkpoint",
        "checkpoint_loaded": False,
        "accelerator_used": False,
        "seed": int(seed),
        "model": {"fixture": "t0102_eval.tiny_model",
                  "synthetic_random_weights": True,
                  "parameter_count": parameter_count,
                  "vocab_size": vocab, "inference_mode": True},
        "shifted_metric": {
            "ids": ids,
            "eval_positions": eval_positions,
            "full_forward_score": full_score,
            "fresh_prefix_oracle_score": oracle_score,
            "nll_abs_delta_full_vs_oracle": metric_delta,
            "wrong_shift_bpb_differs": full_score["bpb"] != wrong_shift["bpb"],
            "per_position": per_position,
            "max_abs_diff_full_vs_oracle": max(
                item["max_abs_diff_full_vs_fresh_prefix"]
                for item in per_position),
            "oracle_tolerance": 1e-5,
        },
        "traces": {
            "prompt_length": len(prompt),
            "prompt_tokens_sha256": hashlib.sha256(
                json.dumps(prompt).encode()).hexdigest(),
            "budget": int(trace_budget),
            "stable": {
                "partition_signature": stable_a["partition_signature"],
                "partition_call_count": stable_a["partition_call_count"],
                "frozen_partition_reproducible": (
                    stable_a["partition_signature"]
                    == stable_b["partition_signature"]),
                "alignment_pass": stable_a["alignment"]["pass"],
                "all_passed": stable_a["all_passed"],
                "commits": len(stable_a["commits"]),
            },
            "d2": {
                "partition_signature": d2_a["partition_signature"],
                "partition_call_count": d2_a["partition_call_count"],
                "frozen_partition_reproducible": (
                    d2_a["partition_signature"]
                    == d2_b["partition_signature"]),
                "alignment_pass": d2_a["alignment"]["pass"],
                "all_passed": d2_a["all_passed"],
                "commits": len(d2_a["commits"]),
            },
        },
        "checks": checks,
        "all_checks_pass": bool(all(checks.values())),
        "no_performance_claim": True,
        "no_learned_quality_claim": True,
        "no_architecture_claim": True,
        "no_real_checkpoint_loaded": True,
        "started_utc": utc(started),
        "elapsed_seconds": time.time() - started,
        "finished_utc": utc(),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": "cpu",
            "mps_used": False,
        },
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=4)
    args = parser.parse_args(argv)
    report = run_adapter(seed=args.seed, trace_budget=args.budget)
    write_json_atomic(args.out, report)
    print(json.dumps({"all_checks_pass": report["all_checks_pass"],
                      "checks": report["checks"]}, sort_keys=True))
    return 0 if report["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
