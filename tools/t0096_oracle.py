#!/usr/bin/env python3
"""T0096 independent FP64 stored-set oracle for precision-first arms.

The oracle reads the packed page codes/scales directly, reconstructs the values
in float64 and computes its own causal/document-masked softmax.  It never calls
the runtime attention.  Retained-set and full-cache checks are reported
separately, including INT4-demoted pages.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from t0094_policy import UACRConfig  # noqa: E402
from t0094_retained_oracle import _compare, _oracle  # noqa: E402
from t0094_traces import make_trace, run_reference  # noqa: E402
from t0096_traces import (run_full_bf16_reference, run_precision_arm)  # noqa: E402

ARMS = ("demote_evict", "demote_token")
FAMILIES = ("delayed_rare_key", "cross_topic_composition")
SEEDS = (61, 62)
FRACTIONS = (0.5, 0.25)
CONFIG = UACRConfig(a_value=0.0, b_uncertainty=0.0, c_recent=0.5,
                    d_recurrence=0.0, e_salience=1.0)


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _full_cases(trace, reference, tier):
    cases = []
    for position in trace["probes"]:
        for lane_index in range(len(trace["lanes"])):
            cache = reference["caches"][lane_index]
            oracle, keys = _oracle(
                cache, trace["queries"][position], position,
                int(trace["documents"][position]))
            cases.append(_compare(
                reference["probes"][lane_index][position]["y"], oracle,
                trace["family"], lane_index, position, "full_cache", 1.0,
                trace["seed"], keys))
    return cases


def run(args):
    torch.set_num_threads(2)
    cases = []
    for family in FAMILIES:
        for seed in SEEDS:
            trace = make_trace(family, 1024, seed)
            mixed = run_reference(trace)
            bf16 = run_full_bf16_reference(trace)
            cases.extend(_full_cases(trace, mixed, "mixed"))
            cases.extend(_full_cases(trace, bf16, "bf16"))
            for fraction in FRACTIONS:
                for arm in ARMS:
                    retained = []

                    def hook(lane_index, position, cache, runtime):
                        oracle, keys = _oracle(
                            cache, trace["queries"][position], position,
                            int(trace["documents"][position]))
                        retained.append(_compare(
                            runtime, oracle, family, lane_index, position,
                            "retained_set", fraction, seed, keys))

                    run_precision_arm(
                        trace, arm, fraction, config=CONFIG, seed=seed,
                        probe_hook=hook)
                    cases.extend(retained)
    retained = [case for case in cases if case["kind"] == "retained_set"]
    full = [case for case in cases if case["kind"] == "full_cache"]
    worst = max(case["nrmse"] for case in cases)
    payload = {
        "schema": "splot-T0096-retained-oracle-v1",
        "seeds": list(SEEDS), "families": list(FAMILIES),
        "arms": list(ARMS), "fractions": list(FRACTIONS),
        "cases": cases,
        "retained_worst_nrmse": max(case["nrmse"] for case in retained),
        "retained_min_cosine": min(case["cosine"] for case in retained),
        "full_worst_nrmse": max(case["nrmse"] for case in full),
        "full_min_cosine": min(case["cosine"] for case in full),
        "all_passed": worst <= args.tolerance,
        "tolerance": args.tolerance,
        "note": ("independent FP64 reconstruction of stored codes/scales, "
                 "own causal/document masks and stable softmax; runtime FP32"),
    }
    _write(Path(args.out), payload)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parsed = parser.parse_args()
    raise SystemExit(run(parsed))
