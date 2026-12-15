#!/usr/bin/env python3
"""Write the frozen T0096 prospective protocol before any outcome.

The protocol is authored once, hashed, and then read by the calibration and
holdout driver.  Editing this file after outcomes changes the recorded SHA and
invalidates the attempt; no post-hoc retuning is permitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SCHEMA = "splot-T0096-preregistration-v1"
DEV_SEEDS = (52,)
HOLDOUT_SEEDS = (61, 62, 63)
LENGTHS = (1024, 4096)
FRACTIONS = (0.75, 0.5, 0.25)
PRIMARY_FRACTIONS = (0.5, 0.25)
PAGE_SIZE = 128
PAGE_SENSITIVITY = (64, 128, 256)
FAMILIES = ("delayed_rare_key", "topic_switch_aba", "repeated_distractors",
            "near_duplicates", "sink_recency", "multi_document",
            "cross_topic_composition")
CANDIDATE_ARMS = ("demote_evict", "demote_token")
CONTROL_ARMS = ("evict", "evict_token", "sliding", "random")
ABLATION_ARMS = ("demote", "sensitive_demote_evict")
REFERENCE_ARMS = ("bf16_full", "mixed_full", "quest_resident")
# Salience/recency factorial; value, uncertainty and recurrence stay at the
# T0094 dev-frozen zero weights.
RECENT_GRID = (0.0, 0.5, 1.0)
SALIENCE_GRID = (0.0, 0.5, 1.0)
FIXED = {"a_value": 0.0, "b_uncertainty": 0.0, "d_recurrence": 0.0,
         "half_life": 512.0}
SELECTION_RULE = (
    "maximize mean planted recall on development seed 52 subject to mean "
    "future-missed-mass <= 0.05; tie-break lower mean FMM, lower worst FMM, "
    "then lexicographic config")
GATES = {
    "rare_recall": 0.95,
    "p95_fmm": 0.05,
    "worst_fmm": 0.10,
    "relative_recall_controls": True,
    "relative_fmm_controls": True,
    "budget_parity": True,
    "precision_first_relative": True,
    "cross_document_mass": 1e-6,
}
LEARNED_GUARDS = {"bpb_delta_max": 0.01, "retrieval_loss_max": 0.05,
                  "causal_leaks": 0, "catastrophic_bpb_delta": 1.0,
                  "min_windows": 8, "min_probes": 8, "bootstrap": 10000}


def payload():
    return {
        "schema": SCHEMA,
        "task": "T0096",
        "attempt": 1,
        "frozen_before_outcomes": True,
        "seeds": {"development": list(DEV_SEEDS),
                  "holdout": list(HOLDOUT_SEEDS),
                  "distinct_from_t0094": True,
                  "t0094_seeds": {"development": [42], "holdout": [43, 44, 46]}},
        "lengths": list(LENGTHS),
        "fractions": list(FRACTIONS),
        "primary_fractions": list(PRIMARY_FRACTIONS),
        "page_size": PAGE_SIZE,
        "page_sensitivity": list(PAGE_SENSITIVITY),
        "families": list(FAMILIES),
        "arms": {"candidates": list(CANDIDATE_ARMS),
                 "controls": list(CONTROL_ARMS),
                 "ablations": list(ABLATION_ARMS),
                 "references": list(REFERENCE_ARMS)},
        "budget_denominator": (
            "qualified mixed INT8/BF16 physical layout at the same trace "
            "length, including per-token metadata and scales; the BF16 and "
            "mixed full-storage references are quality references, not "
            "budget-matched arms"),
        "physical_bytes": (
            "retained packed codes, scales, positions, documents, summaries, "
            "tombstones and capacity slack; transient single-page re-encode "
            "scratch is measured and reported separately"),
        "factorial": {
            "grid": [[recent, salience] for recent in RECENT_GRID
                     for salience in SALIENCE_GRID],
            "recent": list(RECENT_GRID), "salience": list(SALIENCE_GRID),
            "fixed": dict(FIXED),
            "development_seed": DEV_SEEDS[0],
            "note": "recent=0 vs 0.5 is explicitly covered"},
        "selection_rule": SELECTION_RULE,
        "gates": GATES,
        "learned_guards": LEARNED_GUARDS,
        "learned_scope": (
            "only a locally admitted trained checkpoint with verified SHA, "
            "config, tokenizer and data-rights identity can satisfy "
            "learned_context; fixture/random checks are correctness only"),
        "budget_rule": (
            "a main arm is admissible only when every lane's retained bytes "
            "are <= its predeclared cap; protected sink/recent over-cap is "
            "recorded as inadmissible, never substituted"),
        "no_post_hoc_retuning": True,
        "preserved": ["T0093 qualified full-prefix lane", "T0094/001 gates"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    value = payload()
    encoded = json.dumps(value, indent=2, sort_keys=True,
                         allow_nan=False) + "\n"
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded)
    print("preregistration_sha256", hashlib.sha256(
        encoded.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
