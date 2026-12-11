#!/usr/bin/env python3
"""T0097 frozen prospective design for a future mature-checkpoint study.

This is a protocol artifact, not a training launch.  It freezes the matched
short-vs-curriculum comparison, exposure accounting, seeds and guards before any
real outcome.  No real-corpus training is authorized by T0097.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SCHEMA = "splot-T0097-preregistration-v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def build():
    protocol = {
        "schema": SCHEMA,
        "task": "T0097",
        "issue": 323,
        "status": "frozen_prospective_not_authorized",
        "question": (
            "Does a length curriculum from T512 to T4096 improve matched "
            "long-context capability over a T512 continuation control at the "
            "same content exposure, data, optimizer and tuning budget?"),
        "checkpoint": {
            "requirement": (
                "One mature SPLOT native A2 checkpoint, common across arms, "
                "admitted by the T0097 checkpoint contract with verified "
                "source config, tokenizer, data-rights identity and SHA."),
            "format": "splot-t0092-checkpoint-v1 or splot-native-checkpoint-v2",
            "no_fixture": True,
            "no_random_weights": True,
            "transfer": "none; local admission only",
        },
        "arms": {
            "short_control": {
                "stages": [{"length": 512, "content_fraction": 1.0}],
                "description": "T512 continuation control",
            },
            "curriculum": {
                "stages": [
                    {"length": 512, "content_fraction": 0.25},
                    {"length": 1024, "content_fraction": 0.25},
                    {"length": 2048, "content_fraction": 0.25},
                    {"length": 4096, "content_fraction": 0.25},
                ],
                "description": "progressive length curriculum",
            },
        },
        "matching": {
            "content_target_exposure": "exactly equal declared content tokens",
            "data_pool": "same immutable ordered source pool",
            "document_order": "same seeded order within each arm",
            "optimizer": "same optimizer policy, learning-rate-by-token schedule, clip and precision",
            "tuning_budget": "same number of optimizer updates and same hyperparameter search budget",
            "seeds": [101, 102, 103],
            "compute_difference": (
                "reported, not equalized: longer sequences and prefix context "
                "cost more attention/GDN work; no speed claim is made"),
            "initialization": "identical admitted model weights; model-only warm start",
        },
        "evaluation": {
            "frozen_before_training": True,
            "primary": (
                "pooled NTP BPB on held documents at 1024/2048/4096 tokens, "
                "exact target-byte denominator, paired by document"),
            "secondary": [
                "paired same-document support/query distance buckets",
                "counterfactual answer discrimination",
                "greedy diagnostics separate from candidate likelihood",
                "no-answer-leakage audit",
            ],
            "guards": {
                "bpb_delta_max": 0.01,
                "retrieval_loss_max_pp": 5,
                "causal_leaks": 0,
                "catastrophic_bpb_delta": 1.0,
                "insufficient_support": "inconclusive",
                "bootstrap_draws": 10000,
            },
            "separation": {
                "learned_length_generalization": "only from admitted trained checkpoints",
                "numerical_fidelity": "label/position/mask/oracle checks",
                "retention_policy": "not tested by T0097; T0096 owns it",
            },
            "no_extrapolation": "no learned-quality claim at 1M tokens",
        },
        "training_authorization": {
            "real_corpus_training": False,
            "default_adoption": False,
            "launch_requires": "a new reviewed task and named owner authorization",
        },
        "cost_accounting": {
            "record": ["wall_seconds", "peak_rss_bytes", "device", "tokens",
                       "updates", "content_target_tokens"],
            "no_timebox": True,
        },
    }
    protocol["preregistration_sha256"] = hashlib.sha256(
        canonical(protocol)).hexdigest()
    return protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    value = build()
    Path(args.out).write_text(json.dumps(value, indent=2, sort_keys=True,
                                         allow_nan=False) + "\n")
    print(value["preregistration_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
