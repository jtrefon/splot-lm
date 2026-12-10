#!/usr/bin/env python3
"""Focused T0096 protocol/gate tests."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0096_preregister as pre  # noqa: E402
import t0096_study as study  # noqa: E402


class ProtocolTests(unittest.TestCase):
    def test_preregistration_is_complete_and_distinct(self):
        value = pre.payload()
        self.assertEqual(len(value["factorial"]["grid"]), 9)
        self.assertIn([0.0, 1.0], value["factorial"]["grid"])
        self.assertIn([0.5, 1.0], value["factorial"]["grid"])
        self.assertTrue(set(value["seeds"]["holdout"]).isdisjoint(
            {42, 43, 44, 46}))
        self.assertTrue(value["frozen_before_outcomes"])
        self.assertEqual(value["gates"]["rare_recall"], 0.95)
        self.assertEqual(value["learned_guards"]["bpb_delta_max"], 0.01)

    def test_config_grid_contains_recent_zero_and_half(self):
        configs = study._configs()
        self.assertEqual(len(configs), 9)
        recent = sorted({config.c_recent for config in configs})
        self.assertEqual(recent, [0.0, 0.5, 1.0])
        salience = sorted({config.e_salience for config in configs})
        self.assertEqual(salience, [0.0, 0.5, 1.0])

    def test_p95(self):
        self.assertEqual(study._p95([]), 0.0)
        self.assertEqual(study._p95([1.0]), 1.0)
        self.assertEqual(study._p95(list(range(100))), 94)


class GateTests(unittest.TestCase):
    def _groups(self, candidate_fmm=0.01, candidate_recall=1.0):
        groups = []
        for seed in pre.HOLDOUT_SEEDS:
            for fraction in (0.5, 0.25):
                for policy in ("demote_evict", "demote_token", "evict",
                               "evict_token", "sliding", "random"):
                    candidate = policy in ("demote_evict", "demote_token")
                    fmm = candidate_fmm if candidate else 0.30
                    recall = candidate_recall if candidate else 0.40
                    groups.append({
                        "policy": policy, "family": "delayed_rare_key",
                        "length": 1024, "seed": seed,
                        "fraction": fraction, "page_size": 128,
                        "aggregate": {"output_nrmse_mean": 0.01,
                                      "cross_doc_mass_worst": 0.0},
                        "fmm_values": [fmm],
                        "recall_values": [recall],
                        "within_cap": True, "admissible_all": True,
                        "inadmissible_decisions": [],
                    })
        return groups

    def test_gate_passes_with_clean_values(self):
        tmp = Path(tempfile.mkdtemp(prefix="t0096-gates-"))
        try:
            payload = {"groups": self._groups()}
            result = study.gates(payload, "0" * 64, tmp)
            self.assertEqual(result["checks"]["compacted_go_no_go"]["status"],
                             "passed")
            self.assertEqual(result["checks"]["page_go_no_go"]["status"],
                             "passed")
            self.assertEqual(result["checks"]["precision_first_relative"]
                             ["status"], "passed")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_gate_fails_on_quality_or_budget(self):
        tmp = Path(tempfile.mkdtemp(prefix="t0096-gates-"))
        try:
            groups = self._groups(candidate_fmm=0.20, candidate_recall=0.50)
            result = study.gates({"groups": groups}, "0" * 64, tmp)
            self.assertEqual(result["checks"]["compacted_go_no_go"]["status"],
                             "failed")
            self.assertEqual(result["checks"]["page_go_no_go"]["status"],
                             "failed")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
