#!/usr/bin/env python3
"""Focused T0096 learned-protocol and guard tests (fixture scope only)."""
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

import torch

import t0096_learned as learned


class GuardTests(unittest.TestCase):
    def test_fixture_cannot_pass_learned_gate(self):
        record = {"mode": "fixture", "in_distribution": {"windows": 20,
                                                         "bpb_delta": 0.0},
                  "retrieval": {"probes": 20, "accuracy_delta": 0.0},
                  "causal_leaks": 0, "nonfinite": False}
        result = learned.evaluate_guards(record)
        self.assertEqual(result["status"], "inconclusive")

    def test_insufficient_support_is_inconclusive(self):
        record = {"mode": "trained", "in_distribution": {"windows": 2,
                                                         "bpb_delta": 0.0},
                  "retrieval": {"probes": 20, "accuracy_delta": 0.0},
                  "causal_leaks": 0, "nonfinite": False}
        self.assertEqual(learned.evaluate_guards(record)["status"],
                         "inconclusive")
        record["in_distribution"]["windows"] = 20
        record["retrieval"]["probes"] = 2
        self.assertEqual(learned.evaluate_guards(record)["status"],
                         "inconclusive")

    def test_guards_pass_and_fail(self):
        good = {"mode": "trained", "in_distribution": {"windows": 20,
                                                       "bpb_delta": 0.005},
                "retrieval": {"probes": 20, "accuracy_delta": -0.02},
                "causal_leaks": 0, "nonfinite": False,
                "primary_within_cap": True}
        self.assertEqual(learned.evaluate_guards(good)["status"], "passed")
        bad_bpb = dict(good, in_distribution={"windows": 20,
                                              "bpb_delta": 0.02})
        self.assertEqual(learned.evaluate_guards(bad_bpb)["status"], "failed")
        bad_retrieval = dict(good, retrieval={"probes": 20,
                                              "accuracy_delta": -0.2})
        self.assertEqual(learned.evaluate_guards(bad_retrieval)["status"],
                         "failed")
        leak = dict(good, causal_leaks=1)
        self.assertEqual(learned.evaluate_guards(leak)["status"], "failed")
        over = dict(good, primary_within_cap=False)
        self.assertEqual(learned.evaluate_guards(over)["status"], "failed")


class MetricTests(unittest.TestCase):
    def test_bpb_matches_manual_cross_entropy(self):
        logits = torch.zeros(1, 3, 4)
        ids = [0, 1, 2]
        lengths = {0: 1, 1: 2, 2: 3}
        result = learned._bpb(logits, ids, lengths)
        import math
        expected = 2 * math.log(4.0) / (math.log(2.0) * (2 + 3))
        self.assertAlmostEqual(result["bpb"], expected, places=6)

    def test_bootstrap_is_deterministic(self):
        first = learned._bootstrap([0.1, 0.2, 0.3], seed=9, draws=100)
        second = learned._bootstrap([0.1, 0.2, 0.3], seed=9, draws=100)
        self.assertEqual(first, second)
        self.assertLess(first["low"], first["mean"])
        self.assertGreater(first["high"], first["mean"])


class FixtureRunTests(unittest.TestCase):
    def test_fixture_run_is_clearly_labelled(self):
        tmp = Path(tempfile.mkdtemp(prefix="t0096-learned-"))
        try:
            record = learned.run(
                None, None, tmp / "learned.json", lengths=(64,),
                budgets=(0.5,), arms=("demote_evict",), chunk_size=32,
                fixture=True, fixture_root=tmp / "fixture")
            self.assertEqual(record["mode"], "fixture")
            self.assertEqual(record["status"], "inconclusive")
            self.assertEqual(record["guard"]["status"], "inconclusive")
            self.assertIn("fixture mode", record["guard"]["reason"])
            self.assertEqual(record["causal_leaks"], 0)
            self.assertGreater(record["in_distribution"]["windows"], 0)
            self.assertGreater(record["retrieval"]["probes"], 0)
            self.assertTrue(record["causal"].get(
                "future_a_vs_b_within_tolerance"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
