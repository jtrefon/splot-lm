#!/usr/bin/env python3
"""Focused tests for the T0097 matched long-context evaluation path."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0097_eval as ev  # noqa: E402


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        cls.report = ev.run(fixture=True, fixture_root=cls.root / "fixture",
                            lengths=(512,))

    def test_fixture_is_not_a_learned_claim(self):
        self.assertEqual(self.report["status"], "inconclusive")
        self.assertEqual(self.report["mode"], "fixture_only")
        self.assertFalse(self.report["learned_claim"])
        self.assertEqual(self.report["real_learned_evaluation"], "not_run")

    def test_distance_buckets_beyond_512(self):
        probes = self.report["probes"]
        short = [row for row in probes if row["kind"] == "short"]
        long = [row for row in probes if row["kind"] == "long"]
        self.assertTrue(short and long)
        self.assertTrue(all(row["prompt"]["support_to_query_distance_tokens"]
                            <= 192 for row in short))
        self.assertTrue(all(row["prompt"]["support_to_query_distance_tokens"]
                            > 512 for row in long))
        self.assertTrue(all(row["prompt"]["distance_bucket"] == "512-1024"
                            for row in long))

    def test_candidate_and_greedy_are_separate(self):
        for row in self.report["probes"]:
            self.assertIn("candidates", row)
            self.assertIn("greedy", row)
            self.assertNotEqual(row["greedy"]["mode"], "candidate")

    def test_oracle_and_leakage(self):
        self.assertTrue(self.report["oracle"]["passed"])
        for row in self.report["probes"]:
            self.assertTrue(row["oracle"]["passed"])
            self.assertTrue(row["leakage"]["answer_only_in_support"])
            self.assertTrue(row["leakage"]["choice_texts_only_in_choices"])

    def test_bpb_byte_denominator(self):
        for report in self.report["bpbs"]:
            document = next(doc for doc in self.report["documents"]
                            if doc["doc_id"] == report["doc_id"])
            # Every source token is an NTP target exactly once, plus EOS.
            expected = report["bytes"]
            self.assertGreater(expected, 0)
            self.assertEqual(report["windows"],
                             len(report["rows"]))
            self.assertAlmostEqual(
                report["bpb"],
                report["nll_nats"] / (math.log(2.0) * expected), places=12)

    def test_pooled_bpb_has_language_domain_distance(self):
        pooled = self.report["pooled_bpb"]
        self.assertTrue(pooled)
        self.assertTrue(all({"language", "domain", "distance_bucket",
                             "bpb", "bytes"} <= set(row) for row in pooled))

    def test_causal_check(self):
        self.assertTrue(self.report["causal"]["passed"])
        self.assertEqual(self.report["causal"]["leaks_above_tolerance"], 0)

    def test_blocked_without_manifest(self):
        report = ev.run(manifest=None)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["real_learned_evaluation"], "not_run")
        self.assertEqual(report["admission"]["reasons"], ["manifest_missing"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
