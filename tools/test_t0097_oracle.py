#!/usr/bin/env python3
"""Focused tests for the T0097 objective/reset oracle."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0097_oracle as oracle  # noqa: E402


class OracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = oracle.probe(512, seed=97)

    def test_manual_loss_matches_objective(self):
        self.assertTrue(self.result["checks"]["final_ntp"])
        self.assertTrue(self.result["checks"]["early_ntp"])
        self.assertTrue(self.result["checks"]["offset2"])
        self.assertEqual(self.result["manual"]["ntp_count"],
                         self.result["objective"]["ntp_count"])
        self.assertEqual(self.result["manual"]["offset2_count"],
                         self.result["objective"]["offset2_count"])

    def test_reference_model_logits_identical(self):
        self.assertTrue(self.result["checks"]["reference_logits"])
        self.assertEqual(self.result["reference_logit_max_abs"], 0.0)

    def test_document_reset(self):
        self.assertTrue(self.result["reset"]["passed"])
        self.assertLessEqual(self.result["reset"]["max_abs_delta"], 1e-6)

    def test_all_checked(self):
        self.assertTrue(self.result["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
