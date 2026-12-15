#!/usr/bin/env python3
"""Focused tests for the T0097 actual tiny-SPLOT continuation fixture."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0097_train as tr  # noqa: E402


class TrainFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        cls.direct = tr.run_direct(512, updates=4, seed=97)
        cls.checkpoint = cls.root / "checkpoint.pt"
        cls.first = tr.run_checkpoint(512, updates=4, seed=97,
                                      checkpoint=cls.checkpoint)
        cls.resume = tr.run_resume(512, updates=4, seed=97,
                                   checkpoint=cls.checkpoint)

    def test_forward_backward_and_finite(self):
        self.assertEqual(self.direct["updates"], 4)
        self.assertTrue(all(row["finite"] for row in self.direct["history"]))
        self.assertTrue(all(row["grad_norm"] > 0
                            for row in self.direct["history"]))
        self.assertTrue(all(row["ntp_count"] > 0
                            for row in self.direct["history"]))
        self.assertTrue(all(row["offset2_count"] > 0
                            for row in self.direct["history"]))

    def test_strict_resume_identity(self):
        self.assertEqual(self.first["updates"], 2)
        self.assertEqual(self.resume["updates"], 4)
        self.assertEqual(self.direct["model_digest"],
                         self.resume["model_digest"])
        self.assertEqual(self.direct["optimizer_digest"],
                         self.resume["optimizer_digest"])
        self.assertEqual(self.direct["rng_digest"],
                         self.resume["rng_digest"])
        self.assertEqual(self.direct["history"][2:],
                         self.resume["history"][2:])

    def test_checkpoint_contract_roundtrip(self):
        self.assertEqual(self.first["checkpoint_info"]["bytes"] > 0, True)
        self.assertIsNotNone(self.resume["load"])
        self.assertTrue(self.resume["load"]["optimizer"])
        self.assertTrue(self.resume["load"]["rng"])

    def test_curriculum_transition_identity(self):
        checkpoint = self.root / "transition.pt"
        direct = tr.run_transition_direct(seed=97)
        first = tr.run_transition_first(seed=97, checkpoint=checkpoint)
        resume = tr.run_transition_resume(seed=97, checkpoint=checkpoint)
        self.assertEqual(first["updates"], 2)
        self.assertEqual([row["length"] for row in direct["history"]],
                         [512, 512, 1024, 1024])
        self.assertEqual(direct["model_digest"], resume["model_digest"])
        self.assertEqual(direct["optimizer_digest"],
                         resume["optimizer_digest"])
        self.assertEqual(direct["rng_digest"], resume["rng_digest"])
        self.assertEqual(direct["history"][2:], resume["history"][2:])

    def test_stage_shapes(self):
        self.assertEqual([row["length"] for row in self.direct["history"]],
                         [512, 512, 512, 512])
        self.assertEqual(self.direct["parameter_count"], 35096)


if __name__ == "__main__":
    unittest.main(verbosity=2)
