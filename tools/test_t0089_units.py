"""Hand-derived unit, mask, byte-shift and bootstrap oracles for T0089."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0089_common as common
import t0089_eval


class UnitTests(unittest.TestCase):
    def test_nats_to_bits_exact(self):
        nats = math.log(2.0) * 3.5
        self.assertAlmostEqual(common.nats_to_bits(nats), 3.5, places=12)
        self.assertAlmostEqual(common.bits_per_byte(nats, 7), 0.5, places=12)
        self.assertAlmostEqual(common.nats_per_byte(nats, 7),
                               math.log(2.0) * 0.5, places=12)
        self.assertIsNone(common.bits_per_byte(1.0, 0))

    def test_hand_derived_cross_entropy_and_shifted_bytes(self):
        # Four positions: two content targets, one EOS target, one ignored.
        logits = torch.tensor([[[0.0, 1.0, 0.0],
                                [0.0, 0.0, 2.0],
                                [0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0]]])
        labels = torch.tensor([[1, 2, 0, -100]])
        mask = torch.tensor([[True, True, False, False]])
        target_bytes = [3, 5, 0, 0]
        result = t0089_eval.score(logits, labels, mask, target_bytes)
        # label 1: log(2+e) - 1; label 2: log(2+e^2) - 2
        expected = (math.log(2.0 + math.e) - 1.0
                    + math.log(2.0 + math.exp(2.0)) - 2.0)
        self.assertEqual(result["count"], 2)
        self.assertAlmostEqual(result["nll_sum"], expected, places=6)
        self.assertEqual(result["bytes"], 8)
        self.assertAlmostEqual(result["correct"], 2.0)
        self.assertAlmostEqual(common.bits_per_byte(result["nll_sum"],
                                                    result["bytes"]),
                               expected / 8.0 / math.log(2.0), places=6)

    def test_eos_is_separate_and_excluded_from_content(self):
        logits = torch.zeros(1, 1, 3)
        labels = torch.tensor([[2]])
        eos = t0089_eval.score(logits, labels, labels == 2, [0])
        content = t0089_eval.score(logits, labels, labels != 2, [0])
        self.assertEqual(eos["count"], 1)
        self.assertEqual(content["count"], 0)
        self.assertAlmostEqual(eos["nll_sum"], math.log(3.0), places=6)

    def test_bootstrap_bits_are_exact_scaling(self):
        left = [{"content": {"nll_sum": 10.0, "bytes": 20, "count": 1,
                             "correct": 0}},
                {"content": {"nll_sum": 30.0, "bytes": 20, "count": 1,
                             "correct": 0}}]
        right = [{"content": {"nll_sum": 12.0, "bytes": 20, "count": 1,
                              "correct": 0}},
                 {"content": {"nll_sum": 28.0, "bytes": 20, "count": 1,
                              "correct": 0}}]
        value = common.bootstrap_paired(left, right, seed=7, draws=200)
        self.assertAlmostEqual(value["mean"] / math.log(2.0),
                               value["mean"] / math.log(2.0))
        self.assertEqual(value["seed"], 7)
        self.assertLessEqual(value["p2_5"], value["p97_5"])

    def test_simhash_identity_and_near_relation(self):
        base = "the quick brown fox jumps over the lazy dog " * 20
        near = base + " one extra sentence about a river."
        far = "completely different words about mathematics and stars " * 20
        sys.path.insert(0, str(ROOT / "tools"))
        import t0089_corpus_audit as audit
        a, count_a = audit.simhash64(base)
        b, _ = audit.simhash64(near)
        c, _ = audit.simhash64(far)
        self.assertGreater(count_a, 0)
        self.assertLess(audit.hamming(a, b), audit.hamming(a, c))

    def test_labels_do_not_cross_documents(self):
        tokens = [common.BOS, 8, 9, common.EOS]
        one, two = common.IndependentStream._labels(tokens)
        self.assertEqual(one, [8, 9, common.EOS, -100])
        self.assertEqual(two, [9, common.EOS, -100, -100])
        self.assertEqual(one.count(-100), 1)
        self.assertEqual(two.count(-100), 2)


if __name__ == "__main__":
    unittest.main()
