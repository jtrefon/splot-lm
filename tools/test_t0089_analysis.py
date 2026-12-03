"""Lightweight tests for the T0089 paired bootstrap helpers."""
from __future__ import annotations

import unittest

import t0089_analysis as analysis


def row(nll, byte_count):
    return {"content": {"nll_sum": nll, "bytes": byte_count}}


class AnalysisHelpersTests(unittest.TestCase):
    def test_group_rows_pools_blocks(self):
        grouped = analysis.group_rows(
            [{"block_id": 1, "content": {"nll_sum": 2.0, "bytes": 10}},
             {"block_id": 2, "content": {"nll_sum": 3.0, "bytes": 20}},
             {"block_id": 3, "content": {"nll_sum": 4.0, "bytes": 30}}],
            {1: "a", 2: "a", 3: "b"},
        )
        self.assertEqual([row["content"]["nll_sum"] for row in grouped],
                         [5.0, 4.0])
        self.assertEqual([row["content"]["bytes"] for row in grouped], [30, 30])

    def test_bootstrap_identical_is_zero(self):
        rows = [row(1.0, 10), row(2.0, 20), row(3.0, 30)]
        result = analysis.bootstrap_paired(rows, rows, draws=100)
        self.assertEqual(result["mean"], 0.0)
        self.assertEqual(result["p2_5"], 0.0)
        self.assertEqual(result["p97_5"], 0.0)
        self.assertEqual(result["fraction_positive"], 0.0)

    def test_bootstrap_direction_and_determinism(self):
        left = [row(1.0, 10), row(1.0, 10), row(1.0, 10)]
        right = [row(2.0, 10), row(2.0, 10), row(2.0, 10)]
        first = analysis.bootstrap_paired(left, right, seed=42, draws=200)
        second = analysis.bootstrap_paired(left, right, seed=42, draws=200)
        self.assertEqual(first, second)
        self.assertLess(first["mean"], 0.0)
        self.assertEqual(first["fraction_positive"], 0.0)


if __name__ == "__main__":
    unittest.main()
