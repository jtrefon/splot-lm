#!/usr/bin/env python3
"""Focused tests for the T0097 curriculum planner and scalar oracle."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0097_curriculum as cur  # noqa: E402


class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = cur.build_fixture_documents()
        cls.stages = tuple(
            cur.Stage(length, max(64, length * 2), 97 + index)
            for index, length in enumerate(cur.BUCKETS))
        cls.plan = cur.CurriculumPlan(cls.docs, cls.stages)

    def test_document_validation(self):
        with self.assertRaises(cur.CurriculumError):
            cur.Document("bad", (), ())
        with self.assertRaises(cur.CurriculumError):
            cur.Document("bad", (1, 2), (1,))
        with self.assertRaises(cur.CurriculumError):
            cur.Document("bad", (2, 3), (1, 1))

    def test_label_accounting_exact_and_no_duplicates(self):
        result = cur.label_accounting(self.plan)
        self.assertTrue(result["exact_for_touched_documents"])
        self.assertFalse(result["duplicate_ntp_targets"])
        self.assertFalse(result["duplicate_a2_targets"])
        self.assertTrue(result["positions_absolute"])
        self.assertEqual(result["windows"], sum(
            len(self.plan.windows(index))
            for index in range(len(self.stages))))

    def test_every_window_matches_scalar_oracle(self):
        for stage_index, stage in enumerate(self.stages):
            for window in self.plan.windows(stage_index):
                document = next(doc for doc in self.docs
                                if doc.doc_id == window.source_doc_id)
                result = cur.compare_window(window, document, stage)
                self.assertTrue(result["passed"], msg=str(window.window_index))

    def test_partial_and_long_document_windows(self):
        document = next(doc for doc in self.docs
                        if doc.doc_id == "fixture-long-700")
        stage = cur.Stage(512, 700, 7)
        plan = cur.CurriculumPlan((document,), (stage,))
        windows = plan.windows(0)
        self.assertEqual(len(windows), 2)
        self.assertGreater(windows[1].input_length, 512)
        self.assertTrue(all(window.has_eos for window in windows[-1:]))
        expected = cur._document_label_counts(document)
        observed = {
            "ntp": sum(window.ntp_labels for window in windows),
            "a2": sum(window.a2_labels for window in windows),
            "content": sum(window.content_tokens for window in windows),
        }
        self.assertEqual(observed, expected)

    def test_cursor_roundtrip_and_resume(self):
        cursor = self.plan.cursor(0, 2)
        self.assertEqual(self.plan.validate_cursor(cursor), cursor)
        first = next(self.plan.iter_batches(batch_size=2, start_cursor=cursor))
        second = next(self.plan.iter_batches(batch_size=2,
                                             start_cursor=first["cursor"]))
        self.assertEqual(second["cursor"]["window_index"],
                         first["cursor"]["window_index"] + 2)
        self.assertEqual(first["tensors"]["inputs"][0].shape[0], 2)

    def test_batch_padding_and_reset_masks(self):
        batch = next(self.plan.iter_batches(batch_size=2))
        ids, docs, positions, valid = batch["tensors"]["inputs"]
        labels = batch["tensors"]["labels"]
        self.assertEqual(ids.shape, docs.shape)
        self.assertEqual(ids.shape, positions.shape)
        self.assertEqual(ids.shape, valid.shape)
        self.assertEqual(labels[1].shape, ids.shape)
        self.assertTrue((ids[~valid] == cur.PAD).all())
        self.assertTrue((docs[~valid] == -1).all())
        self.assertTrue((positions[~valid] == 0).all())
        self.assertTrue((labels[1][~valid] == cur.IGNORE).all())

    def test_deterministic_identity(self):
        same = cur.CurriculumPlan(self.docs, self.stages)
        self.assertEqual(self.plan.identity_sha256(), same.identity_sha256())
        self.assertEqual(
            [window.identity() for window in self.plan.windows(0)],
            [window.identity() for window in same.windows(0)])

    def test_stage_lengths_and_targets(self):
        counts = [self.plan.stage_counts(index)
                  for index in range(len(self.stages))]
        self.assertTrue(all(row["content_tokens"] > 0 for row in counts))
        self.assertTrue(all(row["ntp_labels"] >= row["content_tokens"]
                            for row in counts))
        self.assertTrue(all(row["a2_labels"] >= row["content_tokens"] - 2
                            for row in counts))

    def test_distance_distribution(self):
        result = cur.distance_distribution(self.plan)
        self.assertGreater(result["eligible_documents"], 0)
        self.assertGreater(sum(result[
            "target_token_distance_buckets"].values()), 0)

    def test_8192_label_smoke(self):
        tokens = tuple(3 + (index * 19) % 200 for index in range(8190))
        document = cur.Document("smoke-8192", tokens,
                                tuple(1 for _ in tokens))
        stage = cur.Stage(8192, 8190, 11)
        window = cur.CurriculumPlan((document,), (stage,)).windows(0)[0]
        self.assertEqual(window.input_length, 8192)
        self.assertEqual(window.content_tokens, 8190)
        self.assertEqual(window.ntp_labels, 8191)
        self.assertTrue(cur.compare_window(window, document, stage)["passed"])

    def test_rejects_unsupported_bucket(self):
        with self.assertRaises(cur.CurriculumError):
            cur.Stage(768, 100, 1)

    def test_plan_requires_unique_ids(self):
        document = self.docs[0]
        with self.assertRaises(cur.CurriculumError):
            cur.CurriculumPlan((document, document), self.stages[:1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
