"""Lightweight tests for the T0089 corpus repair helpers."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import t0089_corpus as corpus


class CorpusHelpersTests(unittest.TestCase):
    def test_family_keys_include_original_keys(self):
        record = {
            "group_id": "dgtchunk:dgt-tm-2012:32011d0122:0",
            "component_id": "comp:abc",
            "provenance": {"family_keys": ["dgt:dgt-tm-2012:32011d0122"]},
        }
        self.assertEqual(
            corpus.family_keys(record),
            {"dgtchunk:dgt-tm-2012:32011d0122:0", "comp:abc",
             "dgt:dgt-tm-2012:32011d0122"},
        )

    def test_normalised_hash_ignores_case_and_punctuation(self):
        self.assertEqual(corpus.normalised_hash("Ala ma kota!"),
                         corpus.normalised_hash("ala   ma, kota"))

    def test_cap_keep_is_deterministic_and_bounded(self):
        rows = [{"doc_id": "a"}, {"doc_id": "b"}, {"doc_id": "c"}]
        counts = {"a": 40, "b": 70, "c": 80}
        kept, total, limit = corpus.cap_keep(rows, counts, 0.25, 300)
        self.assertEqual(limit, 100)
        self.assertEqual([row["doc_id"] for row in kept], ["a"])
        self.assertLessEqual(total, limit)
        self.assertEqual(kept, corpus.cap_keep(rows, counts, 0.25, 300)[0])

    def test_sealed_metadata_discards_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sealed.jsonl"
            path.write_text(json.dumps({
                "doc_id": "d", "group_id": "g", "component_id": "c",
                "content_sha256": "0" * 64, "text": "secret text",
                "provenance": {"family_keys": ["f"]},
            }) + "\n")
            rows = list(corpus.read_sealed_metadata(path))
            self.assertEqual(len(rows), 1)
            self.assertNotIn("text", rows[0])
            self.assertEqual(rows[0]["content_sha256"], "0" * 64)


if __name__ == "__main__":
    unittest.main()
