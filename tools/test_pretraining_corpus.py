"""Contract tests for the bounded bilingual reservoir builder."""
import json
import tempfile
import unittest
from pathlib import Path

import pretraining_corpus.build_reservoir as corpus


class ReservoirContractTests(unittest.TestCase):
    def doc(self, text="Zażółć gęślą jaźń. " * 40, **overrides):
        values = dict(source_id="src", group_id="g1", record_id="r1", text=text,
                      language="pl", domain="literature", subdomain="books",
                      genre="prose", license_id="CC0", license_url="https://example.org",
                      license_evidence_sha256="a" * 64, attribution="test",
                      source_url="https://example.org/doc", revision="rev1")
        values.update(overrides)
        return corpus.Doc(**values)

    def test_doc_id_is_deterministic_and_identity_bound(self):
        first = self.doc()
        self.assertEqual(first.doc_id, self.doc().doc_id)
        self.assertNotEqual(first.doc_id, self.doc(record_id="r2").doc_id)
        self.assertNotEqual(first.doc_id, self.doc(revision="rev2").doc_id)
        self.assertNotEqual(first.doc_id, self.doc(source_id="other").doc_id)

    def test_split_is_deterministic_and_98_1_1(self):
        self.assertEqual(corpus.split_for("g1"), corpus.split_for("g1"))
        counts = {"train": 0, "validation": 0, "test": 0}
        for index in range(10000):
            counts[corpus.split_for(f"group-{index}")] += 1
        self.assertTrue(0.97 < counts["train"] / 10000 < 0.99)
        self.assertTrue(0.005 < counts["validation"] / 10000 < 0.015)
        self.assertTrue(0.005 < counts["test"] / 10000 < 0.015)

    def test_clean_text_strips_control_and_collapses(self):
        value = corpus.clean_text("a\x00b\r\n\r\n\r\n\r\nc   \n")
        self.assertEqual(value, "ab\n\n\nc")

    def test_build_deduplicates_exactly_and_respects_cap(self):
        directory = Path(tempfile.mkdtemp(prefix="splot-reservoir-"))
        docs = [self.doc(), self.doc(record_id="r2"), self.doc(record_id="r3")]
        records, stats = corpus.build(iter(docs), directory)
        self.assertEqual(stats["documents"], 1)
        self.assertEqual(stats["duplicates"], 2)
        self.assertTrue(all(row["schema"] == "splot-doc-v1" for row in records))
        self.assertTrue((directory / "reservoir.jsonl").is_file())
        small, stats = corpus.build(iter(docs), directory, max_total_bytes=10)
        self.assertEqual(small, [])
        self.assertGreaterEqual(stats["rejected"], 1)

    def test_record_cap_rejects_oversized(self):
        directory = Path(tempfile.mkdtemp(prefix="splot-reservoir-"))
        oversized = self.doc(text="x" * (corpus.MAX_RECORD_BYTES + 1))
        records, stats = corpus.build(iter([oversized]), directory)
        self.assertEqual(records, [])
        self.assertEqual(stats["rejected"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
