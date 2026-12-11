"""T0098 corpus normalization, dedup, coverage and packing tests."""
import json
import tempfile
import unittest
from pathlib import Path

import t0098_corpus as corpus


class NormalizationTests(unittest.TestCase):
    def test_gutenberg_header_footer_and_whitespace(self):
        raw = ("The Project Gutenberg eBook of X\r\n"
               "*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n"
               "Title: X\r\n\r\n\r\n"
               "  Hello\u00a0world.  \r\n"
               "*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\n"
               "license")
        text = corpus.normalize_text(raw, "gutenberg")
        self.assertNotIn("Gutenberg", text)
        self.assertNotIn("\r", text)
        self.assertNotIn("\u00a0", text)
        self.assertTrue(text.startswith("Title: X"))
        self.assertTrue(text.endswith("Hello world."))

    def test_tokenizer_and_simhash(self):
        text = "Ala ma kota. Ala ma kota. Ala ma kota."
        tokens = corpus.content_tokens(text)
        self.assertEqual(len(tokens), 12)
        self.assertEqual(tokens[:3], ["Ala", "ma", "kota"])
        self.assertEqual(len(corpus.simhash(text)), 16)
        self.assertEqual(corpus.hamming(corpus.simhash(text),
                                        corpus.simhash(text)), 0)
        near = corpus.simhash("Ala ma kota. Ala ma kota. Ala ma psa.")
        self.assertLessEqual(corpus.hamming(corpus.simhash(text), near), 64)


class CorpusPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "registry.json").write_text(json.dumps(
            corpus.registry(), sort_keys=True))

    def tearDown(self):
        self.tmp.cleanup()

    def _entry(self, source="gutenberg"):
        return next(item for item in corpus.registry()["sources"]
                    if item["id"] == source)

    def _add(self, doc_id, text, title, author, family=None, source="gutenberg",
             allow_none=False):
        record = corpus._document(
            self.root, source_entry=self._entry(source),
            source_item_id=doc_id, title=title, author=author,
            language="en", domain="prose", text=text,
            provenance={"fixture": True}, family=family)
        if allow_none:
            self.assertIsNone(record)
        else:
            self.assertIsNotNone(record)
        return record

    def test_assemble_dedup_split_coverage_pack_verify(self):
        base = " ".join(f"word{index}" for index in range(600))
        self._add("1", base, "Same", "Author")
        self._add("2", base, "Same", "Author")             # exact duplicate
        self._add("3", base.replace("word599", "word598"),
                  "Near", "Other")                          # near duplicate
        self._add("4", base + " tail", "Different", "Writer",
                  family=corpus.family_key("gutenberg", "Different", "Writer"))
        self._add("5", "short text", "Short", "Writer", allow_none=True)
        manifest = corpus.assemble(self.root)
        self.assertEqual(manifest["schema"], corpus.MANIFEST_SCHEMA)
        self.assertEqual(manifest["documents"], 1)
        self.assertEqual(manifest["dropped"]["exact"], 1)
        self.assertGreaterEqual(manifest["dropped"]["near"], 1)
        self.assertGreater(manifest["coverage"]["positions_beyond_512"], 0)
        self.assertEqual(manifest["by_rights_scope"]["research_only"]["documents"], 1)
        self.assertEqual(manifest["by_rights_scope"]["research_only"]["content_tokens"], 600)
        pack = corpus.pack(self.root, lengths=(512,), sample_docs=4)
        self.assertTrue(pack["all_oracles_passed"])
        self.assertTrue(pack["sample_windows"])
        verified = corpus.verify(self.root)
        self.assertTrue(verified["passed"])
        self.assertEqual(verified["cross_split_exact_or_near_duplicates"], 0)

    def test_split_is_family_deterministic(self):
        families = [corpus.family_key("gutenberg", f"T{i}", "A")
                    for i in range(200)]
        splits = [corpus.split_for_family(family) for family in families]
        self.assertEqual(splits, [corpus.split_for_family(family)
                                  for family in families])
        self.assertIn("dev", splits)
        self.assertIn("corpus", splits)

    def test_unlisted_manifest_tamper_is_detected(self):
        base = " ".join(f"word{index}" for index in range(600))
        self._add("1", base, "Same", "Author")
        corpus.assemble(self.root)
        corpus.pack(self.root, lengths=(512,), sample_docs=1)
        manifest = json.loads((self.root / "manifest.json").read_text())
        manifest["content_tokens"] += 1
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(corpus.CorpusError):
            corpus.verify(self.root)


if __name__ == "__main__":
    unittest.main()
