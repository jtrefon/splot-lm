"""Bounded PPC acquisition/extraction/build tests (synthetic fixtures only)."""
import hashlib
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import ppc_corpus

try:
    from tokenizers import Tokenizer
    HAS_TOKENIZERS = True
except ModuleNotFoundError:
    HAS_TOKENIZERS = False

TEI = """<?xml version="1.0" encoding="UTF-8"?>
<teiCorpus xmlns="http://www.tei-c.org/ns/1.0">
  <TEI><text><body>
    <u xml:id="u-1.1" who="#speaker"><wref id="morph_u-1.1.1-seg"/></u>
    <u xml:id="u-1.2" who="#speaker"><wref id="morph_u-1.2.1-seg"/></u>
    <seg corresp="ann_segmentation.xml#segm_u-1.1-seg" xml:id="morph_u-1.1.1-seg">
      <fs type="morph"><f name="orth"><string>Ala</string></f></fs></seg>
    <seg corresp="ann_segmentation.xml#segm_u-1.2-seg" xml:id="morph_u-1.2.1-seg">
      <fs type="morph"><f name="orth"><string>ma</string></f></fs></seg>
    <seg corresp="ann_segmentation.xml#segm_u-1.2-seg" xml:id="morph_u-1.2.2-seg">
      <fs type="morph"><f name="orth"><string>kota</string></f></fs></seg>
    <seg corresp="ann_segmentation.xml#segm_u-1.3-seg" xml:id="morph_u-1.3.1-seg">
      <fs type="morph"><f name="orth"><string>test@example.com</string></f></fs></seg>
    <seg corresp="ann_segmentation.xml#segm_u-1.4-seg" xml:id="morph_u-1.4.1-seg">
      <fs type="morph"><f name="orth"><string>nota</string></f></fs></seg>
  </body></text></TEI>
</teiCorpus>
"""
STRUCTURE = """<?xml version="1.0" encoding="UTF-8"?>
<teiCorpus xmlns="http://www.tei-c.org/ns/1.0"><TEI><text><body>
  <u xml:id="u-1.1" who="#speaker"/>
  <u xml:id="u-1.2" who="#speaker"/>
  <u xml:id="u-1.3" who="#speaker"/>
  <u xml:id="u-1.4" who="Przypis stenotypisty"/>
</body></text></TEI></teiCorpus>
"""
DOC = json.dumps([{"id": "doc-1", "title": "Test sitting", "text_type": "Posiedzenie",
                   "system": "III RP", "house": "Sejm", "termNo": 6,
                   "number": 1, "part": 1, "author": []}])


def build_zip(path, entries):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)


class CorpusSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="splot-ppc-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_acquire_rejects_non_provider_host(self):
        with self.assertRaises(ppc_corpus.CorpusError):
            ppc_corpus.acquire("https://example.com/corpus.zip", self.tmp / "x.zip")

    def test_audit_rejects_unsafe_entries(self):
        traversal = self.tmp / "traversal.zip"
        build_zip(traversal, {"../escape.xml": "x"})
        with self.assertRaises(ppc_corpus.CorpusError):
            ppc_corpus.audit_zip(traversal)
        symlink = self.tmp / "symlink.zip"
        with zipfile.ZipFile(symlink, "w") as archive:
            info = zipfile.ZipInfo("link.xml")
            info.external_attr = 0o120777 << 16
            archive.writestr(info, "")
        with self.assertRaises(ppc_corpus.CorpusError):
            ppc_corpus.audit_zip(symlink)
        good = self.tmp / "good.zip"
        build_zip(good, {"a/doc.json": "[]", "a/mtas_tei.xml": "<x/>"})
        report = ppc_corpus.audit_zip(good)
        self.assertEqual(report["documents"], 1)

    def test_split_is_deterministic_and_balanced(self):
        first = ppc_corpus.split_for("199701-sjm-ipxxx-00001-01")
        self.assertEqual(first, ppc_corpus.split_for("199701-sjm-ipxxx-00001-01"))
        counts = {"train": 0, "validation": 0, "test": 0}
        for index in range(4000):
            counts[ppc_corpus.split_for(f"doc-{index}")] += 1
        self.assertTrue(0.76 < counts["train"] / 4000 < 0.84)
        self.assertTrue(0.07 < counts["validation"] / 4000 < 0.13)
        self.assertTrue(0.07 < counts["test"] / 4000 < 0.13)

    def test_extract_is_utterance_only(self):
        source = self.tmp / "sample.zip"
        build_zip(source, {
            "sitting/doc.json": DOC,
            "sitting/mtas_tei.xml": TEI,
            "sitting/text_structure.xml": STRUCTURE,
        })
        rows = ppc_corpus.extract(source, self.tmp / "text")
        self.assertEqual(len(rows), 1)
        text = (self.tmp / "text" / "doc-1.txt").read_text()
        self.assertIn("Ala", text)
        self.assertIn("ma kota", text)
        self.assertNotIn("test@example.com", text)
        self.assertNotIn("nota", text)
        self.assertEqual(rows[0]["filtered_sensitive"], 1)
        self.assertEqual(rows[0]["excluded_paratext"], 1)

    def test_pack_respects_token_cap_and_bytes(self):
        text = "\n\n".join(["Ala ma kota"] * 40)

        def encode(value, with_offsets=False):
            ids = [ord(character) for character in value]
            return (ids, [(i, i + 1) for i in range(len(value))]) if with_offsets else ids

        blocks = ppc_corpus.pack_paragraphs(text, encode, 40)
        self.assertTrue(blocks)
        self.assertTrue(all(len(encode(block)) <= 40 for block in blocks))
        self.assertEqual("\n\n".join(blocks).replace("\n\n\n\n", "\n\n"),
                         text.replace("\n\n\n\n", "\n\n"))

    def test_end_to_end_build_is_audited(self):
        if not HAS_TOKENIZERS:
            print("tokenizers backend unavailable: build rehearsal not run")
            return
        picks = {}
        for index in range(400):
            split = ppc_corpus.split_for(f"doc-{index}")
            picks.setdefault(split, f"doc-{index}")
        self.assertEqual(set(picks), {"train", "validation", "test"})
        texts = self.tmp / "corpus" / "text"
        texts.mkdir(parents=True)
        rows = []
        for split, doc_id in picks.items():
            body = "\n\n".join(
                f"Uchwała {doc_id} numer {i} w sprawie budżetu gminy {doc_id}"
                for i in range(30))
            (texts / f"{doc_id}.txt").write_text(body)
            rows.append({"doc_id": doc_id, "title": "Test", "text_type": "Posiedzenie",
                         "system": "III RP", "house": "Sejm", "split": split,
                         "text_bytes": len(body.encode())})
        archive = self.tmp / "corpus" / "sample.zip"
        build_zip(archive, {"a/doc.json": DOC})
        meta = {"url": "https://clip.ipipan.waw.pl/PPC",
                "bytes": archive.stat().st_size,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
        (self.tmp / "corpus" / "documents.json").write_text(json.dumps(rows))
        result = ppc_corpus.build(archive, meta, texts, self.tmp / "corpus" / "build",
                                  corpus_id="test-corpus", attribution="test",
                                  target_validation=1000, bpe_vocab_limit=264)
        self.assertTrue(result["audit_matches"])
        self.assertFalse(result["test_blocks_exposed"])
        self.assertGreaterEqual(result["counts"]["by_split"]["test"]["blocks"], 1)
        self.assertTrue(all(result["ngram_overlap"][split]["within_threshold"]
                            for split in ("train", "validation", "test")))
        tokenizer = Tokenizer.from_file(str(self.tmp / "corpus" / "build" / "tokenizer" / "tokenizer.json"))
        self.assertEqual(tokenizer.get_vocab_size(), 264)


if __name__ == "__main__":
    unittest.main(verbosity=2)
