"""Stdlib tests for the real-corpus extraction and chunking adapter."""
import unittest

import pilot_stream_corpus as corpus


class CorpusAdapterTests(unittest.TestCase):
    def test_byte_level_mapping_and_token_table(self):
        forward, inverse = corpus.byte_level_mapping()
        self.assertEqual(len(forward), 256)
        self.assertEqual(set(inverse.values()), set(range(256)))
        vocab = {name: index for index, name in enumerate(corpus.SPECIAL_TOKENS)}
        for value in range(256):
            vocab[forward[value]] = 8 + value
        table = corpus.token_bytes_from_vocab(vocab, set(range(8)))
        self.assertEqual(len(table), 264)
        for value in range(256):
            self.assertEqual(table[8 + value], bytes([value]))

    def test_standard_ebooks_extraction_skips_paratext(self):
        xhtml = b"""<?xml version="1.0" encoding="utf-8"?>
        <html xmlns="http://www.w3.org/1999/xhtml"><body>
          <section><h2>Chapter One</h2>
            <p>First <em>paragraph</em>.</p>
            <p>Second paragraph with <a href="x">link</a>.</p>
            <figure><p>Illustration caption.</p></figure>
          </section>
          <p>Final paragraph.</p>
        </body></html>"""
        text = corpus.extract_standard_ebooks([xhtml])
        self.assertEqual(text, "Chapter One\n\nFirst paragraph.\n\n"
                              "Second paragraph with link.\n\nFinal paragraph.")

    def test_wolne_lektury_extraction_skips_annotations(self):
        xml = """<?xml version="1.0" encoding="utf-8"?>
        <utwor><powiesc>
          <abstrakt><akap>Abstract text.</akap></abstrakt>
          <naglowek_rozdzial>Rozdział</naglowek_rozdzial>
          <akap>Pierwszy <em>akapit</em>.
            <begin/><motyw>Annotation text.</motyw><end/>
            <pe>Verse line.</pe>
          </akap>
          <akap_dialog>— Dialog.</akap_dialog>
          <poezja_cyt><strofa><pe>Poem.</pe></strofa></poezja_cyt>
        </powiesc></utwor>""".encode("utf-8")
        text = corpus.extract_wolne_lektury([xml])
        self.assertEqual(text, "Rozdział\n\nPierwszy akapit.\n\n— Dialog.")

    def test_normalization_and_dedup(self):
        text = ("Zażółć   gęślą jaźń.\n\n"
                "Drugi akapit.\n\n"
                "Zażółć gęślą jaźń.\n\n"
                "DRUGI AKAPIT!\n")
        deduped, report = corpus.dedup_paragraphs(text)
        self.assertEqual(deduped, "Zażółć gęślą jaźń.\n\nDrugi akapit.")
        self.assertEqual(report["input_paragraphs"], 4)
        self.assertEqual(report["kept_paragraphs"], 2)
        self.assertEqual(report["exact_duplicates"], 1)
        self.assertEqual(report["normalized_duplicates"], 1)
        self.assertEqual(corpus.normalize_paragraph("  Zażółć\tgęślą  "),
                         "Zażółć gęślą")

    def test_chunk_text_respects_token_limit_and_offsets(self):
        def encode(text):
            return list(range(len(text.split())))

        def encode_with_offsets(text):
            offsets = []
            position = 0
            for word in text.split():
                start = text.index(word, position)
                offsets.append((start, start + len(word)))
                position = start + len(word)
            return list(range(len(offsets))), offsets

        text = "one two three four five six seven eight nine ten"
        chunks = corpus.chunk_text(text, encode, max_tokens=3,
                                   encode_with_offsets=encode_with_offsets)
        self.assertTrue(chunks)
        self.assertTrue(all(len(encode(chunk)) <= 3 for chunk in chunks))
        self.assertEqual(" ".join(" ".join(chunks).split()), text)

    def test_ngram_overlap_reports_cross_split_leakage(self):
        shared = "one two three four five six seven eight nine ten eleven twelve thirteen"
        report = corpus.ngram_overlap({"train": shared, "validation": shared,
                                       "test": "different words entirely"})
        self.assertEqual(report["train"]["overlap_with_other_splits"], 1)
        self.assertEqual(report["train"]["fraction"], 1.0)
        self.assertFalse(report["train"]["within_threshold"])
        self.assertEqual(report["test"]["overlap_with_other_splits"], 0)
        self.assertTrue(report["test"]["within_threshold"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
