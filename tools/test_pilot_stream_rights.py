"""Stdlib tests for the bounded rights-page archiver."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pilot_stream_rights as rights


STANDARD_PAGE = b"""<html><head><title>Pride and Prejudice, by Jane Austen</title></head>
<body><h1>Pride and Prejudice</h1><p>By Jane Austen.</p>
<p>This Standard Ebooks production is dedicated to the public domain via CC0 1.0.</p>
<p>The underlying work is in the public domain. U.S. public-domain warning.</p>
<p>Edited by Example Editor. Illustrations are separately licensed.</p></body></html>"""

WOLNE_PAGE = """<html><head><title>Lalka, Bolesław Prus</title></head>
<body><h1>Lalka</h1><p>Bolesław Prus</p>
<p>Tekst należy do domeny publicznej. Motywy i przypisy są objęte licencją CC BY-SA.</p>
<p>Opracowanie: Example Editor.</p></body></html>""".encode("utf-8")


class RightsTests(unittest.TestCase):
    def test_url_policy(self):
        rights.validate_url("https://standardebooks.org/ebooks/x")
        rights.validate_url("https://wolnelektury.pl/katalog/lektura/x/")
        for bad in ("http://standardebooks.org/x", "https://example.com/x",
                    "https://user:pass@wolnelektury.pl/x", "ftp://standardebooks.org/x"):
            with self.assertRaises(rights.RightsError):
                rights.validate_url(bad)

    def test_statement_and_identification_extraction(self):
        title, text = rights.page_text(STANDARD_PAGE)
        self.assertIn("Pride and Prejudice", title)
        snippets = rights.rights_snippets(text)
        self.assertTrue(snippets)
        self.assertIn("public domain", snippets[0].casefold())
        record = {"title": "Pride and Prejudice", "author": "Jane Austen",
                  "source_url": "https://standardebooks.org/ebooks/x",
                  "language": "en"}
        ident = rights.identification(text, record)
        self.assertEqual(ident["translator"], None)
        self.assertEqual(ident["editor"], "example editor")
        cls = rights.classify(record, text)
        self.assertTrue(cls["statement_found"])
        self.assertIn("US/EU", cls["territory"])

    def test_wolne_statement(self):
        title, text = rights.page_text(WOLNE_PAGE)
        snippets = rights.rights_snippets(text)
        self.assertTrue(snippets)
        self.assertIn("domeny publicznej", snippets[0].casefold())
        record = {"title": "Lalka", "author": "Bolesław Prus",
                  "source_url": "https://wolnelektury.pl/x", "language": "pl"}
        cls = rights.classify(record, text)
        self.assertTrue(cls["statement_found"])
        self.assertIn("EU/Polish", cls["territory"])

    def test_archive_item_archives_hash_and_statement(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = {"candidate_id": "en-train-x", "family_id": "fam-x",
                      "language": "en", "split": "train", "provider": "Standard Ebooks",
                      "rights_evidence_url": "https://standardebooks.org/ebooks/x",
                      "source_url": "https://standardebooks.org/ebooks/x",
                      "title": "Pride and Prejudice", "author": "Jane Austen"}
            payload = {"requested_url": record["rights_evidence_url"],
                       "final_url": record["rights_evidence_url"], "status": 200,
                       "retrieved_at_utc": "2026-11-29T00:00:00Z",
                       "bytes": len(STANDARD_PAGE), "oversize": False,
                       "data": STANDARD_PAGE}
            with mock.patch.object(rights, "fetch_page", return_value=payload):
                result = rights.archive_item(record, tmp)
            self.assertEqual(result["rights_status"], "archived")
            self.assertEqual(result["response_sha256"],
                             rights._sha(STANDARD_PAGE))
            self.assertTrue((Path(tmp) / "rights" / "pages" / "en-train-x.html").is_file())
            meta = json.loads((Path(tmp) / "rights" / "items" / "en-train-x.json").read_text())
            self.assertEqual(meta["rights_status"], "archived")

    def test_archive_item_blocks_oversize_without_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = {"candidate_id": "en-train-x", "family_id": "fam-x",
                      "language": "en", "split": "train", "provider": "Standard Ebooks",
                      "rights_evidence_url": "https://standardebooks.org/ebooks/x",
                      "source_url": "https://standardebooks.org/ebooks/x",
                      "title": "x", "author": "y"}
            payload = {"requested_url": record["rights_evidence_url"],
                       "final_url": record["rights_evidence_url"], "status": 200,
                       "retrieved_at_utc": "2026-11-29T00:00:00Z",
                       "bytes": rights.MAX_RESPONSE_BYTES + 1, "oversize": True,
                       "data": None}
            with mock.patch.object(rights, "fetch_page", return_value=payload):
                result = rights.archive_item(record, tmp)
            self.assertEqual(result["rights_status"], "blocked")
            self.assertFalse((Path(tmp) / "rights" / "pages" / "en-train-x.html").exists())

    def test_archive_all_caps_item_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry = {"sources": [{"candidate_id": f"x{i}"} for i in range(17)]}
            path = Path(tmp) / "registry.json"
            path.write_text(json.dumps(registry))
            with self.assertRaises(rights.RightsError):
                rights.archive_all(path, tmp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
