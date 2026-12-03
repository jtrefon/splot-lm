"""T0087 acquisition/extraction pure-function tests."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0087_acquire as acquire


class AcquisitionTests(unittest.TestCase):
    def test_wl_year(self):
        self.assertEqual(acquire.wl_year(
            "<dt>Zm.</dt><dd> 19 maja 1912 r. w Warszawie<br></dd>"), 1912)
        self.assertIsNone(acquire.wl_year("<dt>Ur.</dt><dd> 1847</dd>"))

    def test_doc_id_ascii_canonical_and_deterministic(self):
        left = acquire.doc_id("s", "rev", "Fizyka_dla_szkół:chunk1")
        right = acquire.doc_id("s", "rev", "Fizyka_dla_szkół:chunk1")
        self.assertEqual(left, right)
        identity = {
            "source_id": "s", "source_revision": "rev",
            "record_id": "Fizyka_dla_szkół:chunk1",
            "parent_record_id": "", "derivation": "original",
        }
        import hashlib
        expected = hashlib.sha256(json.dumps(
            identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(left, expected)

    def test_clean_text(self):
        value = acquire.clean_text("a\r\n\r\n\r\n\r\nb\x00 \t\n")
        self.assertNotIn("\x00", value)
        self.assertEqual(value, "a\n\n\nb")

    def test_make_doc_contract_and_family(self):
        doc = acquire.make_doc(
            source_id="fixture", source_family="fixture",
            source_url="https://example.invalid/", revision="rev",
            record_id="r1", text="hello world", language="en",
            domain="general", subdomain="general", genre="test",
            license_id="CC-BY-4.0", license_version="4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            evidence="0" * 64, attribution="fixture",
            item_url="https://example.invalid/r1", split="train",
            family_keys=["fixture:work:r1"])
        self.assertEqual(doc["schema"], "splot-doc-v1")
        self.assertEqual(doc["group_id"], "fixture:work:r1")
        self.assertIn("fixture:work:r1", doc["provenance"]["family_keys"])
        self.assertEqual(doc["content_sha256"],
                         acquire.sha_bytes(b"hello world"))
        self.assertEqual(doc["component_id"],
                         doc["provenance"]["component_id"])
        self.assertTrue(doc["component_id"].startswith("comp:"))

    def test_classify(self):
        self.assertEqual(acquire.classify("clinical patient disease"),
                         "life_science")
        self.assertEqual(acquire.classify("quantum physics material"),
                         "physical_science")
        self.assertEqual(acquire.classify("theorem algebra probability"),
                         "math")


if __name__ == "__main__":
    unittest.main()
