"""Targeted tests for T0087 attempt-003 lineage, family, rights and gates."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0087_family as family
import t0087_lineage as lineage
import t0087_oracle3 as oracle
import t0087_rights as rights


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def token_table(vocab=264):
    values = [b""] * vocab
    for index in range(8):
        values[index] = f"<{index}>".encode()
    for value in range(256):
        values[8 + value] = bytes([value])
    return values


class ByteTokenizer:
    class Encoded:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self.Encoded([8 + value for value in text.encode("utf-8")])


def make_doc(source_id="fixture", split="train", text=None,
             record_id="record-1", doc_id=None, family_keys=None):
    if text is None:
        text = f"fixture text {source_id} {record_id}"
    raw = text.encode("utf-8")
    provenance = {
        "source_family": source_id,
        "source_revision": "rev",
        "record_id": record_id,
        "item_sha256": sha(raw),
        "item_url": "https://example.invalid/item",
        "license_id": "CC-BY-4.0",
        "license_version": "4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "license_evidence_sha256": "a" * 64,
        "license_basis": "fixture",
        "attribution": "fixture",
        "derivation": "original",
        "parent_record_id": "",
        "family_keys": family_keys or [f"{source_id}:{record_id}"],
        "retrieved_utc": "2026-12-03T00:00:00Z",
        "raw_bytes": len(raw),
        "notes": "",
        "component_id": "comp:" + sha(f"{source_id}:{record_id}".encode())[:16],
    }
    return {
        "schema": "splot-doc-v1",
        "doc_id": doc_id or sha(canonical({
            "source_id": source_id, "source_revision": "rev",
            "record_id": record_id, "parent_record_id": "",
            "derivation": "original"})),
        "source_id": source_id,
        "group_id": (family_keys or [f"{source_id}:{record_id}"])[0],
        "source_url": "https://example.invalid/source",
        "revision": "rev",
        "license_id": "CC-BY-4.0",
        "license_evidence_sha256": "a" * 64,
        "attribution": "fixture",
        "language": "en",
        "domain": "systems",
        "subdomain": "unit",
        "genre": "test",
        "split": split,
        "content_sha256": sha(raw),
        "text": text,
        "component_id": "comp:" + sha(f"{source_id}:{record_id}".encode())[:16],
        "provenance": provenance,
    }


class LineageTests(unittest.TestCase):
    def setUp(self):
        self.table = token_table()
        self.tokenizer = ByteTokenizer()
        self.text = ("abc def ghi\n" * 100) + "zażółć gęślą jaźń\n" * 40
        self.doc = make_doc(text=self.text, record_id="doc-1")

    def test_real_format_segmented_fixture(self):
        ids, rows = lineage.expected_segment_rows(
            self.doc, self.tokenizer, self.table)
        self.assertEqual(len(ids), len(self.text.encode("utf-8")))
        self.assertGreater(len(rows), 1)
        covered = 0
        for row in rows:
            self.assertGreater(row["text_bytes"], 0)
            covered += row["token_end"] - row["token_start"]
        self.assertEqual(covered, len(ids))
        self.assertEqual(rows[0]["token_start"], 0)
        self.assertEqual(rows[-1]["token_end"], len(ids))

    def test_valid_match(self):
        _, rows = lineage.expected_segment_rows(
            self.doc, self.tokenizer, self.table)
        row = rows[0]
        packed = dict(row)
        packed["doc_id"] = row["segment_doc_id"]
        matched, reason = lineage.match_lineage(rows, packed)
        self.assertIsNone(reason)
        self.assertEqual(matched["doc_id"], self.doc["doc_id"])

    def test_zero_match(self):
        _, rows = lineage.expected_segment_rows(
            self.doc, self.tokenizer, self.table)
        packed = dict(rows[0])
        packed["doc_id"] = rows[0]["segment_doc_id"]
        packed["content_sha256"] = "0" * 64
        _, reason = lineage.match_lineage(rows, packed)
        self.assertEqual(reason, "zero_match")

    def test_orphan_record(self):
        _, rows = lineage.expected_segment_rows(
            self.doc, self.tokenizer, self.table)
        packed = dict(rows[0])
        packed["doc_id"] = rows[0]["segment_doc_id"]
        packed["record_id"] = "orphan"
        _, reason = lineage.match_lineage(rows, packed)
        self.assertEqual(reason, "record_mismatch")

    def test_duplicate_mapping(self):
        _, rows = lineage.expected_segment_rows(
            self.doc, self.tokenizer, self.table)
        duplicate = dict(rows[0])
        duplicate["doc_id"] = "other"
        packed = dict(rows[0])
        packed["doc_id"] = rows[0]["segment_doc_id"]
        _, reason = lineage.match_lineage(rows + [duplicate], packed)
        self.assertEqual(reason, "duplicate_mapping")

    def test_wrong_parent(self):
        _, rows = lineage.expected_segment_rows(
            self.doc, self.tokenizer, self.table)
        packed = dict(rows[0])
        packed["doc_id"] = "wrong"
        _, reason = lineage.match_lineage(rows, packed)
        self.assertEqual(reason, "wrong_parent")

    def test_split_mismatch(self):
        _, rows = lineage.expected_segment_rows(
            self.doc, self.tokenizer, self.table)
        packed = dict(rows[0])
        packed["doc_id"] = rows[0]["segment_doc_id"]
        packed["split"] = "validation"
        _, reason = lineage.match_lineage(rows, packed)
        self.assertEqual(reason, "split_mismatch")

    def test_text_bytes_mismatch(self):
        _, rows = lineage.expected_segment_rows(
            self.doc, self.tokenizer, self.table)
        packed = dict(rows[0])
        packed["doc_id"] = rows[0]["segment_doc_id"]
        packed["text_bytes"] += 1
        _, reason = lineage.match_lineage(rows, packed)
        self.assertEqual(reason, "text_bytes_mismatch")

    def test_retokenized_same_bytes_still_matches(self):
        _, rows = lineage.expected_segment_rows(
            self.doc, self.tokenizer, self.table)
        packed = dict(rows[0])
        packed["doc_id"] = rows[0]["segment_doc_id"]
        # A different but byte-equivalent token sequence is acceptable.
        packed["token_ids"] = b"\x00\x00"
        matched, reason = lineage.match_lineage(rows, packed)
        self.assertIsNone(reason)
        self.assertEqual(matched["doc_id"], self.doc["doc_id"])

    def test_near_index_threshold(self):
        index = oracle.NearIndex()
        base = 0b10101010
        index.add(base, "a")
        self.assertEqual(index.match(base ^ 0b111), "a")
        self.assertIsNone(index.match(base ^ 0b1111))


class GateTests(unittest.TestCase):
    def make(self, *, ppc_tokens=200, social_tokens=400, social_bytes=4000,
             natural_pl=4000, natural_total=10000, val_pl=100000,
             val_en=100000, domains=8):
        inventory = {
            "train": {"content_tokens": 1000, "content_bytes": 10000},
            "validation": {"content_tokens": 100, "content_bytes": 1000},
        }
        by_source_split = {"train": {"ppc": {"content_tokens": ppc_tokens,
                                             "content_bytes": 100}},
                           "validation": {}}
        by_domain_split = {
            "train": {f"domain{i}": {"content_tokens": 10, "content_bytes": 100}
                      for i in range(domains)},
            "validation": {f"domain{i}": {"content_tokens": 1, "content_bytes": 10}
                           for i in range(domains)},
        }
        by_domain_split["train"]["social_science"] = {
            "content_tokens": social_tokens, "content_bytes": social_bytes}
        by_language_split = {"train": {"pl": {"content_bytes": natural_pl}},
                             "validation": {"pl": {"content_bytes": val_pl},
                                            "en": {"content_bytes": val_en}}}
        natural = {"train": {"pl": natural_pl,
                             "en": natural_total - natural_pl},
                   "validation": {"pl": val_pl, "en": val_en}}
        groups = {"g-train": {"train"}, "g-val": {"validation"}}
        return oracle.compute_gate(inventory, by_source_split, by_domain_split,
                                   by_language_split, natural, groups)

    def test_ppc_is_token_not_byte_share(self):
        gate = self.make(ppc_tokens=300)
        self.assertFalse(gate["ppc_25_tokens"])
        self.assertLess(gate["ppc_train_token_share"], 1.0)

    def test_social_requires_both_tokens_and_bytes(self):
        gate = self.make(social_tokens=400, social_bytes=6000)
        self.assertTrue(gate["social_50_tokens"])
        self.assertFalse(gate["social_50_bytes"])
        gate = self.make(social_tokens=600, social_bytes=4000)
        self.assertFalse(gate["social_50_tokens"])
        self.assertTrue(gate["social_50_bytes"])

    def test_pl_natural_share(self):
        self.assertTrue(self.make(natural_pl=4000)["pl_35_65_natural_bytes"])
        self.assertFalse(self.make(natural_pl=3000)["pl_35_65_natural_bytes"])

    def test_held_and_domains(self):
        self.assertFalse(self.make(val_pl=99999)["held_pl_en_100k_natural_bytes"])
        self.assertFalse(self.make(domains=7)["domains_8"])


class FamilyTests(unittest.TestCase):

    def test_plos_chunk_alias(self):
        chunked = make_doc(source_id="plos", record_id="10.1371/x:chunk0",
                           family_keys=["unique:chunked"])
        plain = make_doc(source_id="plos", record_id="plos:10.1371/x",
                         family_keys=["unique:plain"])
        chunked_keys = family.keys_for(chunked, "t0082-manifest", {})
        plain_keys = family.keys_for(plain, "t0087-acquisition", {})
        self.assertIn("doi:10.1371/x", chunked_keys)
        self.assertIn("doi:10.1371/x", plain_keys)

    def test_late_union_keeps_component_whole(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = root / "t0082"
            corpus.mkdir()
            acq = root / "acq" / "documents"
            acq.mkdir(parents=True)
            a = make_doc(record_id="late-a", family_keys=["fam:late-a"])
            b = make_doc(split="validation", record_id="late-b",
                         family_keys=["fam:late-b"])
            bridge_doc = make_doc(record_id="late-bridge",
                                  family_keys=["fam:late-a", "fam:late-b"])
            with (corpus / "manifest.jsonl").open("w") as handle:
                for record in (a, b):
                    line = dict(record)
                    line["bytes"] = len(line["text"].encode())
                    handle.write(canonical(line).decode() + "\n")
            (corpus / "test-metadata.jsonl").write_text("")
            with (corpus / "new-items.jsonl").open("w") as handle:
                handle.write(canonical(bridge_doc).decode() + "\n")
            with (acq / "reuse.jsonl").open("w") as handle:
                for record in (a, b):
                    handle.write(canonical(record).decode() + "\n")
            command = [
                sys.executable, str(TOOLS / "t0087_family.py"),
                "--t0082-corpus", str(corpus),
                "--acquisition", str(root / "acq"),
                "--out", str(root / "family"),
            ]
            subprocess.run(command, check=True, capture_output=True,
                           env={"PYTHONPATH": str(TOOLS)})
            report = json.loads((root / "family" / "family-report.json").read_text())
            quarantined = {row["doc_id"] for row in report["quarantine"]}
            self.assertIn(a["doc_id"], quarantined)
            self.assertIn(b["doc_id"], quarantined)

    def test_transitive_bridge_and_doi_alias(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = root / "t0082"
            corpus.mkdir()
            acq = root / "acq" / "documents"
            acq.mkdir(parents=True)
            clean = make_doc(record_id="clean")
            a = make_doc(record_id="a", family_keys=["fam:bridge"])
            b = make_doc(split="validation", record_id="b",
                         family_keys=["fam:bridge"])
            c = make_doc(record_id="c", family_keys=["fam:bridge"])
            pmc = make_doc(source_id="pmc-oa-cc-by", record_id="pmc:PMC1.1",
                           family_keys=["pmc:PMC1"])
            plos = make_doc(source_id="plos", split="validation",
                            record_id="plos:10.1/x",
                            family_keys=["plos:10.1/x"])
            test = make_doc(split="test", record_id="test",
                            family_keys=["fam:test"])
            d = make_doc(record_id="d", family_keys=["fam:test"])
            with (corpus / "manifest.jsonl").open("w") as handle:
                for record in (clean, a, b, c, pmc, plos, d):
                    line = dict(record)
                    line["bytes"] = len(line["text"].encode())
                    handle.write(canonical(line).decode() + "\n")
            with (corpus / "test-metadata.jsonl").open("w") as handle:
                line = dict(test)
                line["bytes"] = len(line["text"].encode())
                handle.write(canonical(line).decode() + "\n")
            with (corpus / "new-items.jsonl").open("w") as handle:
                handle.write(canonical(c).decode() + "\n")
            with (acq / "reuse.jsonl").open("w") as handle:
                for record in (clean, a, b, c, pmc, plos, d):
                    handle.write(canonical(record).decode() + "\n")
            aliases = {pmc["doc_id"]: ["doi:10.1/x"]}
            (root / "aliases.json").write_text(json.dumps(aliases))
            command = [
                sys.executable, str(TOOLS / "t0087_family.py"),
                "--t0082-corpus", str(corpus),
                "--acquisition", str(root / "acq"),
                "--aliases", str(root / "aliases.json"),
                "--out", str(root / "family"),
            ]
            subprocess.run(command, check=True, capture_output=True,
                           env={"PYTHONPATH": str(TOOLS)})
            report = json.loads((root / "family" / "family-report.json").read_text())
            quarantined = {row["doc_id"] for row in report["quarantine"]}
            self.assertIn(a["doc_id"], quarantined)
            self.assertIn(b["doc_id"], quarantined)
            self.assertIn(d["doc_id"], quarantined)
            self.assertIn(pmc["doc_id"], quarantined)
            self.assertIn(plos["doc_id"], quarantined)
            self.assertNotIn(clean["doc_id"], quarantined)
            self.assertGreaterEqual(report["cross_split_components"]["test_bridge"], 1)


class RightsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def cache(self, name, value):
        path = self.root / "evidence" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes)
                         else canonical(value))

    def test_pmc_exact_license(self):
        doc = make_doc(source_id="pmc-oa-cc-by", text="pmc body " * 100,
                       record_id="pmc:PMC1.1")
        metadata = {"pmcid": "PMC1", "version": 1, "license_code": "CC BY",
                    "is_retracted": False, "text_url": "s3://x/y.txt",
                    "doi": "10.1371/x", "title": "T", "journal": "J"}
        self.cache("pmc/PMC1.1.json", metadata)
        ledger = {"PMC1": {"id": "PMC1", "status": "admitted", "version": 1,
                           "license_code": "CC BY",
                           "text_sha256": doc["content_sha256"],
                           "bytes": len(doc["text"].encode())}}
        row = rights.pmc_verify(doc, self.root, ledger)
        self.assertEqual(row["status"], "verified")
        self.assertIn("doi:10.1371/x", row["aliases"])

    def test_pmc_nc_rejected(self):
        doc = make_doc(source_id="pmc-oa-cc-by", text="pmc body " * 100,
                       record_id="pmc:PMC1.1")
        metadata = {"pmcid": "PMC1", "version": 1, "license_code": "CC BY-NC",
                    "is_retracted": False, "text_url": "s3://x/y.txt"}
        self.cache("pmc/PMC1.1.json", metadata)
        row = rights.pmc_verify(doc, self.root, {})
        self.assertEqual(row["status"], "quarantined")

    def test_plos_crossref_license(self):
        doi = "10.1371/journal.pone.0000001"
        doc = make_doc(source_id="plos", text="plos body " * 100,
                       record_id="plos:" + doi)
        xml = (f'<article><article-id pub-id-type="doi">{doi}</article-id>'
               '<permissions><license><license-p>Creative Commons '
               'Attribution License</license-p></license></permissions></article>')
        self.cache(f"plos/{rights.safe_name(doi)}.xml", xml.encode())
        self.cache(f"plos/crossref/{rights.safe_name(doi)}.json",
                   {"message": {"DOI": doi, "license": [
                       {"URL": "http://creativecommons.org/licenses/by/4.0/"}]}})
        ledger = {doi: {"id": doi, "status": "admitted",
                        "xml_sha256": sha(xml.encode()),
                        "text_sha256": doc["content_sha256"],
                        "bytes": len(doc["text"].encode())}}
        row = rights.plos_verify(doc, self.root, ledger)
        self.assertEqual(row["status"], "verified")
        self.assertEqual(row["license_id"], "CC-BY-4.0")

    def test_wl_translator_rejected(self):
        doc = make_doc(source_id="wolne-lektury", text="Tytuł Testowy\n" * 100,
                       record_id="wl:test", doc_id=None)
        detail = {"language": "pol", "preview": False, "parent": None,
                  "children": [], "translators": [{"name": "T"}],
                  "authors": [], "title": "Tytuł Testowy"}
        self.cache("wolne/test.json", detail)
        row = rights.wl_verify(doc, self.root, {}, {})
        self.assertEqual(row["status"], "quarantined")
        self.assertIn("translator", row["reason"])


if __name__ == "__main__":
    unittest.main()
