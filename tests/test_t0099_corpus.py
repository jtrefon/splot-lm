"""T0099 corpus registry, stratified order and assembly tests."""
import json
import tempfile
import unittest
from pathlib import Path

import t0099_corpus as corpus


def entry(source_id="go-docs"):
    return corpus.source_entry(source_id)


class RegistryTests(unittest.TestCase):
    def test_registry_sources_and_rights(self):
        registry = corpus.registry()
        ids = [item["id"] for item in registry["sources"]]
        self.assertEqual(len(ids), len(set(ids)))
        for required in ("gutenberg", "wolnelektury", "wikipedia",
                         "python-docs", "rust-book", "go-docs",
                         "numpy-docs", "julia-docs"):
            self.assertIn(required, ids)
        for item in registry["sources"]:
            self.assertTrue(item["license_id"])
            self.assertTrue(item["rights_basis"])
            self.assertTrue(item["attribution"])
            self.assertIn(item["rights_scope"],
                          ("research_only", "release_compatible",
                           "release_compatible_sharealike"))

    def test_stratified_is_deterministic_and_balanced(self):
        rows = []
        for index, locc in enumerate(("QA", "QA", "QA", "D", "D", "P")):
            rows.append({"Text#": str(index), "Title": f"t{index}",
                         "LoCC": locc})
        first = corpus.stratified(rows)
        second = corpus.stratified(list(reversed(rows)))
        self.assertEqual([row["Text#"] for row in first],
                         [row["Text#"] for row in second])
        self.assertEqual(len(first), len(rows))
        # First three entries cover three distinct LoCC classes.
        self.assertEqual(len({row["LoCC"][0] for row in first[:3]}), 3)


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        text = ("Ala ma kota i psa. " * 40).strip()
        family_a = "a" * 64
        family_b = "b" * 64
        family_c = "c" * 64
        corpus.make_document(
            self.root, entry=entry(), item_id="1", title="one",
            author="Author", language="en", domain="prose", text=text,
            provenance={}, family=family_a, split_family=family_a)
        # Same family: dropped by the family representative rule.
        corpus.make_document(
            self.root, entry=entry(), item_id="2", title="one",
            author="Author", language="en", domain="prose",
            text=text + " Inny wariant.", provenance={}, family=family_a,
            split_family=family_a)
        # Two different documents in one technical collection: both kept.
        corpus.make_document(
            self.root, entry=entry(), item_id="3", title="doc-3",
            author="Author", language="en", domain="technical",
            text=("History, literature and language. " * 40).strip(),
            provenance={}, family=family_b, split_family="collection")
        corpus.make_document(
            self.root, entry=entry(), item_id="4", title="doc-4",
            author="Author", language="en", domain="technical",
            text=("Vector analysis, matrices and geometry. " * 40).strip(),
            provenance={}, family=family_c, split_family="collection")
        corpus.write_json(self.root / "registry.json", corpus.registry())

    def test_assembly_keeps_collection_documents(self):
        manifest = corpus.assemble(self.root)
        self.assertEqual(manifest["documents"], 3)
        self.assertEqual(manifest["by_source"]["go-docs"]["documents"], 3)
        records = [json.loads(line) for line in
                   (self.root / "documents-final.jsonl").read_text()
                   .splitlines()]
        self.assertEqual(len({record["family"] for record in records}), 3)
        self.assertEqual(len({record["split"] for record in records}), 1)

    def test_verify_recomputes_hashes(self):
        corpus.assemble(self.root)
        report = corpus.verify(self.root)
        self.assertTrue(report["all_verified"])
        self.assertEqual(report["documents"], 3)


if __name__ == "__main__":
    unittest.main()
