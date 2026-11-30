"""Contract tests for T0057 sealed split, family collision and coverage."""
import json
import tempfile
import unittest
from pathlib import Path

from t0057_corpus import build, normalize, sha


def record(doc_id, split, group, text, language="en", domain="math",
           component=None, family=()):
    return {
        "doc_id": doc_id, "source_id": "test", "group_id": group,
        "component_id": component or f"comp:{doc_id[:8]}",
        "split": split, "language": language, "domain": domain,
        "subdomain": "synthetic", "genre": "test",
        "revision": "sha256:" + "a" * 64,
        "license_id": "CC-BY-4.0",
        "license_evidence_sha256": "b" * 64,
        "content_sha256": sha(text.encode()), "text": text,
        "provenance": {
            "source_revision": "sha256:" + "a" * 64,
            "record_id": doc_id, "item_sha256": "c" * 64,
            "family_keys": list(family),
        },
    }


class BuildTests(unittest.TestCase):
    def run_build(self, base, new):
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        base_path = root / "base.jsonl"
        base_path.write_text("\n".join(json.dumps(r) for r in base) + "\n")
        out = root / "out"
        out.mkdir()
        payload = "\n".join(json.dumps(r) for r in new)
        (out / "new-items-final2.jsonl").write_text(payload + ("\n" if payload else ""))
        build(out, base_path)
        return tmp, out

    def test_sealed_test_is_not_in_learning_files(self):
        base = [
            record("train1", "train", "g:train", "train text " * 20,
                   language="pl", domain="literature"),
            record("val1", "validation", "g:val", "validation text " * 20,
                   domain="math"),
            record("test1", "test", "g:test", "SECRET TEST TEXT " * 20,
                   domain="history"),
        ]
        tmp, out = self.run_build(base, [])
        try:
            train = (out / "train.jsonl").read_text()
            validation = (out / "validation.jsonl").read_text()
            sealed = (out / "test-sealed.jsonl").read_text()
            self.assertIn("train text", train)
            self.assertIn("validation text", validation)
            self.assertNotIn("SECRET TEST TEXT", train + validation)
            self.assertIn("SECRET TEST TEXT", sealed)
            audit = json.loads((out / "sealed-audit.json").read_text())
            self.assertEqual(audit["test_documents"], 1)
            self.assertEqual(audit["content_hashes_bad"], 0)
        finally:
            tmp.cleanup()

    def test_held_family_collision_is_rejected(self):
        base = [
            record("train1", "train", "g:train", "train text " * 20),
            record("val1", "validation", "g:val", "validation text " * 20,
                   family=("author:shared",)),
        ]
        new = [record("new1", "train", "g:new", "new text " * 20,
                      family=("author:shared",))]
        tmp, out = self.run_build(base, new)
        try:
            train = (out / "train.jsonl").read_text()
            self.assertNotIn("new text", train)
            dedup = json.loads((out / "dedup.json").read_text())
            self.assertEqual(dedup["rejected"]["held_family_collision"], 1)
            self.assertEqual(dedup["cross_split_collision_count"], 0)
        finally:
            tmp.cleanup()

    def test_exact_duplicate_is_rejected(self):
        text = "duplicate text " * 30
        base = [record("train1", "train", "g:train", text)]
        new = [record("new1", "train", "g:new", text)]
        tmp, out = self.run_build(base, new)
        try:
            self.assertNotIn("new1", (out / "train.jsonl").read_text())
            dedup = json.loads((out / "dedup.json").read_text())
            self.assertEqual(dedup["rejected"]["exact_duplicate"], 1)
        finally:
            tmp.cleanup()

    def test_pl_share_and_domain_coverage(self):
        base = [
            record("train1", "train", "g:train", "polski tekst " * 30,
                   language="pl", domain="literature"),
            record("train2", "train", "g:train2", "math text " * 30,
                   language="en", domain="math"),
            record("val1", "validation", "g:val", "english text " * 30,
                   language="en", domain="math"),
        ]
        new = [record("new1", "train", "g:new", "nowy tekst " * 30,
                      language="pl", domain="education")]
        tmp, out = self.run_build(base, new)
        try:
            coverage = json.loads((out / "coverage.json").read_text())
            self.assertIn("education", coverage["train_domains"])
            self.assertGreater(coverage["train_pl_natural_share"], 0.5)
            self.assertEqual(coverage["shared_train_validation_domains"], ["math"])
        finally:
            tmp.cleanup()

    def test_normalize_ignores_case_and_punctuation(self):
        self.assertEqual(normalize("Zażółć, gęślą!"), normalize("Zażółć gęślą"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
