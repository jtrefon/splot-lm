"""Stdlib tests for the sanitized stream pipeline drivers."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pilot_stream_pipeline as pipeline


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="splot-t0038-pipeline-")
        self.root = Path(self.tmp.name)
        self.private = self.root / "private"
        self.private.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _registry(self, count=4):
        sources = []
        for index in range(count):
            sources.append({
                "candidate_id": f"en-train-{index}", "family_id": f"fam-{index}",
                "title": f"work-{index}", "author": f"author-{index}",
                "language": "en", "split": "train", "provider": "Standard Ebooks",
                "source_url": f"https://example.invalid/{index}",
                "rights_evidence_url": f"https://example.invalid/rights/{index}",
                "revision": "git:" + "0" * 40,
                "selected_parts": [],
            })
        sources.append({
            "candidate_id": "en-validation-x", "family_id": "fam-val",
            "title": "validation", "author": "val-author", "language": "en",
            "split": "validation", "provider": "Standard Ebooks",
            "source_url": "https://example.invalid/val",
            "rights_evidence_url": "https://example.invalid/rights/val",
            "revision": "git:" + "1" * 40, "selected_parts": [],
        })
        return {"schema": "splot-source-registry-T0036-v1",
                "sources": sources}

    def test_train_only_deterministic_sample(self):
        registry = self._registry()
        for item in registry["sources"]:
            (self.private / "content").mkdir(exist_ok=True)
            text = "\n\n".join([f"{item['candidate_id']} paragraph {index} " * 8
                                for index in range(20)])
            (self.private / "content" / f"{item['candidate_id']}.content").write_text(
                text, encoding="utf-8")
        first, report = pipeline.select_train_sample(
            self.private, registry, sample_bytes=2000)
        second, report2 = pipeline.select_train_sample(
            self.private, registry, sample_bytes=2000)
        self.assertEqual(first, second)
        self.assertEqual(report, report2)
        self.assertTrue(report["sample_bytes"] <= 2000)
        self.assertEqual(len(report["train_sources"]), 4)
        self.assertNotIn("en-validation-x", report["train_sources"])

    def test_reconcile_private_bytes_includes_incidental(self):
        (self.private / "raw").mkdir()
        (self.private / "raw" / "a.raw").write_bytes(b"abc")
        (self.private / "parts").mkdir()
        (self.private / "parts" / "b.bin").write_bytes(b"12345")
        (self.private / "incidental.txt").write_bytes(b"xy")
        result = pipeline.reconcile_private_bytes(self.private)
        self.assertEqual(result["total_bytes"], 10)
        self.assertEqual(result["files"], 3)
        self.assertEqual(result["incidental_files"], ["incidental.txt"])
        self.assertTrue(result["within_available"])

    def test_provenance_reports_rights_gap_without_inventing_archive(self):
        cid = "en-train-0"
        raw = b"raw"
        content = b"content"
        part = b"part"
        tokenizer = b"{}"
        manifest = b"manifest"
        for directory in ("raw", "content", "parts", "meta", "tokenizer",
                          "corpus/dataset"):
            (self.private / directory).mkdir(parents=True, exist_ok=True)
        (self.private / "raw" / f"{cid}.raw").write_bytes(raw)
        (self.private / "content" / f"{cid}.content").write_bytes(content)
        (self.private / "parts" / cid).mkdir()
        (self.private / "parts" / cid / "000-x.xml").write_bytes(part)
        (self.private / "meta" / f"{cid}.json").write_text(
            json.dumps({"rights_archived": {"archived": False}}), encoding="utf-8")
        (self.private / "tokenizer" / "tokenizer.json").write_bytes(tokenizer)
        (self.private / "corpus" / "dataset" / "manifest.json").write_bytes(manifest)
        evidence = self.root / "evidence"
        evidence.mkdir()
        acquisition = {"sources_detail": [{
            "candidate_id": cid, "raw_bytes": len(raw), "raw_sha256": sha(raw),
            "content_bytes": len(content), "content_sha256": sha(content),
            "selected_parts": [{"index": 0, "name": "x.xml", "bytes": len(part),
                                "sha256": sha(part)}]}]}
        (evidence / "acquisition.json").write_text(json.dumps(acquisition))
        (evidence / "tokenizer-summary.json").write_text(json.dumps(
            {"artifact_bytes": len(tokenizer), "artifact_sha256": sha(tokenizer)}))
        (evidence / "corpus-identity.json").write_text(json.dumps(
            {"manifest_sha256": sha(manifest)}))
        result = pipeline.verify_provenance(self.private, evidence)
        self.assertTrue(result["hashes_verified"])
        self.assertEqual(result["hash_failures"], [])
        self.assertEqual(result["rights_gate"], "blocked")
        self.assertEqual(result["rights_missing_for"], [cid])
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["private_bytes"]["total_bytes"],
                         len(raw) + len(content) + len(part) + len(tokenizer) + len(manifest)
                         + len(json.dumps({"rights_archived": {"archived": False}})))

    def test_load_registry_schema(self):
        path = self.root / "registry.json"
        path.write_text(json.dumps(self._registry()), encoding="utf-8")
        self.assertEqual(len(pipeline.load_registry(path)["sources"]), 5)
        path.write_text(json.dumps({"schema": "wrong", "sources": []}))
        with self.assertRaises(pipeline.PipelineError):
            pipeline.load_registry(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
