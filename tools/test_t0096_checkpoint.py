#!/usr/bin/env python3
"""Focused T0096 checkpoint admission tests (fixture scope, never learned)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import torch

import t0096_checkpoint as checkpoint


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t0096-admission-"))
        self.info = checkpoint.build_fixture(self.tmp)
        self.manifest = json.loads(Path(self.info["manifest"]).read_text())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _rewrite_manifest(self, mutate):
        value = json.loads(Path(self.info["manifest"]).read_text())
        mutate(value)
        Path(self.info["manifest"]).write_text(
            json.dumps(value, indent=2, sort_keys=True) + "\n")

    def _resave_checkpoint(self, mutate):
        path = Path(self.info["checkpoint"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        mutate(state)
        torch.save(state, path)
        import hashlib
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self._rewrite_manifest(lambda value: value["checkpoint"].update({
            "sha256": digest, "bytes": path.stat().st_size}))

    def test_fixture_admitted_only_with_explicit_allowance(self):
        blocked = checkpoint.admit(self.info["manifest"])
        self.assertEqual(blocked["status"], "blocked")
        self.assertIn("fixture_scope_requires_explicit_allowance",
                      blocked["reasons"])
        admitted = checkpoint.admit(self.info["manifest"], allow_fixture=True)
        self.assertEqual(admitted["status"], "fixture_admitted")
        self.assertEqual(admitted["reasons"], [])
        self.assertEqual(admitted["scope"], "fixture")

    def test_config_and_tokenizer_hashes_are_enforced(self):
        Path(self.info["tokenizer"]).write_bytes(b"{}")
        result = checkpoint.admit(self.info["manifest"], allow_fixture=True)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("tokenizer_sha_mismatch", result["reasons"])

    def test_checkpoint_hash_is_enforced(self):
        path = Path(self.info["checkpoint"])
        path.write_bytes(path.read_bytes() + b"x")
        result = checkpoint.admit(self.info["manifest"], allow_fixture=True)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("checkpoint_sha_mismatch", result["reasons"])
        self.assertIn("checkpoint_size_mismatch", result["reasons"])

    def test_strict_state_dict_load_failure(self):
        def drop(state):
            state["model"].pop(next(iter(state["model"])))
        self._resave_checkpoint(drop)
        result = checkpoint.admit(self.info["manifest"], allow_fixture=True)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("checkpoint_state_dict_strict_load_failed",
                      result["reasons"])

    def test_nonfinite_weights_are_rejected(self):
        def poison(state):
            key = next(iter(state["model"]))
            state["model"][key].view(-1)[0] = float("nan")
        self._resave_checkpoint(poison)
        result = checkpoint.admit(self.info["manifest"], allow_fixture=True)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("checkpoint_nonfinite_weights", result["reasons"])

    def test_model_digest_mismatch_is_rejected(self):
        def corrupt(state):
            state["model_digest"] = "0" * 64
        self._resave_checkpoint(corrupt)
        result = checkpoint.admit(self.info["manifest"], allow_fixture=True)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("checkpoint_model_digest_mismatch", result["reasons"])

    def test_trained_scope_requires_real_corpus_provenance(self):
        self._rewrite_manifest(lambda value: value.update({"scope": "trained"}))
        result = checkpoint.admit(self.info["manifest"])
        self.assertEqual(result["status"], "blocked")
        self.assertIn("checkpoint_not_real_corpus_update", result["reasons"])

    def test_missing_rights_registry_is_rejected(self):
        Path(self.info["rights"]).unlink()
        result = checkpoint.admit(self.info["manifest"], allow_fixture=True)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("data_rights_missing", result["reasons"])

    def test_parameter_digest_matches_t0092_helper(self):
        from experiment import parameter_digest as t0092_digest
        config = json.loads(Path(self.info["config"]).read_text())
        model, _ = checkpoint.build_model(config)
        self.assertEqual(checkpoint.parameter_digest(model),
                         t0092_digest(model))

    def test_malicious_pickle_is_not_executed(self):
        from dataclasses import dataclass

        marker = self.tmp / "executed.txt"

        @dataclass
        class Payload:
            def __reduce__(self):
                return (open, (str(marker), "w"))

        path = self.tmp / "malicious.pt"
        torch.save({"schema": checkpoint.CHECKPOINT_SCHEMA,
                    "model": {"payload": Payload()}},
                   path)
        import hashlib
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = {
            "schema": checkpoint.MANIFEST_SCHEMA, "scope": "fixture",
            "checkpoint": {"path": path.name, "sha256": digest,
                           "bytes": path.stat().st_size},
            "config": {"path": self.info["config"].name,
                       "sha256": hashlib.sha256(
                           Path(self.info["config"]).read_bytes()).hexdigest()},
            "tokenizer": {"path": self.info["tokenizer"].name,
                          "sha256": hashlib.sha256(
                              Path(self.info["tokenizer"]).read_bytes()).hexdigest(),
                          "format": "bpe-reference-v1"},
            "data_rights": {"registry": self.info["rights"].name,
                            "sha256": hashlib.sha256(
                                Path(self.info["rights"]).read_bytes()).hexdigest(),
                            "identity": "fixture"},
            "architecture": {"parameters": 1},
            "provenance": {"training_evidence": "fixture_only",
                           "source_commit": "fixture_only",
                           "content_targets": 1},
        }
        manifest_path = self.tmp / "malicious-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        result = checkpoint.admit(manifest_path, allow_fixture=True)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(marker.exists(), "checkpoint pickle executed code")
        self.assertTrue(any("checkpoint_unreadable" in reason
                            for reason in result["reasons"]))

    def test_missing_manifest_is_blocked(self):
        result = checkpoint.admit(self.tmp / "absent.json")
        self.assertEqual(result["status"], "blocked")
        self.assertIn("manifest_missing", result["reasons"])


if __name__ == "__main__":
    unittest.main()
