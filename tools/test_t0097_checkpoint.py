#!/usr/bin/env python3
"""Focused tests for the T0097 checkpoint continuation contract."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0097_checkpoint as cp  # noqa: E402


class CheckpointContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        cls.info = cp.build_fixture(cls.root / "fixture")
        cls.config = json.loads(Path(cls.info["config"]).read_text())
        cls.manifest = json.loads(Path(cls.info["manifest"]).read_text())
        cls.t92 = Path(cls.info["checkpoint_t0092"])
        cls.native = Path(cls.info["checkpoint_native_v2"])

    def _preflight(self, path, **kwargs):
        return cp.preflight(
            path, mode=kwargs.pop("mode", "resume"),
            source_config=self.config, destination_config=self.config,
            schedule_identity=self.manifest["expected"]["schedule_identity"],
            allow_fixture=True, **kwargs)

    def test_t0092_fixture_admitted(self):
        record = self._preflight(self.t92)
        self.assertEqual(record["status"], "admitted")
        self.assertEqual(record["format"], cp.T0092_SCHEMA)
        self.assertTrue(record["checks"]["strict_load"])
        self.assertTrue(record["checks"]["model_digest_identity"])
        self.assertTrue(record["checks"]["optimizer_digest_identity"])

    def test_native_v2_fixture_admitted(self):
        record = self._preflight(self.native)
        self.assertEqual(record["status"], "admitted")
        self.assertEqual(record["format"], cp.NATIVE_V2_SCHEMA)
        self.assertTrue(record["checks"]["rng_present"])
        self.assertTrue(record["checks"]["optimizer_finite"])

    def test_manifest_admission(self):
        record = cp.manifest_admission(self.info["manifest"], mode="resume",
                                       allow_fixture=True)
        self.assertEqual(record["status"], "fixture_admitted")
        self.assertTrue(record["checks"]["checkpoint_identity"])
        self.assertTrue(record["checks"]["tokenizer_identity"])
        self.assertNotIn("model_state", record)

    def test_warm_start_drops_optimizer_and_rng(self):
        record = self._preflight(self.t92, mode="warm_start")
        self.assertEqual(record["status"], "admitted")
        self.assertTrue(record["optimizer_state_dropped"])
        self.assertTrue(record["rng_state_dropped"])
        model, _ = cp.t96.build_model(self.config, "cpu")
        applied = cp.apply(record, model=model, mode="warm_start")
        self.assertTrue(applied["model"])
        self.assertFalse(applied["optimizer"])
        self.assertFalse(applied["rng"])

    def test_curriculum_accepts_new_schedule(self):
        record = cp.preflight(
            self.t92, mode="curriculum", source_config=self.config,
            destination_config=self.config,
            schedule_identity={"kind": "new-stage", "length": 1024},
            allow_fixture=True)
        self.assertEqual(record["status"], "admitted")

    def test_missing_optimizer_rejected_for_resume(self):
        raw = torch.load(self.t92, map_location="cpu", weights_only=True)
        raw.pop("optimizer")
        path = self.root / "missing-optimizer.pt"
        torch.save(raw, path)
        record = self._preflight(path)
        self.assertEqual(record["status"], "blocked")
        self.assertIn("checkpoint_optimizer_state_missing",
                      record["reasons"])

    def test_digest_tamper_rejected(self):
        raw = torch.load(self.t92, map_location="cpu", weights_only=True)
        raw["model_digest"] = "0" * 64
        path = self.root / "tampered.pt"
        torch.save(raw, path)
        record = self._preflight(path)
        self.assertEqual(record["status"], "blocked")
        self.assertIn("checkpoint_model_digest_mismatch", record["reasons"])

    def test_unsupported_schema_rejected(self):
        raw = torch.load(self.t92, map_location="cpu", weights_only=True)
        raw["schema"] = "unknown-checkpoint-v9"
        path = self.root / "unsupported.pt"
        torch.save(raw, path)
        record = self._preflight(path)
        self.assertEqual(record["status"], "blocked")
        self.assertTrue(any(reason.startswith("checkpoint_schema_unsupported")
                            for reason in record["reasons"]))

    def test_nonfinite_weights_rejected(self):
        raw = torch.load(self.t92, map_location="cpu", weights_only=True)
        key = sorted(raw["model"])[0]
        raw["model"][key] = raw["model"][key].clone()
        raw["model"][key].view(-1)[0] = float("nan")
        path = self.root / "nonfinite.pt"
        torch.save(raw, path)
        record = self._preflight(path)
        self.assertEqual(record["status"], "blocked")
        self.assertIn("checkpoint_nonfinite_weights", record["reasons"])

    def test_missing_manifest_blocked(self):
        record = cp.manifest_admission(self.root / "absent.json")
        self.assertEqual(record["status"], "blocked")
        self.assertIn("manifest_missing", record["reasons"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
