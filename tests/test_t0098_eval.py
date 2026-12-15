"""T0098 unified evaluation fixture, resume and mismatch tests."""
import json
import tempfile
import unittest
from pathlib import Path

import t0098_eval as ev
import t0097_checkpoint as cp


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = Path(cls.tmp.name) / "eval"
        cls.report = ev.run(fixture=True, workdir=cls.workdir)
        cls.manifest = cls.workdir / "fixture" / "fixture-manifest.json"
        cls.plan = cls.workdir / "plan.json"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_all_oracles_and_separate_a2(self):
        report = self.report
        self.assertEqual(report["mode"], "fixture_only")
        self.assertEqual(report["real_learned_evaluation"], "not_run")
        self.assertEqual(report["status"], "inconclusive")
        self.assertTrue(report["oracles"]["all_cells"])
        self.assertGreater(report["bpb_ntp"]["overall"]["bytes"], 0)
        self.assertGreater(report["bpb_native_a2"]["overall"]["bytes"], 0)
        self.assertTrue(report["bpb_native_a2"]["overall"]["nll_nats"] > 0)
        self.assertEqual(len(report["capability"]), 8)
        self.assertEqual(report["mtp"]["rejected"], 0)
        self.assertTrue(report["mtp"]["exact_equal"])
        self.assertEqual(report["routing"]["passes"], ["1", "2"])
        self.assertTrue(report["retention"]["controls"])

    def test_resume_does_not_double_count(self):
        second = ev.run(fixture=True, workdir=self.workdir)
        self.assertEqual(second["deterministic_cell_sha256"],
                         self.report["deterministic_cell_sha256"])
        self.assertEqual(second["resume"]["doubly_counted"], 0)
        lines = (self.workdir / "cells.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), sum(self.report["cells"].values()))

    def test_plan_and_tokenizer_mismatch_rejected(self):
        plan = json.loads(self.plan.read_text())
        tampered = dict(plan, tokenizer_sha256="0" * 64)
        tampered["plan_sha256"] = ev._plan_sha(tampered)
        path = Path(self.tmp.name) / "bad-plan.json"
        ev._write(path, tampered)
        with self.assertRaises(ev.EvalError):
            ev.admit(self.manifest, path, allow_fixture=True)
        tampered = dict(plan, checkpoint_sha256="0" * 64)
        tampered["plan_sha256"] = ev._plan_sha(tampered)
        ev._write(path, tampered)
        with self.assertRaises(ev.EvalError):
            ev.admit(self.manifest, path, allow_fixture=True)
        tampered = dict(plan, sealed=True)
        tampered["plan_sha256"] = ev._plan_sha(tampered)
        ev._write(path, tampered)
        with self.assertRaises(ev.EvalError):
            ev.admit(self.manifest, path, allow_fixture=True)

    def test_missing_trained_manifest_is_blocked(self):
        missing = Path(self.tmp.name) / "missing.json"
        report = ev.run(manifest=str(missing), workdir=Path(self.tmp.name) / "m")
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["real_learned_evaluation"], "not_run")


if __name__ == "__main__":
    unittest.main()
