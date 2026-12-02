"""T0083 capability fixture/scorer tests: deterministic synthetic oracles."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from t0083_capability import (CapabilityError, build_manifest, generate_cases,
                              load_cases, normalize_answer, score_cases,
                              score_response, _validate_case)


class CapabilityFixtureTests(unittest.TestCase):
    def test_generate_bounded_deterministic_and_split_disjoint(self):
        cases = generate_cases()
        self.assertEqual(len(cases), 48)
        self.assertEqual(len({case["case_id"] for case in cases}), 48)
        self.assertEqual(len({case["content_sha256"] for case in cases}), 48)
        for case in cases:
            _validate_case(case)
            self.assertLessEqual(len(json.dumps(case, ensure_ascii=False).encode()),
                                 4096)
        self.assertEqual(cases, generate_cases())
        dev = {case["content_sha256"] for case in cases if case["split"] == "dev"}
        held = {case["content_sha256"] for case in cases if case["split"] == "held"}
        self.assertFalse(dev & held)
        manifest = build_manifest(cases)
        self.assertEqual(manifest["case_count"], 48)
        self.assertFalse(manifest["natural_contexts"]["included"])
        self.assertFalse(manifest["token_distance"]["character_proxy_used"])
        print("T0083_CAPABILITY_SUMMARY " + json.dumps({
            "case_count": manifest["case_count"],
            "splits": manifest["splits"],
            "natural_contexts_included": manifest["natural_contexts"]["included"],
            "token_distance_status": manifest["token_distance"]["status"],
            "character_proxy_used": manifest["token_distance"]["character_proxy_used"],
            "max_case_bytes": max(len(json.dumps(case, ensure_ascii=False).encode())
                                  for case in cases),
            "unique_ids": len({case["case_id"] for case in cases}),
            "unique_hashes": len({case["content_sha256"] for case in cases}),
        }, sort_keys=True))

    def test_answer_foil_counterfactual_and_conditions(self):
        for case in generate_cases():
            self.assertNotEqual(case["answer"], case["foil"])
            self.assertIn(case["answer"], case["choices"])
            self.assertIn(case["foil"], case["choices"])
            self.assertAlmostEqual(case["chance_accuracy"],
                                   1 / len(case["choices"]))
            self.assertNotEqual(case["counterfactual"]["answer"], case["answer"])
            self.assertEqual(case["distance"]["tokens"], None)
            self.assertEqual(case["distance"]["method"],
                             "frozen_tokenizer_at_execution")
            self.assertIn(case["conditions"]["document_mode"],
                          ("isolated_reset", "continuous_control"))
            self.assertIn(case["conditions"]["copy_vs_retrieval"],
                          ("copy", "retrieval"))
            if case["task"] == "counterfactual":
                self.assertTrue(case["conditions"]["causal_perturbation"])
                self.assertEqual(case["counterfactual"]["answer"], case["foil"])
            else:
                self.assertFalse(case["conditions"]["causal_perturbation"])

    def test_normalization_and_exact_scoring(self):
        case = next(case for case in generate_cases() if case["task"] == "retrieval")
        self.assertEqual(normalize_answer("  " + case["answer"].lower() + "! "),
                         normalize_answer(case["answer"]))
        self.assertEqual(score_response(case, case["answer"]), 1)
        self.assertEqual(score_response(case, "  " + case["answer"].lower() + ". "), 1)
        self.assertEqual(score_response(case, case["foil"]), 0)
        self.assertEqual(score_response(case, ""), 0)
        self.assertEqual(score_response(case, None), 0)

    def test_score_report_cells_and_missing_not_zero(self):
        cases = generate_cases()
        responses = {case["case_id"]: case["answer"] for case in cases}
        report = score_cases(cases, responses)
        self.assertEqual(report["coverage"], 1.0)
        self.assertEqual(report["overall"]["accuracy"], 1.0)
        self.assertAlmostEqual(report["overall"]["chance_adjusted"], 1.0)
        self.assertEqual(report["distance_status"], "pending_frozen_tokenizer")
        self.assertTrue(report["cells"]["task"])
        self.assertTrue(report["cells"]["language"])
        self.assertTrue(report["cells"]["distance_bucket"])
        self.assertTrue(report["cells"]["distance_language"])
        self.assertTrue(report["cells"]["document_mode"])
        self.assertTrue(report["cells"]["causal_perturbation"])
        self.assertTrue(report["cells"]["copy_vs_retrieval"])

        partial = dict(list(responses.items())[:10])
        report = score_cases(cases, partial)
        self.assertLess(report["coverage"], 1.0)
        self.assertEqual(report["overall"]["scored"], 10)
        self.assertEqual(report["overall"]["accuracy"], 1.0)
        self.assertEqual(len(report["missing_case_ids"]), 38)
        with self.assertRaises(CapabilityError):
            score_cases(cases, {"unknown": "x"})

    def test_cli_generate_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(__file__).resolve().parents[1]
            out = Path(tmp) / "gen"
            result = subprocess.run(
                [sys.executable, str(root / "tools" / "t0083_capability.py"),
                 "generate", "--out", str(out)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            cases = load_cases(out / "capability-cases.jsonl")
            responses = Path(tmp) / "responses.jsonl"
            responses.write_text("\n".join(json.dumps(
                {"case_id": case["case_id"], "response": case["answer"]})
                for case in cases) + "\n", encoding="utf-8")
            score = Path(tmp) / "score.json"
            markdown = Path(tmp) / "score.md"
            result = subprocess.run(
                [sys.executable, str(root / "tools" / "t0083_capability.py"),
                 "score", "--cases", str(out / "capability-cases.jsonl"),
                 "--responses", str(responses), "--out", str(score),
                 "--markdown", str(markdown)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(score.read_text())
            self.assertEqual(report["overall"]["accuracy"], 1.0)
            self.assertTrue(markdown.is_file())

    def test_invalid_case_rejected(self):
        case = generate_cases()[0]
        case["content_sha256"] = "0" * 64
        with self.assertRaises(CapabilityError):
            _validate_case(case)

    def test_no_torch_import(self):
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
