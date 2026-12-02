"""T0084 capability-fixture tests: tokenized probes and hand oracles."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from t0084_capability import (CapabilityError, DISTANCE_NEAR_MAX,
                              MAX_SEQUENCE_TOKENS, ReferenceTokenizer,
                              build_reference_tokenizer, generate_cases,
                              build_prompt, generate_fixtures, load_cases,
                              normalize_answer, score_forced_choice,
                              score_free_generation, _validate_case)


class CapabilityFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = ReferenceTokenizer(
            build_reference_tokenizer(),
            __import__("bpe_reference").artifact_sha256(
                build_reference_tokenizer()))
        cls.cases = generate_cases(cls.tokenizer)

    def test_bounded_deterministic_and_split_disjoint(self):
        cases = self.cases
        self.assertEqual(len(cases), 48)
        self.assertEqual(len({case["case_id"] for case in cases}), 48)
        self.assertEqual(len({case["content_sha256"] for case in cases}), 48)
        for case in cases:
            _validate_case(case, self.tokenizer)
            self.assertLessEqual(len(json.dumps(case, ensure_ascii=False).encode()),
                                 16 * 1024)
        self.assertEqual(cases, generate_cases(self.tokenizer))
        dev = {case["content_sha256"] for case in cases
               if case["split"] == "dev"}
        held = {case["content_sha256"] for case in cases
                if case["split"] == "held"}
        self.assertFalse(dev & held)
        self.assertEqual(len({case["pair_id"] for case in cases}), 24)

    def test_measured_token_distance_and_no_character_proxy(self):
        distances = []
        for case in self.cases:
            tokenization = case["tokenization"]
            self.assertEqual(tokenization["character_proxy_used"], False)
            self.assertEqual(tokenization["truncated"], False)
            self.assertEqual(tokenization["tokenizer_sha256"],
                             self.tokenizer.sha256)
            self.assertGreater(tokenization["prompt_token_count"], 0)
            self.assertLessEqual(tokenization["prompt_token_count"],
                                 MAX_SEQUENCE_TOKENS)
            self.assertGreaterEqual(
                tokenization["support_to_query_distance_tokens"], 0)
            self.assertIn(tokenization["distance_bucket"], ("near", "far"))
            distances.append(tokenization["support_to_query_distance_tokens"])
            support = tokenization["support_token_span"]
            self.assertLess(support["start"], support["end"])
            self.assertLessEqual(support["end"],
                                 tokenization["query_token_start"])
        self.assertGreater(len(set(distances)), 1)

    def test_filler_is_between_support_and_query(self):
        for case in self.cases:
            if case["task"] not in ("multi_hop", "context_distance",
                                    "distractor"):
                continue
            rows = case["tokenization"]["segment_rows"]
            roles = [row["role"] for row in rows]
            support_index = roles.index("support")
            question_index = roles.index("question")
            self.assertLess(support_index, question_index)
            if case["task"] in ("multi_hop", "context_distance"):
                self.assertIn("filler", roles[support_index + 1:question_index])
            if case["task"] == "distractor":
                extra = " ".join(row["text"] for row in
                                 rows[support_index + 1:question_index])
                self.assertTrue(
                    {"distractor", "neutral_value_distractor"}
                    & set(roles[support_index + 1:question_index]))
                self.assertTrue("Archiwum jest spokojne" in extra
                                or "The archive is quiet" in extra)

    def test_paired_near_far_and_matched_distractor(self):
        by_pair = {}
        for case in self.cases:
            by_pair.setdefault(case["pair_id"], []).append(case)
        for pair in by_pair.values():
            roles = {case["pair_role"]: case for case in pair}
            if "near" in roles and "far" in roles:
                near = roles["near"]["tokenization"]
                far = roles["far"]["tokenization"]
                self.assertLess(near["support_to_query_distance_tokens"],
                                far["support_to_query_distance_tokens"])
                self.assertEqual(near["distance_bucket"], "near")
                self.assertEqual(far["distance_bucket"], "far")
                self.assertGreater(
                    far["support_to_query_distance_tokens"],
                    DISTANCE_NEAR_MAX)
            if "distractor" in roles and "matched_neutral_value" in roles:
                left = roles["distractor"]["tokenization"]
                right = roles["matched_neutral_value"]["tokenization"]
                self.assertEqual(left["support_to_query_distance_tokens"],
                                 right["support_to_query_distance_tokens"])
                self.assertEqual(left["prompt_token_count"],
                                 right["prompt_token_count"])

    def test_actual_reset_control_document_ids(self):
        by_pair = {}
        for case in self.cases:
            by_pair.setdefault(case["pair_id"], []).append(case)
        for pair in by_pair.values():
            roles = {case["pair_role"]: case for case in pair}
            if "reset" not in roles or "control" not in roles:
                continue
            reset = roles["reset"]
            control = roles["control"]
            reset_prompt = build_prompt(reset, self.tokenizer, True)
            control_prompt = build_prompt(control, self.tokenizer, True)
            self.assertEqual(reset_prompt["input_ids"],
                             control_prompt["input_ids"])
            self.assertNotEqual(reset_prompt["document_ids"],
                                control_prompt["document_ids"])
            self.assertGreater(len(set(reset_prompt["document_ids"])), 1)
            self.assertEqual(len(set(control_prompt["document_ids"])), 1)
            self.assertEqual(reset["document_mode"], "reset")
            self.assertEqual(control["document_mode"], "continuous")

    def test_counterfactual_pair_and_choice_balance(self):
        by_pair = {}
        positions = []
        for case in self.cases:
            by_pair.setdefault(case["pair_id"], []).append(case)
            choice_ids = [choice["choice_id"] for choice in case["choices"]]
            positions.append(choice_ids.index(case["answer_choice_id"]))
        for pair in by_pair.values():
            roles = {case["pair_role"]: case for case in pair}
            if "factual" not in roles or "counterfactual" not in roles:
                continue
            factual = roles["factual"]
            counter = roles["counterfactual"]
            self.assertNotEqual(factual["answer_text"],
                                counter["answer_text"])
            self.assertEqual({choice["text"] for choice in factual["choices"]},
                             {choice["text"] for choice in counter["choices"]})
            factual_prompt = build_prompt(factual, self.tokenizer, True)
            counter_prompt = build_prompt(counter, self.tokenizer, True)
            self.assertNotEqual(factual_prompt["prompt_sha256"],
                                counter_prompt["prompt_sha256"])
        # The answer is not fixed to one choice position.
        self.assertEqual(sorted(set(positions)), [0, 1, 2, 3])
        self.assertLessEqual(max(positions.count(position)
                                 for position in set(positions)), 16)

    def test_no_answer_prefix_and_oracle_not_in_prompt(self):
        for case in self.cases:
            for choice in case["choices"]:
                self.assertFalse(
                    normalize_answer(choice["text"])
                    .startswith(normalize_answer(case["answer_text"]))
                    and normalize_answer(choice["text"])
                    != normalize_answer(case["answer_text"]))
            prompt = build_prompt(case, self.tokenizer, True)
            self.assertNotIn("answer_oracle", prompt)
            # Mutating the oracle must not alter the prompt.
            mutated = json.loads(json.dumps(case))
            mutated["answer_oracle"]["accepted"] = ["not-used"]
            self.assertEqual(
                prompt["prompt_sha256"],
                build_prompt(mutated, self.tokenizer, True)["prompt_sha256"])

    def test_forced_choice_hand_oracle_and_chance(self):
        responses = {
            case["case_id"]: {
                "case_id": case["case_id"],
                "choice_id": case["answer_choice_id"],
            } for case in self.cases
        }
        report = score_forced_choice(self.cases, responses)
        self.assertEqual(report["coverage"], 1.0)
        self.assertEqual(report["overall"]["accuracy"], 1.0)
        self.assertAlmostEqual(report["overall"]["chance_accuracy"], 0.25)
        self.assertAlmostEqual(report["overall"]["chance_adjusted"], 1.0)
        self.assertEqual(len(report["paired"]), 24)
        self.assertTrue(all(row["missing"] == 0 for row in report["paired"]))
        partial = dict(list(responses.items())[:10])
        partial_report = score_forced_choice(self.cases, partial)
        self.assertEqual(partial_report["overall"]["scored"], 10)
        self.assertEqual(partial_report["overall"]["accuracy"], 1.0)
        self.assertEqual(len(partial_report["missing_case_ids"]), 38)
        self.assertTrue(all(reason == "missing_prediction"
                            for reason in partial_report["missing_reasons"].values()))
        with self.assertRaises(CapabilityError):
            score_forced_choice(self.cases, {"unknown": responses[
                self.cases[0]["case_id"]]})
        wrong = dict(responses)
        case = self.cases[0]
        foil_choice = next(choice["choice_id"] for choice in case["choices"]
                           if choice["text"] != case["answer_text"])
        wrong[case["case_id"]] = {"case_id": case["case_id"],
                                  "choice_id": foil_choice}
        report = score_forced_choice(self.cases, wrong)
        self.assertEqual(report["overall"]["correct"], 47)

    def test_candidate_logprob_tie_rule(self):
        case = self.cases[0]
        choice_ids = [choice["choice_id"] for choice in case["choices"]]
        scores = {choice_id: -1.0 for choice_id in choice_ids}
        prediction = {
            "case_id": case["case_id"],
            "choice_id": sorted(choice_ids)[0],
            "candidate_logprobs": scores,
        }
        report = score_forced_choice([case], {case["case_id"]: prediction})
        self.assertEqual(report["overall"]["scored"], 1)
        bad = dict(prediction)
        bad["choice_id"] = sorted(choice_ids)[1]
        with self.assertRaises(CapabilityError):
            score_forced_choice([case], {case["case_id"]: bad})
        incomplete = dict(prediction)
        incomplete["candidate_logprobs"] = {choice_ids[0]: -1.0}
        with self.assertRaises(CapabilityError):
            score_forced_choice([case], {case["case_id"]: incomplete})

    def test_free_generation_separate_and_no_chance(self):
        responses = {case["case_id"]: case["answer_text"]
                     for case in self.cases}
        report = score_free_generation(self.cases, responses)
        self.assertEqual(report["mode"], "free_generation")
        self.assertEqual(report["overall"]["accuracy"], 1.0)
        self.assertIsNone(report["overall"]["chance_accuracy"])
        self.assertIsNone(report["overall"]["chance_adjusted"])
        normalized = {case["case_id"]: "  " + case["answer_text"].lower() + ". "
                      for case in self.cases}
        normalized_report = score_free_generation(self.cases, normalized)
        self.assertEqual(normalized_report["overall"]["accuracy"], 1.0)
        partial = dict(list(responses.items())[:5])
        partial_report = score_free_generation(self.cases, partial)
        self.assertEqual(partial_report["overall"]["scored"], 5)
        self.assertEqual(len(partial_report["missing_case_ids"]), 43)
        with self.assertRaises(CapabilityError):
            score_free_generation(self.cases, {"unknown": "x"})

    def test_cli_generate_score_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "gen"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1]
                                    / "tools" / "t0084_capability.py"),
                 "generate", "--out", str(out)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((out / "capability-manifest.json").read_text())
            tokenizer = ReferenceTokenizer.from_path(
                out / "tokenizer.json", manifest["tokenizer"]["sha256"])
            cases = load_cases(out / "capability-cases.jsonl", tokenizer)
            self.assertEqual(len(cases), 48)
            predictions = Path(tmp) / "predictions.jsonl"
            predictions.write_text("\n".join(json.dumps({
                "case_id": case["case_id"],
                "choice_id": case["answer_choice_id"],
            }) for case in cases) + "\n", encoding="utf-8")
            report = Path(tmp) / "report.json"
            markdown = Path(tmp) / "report.md"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1]
                                    / "tools" / "t0084_capability.py"),
                 "score-forced", "--cases",
                 str(out / "capability-cases.jsonl"), "--tokenizer",
                 str(out / "tokenizer.json"), "--predictions", str(predictions),
                 "--out", str(report), "--markdown", str(markdown)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(report.read_text())["overall"]["accuracy"],
                             1.0)
            self.assertTrue(markdown.is_file())

    def test_truncation_and_invalid_case_rejected(self):
        case = json.loads(json.dumps(self.cases[0]))
        case["tokenization"]["truncated"] = True
        with self.assertRaises(CapabilityError):
            _validate_case(case, self.tokenizer)
        case = json.loads(json.dumps(self.cases[0]))
        case["content_sha256"] = "0" * 64
        with self.assertRaises(CapabilityError):
            _validate_case(case, self.tokenizer)
        case = json.loads(json.dumps(self.cases[0]))
        case["tokenization"]["support_to_query_distance_tokens"] += 1
        with self.assertRaises(CapabilityError):
            _validate_case(case, self.tokenizer)


if __name__ == "__main__":
    unittest.main()
