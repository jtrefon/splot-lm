"""T0084 adapter tests: actual tiny SPLOT forward and independent oracles."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from splot import DenseConfig, RecurrentConfig, SPLOTLM
import bpe_reference as bpe
from t0084_adapter import (AdapterError, CheckpointAdapter, independent_oracle)
from t0084_capability import (BOUNDARY_ID, EOS_ID, ReferenceTokenizer,
                              build_prompt, build_reference_tokenizer,
                              generate_cases)


def _tiny_config() -> dict:
    return {
        "dense": {
            "vocab_size": 320,
            "width": 32,
            "layers": 8,
            "q_heads": 4,
            "kv_heads": 2,
            "head_dim": 8,
            "intermediate": 64,
            "rope_theta": 1000000,
            "eps": 1e-5,
            "init_std": 0.02,
        },
        "recurrence": {
            "prelude": 2,
            "core": 4,
            "coda": 2,
            "max_loops": 4,
            "default_loops": 2,
            "injection": "none",
            "injection_strength": 0.1,
            "residual_scale": "unscaled",
            "depth_embedding": False,
        },
        "expert_intermediate": 32,
    }


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="t0084-adapter-"))
        artifact = build_reference_tokenizer()
        cls.tokenizer = ReferenceTokenizer(artifact,
                                           bpe.artifact_sha256(artifact))
        cls.tokenizer_path = cls.tmp / "tokenizer.json"
        cls.tokenizer_path.write_text(bpe.serialize_artifact(artifact),
                                      encoding="utf-8")
        config = _tiny_config()
        cls.config = config
        cls.config_path = cls.tmp / "config.json"
        cls.config_path.write_text(json.dumps(config, sort_keys=True, indent=2)
                                   + "\n", encoding="utf-8")
        cls.config_sha = hashlib.sha256(
            cls.config_path.read_bytes()).hexdigest()
        torch.manual_seed(7)
        dense = DenseConfig(**config["dense"])
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        model = SPLOTLM(recurrence,
                        expert_intermediate=config["expert_intermediate"])
        cls.checkpoint_path = cls.tmp / "checkpoint.pt"
        torch.save({
            "model": model.state_dict(),
            "identity": {
                "config_sha256": cls.config_sha,
                "tokenizer_binding": {"artifact_sha256": cls.tokenizer.sha256},
            },
            "history": [],
        }, cls.checkpoint_path)
        cls.checkpoint_sha = hashlib.sha256(
            cls.checkpoint_path.read_bytes()).hexdigest()
        cls.adapter = CheckpointAdapter.from_files(
            checkpoint=cls.checkpoint_path, config=cls.config_path,
            tokenizer=cls.tokenizer_path, source_commit="1" * 40,
            split="dev", model_id="t0084-tiny-actual-splot", loops=2,
            expected_checkpoint_sha256=cls.checkpoint_sha,
            expected_config_sha256=cls.config_sha,
            expected_tokenizer_sha256=cls.tokenizer.sha256)
        cls.cases = generate_cases(cls.tokenizer)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_actual_splot_forward_deterministic_and_not_learned(self):
        case = next(case for case in self.cases
                    if case["split"] == "dev" and case["task"] == "retrieval")
        first = self.adapter.score_case(case)
        second = self.adapter.score_case(case)
        self.assertEqual(first["candidate_logprobs"],
                         second["candidate_logprobs"])
        self.assertEqual(first["choice_id"], second["choice_id"])
        self.assertEqual(self.adapter.checkpoint_kind,
                         "random_weight_fixture")
        self.assertEqual(len(first["candidate_scores"]),
                         len(case["choices"]))
        for score in first["candidate_scores"].values():
            self.assertTrue(math.isfinite(score["sum_logprob"]))
            self.assertTrue(math.isfinite(score["mean_logprob"]))
            self.assertEqual(score["target_count_including_eos"],
                             score["candidate_token_count"] + 1)
            self.assertEqual(score["target_ids"][-1], EOS_ID)
            self.assertEqual(score["target_ids"][:-1],
                             score["candidate_ids"])
            self.assertAlmostEqual(
                score["mean_logprob"],
                score["sum_logprob"]
                / score["target_count_including_eos"], places=12)
        self.assertFalse(first["token_distance"]["character_proxy_used"])
        self.assertFalse(first["token_distance"]["truncated"])

    def test_independent_direct_logits_oracle(self):
        case = next(case for case in self.cases
                    if case["split"] == "dev"
                    and case["task"] == "context_distance")
        prompt = build_prompt(case, self.tokenizer, include_choices=True)
        for choice in case["choices"]:
            adapter_score = self.adapter.score_token_candidate(
                prompt, choice["text"])
            oracle = independent_oracle(self.adapter, case, choice)
            self.assertAlmostEqual(adapter_score["sum_logprob"],
                                   oracle["sum_logprob"], places=5)
            self.assertAlmostEqual(adapter_score["mean_logprob"],
                                   oracle["mean_logprob"], places=5)
            self.assertEqual(adapter_score["target_count_including_eos"],
                             oracle["token_count"])

    def test_multi_token_normalization_and_prefix_boundary(self):
        case = next(case for case in self.cases
                    if case["split"] == "dev" and case["language"] == "en")
        prompt = build_prompt(case, self.tokenizer, include_choices=True)
        first = self.adapter.score_token_candidate(prompt, "V00001")
        second = self.adapter.score_token_candidate(prompt, "V00001X")
        self.assertEqual(first["candidate_ids"],
                         self.tokenizer.encode("V00001"))
        self.assertEqual(second["candidate_ids"],
                         self.tokenizer.encode("V00001X"))
        self.assertGreater(second["candidate_token_count"],
                           first["candidate_token_count"])
        self.assertEqual(first["boundary_position"],
                         second["boundary_position"])
        self.assertNotEqual(first["mean_logprob"],
                            second["mean_logprob"])
        self.assertAlmostEqual(
            second["mean_logprob"],
            second["sum_logprob"] / second["target_count_including_eos"],
            places=12)
        self.assertEqual(second["target_ids"][:-1],
                         second["candidate_ids"])
        self.assertEqual(second["target_ids"][-1], EOS_ID)

    def test_masks_reset_control_causality_and_distance(self):
        controls = self.adapter.prove_controls(
            [case for case in self.cases if case["split"] == "dev"])
        reset = controls["reset_control"]
        self.assertIsNotNone(reset)
        self.assertTrue(reset["same_input_token_ids"])
        self.assertTrue(reset["different_document_ids"])
        self.assertGreater(len(set(reset["observed_document_ids"]["reset"])), 1)
        self.assertEqual(len(set(reset["observed_document_ids"]["control"])), 1)
        self.assertIsNotNone(controls["counterfactual"])
        self.assertTrue(controls["counterfactual"]["prompt_hashes_differ"])
        self.assertTrue(controls["counterfactual"]["answers_differ"])
        self.assertTrue(controls["counterfactual"]["same_choice_set"])
        self.assertIsNotNone(controls["causality"])
        self.assertTrue(controls["causality"]["causal_prefix_unchanged"])
        self.assertLessEqual(
            controls["causality"]["max_prefix_logit_difference"], 1e-5)
        self.assertTrue(controls["distance_monotonicity"])
        self.assertTrue(all(row["monotonic"]
                            for row in controls["distance_monotonicity"]))

    def test_truncation_split_and_identity_rejection(self):
        case = self.cases[0]
        with self.assertRaises(AdapterError):
            self.adapter.run_cases([case], split="held")
        bad = json.loads(json.dumps(case))
        bad["split"] = "test"
        with self.assertRaises(AdapterError):
            self.adapter.run_cases([bad], split="dev")
        prompt = build_prompt(case, self.tokenizer, include_choices=True)
        with self.assertRaises(AdapterError):
            self.adapter.score_token_candidate(prompt, "word " * 700)
        with self.assertRaises(AdapterError):
            CheckpointAdapter.from_files(
                checkpoint=self.checkpoint_path, config=self.config_path,
                tokenizer=self.tokenizer_path, source_commit="1" * 40,
                split="dev", model_id="bad", loops=2,
                expected_checkpoint_sha256="0" * 64)
        with self.assertRaises(AdapterError):
            CheckpointAdapter.from_files(
                checkpoint=self.checkpoint_path, config=self.config_path,
                tokenizer=self.tokenizer_path, source_commit="1" * 40,
                split="dev", model_id="bad", loops=2,
                expected_tokenizer_sha256="0" * 64)

    def test_cli_reproducible_report(self):
        subset = [case for case in self.cases
                  if case["split"] == "dev" and case["task"] == "multi_hop"][:2]
        cases_path = self.tmp / "two-cases.jsonl"
        cases_path.write_text("\n".join(json.dumps(case, sort_keys=True)
                                        for case in subset) + "\n",
                              encoding="utf-8")
        out = self.tmp / "adapter-report.json"
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, str(root / "tools" / "t0084_adapter.py"),
             "score", "--checkpoint", str(self.checkpoint_path),
             "--config", str(self.config_path),
             "--tokenizer", str(self.tokenizer_path),
             "--cases", str(cases_path), "--split", "dev",
             "--source-commit", "1" * 40, "--model-id", "cli-tiny",
             "--loops", "2", "--out", str(out),
             "--expected-checkpoint-sha256", self.checkpoint_sha,
             "--expected-config-sha256", self.config_sha,
             "--expected-tokenizer-sha256", self.tokenizer.sha256],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(out.read_text())
        self.assertEqual(report["split"], "dev")
        self.assertEqual(report["case_count"], 2)
        self.assertEqual(report["coverage"], 1.0)
        self.assertFalse(report["capability_claim"])
        self.assertFalse(report["learned_capability_claim"])
        self.assertEqual(report["model"]["checkpoint_kind"],
                         "random_weight_fixture")
        self.assertEqual(report["model"]["checkpoint_sha256"],
                         self.checkpoint_sha)
        self.assertTrue(report["paired_controls"]["distance_monotonicity"])


if __name__ == "__main__":
    unittest.main()
