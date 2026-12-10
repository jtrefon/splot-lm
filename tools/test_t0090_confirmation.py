"""Fast CPU tests for the T0090/011 confirmation tooling."""
from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import t0090_confirmation_capability as capability
import t0090_confirmation_freeze as freeze
import t0090_confirmation_inference as inference
import t0090_learning_common as common


def _tiny_config():
    return {
        "model_family": "splot",
        "dense": {
            "vocab_size": 64,
            "width": 32,
            "layers": 8,
            "q_heads": 2,
            "kv_heads": 1,
            "head_dim": 16,
            "intermediate": 64,
            "init_std": 0.02,
            "eps": 1e-5,
            "rope_theta": 1000000,
        },
        "recurrence": {
            "prelude": 2,
            "core": 4,
            "coda": 2,
            "default_loops": 2,
            "max_loops": 2,
            "residual_scale": "unscaled",
            "injection": "none",
            "injection_strength": 0.1,
            "depth_embedding": False,
            "gdn_algorithm": "chunk64",
        },
        "expert_intermediate": 16,
        "training": {"seed": 43, "precision": "fp32"},
    }


class SeedPlumbingTests(unittest.TestCase):
    def test_config_seed_changes_common_state_and_stays_exact(self):
        base = _tiny_config()
        memory = freeze._config_with_memory(base, 43)
        for seed in (43, 44):
            configs = {
                "I0": copy.deepcopy(base),
                "M0": copy.deepcopy(memory),
            }
            for arm, config in configs.items():
                config["training"]["seed"] = seed
                config["arm"] = arm
                if arm == "M0":
                    config["memory"]["seed"] = seed
            models = {arm: common.build_model(configs[arm], arm, "cpu")
                      for arm in configs}
            reference = [key for key in models["I0"].state_dict()
                         if not key.startswith("memory.")]
            digests = {arm: common.common_state(
                models[arm], arm, reference_keys=reference)["digest"]
                for arm in models}
            self.assertEqual(len(set(digests.values())), 1)
            self.assertEqual(common.arm_inventory(models["I0"], "I0")[
                "parameters"] < common.arm_inventory(
                    models["M0"], "M0")["parameters"], True)
            if seed == 43:
                first = digests["I0"]
            else:
                self.assertNotEqual(first, digests["I0"])
                explicit = common.build_model(
                    configs["I0"], "I0", "cpu", seed=44)
                self.assertEqual(
                    common.t92.parameter_digest(explicit),
                    common.t92.parameter_digest(models["I0"]))

    def test_memory_and_training_seed_are_set(self):
        config = freeze._config_with_memory(_tiny_config(), 45)
        self.assertEqual(config["memory"]["seed"], 45)
        self.assertEqual(freeze._config_with_control(
            _tiny_config())["control"], {"hidden1": 543, "hidden2": 1011})


class InferenceTests(unittest.TestCase):
    def test_sign_test_and_seed_summary(self):
        summary = inference._seed_summary([-0.02, -0.01, -0.03])
        self.assertAlmostEqual(summary["mean"], -0.02)
        self.assertAlmostEqual(summary["sample_sd"], 0.01)
        self.assertAlmostEqual(
            summary["one_sided_975_bonferroni_upper"],
            -0.02 + inference.T975_DF2 * 0.01 / math.sqrt(3))
        self.assertEqual(summary["sign_test"]["negative"], 3)
        self.assertAlmostEqual(summary["sign_test"]["two_sided_p"],
                                 0.25)
        constant = inference._seed_summary([-0.02, -0.02, -0.02])
        self.assertAlmostEqual(
            constant["one_sided_975_bonferroni_upper"], -0.02)
        self.assertEqual(constant["sample_sd"], 0.0)


class CapabilityDiagnosticTests(unittest.TestCase):
    def test_content_and_eos_only_winners(self):
        row = {
            "answer_choice_id": "a",
            "predicted_choice_id": "b",
            "correct": False,
            "answer_content_bytes": 4,
            "candidate_scores": [
                {"choice_id": "a", "content_sum_logprob": -1.0,
                 "eos_logprob": -9.0, "candidate_token_count": 1,
                 "target_count_including_eos": 2, "content_bytes": 4},
                {"choice_id": "b", "content_sum_logprob": -2.0,
                 "eos_logprob": -1.0, "candidate_token_count": 1,
                 "target_count_including_eos": 2, "content_bytes": 4},
            ],
        }
        self.assertEqual(capability._winner(row, "content_only"), "a")
        self.assertEqual(capability._winner(row, "eos_only"), "b")
        diagnostics = capability._diagnostics([row])
        self.assertEqual(diagnostics["content_only"]["correct"], 1)
        self.assertEqual(diagnostics["eos_only"]["correct"], 0)
        self.assertEqual(diagnostics["candidate_length"]["buckets"][
            "<=8"]["cases"], 1)

    def test_new_failure_cell_detection(self):
        rows = [
            {"case_id_sha256": "a", "task": "retrieval", "language": "en",
             "correct": True, "answer_content_bytes": 2},
            {"case_id_sha256": "b", "task": "retrieval", "language": "pl",
             "correct": False, "answer_content_bytes": 2},
        ]
        cells = capability._cells(rows)
        self.assertEqual(cells[("retrieval", "en")], 1)
        self.assertEqual(cells[("retrieval", "pl")], 0)


if __name__ == "__main__":
    unittest.main()
