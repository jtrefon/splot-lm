"""Fast CPU tests for T0090/009 task-owned learning helpers."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))

import t0090_capability_audit as audit
import t0090_learning_common as common
import t0090_learning_eval as evaluation
from splot.moe import Route


class ArmIdentityTests(unittest.TestCase):
    def test_arm_identity_and_common_state(self):
        configs = {
            arm: common.load_config(ROOT / "experiments/configs/T0090"
                                    / f"config-{arm}.json")
            for arm in common.ARMS}
        models = {arm: common.build_model(configs[arm], arm, "cpu")
                  for arm in common.ARMS}
        reference = [key for key in models["I0"].state_dict()
                     if not key.startswith("memory.")
                     and not key.startswith("control.")]
        digests = {arm: common.common_state(
            models[arm], arm, reference_keys=reference)["digest"]
            for arm in common.ARMS}
        self.assertEqual(len(set(digests.values())), 1)
        self.assertEqual(common.arm_inventory(models["I0"], "I0")["parameters"],
                         36_763_620)
        self.assertEqual(common.arm_inventory(models["M0"], "M0")["parameters"],
                         37_911_269)
        self.assertEqual(common.arm_inventory(models["C0"], "C0")["parameters"],
                         37_911_269)
        self.assertEqual(common.arm_inventory(models["M0"], "M0")[
            "table_parameters"], 1_048_576)
        self.assertEqual(common.arm_inventory(models["C0"], "C0")[
            "control_parameters"], 1_147_649)

    def test_frozen_config_i0_is_byte_identical(self):
        self.assertEqual(
            common.sha_file(ROOT / "experiments/configs/T0090/config-I0.json"),
            "8360c79bc6d3b51273b0dcd9388d2dd0b42a650bf723dc7716bc6879321827d7")


class OffsetTargetTests(unittest.TestCase):
    def test_offset2_bytes_use_offset2_target(self):
        block = {
            "input_ids": [0, 1, 2, 3, 4, 5, 6, 7],
            "control_mask": [False, False, False, True, False, False, False,
                             False],
            "token_byte_lengths": [1, 2, 3, 4, 5, 6, 7, 8],
        }
        labels = torch.tensor([0, 1, 2, 3, 4, 5, -100, -100])
        positions, content, byte_count, eos = evaluation._targets(
            block, labels, 2)
        self.assertEqual(positions, [0, 1, 2, 3, 4, 5])
        self.assertEqual(content, [0, 2, 3, 4, 5])
        self.assertEqual(byte_count, 3 + 5 + 6 + 7 + 8)
        self.assertEqual(eos, [])
        ntp_positions, ntp_content, ntp_bytes, _ = evaluation._targets(
            block, labels, 1)
        self.assertNotEqual(byte_count, ntp_bytes)


class RoutingOracleTests(unittest.TestCase):
    def test_valid_token_and_assignment_oracle(self):
        valid = torch.tensor([[True, True, False, True],
                              [True, False, True, True]])
        indices = valid.reshape(-1).nonzero(as_tuple=False).flatten()
        count = indices.numel()
        probabilities = torch.full((count, 3), 1 / 3)
        selected = torch.tensor([[0, 1]] * count)
        weights = torch.full((count, 2), 0.5)
        route = Route(indices, probabilities, selected, weights)
        inputs = (torch.zeros((2, 4), dtype=torch.long),
                  torch.zeros((2, 4), dtype=torch.long),
                  torch.zeros((2, 4), dtype=torch.long), valid)
        passes, checks = evaluation._routing_aggregate(
            [(("C", 1, 0), route)], inputs)
        entry = passes["C1|0"]
        self.assertEqual(entry["tokens"], count)
        self.assertEqual(entry["assignments"], count * 2)
        self.assertEqual(checks["records"], 1)
        self.assertEqual(checks["index_identity"], 1)
        self.assertEqual(checks["assignment_identity"], 1)
        self.assertEqual(checks["topk_identity"], 1)


class CapabilityTests(unittest.TestCase):
    def test_capability_aggregate_and_long_probe(self):
        rows = [
            {"case_id_sha256": "a", "task": "context_distance",
             "language": "en", "pair_role": "far", "split": "held",
             "correct": True, "answer_nll": 2.0,
             "answer_content_bytes": 4},
            {"case_id_sha256": "b", "task": "retrieval",
             "language": "pl", "pair_role": "reset", "split": "held",
             "correct": False, "answer_nll": 4.0,
             "answer_content_bytes": 2},
        ]
        extra = common.capability_aggregate_extra(rows)
        self.assertEqual(extra["long_distance_probe"]["cases"], 1)
        self.assertAlmostEqual(extra["long_distance_probe"]["answer_bpb"],
                               2.0 / (math.log(2) * 4))
        self.assertEqual(extra["by_task"]["retrieval"]["accuracy"], 0.0)
        self.assertFalse(extra["learned_capability_claim"])

    def test_original_candidate_mean_uses_content_plus_eos_count(self):
        score = {
            "candidate_token_count": 2,
            "target_count_including_eos": 3,
            "content_sum_logprob": -2.0,
            "eos_logprob": -1.0,
        }
        value = audit._score_value(score, "mean_content_plus_eos", 4)
        self.assertAlmostEqual(value, -1.0)
        content = audit._score_value(score, "mean_content_excluding_eos", 4)
        self.assertAlmostEqual(content, -1.0)

    def test_capability_transition(self):
        first = [{"case_id_sha256": "a", "task": "retrieval",
                  "language": "en", "pair_role": "reset", "split": "dev",
                  "correct": True, "answer_nll": 1.0,
                  "answer_content_bytes": 1}]
        second = [{"case_id_sha256": "a", "task": "retrieval",
                   "language": "en", "pair_role": "reset", "split": "dev",
                   "correct": False, "answer_nll": 1.0,
                   "answer_content_bytes": 1}]
        result = common.capability_transition(first, second)
        self.assertEqual(result["counts"]["correct_to_wrong"], 1)


class PairedTests(unittest.TestCase):
    def test_paired_group_bootstrap(self):
        import t0090_learning_paired as paired
        left = {"groups": {
            "a": {"content_nll": 10.0, "content_bytes": 100, "language": "en",
                  "domain": "x"},
            "b": {"content_nll": 20.0, "content_bytes": 100, "language": "pl",
                  "domain": "x"}}}
        right = {"groups": {
            "a": {"content_nll": 9.0, "content_bytes": 100, "language": "en",
                  "domain": "x"},
            "b": {"content_nll": 19.0, "content_bytes": 100, "language": "pl",
                  "domain": "x"}}}
        result = paired._paired(left, right, "test", resamples=100)
        expected = -2.0 / (math.log(2) * 200)
        self.assertAlmostEqual(result["pooled_bpb_difference"], expected)
        self.assertLess(result["bootstrap"]["upper_97.5pct"], 0)


if __name__ == "__main__":
    unittest.main()
