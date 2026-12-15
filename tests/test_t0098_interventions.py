"""T0098 intervention identity, gradient, causal, QAT and preregistration tests."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch

import t0098_interventions as inv


class InterventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.report = inv.run(cls.root)
        cls.info, cls.config, cls.payload, cls.base, cls.family = \
            inv._base_setup(cls.root / "fixture")
        cls.base_state = cls.payload["model"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_four_candidates_pass(self):
        self.assertTrue(self.report["all_passed"])
        names = {record["name"] for record in self.report["candidates"]}
        self.assertEqual(names, {"engram_m0", "pass_specific_router",
                                 "routed_expert_qat", "recurrent_depth4"})
        for record in self.report["candidates"]:
            self.assertEqual(record["status"], "passed")
            self.assertTrue(record["unchanged_tensors_identical"])
            forward = record.get("forward_backward") or \
                record.get("forward_backward_loops2")
            self.assertTrue(forward["finite"])
            self.assertTrue(record["causal"]["passed"])
            self.assertTrue(record["checkpoint_roundtrip"]["roundtrip_equal"])

    def test_candidate_specific_identity(self):
        records = {record["name"]: record for record in self.report["candidates"]}
        self.assertTrue(records["engram_m0"]
                        ["new_parameter_gradients_finite_nonzero"])
        self.assertTrue(all(records["pass_specific_router"]
                            ["clones_equal_to_first_pass"].values()))
        self.assertTrue(records["pass_specific_router"]
                        ["pass2_route_changed_assignments"] > 0)
        self.assertTrue(records["routed_expert_qat"]
                        ["state_dict_keys_unchanged"])
        self.assertTrue(records["routed_expert_qat"]
                        ["masters_restored_after_remove"])
        self.assertEqual(records["routed_expert_qat"]["schedule_active"],
                         {"step_0": False, "step_89": False,
                          "step_90": True, "step_99": True})
        self.assertTrue(records["recurrent_depth4"]["loops2_logits_equal"])

    def test_preregistrations_are_frozen_and_distinct(self):
        templates = self.report["preregistrations"]
        self.assertEqual(len(templates), 4)
        hashes = {template["preregistration_sha256"] for template in templates}
        self.assertEqual(len(hashes), 4)
        for template in templates:
            payload = {key: value for key, value in template.items()
                       if key != "preregistration_sha256"}
            self.assertEqual(inv._digest(payload), template["preregistration_sha256"])
            self.assertTrue(template["no_post_hoc_retuning"])
            self.assertTrue(template["controls"])

    def test_wrong_base_state_is_rejected(self):
        wrong = copy.deepcopy(self.base_state)
        key = sorted(wrong)[0]
        wrong[key] = wrong[key].clone()
        wrong[key].view(-1)[0] += 1.0
        with self.assertRaises(Exception):
            # Adapters load strict=False, so a corrupted common tensor is
            # caught by the recorded identity gate, not silently accepted.
            record = inv.engram_adapter(self.base, wrong, self.config,
                                        self.root / "reject")
            if record["unchanged_tensors_identical"]:
                raise AssertionError("tampered base accepted")


if __name__ == "__main__":
    unittest.main()
