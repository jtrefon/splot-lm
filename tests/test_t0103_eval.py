"""T0103 irreversible-depth, router-margin and accounting tests."""
import unittest

import numpy as np
import torch

import t0103_eval as ev


def synthetic_example(language="en"):
    prefix = [ev.BOS] + [(index % 61) + 2 for index in range(383)]
    cont = [(index % 59) + 3 for index in range(128)]
    target = [(index % 57) + 4 for index in range(128)]
    return {
        "panel_id": "synthetic-" + language,
        "language": language,
        "family_digest": "0" * 64,
        "doc_digest": "1" * 64,
        "input_ids": prefix + cont,
        "prefix": prefix,
        "continuation": cont,
        "target": target,
        "target_bytes": [2] * 128,
        "target_byte_sum": 256,
        "position_ids": list(range(512)),
    }


class IrreversibleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ev.t2.tiny_model(42)

    def test_fixtures_are_exact(self):
        report = ev.run_fixtures(self.model, 1e18)
        self.assertTrue(report["all_pass"])
        by_name = {item["policy"]: item for item in report["cases"]}
        self.assertEqual(by_name["no_switch"]["switch_position"], 8)
        self.assertEqual(by_name["immediate"]["switch_position"], 0)
        self.assertEqual(by_name["switch25"]["switch_position"], 2)
        self.assertEqual(by_name["switch50"]["switch_position"], 4)
        self.assertEqual(by_name["switch75"]["switch_position"], 6)
        self.assertTrue(by_name["immediate"]["sealed"])
        for item in report["cases"]:
            for check in item["checks"]:
                self.assertEqual(check["logits"], 0.0)
                self.assertEqual(check["state"]["max_abs_diff"], 0.0)
        self.assertTrue(report["boundary"]["all_pass"])
        self.assertTrue(report["rejection"]["all_pass"])

    def test_permuted_experts(self):
        fixture = ev.permuted_expert_fixture()
        self.assertTrue(fixture["pass"])
        self.assertTrue(fixture["corrected_invariant"])
        self.assertTrue(fixture["flawed_changed"])

    def test_quality_and_counts(self):
        example = synthetic_example()
        report = ev.evaluate_model(
            self.model, [example],
            {"en": {"threshold": 1e9}, "pl": {"threshold": 1e9}},
            1e18, "/tmp/t0103-test")
        for policy in ev.POLICIES:
            summary = report["summary"][policy]
            self.assertTrue(summary["parity_pass"], policy)
        self.assertEqual(
            report["summary"]["always_r2_single"]["bpb"],
            report["summary"]["always_r2_dual"]["bpb"])
        self.assertLess(report["summary"]["always_r1"]["bpb"],
                        report["summary"]["always_r2_single"]["bpb"] + 1.0)
        counts = ev.counts_report(report)["policies"]
        self.assertEqual(counts["always_r2_single"]["decode_core2_positions"],
                         128)
        self.assertEqual(counts["always_r1"]["decode_core2_positions"], 0)
        self.assertEqual(counts["switch50"]["decode_core2_positions"], 64)
        self.assertEqual(counts["switch50"]["hidden_r2_recovery"], 0)
        self.assertEqual(counts["always_r1"]["hidden_r2_recovery"], 0)

    def test_expert_margin_report(self):
        example = synthetic_example()
        report = ev.expert_margin_report(
            self.model, [example],
            {"en": {"threshold": 1e9}, "pl": {"threshold": 1e9}},
            1e18, "/tmp/t0103-test")
        self.assertTrue(report["pass"])
        self.assertTrue(report["fixtures"]["pass"])
        self.assertEqual(report["per_language"]["en"]["pass1_layer0"][
            "selected_agreement"], 1.0)
        self.assertLessEqual(report["per_language"]["en"]["pass1_layer0"][
            "sum_max_error"], 1e-5)


class PromotionTests(unittest.TestCase):
    def test_bootstrap_and_criterion(self):
        values = [0.0, 0.001, -0.001, 0.002]
        result = ev._bootstrap_mean(values, reps=1000, seed=42)
        self.assertEqual(result["n"], 4)
        self.assertLess(result["lower"], result["mean"])
        self.assertGreater(result["upper"], result["mean"])


if __name__ == "__main__":
    unittest.main()
