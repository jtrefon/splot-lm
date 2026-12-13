"""T0102 exact catch-up, rejection, margin and work-accounting tests."""
import math
import unittest

import torch

import t0102_eval as ev


def synthetic_example(language="en"):
    prefix = [ev.BOS] + [(index % 61) + 2 for index in range(127)]
    cont = [(index % 59) + 3 for index in range(16)]
    target = [(index % 57) + 4 for index in range(16)]
    return {
        "panel_id": "synthetic-" + language,
        "language": language,
        "family_digest": "0" * 64,
        "doc_digest": "1" * 64,
        "input_ids": prefix + cont,
        "prefix": prefix,
        "continuation": cont,
        "target": target,
        "target_bytes": [2] * 16,
        "target_byte_sum": 32,
        "position_ids": list(range(144)),
    }


class EngineFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ev.tiny_model(42)

    def test_masks_are_exact(self):
        prefix, cont = ev.fixture_sequence()
        for mask in ("none", "one", "two", "four", "alternating",
                     "terminal", "eight"):
            case = ev.fixture_case(mask, self.model, prefix, cont, mask)
            self.assertTrue(case["all_pass"], mask)
            for check in case["checks"]:
                self.assertEqual(check["logits_control"], 0.0)
                self.assertEqual(check["logits_oracle"], 0.0)
                self.assertEqual(check["state_control"]["max_abs_diff"], 0.0)
                self.assertEqual(check["state_oracle"]["max_abs_diff"], 0.0)

    def test_boundary_reset_and_rejections(self):
        boundary = ev.boundary_fixture(self.model)
        self.assertTrue(boundary["all_pass"])
        self.assertEqual(boundary["doc1_terminal_discarded"], [8])
        rejection = ev.rejection_fixtures(self.model)
        self.assertTrue(rejection["all_pass"])
        for item in rejection["cases"]:
            self.assertTrue(item["rejected"], item["name"])
            self.assertTrue(item["state_unchanged"], item["name"])
        for item in rejection["public_api"]:
            self.assertTrue(item["rejected"], item["name"])
            self.assertTrue(item["state_unchanged"], item["name"])

    def test_causality(self):
        report = ev.causality_fixture(self.model)
        self.assertTrue(report["pass"])
        self.assertEqual(report["future_change_logits1_max_abs_diff"], 0.0)
        self.assertEqual(report["future_change_logits2_max_abs_diff"], 0.0)
        self.assertGreater(report["past_change_logits1_max_abs_diff"], 0.0)

    def test_work_counters(self):
        example = synthetic_example()
        actual = ev.run_actual(self.model, [example],
                               {"en": {"threshold": 1e9},
                                "pl": {"threshold": 1e9}}, 1e18)
        self.assertTrue(actual["all_parity"])
        always = actual["arms"]["always_r2"][0]["work"]
        self.assertEqual(always["core2_positions"], 16)
        self.assertEqual(always["r2_logits_calls"], 16)
        for arm in ("alternating", "burst4"):
            work = actual["arms"][arm][0]["work"]
            self.assertEqual(work["core2_positions"], 16)
            self.assertEqual(work["r1_logits_calls"], 16)
            self.assertLessEqual(work["r2_logits_calls"], 16)
        accounting = ev.work_accounting(actual)
        self.assertEqual(
            accounting["arms"]["always_r2"]["r2_positions_ratio"], 1.0)
        self.assertEqual(
            accounting["arms"]["always_r2"]["true_r2_work_avoided"], 0)


class MarginTests(unittest.TestCase):
    def test_fixed_columns_can_be_negative_while_top_two_is_not(self):
        logits = torch.tensor([0.0, 5.0, 4.0, -10.0])
        corrected, _, _ = ev.corrected_margin(logits)
        flawed = ev.flawed_margin(logits)
        self.assertGreaterEqual(float(corrected), 0.0)
        self.assertLess(float(flawed), 0.0)
        report = ev.router_margin_report({
            "margin_rows": [{
                "language": "en", "flawed_margin": float(flawed),
                "corrected_margin": float(corrected), "entropy": 1.0,
            }]
        })
        self.assertTrue(report["pass"])
        self.assertEqual(report["pooled"]["corrected_negative"], 0)
        self.assertEqual(report["pooled"]["flawed_negative"], 1)


if __name__ == "__main__":
    unittest.main()
