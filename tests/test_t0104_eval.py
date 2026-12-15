"""T0104 anchored-D2 exactness, D0038 and timing tests."""
import unittest

import numpy as np
import torch

import t0104_eval as ev


class T0104Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ev.t2.tiny_model(42)

    def test_tree_and_key_stats(self):
        left = (torch.ones(2, 3), None)
        right = (torch.ones(2, 3), None)
        ok, maximum, normalized = ev.tree_stats(left, right)
        self.assertTrue(ok)
        self.assertEqual(maximum, 0.0)
        self.assertEqual(normalized, 0.0)
        self.assertFalse(ev.tree_stats(left, (torch.zeros(2, 3), None))[0])

    def test_teacher_forced(self):
        prompt = [ev.BOS] + [3] * 7
        gold = [(index % 61) + 2 for index in range(32)]
        report = ev.teacher_forced(self.model, prompt, gold, 1e18)
        self.assertEqual(report["ntp_positions"], 31)
        self.assertEqual(report["offset2_positions"], 31)
        self.assertGreaterEqual(report["ntp_top1_accuracy"], 0.0)
        self.assertLessEqual(report["ntp_top1_accuracy"], 1.0)

    def test_exactness_and_timing(self):
        prompt = [ev.BOS] + [(index % 61) + 2 for index in range(7)]
        gold = [(index % 57) + 3 for index in range(32)]
        exact = ev.exactness_cell(self.model, prompt, gold, 1e18)
        self.assertTrue(exact["tokens_equal"])
        self.assertTrue(exact["count_identity"])
        self.assertTrue(exact["token_exact"])
        self.assertTrue(exact["same_partition_d0_pass"])
        self.assertTrue(exact["same_partition_d2_pass"])
        self.assertEqual(exact["same_partition_d2_max_norm"], 0.0)
        timing = ev.timed_run(self.model, prompt, "d0", reps=1)
        self.assertIn("d0", timing["policies"])
        self.assertIn("d2", timing["policies"])
        self.assertEqual(timing["policies"]["d0"]["max_offset2_bytes"], 0)
        self.assertGreater(
            timing["policies"]["d2"]["max_offset2_bytes"], 0)

    def test_fixtures_and_eos(self):
        prompt = [ev.BOS] + [(index % 61) + 2 for index in range(7)]
        eos_prompt = ev.find_eos_prompt(self.model)
        self.assertIsNotNone(eos_prompt)
        fixtures = ev.fixture_rejections(
            self.model, prompt, eos_model=self.model, eos_prompt=eos_prompt)
        self.assertTrue(fixtures["all_pass"])
        names = {item["name"] for item in fixtures["cases"]}
        self.assertIn("accept_both", names)
        self.assertIn("reject_second", names)
        self.assertIn("reject_first", names)
        self.assertIn("eos_first", names)
        self.assertIn("budget_one", names)
        self.assertTrue(fixtures["document_reset"]["pass"])

    def test_promotion_gate(self):
        rows = []
        for context in (128, 512):
            for _ in range(4):
                rows.append({"context": context, "decode_reduction": 0.12,
                             "total_reduction": 0.01})
        report = ev.promotion_report({"rows": rows}, "147m")
        self.assertTrue(report["gate"])
        rows[0]["decode_reduction"] = -0.06
        self.assertFalse(ev.promotion_report({"rows": rows}, "147m")["gate"])


if __name__ == "__main__":
    unittest.main()
