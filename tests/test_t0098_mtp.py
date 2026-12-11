"""T0098 MTP exactness, cache reuse and profiling tests."""
import tempfile
import unittest
from pathlib import Path

import t0097_checkpoint as cp
import t0097_eval as t97e
import t0098_mtp as mtp


class MTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        info = cp.build_fixture(Path(cls.tmp.name) / "fixture", seed=97)
        loaded, blocked = t97e._load_model(info["manifest"], allow_fixture=True)
        if blocked:
            raise AssertionError(blocked)
        cls.model = loaded["model"]
        cls.tokenizer = loaded["tokenizer"]
        cls.prompt = list(cls.tokenizer.encode(
            "The quiet archive stores maps and values. Question: what is the key? Answer:"))[:64]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exactness_including_adversarial_and_eos(self):
        report = mtp.exactness_report(self.model, self.prompt, max_new_tokens=12)
        self.assertTrue(report["passed"])
        for case in report["cases"]:
            self.assertTrue(case["tokens_equal"])
            self.assertTrue(case["cache_checks"]["target_cache_equal"])
            self.assertTrue(case["cache_checks"]["improved_shallow_within_1e_6"])
            self.assertTrue(case["shallow_calls_not_increased"])
        adversarial = [case for case in report["cases"]
                       if case["case"] == "adversarial_rejection"][0]
        self.assertTrue(adversarial["rejections_present"])
        self.assertGreater(adversarial["baseline"]["rejected"], 0)
        eos = [case for case in report["cases"]
               if case["case"] == "eos_boundary"][0]
        self.assertTrue(eos["eos_stopped"] or eos["tokens_equal"])

    def test_profile_reports_bottleneck_and_improvement(self):
        report = mtp.profile(self.model, self.tokenizer, max_new_tokens=12,
                             trials=2, seed=101)
        self.assertTrue(report["exact"])
        self.assertIn(report["bottleneck"],
                      set(report["baseline"]["phase_ns"]))
        self.assertIn("shallow", report["role_totals"])
        self.assertIn("target", report["role_totals"])
        total = sum(report["role_totals"].values())
        self.assertGreater(report["role_totals"]["shallow"], 0.35 * total)
        self.assertGreaterEqual(report["improved"]["speedup"], 0.5)
        self.assertEqual(report["device_decoders"]["d0_greedy"]["tokens"],
                         report["baseline"]["tokens"])
        self.assertEqual(report["device_decoders"]["d2_anchored"]["tokens"],
                         report["baseline"]["tokens"])

    def test_reuse_reduces_forwarded_tokens(self):
        prompt = self.prompt
        baseline, target_a, shallow_a, _ = mtp._run_reference(
            self.model, prompt, 12, reuse=False, seed=7)
        improved, target_b, shallow_b, _ = mtp._run_reference(
            self.model, prompt, 12, reuse=True, seed=7)
        self.assertEqual(baseline.tokens, improved.tokens)
        self.assertLessEqual(shallow_b.forwarded_tokens,
                             shallow_a.forwarded_tokens)
        self.assertLessEqual(shallow_b.model_calls, shallow_a.model_calls)


if __name__ == "__main__":
    unittest.main()
