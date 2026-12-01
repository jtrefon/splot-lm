"""Tiny pure-Python tests for the T0063 MTP plan/oracle. No torch or model."""
import unittest

from t0063_mtp import (BenchmarkPlan, MTPPlanError, SYSTEMS, acceptance,
                       build_run_template, dummy_benchmark_plan, run_plan,
                       synthetic_run, tokens_per_second, validate_observation)


class PlanTests(unittest.TestCase):
    def test_valid_plan_and_template_pin_identity(self):
        plan = dummy_benchmark_plan()
        plan.validate()
        argv = build_run_template(plan)
        self.assertIn(plan.checkpoint_sha256, argv)
        self.assertIn("heldout-9", argv)
        self.assertNotIn("test", " ".join(argv).lower())

    def test_plan_rejects_panel_hashes_repetitions_test_split(self):
        for bad in ({"panel_domains": 7}, {"repetitions": 2}, {"warmup": 0},
                    {"contexts": (256,)}, {"no_test_split": False},
                    {"checkpoint_sha256": "short"}, {"prompt_hashes": ()}):
            with self.assertRaises(Exception):
                dummy_benchmark_plan(**bad).validate()

    def test_observation_accounting(self):
        obs = synthetic_run("D1", [1, 2], 8)
        validate_observation(obs)
        bad = dict(obs)
        bad["committed"] += 1
        with self.assertRaises(Exception):
            validate_observation(bad)
        bad = dict(obs)
        bad["decode_s"] = float("nan")
        with self.assertRaises(Exception):
            validate_observation(bad)


class OracleTests(unittest.TestCase):
    def test_greedy_d1_d2_equal_d0_and_caches(self):
        for prompt in ([1, 2, 3], [3, 3, 2], [1, 1, 1]):
            d0 = synthetic_run("D0", prompt, 12)
            for strategy in ("D1", "D2"):
                obs = synthetic_run(strategy, prompt, 12)
                self.assertEqual(obs["tokens"], d0["tokens"], (prompt, strategy))
                self.assertEqual(obs["target_cache_length"],
                                 len(prompt) + obs["committed"])
                self.assertEqual(obs["target_cache_length"],
                                 obs["shallow_cache_length"])
                self.assertIsNotNone(acceptance(obs))
                self.assertGreater(tokens_per_second(obs), 0)
                self.assertGreater(obs["prompt_bytes"], 0)
                self.assertGreaterEqual(obs["output_bytes"], 0)

    def test_rejection_triggers_correction_and_rollback(self):
        obs = synthetic_run("D1", [1, 2], 8)
        self.assertGreater(obs["rejected"], 0)
        self.assertGreater(obs["correction"], 0)
        self.assertGreater(obs["target_cache_rollbacks"], 0)
        self.assertGreater(obs["shallow_cache_rollbacks"], 0)
        self.assertEqual(obs["committed"], obs["accepted"] + obs["correction"] + obs["bonus"])

    def test_zero_budget_and_fake_clock(self):
        obs = synthetic_run("D2", [1, 2], 0, clock=lambda: 0.0)
        self.assertEqual(obs["committed"], 0)
        self.assertEqual(obs["decode_s"], 0.0)

    def test_run_plan_rotates_and_summarizes(self):
        plan = dummy_benchmark_plan(contexts=(128,), max_wall_s=60.0)
        def runner(system, context, repetition):
            obs = synthetic_run(system, [1, 2, 3], 6, context=context,
                                repetition=repetition)
            if repetition == 0:
                return {**obs, "warmup": True}
            return obs
        result = run_plan(plan, runner)
        self.assertEqual(len(result["observations"]), 3 * 3)
        self.assertEqual(set(result["summary"]), set(SYSTEMS))
        self.assertTrue(all(v["runs"] == 3 for v in result["summary"].values()))


if __name__ == "__main__":
    unittest.main()
