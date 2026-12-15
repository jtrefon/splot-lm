"""T0107/002 tiny synthetic-weight SPLOT adapter test (no checkpoint)."""
import unittest

import t0107_splot_adapter as adapter


class T0107SplotAdapterTests(unittest.TestCase):
    def test_tiny_synthetic_weight_adapter(self):
        report = adapter.run_adapter(seed=42, trace_budget=2)
        self.assertTrue(report["all_checks_pass"], report["checks"])
        self.assertFalse(report["checkpoint_loaded"])
        self.assertFalse(report["accelerator_used"])
        self.assertTrue(report["no_performance_claim"])
        self.assertTrue(report["no_learned_quality_claim"])
        self.assertGreaterEqual(
            len(report["shifted_metric"]["full_forward_score"][
                "distinct_byte_lengths"]), 2)
        self.assertLessEqual(
            report["shifted_metric"]["max_abs_diff_full_vs_oracle"], 1e-5)
        self.assertTrue(report["traces"]["stable"][
            "frozen_partition_reproducible"])
        self.assertTrue(report["traces"]["d2"][
            "frozen_partition_reproducible"])


if __name__ == "__main__":
    unittest.main()
