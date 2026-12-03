"""T0088 attempt-002 actual Nano representative checks (bounded CI)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from t0088_common import (build_stable, load_config, make_packed_batch)
from t0088_representative import (cache_transactions, inventory,
                                  packed_forward_backward, _config_with_algorithm,
                                  _stats)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "experiments"
                     / "splot-stable-delta-nano.json")


class RepresentativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_common_initialization_and_inventory(self):
        result = inventory(CONFIG, out=self.out)
        self.assertEqual(result["status"], "passed", result["checks"])
        self.assertEqual(result["parameter_counts"]["baseline_i0"], 36763620)
        self.assertEqual(result["parameter_counts"]["stable_kda_plus"],
                         38078034)
        self.assertEqual(result["parameter_counts"]["candidate_extra"],
                         1314414)
        self.assertEqual(result["common_initialization"]
                         ["value_mismatches"], [])

    def test_packed_forward_backward(self):
        result = packed_forward_backward(CONFIG, length=64, batch=1,
                                         out=self.out)
        self.assertEqual(result["status"], "passed", result["checks"])
        self.assertTrue(result["checks"]["packed_matches_isolated"])
        self.assertTrue(result["checks"]["all_stable_gradients_finite"])

    def test_scan_chunk_forward_parity(self):
        scan = build_stable(_config_with_algorithm(CONFIG, "scan"), seed=21)
        chunk = build_stable(_config_with_algorithm(CONFIG, "chunk64"),
                             seed=21)
        chunk.load_state_dict(scan.state_dict())
        scan.eval()
        chunk.eval()
        inputs, _ = make_packed_batch(65, 1, seed=22,
                                      vocab=CONFIG["dense"]["vocab_size"])
        with torch.no_grad():
            left = scan(*inputs, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2), use_cache=True)
            right = chunk(*inputs, loops=2, readouts=(1, 2),
                          offset2_depths=(1, 2), use_cache=True)
        self.assertLessEqual(_stats(right.logits[2], left.logits[2])
                             ["max_abs"], 2e-4)
        self.assertLessEqual(_stats(right.offset2[2], left.offset2[2])
                             ["max_abs"], 2e-4)

    def test_cache_transactions(self):
        result = cache_transactions(CONFIG, out=self.out)
        self.assertEqual(result["status"], "passed", result["checks"])
        for name in ("continuation_logits", "document_reset",
                     "future_perturbation", "owner_rejected",
                     "algorithm_rejected", "layout_rejected",
                     "dtype_rejected", "device_rejected", "nan_rejected",
                     "stale_position_rejected", "no_partial_mutation",
                     "speculative_rollback", "eos_cache"):
            self.assertTrue(result["checks"][name], name)


if __name__ == "__main__":
    unittest.main()
