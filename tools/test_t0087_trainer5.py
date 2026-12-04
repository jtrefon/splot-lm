"""CPU synthetic-fixture tests for the native ordered-schedule trainer."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import t0087_trainer5 as trainer


def tiny_config():
    return {
        "model_family": "splot",
        "dense": {
            "width": 32, "layers": 8, "q_heads": 2, "kv_heads": 1,
            "head_dim": 8, "intermediate": 32, "vocab_size": 64,
            "eps": 1e-5, "init_std": 0.02, "rope_theta": 10000,
        },
        "expert_intermediate": 16,
        "recurrence": {
            "prelude": 2, "core": 4, "coda": 2, "default_loops": 2,
            "max_loops": 4, "depth_embedding": False,
            "gdn_algorithm": "scan", "injection": "none",
            "injection_strength": 0.1, "residual_scale": "unscaled",
        },
        "training": {
            "mode": "A2", "loops": 2, "depth_weight": 0.25,
            "offset_weight": 0.25, "balance_weight": 0.01,
            "batch_size": 2, "checkpoint_interval": 1,
            "data": "pretraining-stream-v4", "lr": 0.003,
            "precision": "fp32", "seed": 7, "sequence_length": 512,
            "weight_decay": 0.0,
            "optimizer": {"name": "adamw",
                          "adamw": {"lr": 0.003, "betas": [0.9, 0.999],
                                    "eps": 1e-8, "weight_decay": 0.0}},
        },
    }


class NativeTrainerTests(unittest.TestCase):
    def test_synthetic_resume_is_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            result = trainer.resume_equivalence(
                trainer.synthetic_schedule, tiny_config(), updates=2,
                device="cpu", out=directory)
            self.assertTrue(result["passed"], result)
            self.assertTrue(result["model_equal"])
            self.assertTrue(result["cursor_equal"])
            self.assertTrue(result["history_tail_equal"])

    def test_single_run_records_masks_and_no_real_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            run = trainer.run(trainer.synthetic_schedule(), tiny_config(),
                              updates=1, device="cpu", out=directory)
            self.assertEqual(run["training_data"], "synthetic_authored")
            self.assertFalse(run["real_corpus_update"])
            self.assertEqual(run["updates"], 1)
            row = run["history"][0]
            self.assertGreater(row["content_tokens"], 0)
            self.assertGreater(row["ntp_labels"], 0)
            self.assertGreater(row["a2_labels"], 0)
            self.assertEqual(len(row["cursor_sha256"]), 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
