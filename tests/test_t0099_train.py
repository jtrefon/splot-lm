"""T0099 trainer geometry, learning-rate and exact-checkpointing tests."""
import json
import unittest
from pathlib import Path

import torch

import t0092_common as t92
import t0099_train as tr
from experiment import parameter_digest, seed_all

CONFIG = json.loads(
    (Path(__file__).resolve().parents[1]
     / "configs/experiments/splot-t0099-nano-r2-i0-v16k.json").read_text())


class GeometryTests(unittest.TestCase):
    def test_model_digest_matches_reference_builder(self):
        config = tr.stage_config({"length": 512})
        seed_all(42)
        reference, _, _ = t92.build_model(config, "cpu")
        seed_all(42)
        model, family, _ = tr.build_model(config, "cpu")
        self.assertEqual(family, "splot")
        self.assertEqual(parameter_digest(reference), parameter_digest(model))
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         36_763_620)

    def test_stage_config_keeps_architecture(self):
        first = tr.stage_config({"length": 512})
        last = tr.stage_config({"length": 4096})
        self.assertEqual(first["dense"], last["dense"])
        self.assertEqual(first["recurrence"], last["recurrence"])
        self.assertEqual(first["training"]["mode"], "A2")
        self.assertEqual(first["training"]["loops"], 2)
        self.assertEqual(first["training"]["precision"], "fp32")
        self.assertEqual(last["training"]["sequence_length"], 4096)

    def test_geometry_is_declared(self):
        for length, (micro, accum) in tr.GEOMETRY.items():
            self.assertEqual(micro, 1)
            self.assertEqual(accum, 16)
            self.assertEqual(micro * accum * length, 16 * length)
        self.assertEqual(tr.CHECKPOINT_POLICY[512], "none")
        self.assertEqual(tr.CHECKPOINT_POLICY[1024], "none")
        self.assertEqual(tr.CHECKPOINT_POLICY[2048], "full")

    def test_lr_policy(self):
        self.assertAlmostEqual(tr.lr_at(0), tr.PEAK_LR / tr.WARMUP_TOKENS)
        self.assertAlmostEqual(tr.lr_at(tr.WARMUP_TOKENS),
                               tr.PEAK_LR)
        midpoint = tr.lr_at(tr.WARMUP_TOKENS
                            + (1_000_000_000 - tr.WARMUP_TOKENS) // 2)
        self.assertLess(midpoint, tr.PEAK_LR)
        self.assertGreater(midpoint,
                           tr.PEAK_LR * tr.FINAL_LR_FRACTION)
        self.assertAlmostEqual(tr.lr_at(1_000_000_000),
                               tr.PEAK_LR * tr.FINAL_LR_FRACTION)


class CheckpointingExactnessTests(unittest.TestCase):
    def test_checkpointed_forward_backward_is_exact(self):
        config = tr.stage_config({"length": 512})
        for mode in ("selective", "full"):
            self._check_mode(config, mode)

    def _check_mode(self, config, mode):
        seed_all(42)
        base, _, _ = t92.build_model(config, "cpu")
        seed_all(42)
        wrapped, _, _ = tr.build_model(config, "cpu",
                                       activation_checkpointing=mode)
        batch, length = 1, 32
        generator = torch.Generator().manual_seed(9)
        ids = torch.randint(8, 16384, (batch, length), generator=generator)
        labels = {
            1: torch.cat((ids[:, 1:],
                          torch.full((batch, 1), 2)), dim=1),
            2: torch.cat((ids[:, 2:],
                          torch.full((batch, 2), -100)), dim=1),
        }
        inputs = (ids, torch.zeros_like(ids),
                  torch.arange(length)[None, :].expand(batch, -1),
                  torch.ones_like(ids, dtype=torch.bool))
        base_objective = t92.build_optimizer_and_objective(base, config)[2]
        wrapped_objective = t92.build_optimizer_and_objective(
            wrapped, config)[2]
        base_out = base_objective(base, inputs, labels)
        wrapped_out = wrapped_objective(wrapped, inputs, labels)
        self.assertEqual(float(base_out.total.detach()),
                         float(wrapped_out.total.detach()))
        base_out.total.backward()
        wrapped_out.total.backward()
        for (name, left), (other, right) in zip(
                base.named_parameters(), wrapped.named_parameters()):
            self.assertEqual(name, other)
            if left.grad is None:
                self.assertIsNone(right.grad)
                continue
            self.assertTrue(torch.equal(left.grad, right.grad), name)


if __name__ == "__main__":
    unittest.main()
