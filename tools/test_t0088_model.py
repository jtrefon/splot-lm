"""T0088 actual Nano, native Muon/AdamW and packed A2 tests."""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import torch

from optimizers import build_optimizer, optimizer_state_inventory
from t0080_common import TINY_CONFIG, build_stable as build_tiny
from t0088_common import (build_baseline, build_stable, load_config,
                          optimizer_digest, train_step)


def _batch(length=8, batch=2, vocab=16384, seed=11):
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(8, vocab, (batch, length),
                              generator=generator)
    document_ids = torch.zeros((batch, length), dtype=torch.long)
    document_ids[:, length // 2:] = 1
    positions = torch.cat((torch.arange(length // 2),
                           torch.arange(length - length // 2))).unsqueeze(0)
    positions = positions.repeat(batch, 1)
    valid = torch.ones((batch, length), dtype=torch.bool)
    labels = {1: torch.roll(input_ids, -1, dims=1),
              2: torch.roll(input_ids, -2, dims=1)}
    labels[1][:, -1] = -100
    labels[2][:, -1:] = -100
    return input_ids, document_ids, positions, valid, labels


class ActualNanoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(
            Path(__file__).resolve().parents[1]
            / "configs" / "experiments" / "splot-stable-delta-nano.json")
        cls.config["training"]["sequence_length"] = 8
        cls.config["training"]["batch_size"] = 2
        cls.baseline = build_baseline(cls.config, seed=0)
        cls.stable = build_stable(cls.config, seed=0)

    def test_actual_nano_parameter_inventory(self):
        base = sum(parameter.numel() for parameter in
                   self.baseline.parameters())
        stable = sum(parameter.numel() for parameter in
                     self.stable.parameters())
        self.assertEqual(base, 36763620)
        self.assertEqual(stable, 38078034)
        self.assertGreater(stable, base)

    def test_packed_b2_actual_forward_and_offsets(self):
        input_ids, document_ids, positions, valid, _ = _batch()
        with torch.no_grad():
            out = self.stable(input_ids, document_ids, positions, valid,
                              loops=2, readouts=(1, 2), offset2_depths=(1, 2))
        self.assertEqual(out.logits[1].shape, (2, 8, 16384))
        self.assertEqual(out.logits[2].shape, (2, 8, 16384))
        self.assertEqual(out.offset2[1].shape, (2, 8, 16384))
        self.assertEqual(out.offset2[2].shape, (2, 8, 16384))
        self.assertTrue(torch.isfinite(out.logits[2]).all())
        self.assertTrue(torch.isfinite(out.balance_loss))
        self.assertTrue(out.routing)

    def test_native_muon_partition_and_update(self):
        model = build_tiny(TINY_CONFIG, seed=0)
        training = dict(TINY_CONFIG["training"])
        training["weight_decay"] = 0.0
        training["optimizer"] = {
            "name": "muon", "muon": {"lr": 0.003},
            "adamw": {"lr": 0.003}}
        optimizer, policy = build_optimizer(model, training)
        self.assertEqual(policy["name"], "muon")
        entries = {entry["name"]: dict(entry, group=group)
                   for group in ("muon", "adamw") for entry in
                   policy["partition"]["groups"][group]["entries"]}
        for name in ("core.0.attn.f.weight", "core.0.attn.b_gate.weight",
                     "core.0.attn.w_gate.weight", "core.0.attn.q.weight"):
            self.assertEqual(entries[name]["group"], "muon", name)
        for name in ("core.0.attn.log_A", "core.0.attn.dt_bias",
                     "core.0.attn.conv"):
            self.assertEqual(entries[name]["group"], "adamw", name)
        before = {name: value.detach().clone() for name, value in
                  model.named_parameters()}
        train_step(model, optimizer, 0, TINY_CONFIG, seed=0)
        changed = [name for name, value in model.named_parameters()
                   if not torch.equal(before[name], value.detach())]
        for name in ("core.0.attn.f.weight", "core.0.attn.b_gate.weight",
                     "core.0.attn.w_gate.weight", "core.0.attn.q.weight",
                     "core.0.attn.log_A", "core.0.attn.dt_bias",
                     "core.0.attn.conv"):
            self.assertIn(name, changed)
        inventory = optimizer_state_inventory(optimizer)
        self.assertTrue(inventory["total"]["finite"])
        self.assertGreater(inventory["total"]["bytes"], 0)

    def test_actual_nano_native_a2_step(self):
        config = copy.deepcopy(self.config)
        config["training"]["sequence_length"] = 4
        config["training"]["batch_size"] = 1
        model = build_stable(config, seed=0)
        optimizer, policy = build_optimizer(model, config["training"])
        before = optimizer_digest(optimizer)
        row = train_step(model, optimizer, 0, config, seed=0)
        self.assertTrue(torch.isfinite(torch.tensor(row["loss"])))
        self.assertNotEqual(before, optimizer_digest(optimizer))
        inventory = optimizer_state_inventory(optimizer)
        self.assertTrue(inventory["total"]["finite"])
        self.assertGreater(inventory["total"]["bytes"], 0)
        self.assertEqual(policy["name"], "muon")


if __name__ == "__main__":
    unittest.main()
