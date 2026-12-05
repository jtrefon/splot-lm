"""T0090 attempt-004 allocation-matched C0 control tests."""
from __future__ import annotations

import copy
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from optimizers import build_optimizer
from splot import DenseConfig, RecurrentConfig, SPLOTLM
from splot.allocation_control import (C0_PARAMETERS, DenseCapacityControl,
                                      SPLOTCapacityLM)
from splot.dense import RMSNorm
from splot.m0_training import (M0Trainer, load_native_checkpoint)
from t0090_common import make_packed_batch
from test_t0090_model import tiny_config


def recurrence(config):
    dense = DenseConfig(**config["dense"])
    return RecurrentConfig(dense=dense, **config["recurrence"])


class AllocationIdentityTests(unittest.TestCase):
    def test_exact_parameter_and_optimizer_identity(self):
        import json
        from pathlib import Path
        config = json.loads((Path(__file__).resolve().parents[1]
                             / "configs/experiments/"
                               "splot-nano-v16384-c0.json").read_text())
        actual = SPLOTCapacityLM(
            recurrence(config), expert_intermediate=config["expert_intermediate"],
            pass_routers=1)
        self.assertEqual(actual.control_parameter_count(), C0_PARAMETERS)
        self.assertEqual(sum(parameter.numel()
                             for parameter in actual.parameters()), 37911269)
        self.assertEqual(actual.control_active_macs_per_token(), 1145709)
        self.assertTrue(all(parameter.requires_grad
                            for parameter in actual.control.parameters()))
        self.assertFalse(hasattr(actual, "memory"))

        model = SPLOTCapacityLM(
            recurrence(config), expert_intermediate=config["expert_intermediate"],
            pass_routers=1)
        _, policy = build_optimizer(model, config["training"])
        groups = policy["partition"]["groups"]
        muon = {entry["name"]: entry["role"]
                for entry in groups["muon"]["entries"]}
        adamw = {entry["name"]: entry["role"]
                 for entry in groups["adamw"]["entries"]}
        for name in ("control.W1.weight", "control.W2.weight",
                     "control.W3.weight"):
            self.assertEqual(muon[name], "capacity_projection")
        for name in ("control.bias1", "control.bias2"):
            self.assertEqual(adamw[name], "capacity_bias")
        for name in ("control.gate_weight", "control.gate_bias"):
            self.assertEqual(adamw[name], "capacity_gate")
        self.assertEqual(groups["frozen"]["count"], 0)
        self.assertEqual(groups["muon"]["numel"] + groups["adamw"]["numel"],
                         37911269)

        router = SPLOTCapacityLM(
            recurrence(config), expert_intermediate=config["expert_intermediate"],
            pass_routers=2)
        self.assertEqual(sum(parameter.numel()
                             for parameter in router.parameters()), 37923557)

    def test_default_common_initialization_and_control_presence(self):
        config = tiny_config()
        config.pop("memory", None)
        config["pass_routers"] = 2
        torch.manual_seed(3)
        i0 = SPLOTLM(recurrence(config),
                     expert_intermediate=config["expert_intermediate"],
                     pass_routers=1)
        torch.manual_seed(3)
        c0 = SPLOTCapacityLM(
            recurrence(config), expert_intermediate=config["expert_intermediate"],
            pass_routers=1)
        left, right = i0.state_dict(), c0.state_dict()
        self.assertFalse(any("control." in key for key in left))
        extras = sorted(set(right) - set(left))
        self.assertTrue(extras)
        self.assertTrue(all(key.startswith("control.") for key in extras))
        self.assertEqual(set(left) - set(right), set())
        for key in left:
            self.assertTrue(torch.equal(left[key], right[key]), key)
        self.assertTrue(all(not key.startswith("memory.")
                            for key in right))


class ControlOracleTests(unittest.TestCase):
    def test_independent_forward_and_gradients(self):
        torch.manual_seed(4)
        config = DenseConfig(vocab_size=64, width=16, layers=8, q_heads=2,
                             kv_heads=1, head_dim=8, intermediate=32,
                             rope_theta=1e6, eps=1e-5, init_std=0.02)
        control = DenseCapacityControl(
            config, hidden1=9, hidden2=7).double()
        x = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
        y = control(x)

        w1 = x @ control.W1.weight.t() + control.bias1
        u = F.silu(w1)
        v = u @ control.W2.weight.t() + control.bias2
        raw = v @ control.W3.weight.t()
        norm = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True)
                                 + config.eps) * control.norm.weight
        gate = torch.sigmoid(
            control.gate_weight * norm.mean(-1, keepdim=True)
            + control.gate_bias)
        expected = gate * norm
        torch.testing.assert_close(y, expected, atol=1e-12, rtol=1e-12)
        parameters = list(control.parameters())
        actual = torch.autograd.grad(y.square().sum(), [x, *parameters],
                                     allow_unused=True, retain_graph=True)
        reference = torch.autograd.grad(expected.square().sum(), [x, *parameters],
                                        allow_unused=True)
        for left, right in zip(actual, reference):
            if left is None:
                self.assertIsNone(right)
            else:
                torch.testing.assert_close(left, right, atol=1e-12,
                                           rtol=1e-12)
        y.square().sum().backward()
        self.assertGreater(control.gate_weight.grad.abs().item(), 0)
        self.assertGreater(control.W1.weight.grad.abs().sum().item(), 0)


class ControlModelTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_config()
        self.config.pop("memory", None)
        torch.manual_seed(5)
        self.model = SPLOTCapacityLM(
            recurrence(self.config),
            expert_intermediate=self.config["expert_intermediate"])
        self.model.eval()
        self.inputs, _ = make_packed_batch(24, 1, vocab=64, seed=5)

    def test_cache_pad_document_and_future(self):
        input_ids, docs, positions, valid = self.inputs
        with torch.no_grad():
            full = self.model(*self.inputs, loops=2, readouts=(2,))
            prefix = self.model(input_ids[:, :-1], docs[:, :-1],
                                positions[:, :-1], valid[:, :-1], loops=2,
                                readouts=(2,), use_cache=True)
            final = self.model(input_ids[:, -1:], docs[:, -1:],
                               positions[:, -1:], valid[:, -1:], loops=2,
                               readouts=(2,), cache=prefix.cache,
                               use_cache=True)
        self.assertLess(float((final.logits[2][:, 0]
                               - full.logits[2][:, -1]).abs().max()), 2e-5)
        mutated = input_ids.clone()
        mutated[:, -1] = (mutated[:, -1] + 1) % 64
        with torch.no_grad():
            left = self.model(input_ids, docs, positions, valid, loops=2,
                              readouts=(2,))
            right = self.model(mutated, docs, positions, valid, loops=2,
                               readouts=(2,))
        self.assertLess(float((left.logits[2][:, :-1]
                               - right.logits[2][:, :-1]).abs().max()), 2e-5)

        padded = [tensor.clone() for tensor in self.inputs]
        padded[0][0, -5:] = 0
        padded[1][0, -5:] = -1
        padded[2][0, -5:] = 0
        padded[3][0, -5:] = False
        with torch.no_grad():
            out = self.model(*padded, loops=2, readouts=(2,))
        self.assertTrue(torch.equal(out.logits[2][0, -5:],
                                    torch.zeros_like(out.logits[2][0, -5:])))

    def test_backward_all_control_parameters_and_r2_compatibility(self):
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        out = self.model(*self.inputs, loops=2, readouts=(1, 2))
        out.logits[2].square().mean().backward()
        for name, parameter in self.model.control.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
        self.model.eval()
        with torch.no_grad():
            shared = self.model(*self.inputs, loops=2, readouts=(1, 2))
        torch.manual_seed(5)
        split = SPLOTCapacityLM(
            recurrence(self.config),
            expert_intermediate=self.config["expert_intermediate"],
            pass_routers=2)
        split.eval()
        with torch.no_grad():
            routed = split(*self.inputs, loops=2, readouts=(1, 2))
        for depth in shared.logits:
            self.assertTrue(torch.equal(shared.logits[depth],
                                        routed.logits[depth]))
        for (_, a), (_, b) in zip(shared.routing, routed.routing):
            self.assertTrue(torch.equal(a.selected, b.selected))
        self.assertEqual(split.pass_routers, 2)

    def test_native_checkpoint_roundtrip_and_fail_closed(self):
        import random
        import tempfile
        config = copy.deepcopy(self.config)
        torch.manual_seed(71)
        model = SPLOTCapacityLM(
            recurrence(config), expert_intermediate=config["expert_intermediate"])
        base, _ = build_optimizer(model, config["training"])
        trainer = M0Trainer(model, base, None, accumulation=2, loops=2)
        batches = [make_packed_batch(24, 1, vocab=64, seed=72),
                   make_packed_batch(24, 1, vocab=64, seed=73)]
        trainer.step(batches)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.pt"
            trainer.save_checkpoint(path, step=1, config=config,
                                    data_cursor={"next_step": 1})
            torch.manual_seed(999)
            random.seed(999)
            other = SPLOTCapacityLM(
                recurrence(config),
                expert_intermediate=config["expert_intermediate"])
            other_base, _ = build_optimizer(other, config["training"])
            other_trainer = M0Trainer(other, other_base, None,
                                      accumulation=2, loops=2)
            payload = load_native_checkpoint(
                path, other, other_base, config=config,
                expected_step=1, expected_cursor={"next_step": 1},
                expected_schedule=None,
                expected_policy=other_trainer.policy(),
                expected_optimizer_identity=other_trainer.optimizer_identity(),
                expected_topology=other_trainer.topology_identity())
            self.assertEqual(payload["step"], 1)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, other.state_dict()[key]),
                                key)
            wrong = copy.deepcopy(config)
            wrong["training"] = dict(wrong["training"], sequence_length=25)
            with self.assertRaises(ValueError):
                load_native_checkpoint(path, other, other_base, config=wrong)

    def test_memory_free_trainer_and_partial_window(self):
        config = copy.deepcopy(self.config)
        torch.manual_seed(7)
        model = SPLOTCapacityLM(
            recurrence(config), expert_intermediate=config["expert_intermediate"])
        base, policy = build_optimizer(model, config["training"])
        trainer = M0Trainer(model, base, None, accumulation=2, loops=2)
        batches = [make_packed_batch(24, 1, vocab=64, seed=8),
                   make_packed_batch(24, 1, vocab=64, seed=9)]
        result = trainer.step(batches)
        self.assertGreater(result.loss, 0)
        self.assertEqual(result.selected_rows, 0)
        self.assertTrue(policy["partition"]["groups"])
        partial = trainer.step([batches[0]], final_window=True)
        self.assertTrue(partial.partial_window)
        self.assertEqual(partial.window_microbatches, 1)
        self.assertEqual(partial.accumulation, 2)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
