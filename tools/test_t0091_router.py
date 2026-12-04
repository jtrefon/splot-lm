"""T0091 independent routing, shared-expert gradient and default parity tests."""
from __future__ import annotations

import unittest
from pathlib import Path

import torch

from optimizers import build_optimizer
from splot import DenseConfig, RecurrentConfig, SPLOTLM
from splot.moe import SparseFFN
from splot.splot_memory import SPLOTMemoryLM
from t0091_common import (build_baseline, build_m0, load_config,
                          make_bilingual_packed_batch, memory_config)
from t0091_oracle import (reference_forward, route_oracle, untied_weights)
from test_t0090_model import tiny_config


def tie_weights(module):
    with torch.no_grad():
        module.router.weight.zero_()
        if module.pass_router is not None:
            module.pass_router.weight.zero_()


class RouterOracleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.module = SparseFFN(6, 10, experts=8, topk=2, std=0.02).double()
        self.module.enable_pass_router()
        with torch.no_grad():
            # Deliberately distinct routers so pass 2 is not a clone here.
            self.module.pass_router.weight.copy_(
                torch.randn_like(self.module.pass_router.weight))
        self.x = torch.randn(2, 5, 6, dtype=torch.float64,
                             requires_grad=True)
        self.valid = torch.tensor([[True, True, False, True, True],
                                   [True, False, True, True, True]])

    def _gradients(self, loss, parameters):
        values = torch.autograd.grad(loss, parameters, allow_unused=True,
                                     retain_graph=False)
        return values

    def test_route_logits_probabilities_ties_and_no_token_drop(self):
        for pass_id in (1, 2):
            y, route = self.module(self.x, self.valid, pass_id=pass_id)
            oracle = route_oracle(
                self.x[self.valid],
                self.module.router.weight if pass_id == 1
                else self.module.pass_router.weight, 2)
            self.assertTrue(torch.equal(route.selected, oracle["selected"]))
            torch.testing.assert_close(route.probabilities,
                                       oracle["probabilities"], atol=1e-15,
                                       rtol=1e-15)
            torch.testing.assert_close(route.weights, oracle["weights"],
                                       atol=1e-15, rtol=1e-15)
            self.assertEqual(route.indices.tolist(),
                             self.valid.reshape(-1).nonzero().flatten().tolist())
            self.assertEqual(route.selected.shape,
                             (int(self.valid.sum()), 2))
            torch.testing.assert_close(
                route.weights.sum(-1),
                torch.ones(int(self.valid.sum()), dtype=torch.float64),
                atol=1e-15, rtol=1e-15)
            self.assertTrue(torch.equal(y[~self.valid],
                                        torch.zeros_like(y[~self.valid])))
        tie_module = SparseFFN(6, 10, experts=8, topk=2, std=0.02).double()
        tie_module.enable_pass_router()
        tie_weights(tie_module)
        for pass_id in (1, 2):
            _, route = tie_module(self.x.detach(), self.valid,
                                  pass_id=pass_id)
            self.assertEqual(route.selected.tolist(),
                             [[0, 1]] * int(self.valid.sum()))

    def test_independent_outputs_and_gradients_both_passes(self):
        weights = untied_weights(self.module)
        y1, route1 = self.module(self.x, self.valid, pass_id=1)
        y2, route2 = self.module(self.x, self.valid, pass_id=2)
        r1, ref_route1 = reference_forward(self.x, self.valid, weights,
                                           pass_id=1)
        r2, ref_route2 = reference_forward(self.x, self.valid, weights,
                                           pass_id=2)
        torch.testing.assert_close(y1, r1, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(y2, r2, atol=1e-12, rtol=1e-12)
        self.assertTrue(torch.equal(route1.selected, ref_route1["selected"]))
        self.assertTrue(torch.equal(route2.selected, ref_route2["selected"]))
        self.assertFalse(torch.equal(route1.selected, route2.selected))

        loss = (y1.square().sum() + 2.0 * y2.square().sum())
        ref_loss = (r1.square().sum() + 2.0 * r2.square().sum())
        parameters = [self.module.router.weight,
                      self.module.pass_router.weight]
        shared = ((self.module.shared.gate.weight,
                   self.module.shared.up.weight,
                   self.module.shared.down.weight))
        parameters.extend(shared)
        for expert in self.module.experts:
            parameters.extend((expert.gate.weight, expert.up.weight,
                               expert.down.weight))
        ref_parameters = [weights.router, weights.pass_router]
        ref_parameters.extend(weights.shared)
        for expert in weights.experts:
            ref_parameters.extend(expert)
        actual = self._gradients(loss, parameters)
        expected = self._gradients(ref_loss, ref_parameters)
        for index, (left, right) in enumerate(zip(actual, expected)):
            if left is None:
                self.assertIsNone(right, index)
            else:
                self.assertIsNotNone(right, index)
                torch.testing.assert_close(left, right, atol=1e-12,
                                           rtol=1e-12)

    def test_shared_expert_gradient_sum_and_absent_experts(self):
        weights = untied_weights(self.module)
        y1, _ = self.module(self.x, self.valid, pass_id=1)
        y2, _ = self.module(self.x, self.valid, pass_id=2)
        joint = y1.square().sum() + y2.square().sum()
        parameters = [self.module.shared.gate.weight,
                      self.module.shared.up.weight,
                      self.module.shared.down.weight]
        joint_grads = self._gradients(joint, parameters)
        separate = []
        for pass_id in (1, 2):
            module = SparseFFN(6, 10, experts=8, topk=2, std=0.02).double()
            module.enable_pass_router()
            module.load_state_dict(self.module.state_dict())
            y, _ = module(self.x, self.valid, pass_id=pass_id)
            module_parameters = [module.shared.gate.weight,
                                 module.shared.up.weight,
                                 module.shared.down.weight]
            separate.append(self._gradients(y.square().sum(),
                                            module_parameters))
        for index, value in enumerate(joint_grads):
            torch.testing.assert_close(
                value, separate[0][index] + separate[1][index],
                atol=1e-12, rtol=1e-12)
        # A stable all-zero router selects experts 0 and 1 only.
        tie_weights(self.module)
        y, route = self.module(self.x, self.valid, pass_id=2)
        y.square().sum().backward()
        self.assertTrue(set(route.selected.flatten().tolist()) <= {0, 1})
        for index, expert in enumerate(self.module.experts):
            if index > 1:
                self.assertIsNone(expert.gate.weight.grad, index)
        self.assertIsNotNone(self.module.shared.gate.weight.grad)
        self.assertIsNotNone(self.module.pass_router.weight.grad)


class ModelParityTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_config()
        self.config["pass_routers"] = 2
        self.config["memory"] = {"enabled": False}
        self.inputs, _ = make_bilingual_packed_batch(
            24, 1, vocab=64, seed=4)

    def test_common_initialization_and_clone_parity(self):
        shared = build_m0(self.config, seed=7, pass_routers=1, memory=False)
        candidate = build_m0(self.config, seed=7, pass_routers=2,
                             memory=False)
        left = shared.state_dict()
        right = candidate.state_dict()
        self.assertFalse(any("pass_router" in key for key in left))
        extras = sorted(set(right) - set(left))
        self.assertEqual(extras, [f"core.{index}.moe.pass_router.weight"
                                  for index in range(4)])
        self.assertEqual(set(left) - set(right), set())
        for key in left:
            self.assertTrue(torch.equal(left[key], right[key]), key)
        for index, block in enumerate(candidate.core):
            self.assertTrue(torch.equal(block.moe.router.weight,
                                        block.moe.pass_router.weight), index)
        shared.eval()
        candidate.eval()
        with torch.no_grad():
            for loops in (1, 2):
                a = shared(*self.inputs, loops=loops,
                           readouts=tuple(range(1, loops + 1)))
                b = candidate(*self.inputs, loops=loops,
                              readouts=tuple(range(1, loops + 1)))
                for depth in a.logits:
                    self.assertTrue(torch.equal(a.logits[depth],
                                                b.logits[depth]), depth)
                self.assertEqual(len(a.routing), len(b.routing))
                for (ka, ra), (kb, rb) in zip(a.routing, b.routing):
                    self.assertEqual(ka, kb)
                    self.assertTrue(torch.equal(ra.probabilities,
                                                rb.probabilities))
                    self.assertTrue(torch.equal(ra.selected, rb.selected))
                    self.assertTrue(torch.equal(ra.weights, rb.weights))

    def test_forced_divergence_keeps_r1_and_changes_r2(self):
        candidate = build_m0(self.config, seed=8, pass_routers=2,
                             memory=False)
        candidate.eval()
        with torch.no_grad():
            base = candidate(*self.inputs, loops=2, readouts=(1, 2))
            for block in candidate.core:
                block.moe.pass_router.weight.add_(
                    torch.randn_like(block.moe.pass_router.weight))
            changed = candidate(*self.inputs, loops=2, readouts=(1, 2))
        base_routes = dict(base.routing)
        changed_routes = dict(changed.routing)
        changed_r2 = 0
        for key in base_routes:
            if key[0] != "C":
                continue
            left = base_routes[key]
            right = changed_routes[key]
            if key[1] == 1:
                self.assertTrue(torch.equal(left.selected, right.selected),
                                key)
                self.assertTrue(torch.equal(left.probabilities,
                                            right.probabilities), key)
            else:
                changed_r2 += int(not torch.equal(left.selected,
                                                  right.selected))
        self.assertGreater(changed_r2, 0)
        self.assertTrue(torch.equal(base.logits[1], changed.logits[1]))
        self.assertFalse(torch.equal(base.logits[2], changed.logits[2]))

    def test_r1_only_uses_first_router_and_r3_r4_are_rejected(self):
        config = tiny_config()
        config["pass_routers"] = 2
        model = build_baseline(config, seed=9, pass_routers=2)
        model.eval()
        with torch.no_grad():
            out = model(*self.inputs, loops=1, readouts=(1,))
        for key, _ in out.routing:
            self.assertEqual(key[1], 1)
        model.train()
        objective = model(*self.inputs, loops=1, readouts=(1,))
        objective.logits[1].square().sum().backward()
        for block in model.core:
            self.assertIsNotNone(block.moe.router.weight.grad)
            self.assertIsNone(block.moe.pass_router.weight.grad)
        for loops in (3, 4):
            with self.assertRaises(ValueError):
                model(*self.inputs, loops=loops,
                      readouts=tuple(range(1, loops + 1)))
        with self.assertRaises(ValueError):
            SPLOTLM(RecurrentConfig(dense=DenseConfig(**config["dense"]),
                                    **config["recurrence"]),
                    expert_intermediate=config["expert_intermediate"],
                    pass_routers=3)
        shared = SparseFFN(6, 10, experts=8, topk=2, std=0.02)
        with self.assertRaises(ValueError):
            shared(torch.randn(1, 4, 6), torch.ones(1, 4, dtype=torch.bool),
                   pass_id=2)

    def test_dtype_autocast_and_no_router_alias(self):
        module = SparseFFN(8, 12, experts=8, topk=2, std=0.02).float()
        module.enable_pass_router()
        self.assertNotEqual(module.router.weight.data_ptr(),
                            module.pass_router.weight.data_ptr())
        original = module.router.weight.detach().clone()
        with torch.no_grad():
            module.pass_router.weight.add_(1.0)
        self.assertTrue(torch.equal(module.router.weight, original))
        x = torch.randn(1, 4, 8)
        valid = torch.ones(1, 4, dtype=torch.bool)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y, route = module(x, valid, pass_id=2)
        self.assertEqual(route.probabilities.dtype, torch.float32)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(route.selected.shape, (4, 2))

    def test_actual_parameter_and_optimizer_partition_identity(self):
        config = load_config(Path(__file__).resolve().parents[1]
                             / "configs/experiments/"
                               "splot-nano-v16384-m0-router.json")
        dense = DenseConfig(**config["dense"])
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        with torch.device("meta"):
            i0 = SPLOTLM(recurrence,
                         expert_intermediate=config["expert_intermediate"])
            i0r = SPLOTLM(recurrence,
                          expert_intermediate=config["expert_intermediate"],
                          pass_routers=2)
            m0 = SPLOTMemoryLM(
                recurrence, expert_intermediate=config["expert_intermediate"],
                memory_config=memory_config(config), pass_routers=1)
            m0r = SPLOTMemoryLM(
                recurrence, expert_intermediate=config["expert_intermediate"],
                memory_config=memory_config(config), pass_routers=2)
        self.assertEqual(sum(p.numel() for p in i0.parameters()), 36763620)
        self.assertEqual(sum(p.numel() for p in i0r.parameters()), 36775908)
        self.assertEqual(sum(p.numel() for p in m0.parameters()), 37911269)
        self.assertEqual(sum(p.numel() for p in m0r.parameters()), 37923557)
        model = build_baseline(config, seed=0, pass_routers=2)
        _, policy = build_optimizer(model, config["training"])
        entries = policy["partition"]["groups"]["adamw"]["entries"]
        pass_entries = [entry for entry in entries
                        if entry["name"].endswith(".moe.pass_router.weight")]
        self.assertEqual(len(pass_entries), 4)
        self.assertTrue(all(entry["role"] == "moe_pass_router"
                            for entry in pass_entries))
        self.assertEqual(policy["partition"]["groups"]["frozen"]["count"], 0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
