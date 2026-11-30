"""CPU equivalence tests for the opt-in grouped sparse expert dispatch."""
import os
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TOOLS))

import torch

from splot.moe import SparseFFN


def run(model, x, valid, grouped):
    os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "0"
    os.environ["SPLOT_MOE_GROUPED_DISPATCH"] = "1" if grouped else "0"
    try:
        return model(x, valid)
    finally:
        os.environ.pop("SPLOT_MOE_GROUPED_DISPATCH", None)


def relative(left, right):
    denominator = max(float(right.norm()), 1e-12)
    return float((left - right).norm()) / denominator


class GroupedDispatchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = SparseFFN(16, 24, experts=4, topk=2, std=0.02)
        self.x = torch.randn(2, 9, 16)
        self.valid = torch.tensor([[True] * 9, [True] * 7 + [False] * 2])

    def test_logits_routes_and_gradients_match_reference(self):
        reference, reference_route = run(self.model, self.x, self.valid, False)
        candidate, candidate_route = run(self.model, self.x, self.valid, True)
        self.assertTrue(torch.equal(reference_route.indices,
                                    candidate_route.indices))
        self.assertTrue(torch.equal(reference_route.selected,
                                    candidate_route.selected))
        self.assertTrue(torch.equal(reference_route.probabilities,
                                    candidate_route.probabilities))
        self.assertTrue(torch.equal(reference_route.weights,
                                    candidate_route.weights))
        self.assertTrue(torch.allclose(reference, candidate, atol=1e-6, rtol=1e-5))
        reference.square().mean().backward()
        reference_grads = {name: parameter.grad.clone()
                           for name, parameter in self.model.named_parameters()
                           if parameter.grad is not None}
        self.model.zero_grad(set_to_none=True)
        candidate.square().mean().backward()
        candidate_grads = {name: parameter.grad
                           for name, parameter in self.model.named_parameters()
                           if parameter.grad is not None}
        self.assertEqual(set(reference_grads), set(candidate_grads))
        for name, value in reference_grads.items():
            self.assertLessEqual(relative(candidate_grads[name], value), 1e-4,
                                 name)

    def test_ties_preserve_stable_selection(self):
        with torch.no_grad():
            self.model.router.weight.zero_()
        reference, reference_route = run(self.model, self.x, self.valid, False)
        candidate, candidate_route = run(self.model, self.x, self.valid, True)
        self.assertTrue(torch.equal(reference_route.selected,
                                    candidate_route.selected))
        self.assertTrue(torch.equal(reference_route.weights,
                                    candidate_route.weights))
        self.assertTrue(torch.allclose(reference, candidate, atol=1e-6, rtol=1e-5))

    def test_unused_experts_have_no_gradient(self):
        with torch.no_grad():
            self.model.router.weight.zero_()
        _, route = run(self.model, self.x, self.valid, True)
        self.assertTrue(route.selected.max() <= 1)
        candidate, _ = run(self.model, self.x, self.valid, True)
        candidate.square().mean().backward()
        for index, expert in enumerate(self.model.experts):
            has_gradient = any(parameter.grad is not None
                               for parameter in expert.parameters())
            self.assertEqual(has_gradient, index < 2, f"expert {index}")

    def test_invalid_dispatch_combination_rejected(self):
        os.environ["SPLOT_MOE_GROUPED_DISPATCH"] = "1"
        os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "1"
        try:
            with self.assertRaises(ValueError):
                self.model(self.x, self.valid)
        finally:
            os.environ.pop("SPLOT_MOE_GROUPED_DISPATCH", None)
            os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)


if __name__ == "__main__":
    unittest.main()
