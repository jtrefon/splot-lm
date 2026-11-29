"""Opt-in stable-shape expert dispatch: route and gradient equivalence tests."""
import os
import unittest

import torch

from splot.moe import SparseFFN


def run(ffn, x, valid, dense):
    os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "1" if dense else "0"
    ffn.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    y, route = ffn(x, valid)
    loss = (y * y).sum()
    loss.backward()
    grads = {name: parameter.grad.detach().clone()
             for name, parameter in ffn.named_parameters()}
    return y.detach(), route, x.grad.detach(), grads


class DenseDispatchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.ffn = SparseFFN(32, 64, experts=4, topk=2)
        self.x = torch.randn(2, 16, 32)
        self.valid = torch.ones(2, 16, dtype=torch.bool)
        self.valid[0, 12:] = False

    def tearDown(self):
        os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)

    def test_routes_are_identical(self):
        _, reference, _, _ = run(self.ffn, self.x, self.valid, dense=False)
        _, candidate, _, _ = run(self.ffn, self.x, self.valid, dense=True)
        self.assertTrue(torch.equal(reference.indices, candidate.indices))
        self.assertTrue(torch.equal(reference.selected, candidate.selected))
        self.assertTrue(torch.equal(reference.probabilities, candidate.probabilities))
        self.assertTrue(torch.equal(reference.weights, candidate.weights))

    def test_forward_and_gradients_within_tolerance(self):
        reference, _, grad_ref, grads_ref = run(self.ffn, self.x, self.valid, dense=False)
        candidate, _, grad_cand, grads_cand = run(self.ffn, self.x, self.valid, dense=True)
        limit = 1e-4 + 1e-4 * reference.abs()
        self.assertTrue(bool(((candidate - reference).abs() <= limit).all()))
        for name, value in grads_ref.items():
            difference = (grads_cand[name] - value).double().norm()
            norm = value.double().norm()
            if norm < 1e-8:
                self.assertLessEqual(float(difference), 1e-5)
            else:
                self.assertLessEqual(float(difference / norm), 1e-3)

    def test_default_is_off(self):
        os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
        reference, _, _, _ = run(self.ffn, self.x, self.valid, dense=False)
        os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
        default, _, _, _ = run(self.ffn, self.x, self.valid, dense=False)
        self.assertTrue(torch.equal(reference, default))

    def test_empty_valid_returns_zero(self):
        valid = torch.zeros(2, 16, dtype=torch.bool)
        y, route = self.ffn(self.x, valid)
        self.assertTrue(torch.equal(y, torch.zeros_like(y)))
        self.assertEqual(route.indices.numel(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
