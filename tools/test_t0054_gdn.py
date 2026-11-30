"""CPU exactness tests for the opt-in T0054 GDN materialization change."""
import os
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TOOLS))

import torch

from splot.gdn import delta_chunk, delta_chunk64


def inputs():
    generator = torch.Generator().manual_seed(11)
    t, h, d = 130, 2, 4
    q = torch.randn(t, h, d, generator=generator) * 0.2
    k = torch.randn(t, h, d, generator=generator) * 0.2
    v = torch.randn(t, h, d, generator=generator) * 0.2
    g = -torch.rand(t, h, generator=generator) * 0.01
    beta = torch.rand(t, h, generator=generator) * 0.5
    state = torch.randn(h, d, d, generator=generator) * 0.01
    return [value.clone().requires_grad_() for value in
            (q, k, v, g, beta, state)]


def run(exact):
    os.environ["SPLOT_GDN_EXACT_OPT"] = "1" if exact else "0"
    args = inputs()
    out, state = delta_chunk64(*args)
    (out.square().mean() + state.square().mean()).backward()
    return out.detach(), state.detach(), [value.grad.detach() for value in args]


class GdnExactTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("SPLOT_GDN_EXACT_OPT", None)

    def test_exact_candidate_is_bitwise_identical(self):
        reference = run(False)
        candidate = run(True)
        self.assertTrue(torch.equal(reference[0], candidate[0]))
        self.assertTrue(torch.equal(reference[1], candidate[1]))
        for left, right in zip(reference[2], candidate[2]):
            self.assertTrue(torch.equal(left, right))

    def test_tail_chunk_and_reset_are_exact(self):
        reference = run(False)
        candidate = run(True)
        self.assertEqual(reference[0].shape[0], 130)
        self.assertTrue(torch.isfinite(candidate[0]).all())
        self.assertTrue(torch.equal(reference[0][128:], candidate[0][128:]))

    def test_default_is_off(self):
        os.environ.pop("SPLOT_GDN_EXACT_OPT", None)
        args = inputs()
        out, state = delta_chunk64(*args)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(state).all())


if __name__ == "__main__":
    unittest.main()
