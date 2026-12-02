"""T0088 corrected reference tests: decay, strong decay, endpoints, gradients."""
from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from splot import DenseConfig
from splot.stable_delta import (kda_plus_chunk64, kda_plus_scan, safe_sqrt,
                                kda_plus_step)
from splot.stable_delta_lm import StableDeltaMixer


def _strong_case(seed=0, t=130, h=2, dk=4, dv=3, scale=-100.0):
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(t, h, dk, generator=generator, dtype=torch.float64)
    k = torch.randn(t, h, dk, generator=generator, dtype=torch.float64)
    k = k / torch.linalg.vector_norm(k, dim=-1, keepdim=True)
    v = torch.randn(t, h, dv, generator=generator, dtype=torch.float64)
    b = torch.rand(t, h, dk, generator=generator, dtype=torch.float64)
    w = torch.rand(t, h, dv, generator=generator, dtype=torch.float64)
    b[0, 0, 0] = 0.0
    b[0, 0, 1] = 1.0
    w[0, 0, 0] = 0.0
    w[0, 0, 1] = 1.0
    g = torch.full((t, h, dk), scale, dtype=torch.float64)
    state = torch.randn(h, dk, dv, generator=generator, dtype=torch.float64)
    return q, k, v, g, b, w, state


class CorrectedReferenceTests(unittest.TestCase):
    def test_decay_projection_has_exp_and_independent_fp64(self):
        c = DenseConfig(vocab_size=64, width=16, layers=8, q_heads=2,
                        kv_heads=1, head_dim=8, intermediate=32)
        mixer = StableDeltaMixer(c, algorithm="scan").double()
        generator = torch.Generator().manual_seed(4)
        x = torch.randn(6, c.width, generator=generator,
                        dtype=torch.float64)
        for value in (-2.0, 0.0, 2.0):
            with torch.no_grad():
                mixer.log_A.fill_(value)
                actual = mixer.decay_log(x)
                manual = -torch.exp(mixer.log_A)[None, :, None] * F.softplus(
                    mixer.f(x).reshape(6, mixer.heads, mixer.dim)
                    + mixer.dt_bias[None, :, :])
            self.assertTrue(torch.allclose(actual, manual, atol=1e-12,
                                           rtol=1e-12))
            self.assertTrue(torch.isfinite(actual).all())
            self.assertTrue((actual <= 0).all())
        mixer.f.weight.grad = None
        mixer.log_A.grad = None
        mixer.dt_bias.grad = None
        mixer.decay_log(x).square().mean().backward()
        for gradient in (mixer.f.weight.grad, mixer.log_A.grad,
                         mixer.dt_bias.grad):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())

    def test_safe_sqrt_endpoint_gradients(self):
        x = torch.tensor([0.0, 1.0, 1e-12, 0.5], dtype=torch.float64,
                         requires_grad=True)
        y = safe_sqrt(x)
        self.assertTrue(torch.isfinite(y).all())
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(float(x.grad[0]), 0.0)
        self.assertEqual(float(x.grad[1]), 0.5)

    def test_strong_decay_scan_chunk_parity(self):
        for scale in (0.0, -1e-9, -50.0, -100.0):
            q, k, v, g, b, w, state = _strong_case(scale=scale)
            for residual in (True, False):
                out_scan, state_scan = kda_plus_scan(
                    q, k, v, g, b, w, state, residual=residual)
                out_chunk, state_chunk = kda_plus_chunk64(
                    q, k, v, g, b, w, state, residual=residual)
                self.assertTrue(torch.isfinite(out_chunk).all())
                self.assertTrue(torch.isfinite(state_chunk).all())
                self.assertLess(float((out_scan - out_chunk).abs().max()),
                                1e-9)
                self.assertLess(float((state_scan - state_chunk).abs().max()),
                                1e-9)

    def test_strong_decay_gradients_scan_chunk(self):
        q, k, v, g, b, w, state = _strong_case(t=64, scale=-100.0)
        tensors = [x.clone().requires_grad_(True) for x in
                   (q, k, v, g, b, w, state)]

        def run(kind):
            qv, kv, vv, gv, bv, wv, sv = tensors
            if kind == "scan":
                out, final = kda_plus_scan(qv, kv, vv, gv, bv, wv, sv)
            else:
                out, final = kda_plus_chunk64(qv, kv, vv, gv, bv, wv, sv)
            return out.square().mean() + final.square().mean()

        scan_grads = torch.autograd.grad(run("scan"), tensors)
        chunk_grads = torch.autograd.grad(run("chunk"), tensors)
        for left, right in zip(scan_grads, chunk_grads):
            self.assertTrue(torch.isfinite(left).all())
            self.assertTrue(torch.isfinite(right).all())
            self.assertLess(float((left - right).abs().max()), 1e-8)

    def test_safe_residual_at_exact_boundary(self):
        q, k, v, g, b, w, state = _strong_case(t=2, scale=0.0)
        out, final = kda_plus_step(q[0], k[0], v[0], g[0], b[0], w[0],
                                   state, residual=True)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(final).all())


if __name__ == "__main__":
    unittest.main()
