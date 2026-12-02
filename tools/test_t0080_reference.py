"""T0080 reference tests: hand oracles, reductions, chunk and gradients."""
from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from splot.gdn import delta_scan
from splot.stable_delta import (StableDeltaError, gdn2_erase, gdn2_scan,
                                gdn2_step, kda_plus_chunk64,
                                kda_plus_erase, kda_plus_scan,
                                kda_plus_step, operator_norm,
                                paper_adversarial_sequence)


def _rand_inputs(seed=0, t=6, h=2, dk=3, dv=4, dtype=torch.float64):
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(t, h, dk, generator=generator, dtype=dtype)
    k = torch.randn(t, h, dk, generator=generator, dtype=dtype)
    k = k / torch.linalg.vector_norm(k, dim=-1, keepdim=True)
    v = torch.randn(t, h, dv, generator=generator, dtype=dtype)
    g = -torch.rand(t, h, dk, generator=generator, dtype=dtype) * 0.2
    b = torch.rand(t, h, dk, generator=generator, dtype=dtype)
    w = torch.rand(t, h, dv, generator=generator, dtype=dtype)
    state = torch.randn(h, dk, dv, generator=generator, dtype=dtype)
    return q, k, v, g, b, w, state


class HandOracleTests(unittest.TestCase):
    def test_gdn2_first_step_hand_oracle(self):
        q = torch.tensor([[[1.0, 2.0]]], dtype=torch.float64)
        k = torch.tensor([[[0.6, 0.8]]], dtype=torch.float64)
        v = torch.tensor([[[3.0]]], dtype=torch.float64)
        g = torch.zeros((1, 1, 2), dtype=torch.float64)
        b = torch.tensor([[[0.5, 0.25]]], dtype=torch.float64)
        w = torch.tensor([[[0.75]]], dtype=torch.float64)
        state = torch.zeros((1, 2, 1), dtype=torch.float64)
        out, next_state = gdn2_step(q[0], k[0], v[0], g[0], b[0], w[0], state)
        expected_state = k[0, 0].unsqueeze(1) * (w[0, 0] * v[0, 0])
        self.assertTrue(torch.allclose(next_state[0], expected_state))
        expected_out = expected_state.transpose(0, 1) @ q[0, 0]
        self.assertTrue(torch.allclose(out[0], expected_out))

    def test_kda_plus_hand_oracle_with_zero_erase(self):
        q = torch.tensor([[[1.0, -1.0]]], dtype=torch.float64)
        k = torch.tensor([[[0.6, 0.8]]], dtype=torch.float64)
        v = torch.tensor([[[2.0]]], dtype=torch.float64)
        g = torch.log(torch.tensor([[[0.5, 0.25]]], dtype=torch.float64))
        b = torch.zeros((1, 1, 2), dtype=torch.float64)
        w = torch.tensor([[[0.75]]], dtype=torch.float64)
        state = torch.tensor([[[1.0], [2.0]]], dtype=torch.float64)
        out, next_state = kda_plus_step(q[0], k[0], v[0], g[0], b[0], w[0],
                                        state)
        # u=0 and r=sqrt(1-d^2)*k, so this is decay plus residual write.
        d = g[0].exp()
        r = (1.0 - d.square()).sqrt() * k[0]
        expected_state = d.unsqueeze(-1) * state \
            + r.unsqueeze(-1) * (w[0] * v[0])
        self.assertTrue(torch.allclose(next_state, expected_state))
        self.assertTrue(torch.allclose(out[0],
                                       expected_state[0].transpose(0, 1) @ q[0, 0]))

    def test_kda_collapse_to_original_gdn(self):
        generator = torch.Generator().manual_seed(11)
        t, h, d = 9, 2, 4
        q = torch.randn(t, h, d, generator=generator, dtype=torch.float64)
        k = torch.randn(t, h, d, generator=generator, dtype=torch.float64)
        k = k / torch.linalg.vector_norm(k, dim=-1, keepdim=True)
        v = torch.randn(t, h, d, generator=generator, dtype=torch.float64)
        alpha = 0.2 + 0.7 * torch.rand(t, h, generator=generator,
                                       dtype=torch.float64)
        beta = 0.1 + 0.8 * torch.rand(t, h, generator=generator,
                                      dtype=torch.float64)
        state = torch.randn(h, d, d, generator=generator,
                            dtype=torch.float64)
        old_out, old_state = delta_scan(q, k, v, alpha.log(), beta, state)
        g = alpha.log().unsqueeze(-1).expand(t, h, d)
        b = beta.unsqueeze(-1).expand(t, h, d)
        w = beta.sqrt().unsqueeze(-1).expand(t, h, d)
        new_out, new_state = kda_plus_scan(q, k, v, g, b, w, state,
                                           residual=False)
        self.assertTrue(torch.allclose(old_out, new_out, atol=1e-12,
                                       rtol=1e-12))
        self.assertTrue(torch.allclose(old_state, new_state, atol=1e-12,
                                       rtol=1e-12))


    def test_kda_collapse_fp32_prospective_tolerance(self):
        generator = torch.Generator().manual_seed(17)
        t, h, d = 7, 2, 4
        q = torch.randn(t, h, d, generator=generator)
        k = torch.randn(t, h, d, generator=generator)
        k = k / torch.linalg.vector_norm(k, dim=-1, keepdim=True)
        v = torch.randn(t, h, d, generator=generator)
        alpha = 0.2 + 0.7 * torch.rand(t, h, generator=generator)
        beta = 0.1 + 0.8 * torch.rand(t, h, generator=generator)
        state = torch.randn(h, d, d, generator=generator)
        old_out, old_state = delta_scan(q, k, v, alpha.log(), beta, state)
        g = alpha.log().unsqueeze(-1).expand(t, h, d)
        b = beta.unsqueeze(-1).expand(t, h, d)
        w = beta.sqrt().unsqueeze(-1).expand(t, h, d)
        new_out, new_state = kda_plus_scan(q, k, v, g, b, w, state,
                                           residual=False)
        # Prospectively declared FP32 tolerance; no post-outcome relaxation.
        self.assertTrue(torch.allclose(old_out, new_out, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(old_state, new_state, atol=1e-4,
                                       rtol=1e-4))

    def test_gdn2_collapse_when_erase_all_ones(self):
        q, k, v, g, _b, w, state = _rand_inputs(seed=4)
        ones = torch.ones_like(_b)
        gdn_out, gdn_state = gdn2_scan(q, k, v, g, ones, w, state)
        kda_out, kda_state = kda_plus_scan(q, k, v, g, ones, w, state,
                                           residual=False)
        self.assertTrue(torch.allclose(gdn_out, kda_out, atol=1e-12,
                                       rtol=1e-12))
        self.assertTrue(torch.allclose(gdn_state, kda_state, atol=1e-12,
                                       rtol=1e-12))

    def test_chunk_matches_token_scan_fp64(self):
        q, k, v, g, b, w, state = _rand_inputs(seed=7, t=32, h=2, dk=4,
                                                dv=3)
        out_scan, state_scan = kda_plus_scan(q, k, v, g, b, w, state)
        out_chunk, state_chunk = kda_plus_chunk64(q, k, v, g, b, w, state)
        self.assertTrue(torch.allclose(out_scan, out_chunk, atol=1e-10,
                                       rtol=1e-10))
        self.assertTrue(torch.allclose(state_scan, state_chunk, atol=1e-10,
                                       rtol=1e-10))

    def test_chunk_multiple_blocks_and_residual_off(self):
        q, k, v, g, b, w, state = _rand_inputs(seed=8, t=130, h=1, dk=3,
                                                dv=2)
        for residual in (True, False):
            out_scan, state_scan = kda_plus_scan(q, k, v, g, b, w, state,
                                                 residual=residual)
            out_chunk, state_chunk = kda_plus_chunk64(
                q, k, v, g, b, w, state, residual=residual)
            self.assertTrue(torch.allclose(out_scan, out_chunk, atol=1e-9,
                                           rtol=1e-9))
            self.assertTrue(torch.allclose(state_scan, state_chunk, atol=1e-9,
                                           rtol=1e-9))

    def test_long_context_gradient_and_write_residual_separation(self):
        generator = torch.Generator().manual_seed(23)
        t, h, d = 128, 1, 2
        q = torch.randn(t, h, d, generator=generator, dtype=torch.float64,
                        requires_grad=True)
        k_leaf = torch.randn(t, h, d, generator=generator,
                             dtype=torch.float64, requires_grad=True)
        k = k_leaf / torch.linalg.vector_norm(k_leaf, dim=-1, keepdim=True)
        v = torch.randn(t, h, d, generator=generator, dtype=torch.float64,
                        requires_grad=True)
        g_raw = torch.rand(t, h, d, generator=generator,
                           dtype=torch.float64, requires_grad=True)
        g = -g_raw * 0.01
        b = torch.rand(t, h, d, generator=generator, dtype=torch.float64,
                       requires_grad=True)
        w = torch.rand(t, h, d, generator=generator, dtype=torch.float64,
                       requires_grad=True)
        state = torch.randn(h, d, d, generator=generator,
                            dtype=torch.float64, requires_grad=True)
        out, final = kda_plus_scan(q, k, v, g, b, w, state)
        (out.square().mean() + final.square().mean()).backward()
        for tensor in (q, k_leaf, v, g_raw, b, w, state):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all().item())

        # With v=0 the residual write vanishes, so residual on/off match the
        # same decay/erase transition; with v!=0 only the write term changes.
        q0, k0, v0, g0, b0, w0, s0 = _rand_inputs(seed=24, t=2, h=1, dk=2,
                                                   dv=2)
        zero = torch.zeros_like(v0)
        _, left = kda_plus_step(q0[0], k0[0], zero[0], g0[0], b0[0], w0[0],
                                s0, residual=True)
        _, right = kda_plus_step(q0[0], k0[0], zero[0], g0[0], b0[0], w0[0],
                                 s0, residual=False)
        self.assertTrue(torch.allclose(left, right, atol=1e-12, rtol=1e-12))
        _, written = kda_plus_step(q0[0], k0[0], v0[0], g0[0], b0[0], w0[0],
                                   s0, residual=True)
        self.assertFalse(torch.allclose(left, written))


    def test_dtype_and_invalid_gates_fail_closed(self):
        q, k, v, g, b, w, state = _rand_inputs(seed=9, t=2, h=1, dk=2,
                                                dv=1)
        with self.assertRaises(StableDeltaError):
            kda_plus_step(q[0], k[0], v[0], g[0], b[0] * 2, w[0], state)
        with self.assertRaises(StableDeltaError):
            kda_plus_step(q[0], k[0], v[0], -g[0], b[0], w[0], state)
        with self.assertRaises(StableDeltaError):
            kda_plus_step(q[0], k[0], v[0], g[0], b[0], w[0],
                          torch.zeros((2, 2, 2), dtype=torch.float64))
        with self.assertRaises(StableDeltaError):
            kda_plus_step(q[0].float(), k[0], v[0], g[0], b[0], w[0], state)
        bad = q.clone()
        bad[0, 0, 0] = float("nan")
        with self.assertRaises(StableDeltaError):
            kda_plus_step(bad[0], k[0], v[0], g[0], b[0], w[0], state)

    def test_gradcheck_all_kda_inputs_and_state(self):
        generator = torch.Generator().manual_seed(13)
        t, h, d = 2, 1, 2
        q = torch.randn(t, h, d, generator=generator, dtype=torch.float64,
                        requires_grad=True)
        k = torch.randn(t, h, d, generator=generator, dtype=torch.float64,
                        requires_grad=True)
        v = torch.randn(t, h, d, generator=generator, dtype=torch.float64,
                        requires_grad=True)
        raw_g = torch.randn(t, h, d, generator=generator,
                            dtype=torch.float64, requires_grad=True)
        raw_b = torch.randn(t, h, d, generator=generator,
                            dtype=torch.float64, requires_grad=True)
        raw_w = torch.randn(t, h, d, generator=generator,
                            dtype=torch.float64, requires_grad=True)
        state = torch.randn(h, d, d, generator=generator,
                            dtype=torch.float64, requires_grad=True)

        def function(qv, kv, vv, gv, bv, wv, sv):
            out, final = kda_plus_scan(
                qv, kv, vv, -F.softplus(gv), bv.sigmoid(), wv.sigmoid(), sv)
            return out, final

        self.assertTrue(torch.autograd.gradcheck(
            function, (q, k, v, raw_g, raw_b, raw_w, state),
            eps=1e-5, atol=1e-4, rtol=1e-3, raise_exception=True))


class StabilityPrimitiveTests(unittest.TestCase):
    def test_asymmetric_norm_matches_svd_and_exceeds_one(self):
        generator = torch.Generator().manual_seed(2)
        k = torch.randn(5, generator=generator, dtype=torch.float64)
        k = k / torch.linalg.vector_norm(k)
        b = torch.rand(5, generator=generator, dtype=torch.float64)
        asymmetric = gdn2_erase(k, b)
        symmetric = kda_plus_erase(k, b)
        self.assertGreater(operator_norm(asymmetric), 1.0)
        self.assertLessEqual(operator_norm(symmetric), 1.0 + 1e-12)
        from splot.stable_delta import asymmetric_erase_norm
        self.assertAlmostEqual(operator_norm(asymmetric),
                               asymmetric_erase_norm(k, b), places=10)

    def test_paper_sequence_growth_and_stable_bound(self):
        result = paper_adversarial_sequence(steps=16)
        self.assertGreater(result["gdn2_final_over_initial"], 1.0)
        self.assertLessEqual(result["kda_plus_final_over_initial"], 1.0)
        self.assertAlmostEqual(result["gdn2_final_over_initial"],
                               result["theoretical_final_over_initial"],
                               places=10)


if __name__ == "__main__":
    unittest.main()
