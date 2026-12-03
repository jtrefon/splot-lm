"""T0088 attempt-002 numerical fidelity tests (independent oracles)."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import torch

from splot.stable_delta import StableDeltaError, decay_residual, safe_sqrt
from t0088_numerics import (THRESHOLDS, matrix_oracle, prefix_cancellation,
                            residual_diagnostics, token_oracle, run)


class NumericsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run()

    def test_expm1_residual_and_endpoint_contract(self):
        rows = residual_diagnostics()
        self.assertTrue(all(rows["checks"].values()), rows["checks"])
        values = torch.tensor([0.0, -1e-12, -1e-9, -1e-6, -1e-4],
                              dtype=torch.float64)
        expected = torch.sqrt(-torch.expm1(2.0 * values))
        actual = decay_residual(values)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-12,
                                       rtol=1e-12))
        endpoint = torch.tensor([0.0], dtype=torch.float64,
                                requires_grad=True)
        decay_residual(endpoint).backward()
        self.assertEqual(float(endpoint.grad[0]), 0.0)
        with self.assertRaises(StableDeltaError):
            decay_residual(torch.tensor([1e-9], dtype=torch.float64))
        x = torch.tensor([0.0, 1.0, 1e-12], dtype=torch.float64,
                         requires_grad=True)
        safe_sqrt(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(float(x.grad[0]), 0.0)

    def test_prefix_cancellation_is_removed_and_prior_failure_preserved(self):
        result = prefix_cancellation()
        self.assertTrue(all(result["checks"].values()), result["checks"])
        fp32 = next(row for row in result["cases"]
                    if row["dtype"] == "float32")
        self.assertLessEqual(fp32["new_vs_token"]["output"]["max_abs"],
                             THRESHOLDS["fp32_value_abs"])
        self.assertGreater(fp32["prior_vs_token"]["output"]["max_abs"],
                           1e-2)
        self.assertGreater(max(row["max_abs"] for row in
                               fp32["pair_error_prefix_vs_segment"]),
                           0.1)

    def test_fp64_and_fp32_value_fidelity(self):
        checks = self.result["value_fidelity"]["checks"]
        self.assertTrue(all(checks.values()), checks)
        for row in self.result["value_fidelity"]["cases"]:
            if row["kind"] == "fp64_scan_chunk":
                self.assertLessEqual(row["output"]["max_abs"],
                                     THRESHOLDS["fp64_value_abs"])
            elif row["kind"] == "fp32_actual_scan_chunk":
                self.assertLessEqual(row["output"]["max_abs"],
                                     THRESHOLDS["fp32_value_abs"])
            else:
                self.assertLessEqual(row["output"]["max_abs"],
                                     THRESHOLDS["fp32_vs_fp64_value_abs"])

    def test_fp64_and_fp32_gradient_fidelity_and_finite_difference(self):
        section = self.result["gradient_fidelity"]
        self.assertTrue(all(section["checks"].values()), section["checks"])
        for row in section["finite_difference"]:
            self.assertTrue(row["passed"], row)
        for row in section["learned_projection"]["finite_difference"]:
            self.assertTrue(row["passed"], row)
        self.assertTrue(all(row["finite"] for row in
                            section["learned_projection"]["gradients"].values()))

    def test_matrix_oracle_agrees_with_token_oracle(self):
        generator = torch.Generator().manual_seed(71)
        t, h, dk, dv = 6, 2, 4, 3
        q = torch.randn(t, h, dk, generator=generator, dtype=torch.float64)
        k = torch.randn(t, h, dk, generator=generator, dtype=torch.float64)
        k = k / torch.linalg.vector_norm(k, dim=-1, keepdim=True)
        v = torch.randn(t, h, dv, generator=generator, dtype=torch.float64)
        b = torch.rand(t, h, dk, generator=generator, dtype=torch.float64)
        w = torch.rand(t, h, dv, generator=generator, dtype=torch.float64)
        g = torch.full((t, h, dk), -0.4, dtype=torch.float64)
        state = torch.randn(h, dk, dv, generator=generator,
                            dtype=torch.float64)
        left = token_oracle(q, k, v, g, b, w, state)
        right = matrix_oracle(q, k, v, g, b, w, state)
        for actual, expected in zip(right, left):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-12,
                                           rtol=1e-12))


if __name__ == "__main__":
    unittest.main()
