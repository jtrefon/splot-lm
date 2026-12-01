"""CPU-only T0064 guards, explicit attachment and lifetime regression tests."""
from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import splot.gdn as gdn
from splot.delta_graph import DeltaGraphPool, GuardInputs, guard_reason
from splot.gdn import GatedDeltaNet


def valid_guard() -> GuardInputs:
    return GuardInputs(
        active=True, poisoned=False, training=True, grad_enabled=True,
        inference_mode=False, autocast=False, device_type="cuda",
        device_index=0, pool_device_index=0, stream_ok=True,
        q_shape=(4, 2, 3), q_dtype=torch.float32, q_stride=(6, 3, 1),
        k_shape=(4, 2, 3), k_stride=(6, 3, 1),
        v_shape=(4, 2, 3), v_stride=(6, 3, 1),
        g_shape=(4, 2), g_stride=(2, 1),
        beta_shape=(4, 2), beta_stride=(2, 1),
        state_shape=(2, 3, 3), state_dtype=torch.float32,
        state_stride=(9, 3, 1), inputs_require_grad=True,
        length=4, heads=2, dim=3, index=0, pool_size=4)


class GuardTests(unittest.TestCase):
    def assert_reason(self, reason, **changes):
        value = dataclasses.replace(valid_guard(), **changes)
        self.assertEqual(guard_reason(value), reason)

    def test_valid(self):
        self.assertIsNone(guard_reason(valid_guard()))

    def test_state_machine_and_flags(self):
        self.assert_reason("pool_poisoned", poisoned=True)
        self.assert_reason("step_not_active", active=False)
        self.assert_reason("model_eval", training=False)
        self.assert_reason("grad_disabled", grad_enabled=False)
        self.assert_reason("inference_mode", inference_mode=True)
        self.assert_reason("autocast", autocast=True)

    def test_device_and_stream(self):
        self.assert_reason("device_not_cuda", device_type="cpu")
        self.assert_reason("device_index_mismatch", device_index=1)
        self.assert_reason("stream_mismatch", stream_ok=False)

    def test_shapes(self):
        self.assert_reason("qkv_shape_mismatch", q_shape=(5, 2, 3))
        self.assert_reason("gate_shape_mismatch", g_shape=(4, 3))
        self.assert_reason("beta_shape_mismatch", beta_shape=(5, 2))
        self.assert_reason("state_shape_mismatch", state_shape=(2, 3, 4))

    def test_dtype_and_layout(self):
        self.assert_reason("dtype_not_fp32", q_dtype=torch.float16)
        self.assert_reason("dtype_not_fp32", state_dtype=torch.float64)
        self.assert_reason("qkv_layout_unsupported", q_stride=(5, 3, 1))
        self.assert_reason("gate_layout_unsupported", g_stride=(1, 1))
        self.assert_reason("state_layout_unsupported", state_stride=(8, 3, 1))

    def test_grad_and_pool(self):
        self.assert_reason("inputs_do_not_require_grad",
                           inputs_require_grad=False)
        self.assert_reason("pool_exhausted", index=4)


class ExplicitPathTests(unittest.TestCase):
    @staticmethod
    def config():
        return SimpleNamespace(q_heads=2, head_dim=4, width=8, eps=1e-5,
                               init_std=.02)

    def test_default_is_eager_and_not_patched(self):
        original = gdn.delta_chunk64
        model = GatedDeltaNet(self.config(), algorithm="chunk64")
        self.assertIsNone(model.delta_graph)
        self.assertFalse(any("delta_graph" in key for key in model.state_dict()))
        x = torch.randn(5, 8)
        y, (state, history) = model.run(x, None)
        self.assertEqual(tuple(y.shape), (5, 8))
        self.assertEqual(tuple(state.shape), (2, 4, 4))
        self.assertEqual(tuple(history.shape), (3, 24))
        self.assertIs(gdn.delta_chunk64, original)

    def test_attach_and_clear_keep_state_dict(self):
        model = GatedDeltaNet(self.config(), algorithm="chunk64")
        before = set(model.state_dict())
        pool = DeltaGraphPool(length=5, heads=2, dim=4, pool_size=2,
                              eager=gdn.delta_chunk64, device="cpu",
                              capture=False)
        model.set_delta_graph(pool)
        self.assertIs(model.delta_graph, pool)
        self.assertEqual(set(model.state_dict()), before)
        model.clear_delta_graph()
        self.assertIsNone(model.delta_graph)

    def test_cpu_pool_falls_back_and_records_reason(self):
        model = GatedDeltaNet(self.config(), algorithm="chunk64")
        pool = DeltaGraphPool(length=5, heads=2, dim=4, pool_size=2,
                              eager=gdn.delta_chunk64, device="cpu",
                              capture=False)
        model.set_delta_graph(pool)
        x = torch.randn(5, 8)
        pool.begin_step()
        first = model.run(x, None)
        second = model.run(x, None)
        pool.end_step()
        self.assertTrue(torch.equal(first[0], second[0]))
        stats = pool.stats()
        self.assertEqual(stats["graph_calls"], 0)
        self.assertEqual(stats["calls"], 2)
        self.assertEqual(stats["fallback_reasons"], {"device_not_cuda": 2})
        self.assertEqual(stats["steps"], 1)

    def test_lifetime_fail_closed(self):
        pool = DeltaGraphPool(length=4, heads=2, dim=3, pool_size=1,
                              eager=lambda *args: args[:2], device="cpu",
                              capture=False)
        with self.assertRaises(RuntimeError):
            pool.end_step()
        pool.begin_step()
        with self.assertRaises(RuntimeError):
            pool.begin_step()
        pool.abort_step()
        self.assertTrue(pool.begin_step() is False)
        self.assertTrue(pool.stats()["poisoned"])
        pool.end_step()

    def test_capture_requires_cuda(self):
        with self.assertRaises(ValueError):
            DeltaGraphPool(length=4, heads=2, dim=3, pool_size=1,
                           eager=lambda *args: args[:2], device="cpu")
        with self.assertRaises(ValueError):
            DeltaGraphPool(length=4, heads=2, dim=3, pool_size=1,
                           eager=lambda *args: args[:2], device="cpu",
                           capture_limit_bytes=-1, capture=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
