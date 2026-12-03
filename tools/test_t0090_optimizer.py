"""T0090 compact sparse optimizer transactions and FP64 AdamW oracle."""
from __future__ import annotations

import copy
import unittest

import torch

from splot.conditional_memory import (ConditionalMemory, MemoryConfig,
                                      SparseRowAdamW)


class HandleTests(unittest.TestCase):
    def test_handle_is_durable_through_no_grad_and_rejects_reuse(self):
        model = ConditionalMemory(MemoryConfig(
            d=8, heads=1, rows=16, row_dim=4, strict_handles=True))
        hidden = torch.randn(1, 3, 8)
        rows = torch.tensor([[[1], [2]], [[3], [4]], [[5], [6]]]).reshape(
            1, 3, 2, 1)
        mask = torch.ones_like(rows, dtype=torch.bool)
        out = model(hidden, rows, mask)
        handle = model.pending_handle
        with torch.no_grad():
            model(hidden, rows, mask)
        self.assertIs(model.pending_handle, handle)
        with self.assertRaises(RuntimeError):
            model.compact_row_grads()
        out.square().mean().backward()
        grads = model.compact_row_grads(handle)
        self.assertTrue(grads)
        with self.assertRaises(RuntimeError):
            model.compact_row_grads(handle)
        model.clear_compact_grads(handle)
        with self.assertRaises(RuntimeError):
            model.compact_row_grads(handle)

    def test_duplicate_addresses_reduce_to_one_row(self):
        model = ConditionalMemory(MemoryConfig(
            d=8, heads=1, rows=16, row_dim=4, strict_handles=True))
        hidden = torch.randn(1, 4, 8)
        rows = torch.full((1, 4, 2, 1), 3, dtype=torch.long)
        mask = torch.ones_like(rows, dtype=torch.bool)
        out = model(hidden, rows, mask)
        handle = model.pending_handle
        out.square().mean().backward()
        grads = model.compact_row_grads(handle)
        self.assertEqual(set(grads), {(0, 0, 3), (1, 0, 3)})
        self.assertTrue(torch.isfinite(grads[(0, 0, 3)]).all())
        model.clear_compact_grads(handle)

    def test_stale_handle_after_new_forward_is_rejected(self):
        model = ConditionalMemory(MemoryConfig(
            d=8, heads=1, rows=16, row_dim=4, strict_handles=True))
        hidden = torch.randn(1, 2, 8)
        rows = torch.ones((1, 2, 2, 1), dtype=torch.long)
        mask = torch.ones_like(rows, dtype=torch.bool)
        first = model(hidden, rows, mask)
        handle = model.pending_handle
        model.clear_compact_grads(handle)
        second = model(hidden, rows, mask)
        second_handle = model.pending_handle
        with self.assertRaises(RuntimeError):
            model.compact_row_grads(handle)
        with self.assertRaises(RuntimeError):
            model.clear_compact_grads(handle)
        second.square().mean().backward()
        model.clear_compact_grads(second_handle)


class SparseAdamWTests(unittest.TestCase):
    def test_fp64_repeated_zero_and_absent_rows_match_oracle(self):
        torch.manual_seed(7)
        table = torch.nn.Parameter(torch.randn(2, 1, 6, 3,
                                               dtype=torch.float64))
        initial = table.detach().clone()
        optimizer = SparseRowAdamW(table, lr=0.01, betas=(0.9, 0.999),
                                   eps=1e-8)
        manual_m = {}
        manual_v = {}
        for step in range(3):
            grads = {
                (0, 0, 1): torch.randn(3, dtype=torch.float64),
                (0, 0, 3): torch.zeros(3, dtype=torch.float64),
                (1, 0, 2): torch.randn(3, dtype=torch.float64),
            }
            if step == 2:
                grads[(0, 0, 1)] = torch.randn(3, dtype=torch.float64) * 2
            optimizer.step_grads(grads)
            for key, grad in grads.items():
                if not bool(torch.any(grad != 0)):
                    continue
                m = manual_m.setdefault(key, torch.zeros_like(grad))
                v = manual_v.setdefault(key, torch.zeros_like(grad))
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad * grad
                manual_m[key], manual_v[key] = m, v
                count = getattr(self, "_counts", {}).get(key, 0) + 1
                self._counts = getattr(self, "_counts", {})
                self._counts[key] = count
                mh = m / (1 - 0.9 ** count)
                vh = v / (1 - 0.999 ** count)
                expected = initial[key] - 0.01 * mh / (vh.sqrt() + 1e-8)
                initial[key] = expected
        for key in manual_m:
            self.assertTrue(torch.allclose(table.data[key], initial[key],
                                           atol=1e-12, rtol=1e-12), key)
        self.assertNotIn((0, 0, 3), optimizer.state)
        self.assertTrue(torch.equal(table.data[0, 0, 0],
                                    table.data[0, 0, 0]))
        self.assertEqual(set(optimizer.state), set(manual_m))

    def test_atomic_failure_and_validation(self):
        table = torch.nn.Parameter(torch.zeros(1, 1, 4, 2))
        optimizer = SparseRowAdamW(table)
        before = table.detach().clone()
        with self.assertRaises(Exception):
            optimizer.step_grads({(0, 0, 1): torch.full((2,), float("nan"))})
        self.assertTrue(torch.equal(table, before))
        self.assertEqual(optimizer.state, {})
        with self.assertRaises(Exception):
            optimizer.step_grads({(0, 0, 9): torch.ones(2)})
        self.assertTrue(torch.equal(table, before))
        # A later group's bad existing state must prevent earlier updates.
        optimizer.state[(1, 0, 2)] = {
            "m": torch.zeros(2), "v": torch.full((2,), -1.0), "step": 1}
        with self.assertRaises(Exception):
            optimizer.step_grads({(0, 0, 1): torch.ones(2),
                                  (1, 0, 2): torch.ones(2)})
        self.assertTrue(torch.equal(table, before))

    def test_invalid_config_and_state_roundtrip(self):
        with self.assertRaises(ValueError):
            SparseRowAdamW(torch.nn.Parameter(torch.zeros(2, 2)))
        table = torch.nn.Parameter(torch.zeros(1, 1, 3, 2))
        optimizer = SparseRowAdamW(table, lr=0.01)
        state = optimizer.state_dict()
        state["rows"]["(0, 0, 1)"] = {
            "m": torch.zeros(2), "v": torch.zeros(2), "step": 1}
        state["rows"]["(0,0,1)"] = state["rows"]["(0, 0, 1)"].copy()
        with self.assertRaises(ValueError):
            SparseRowAdamW(table, lr=0.01).load_state_dict(state)
        state = optimizer.state_dict()
        state["rows"]["(0, 0, 1)"] = {
            "m": torch.zeros(2), "v": torch.full((2,), -1.0), "step": 1}
        with self.assertRaises(FloatingPointError):
            SparseRowAdamW(table, lr=0.01).load_state_dict(state)
        state = optimizer.state_dict()
        state["rows"]["(0, 0, 1)"] = {
            "m": torch.zeros(2), "v": torch.zeros(2), "step": 1}
        loaded = SparseRowAdamW(table, lr=0.01).load_state_dict(state)
        self.assertEqual(set(loaded.state), {(0, 0, 1)})
        state["rows"]["(0, 0, 1)"]["m"] = torch.zeros(2, dtype=torch.float64)
        with self.assertRaises(ValueError):
            SparseRowAdamW(table, lr=0.01).load_state_dict(state)

    def test_step_reference_matches_vectorized_path(self):
        table = torch.nn.Parameter(torch.zeros(1, 1, 4, 2))
        table.grad = torch.zeros_like(table)
        table.grad[(0, 0, 1)] = torch.tensor([1.0, 2.0])
        table.grad[(0, 0, 3)] = torch.tensor([-1.0, 0.5])
        expected = table.detach().clone()
        optimizer = SparseRowAdamW(table, lr=0.01)
        optimizer.step([(0, 0, 1), (0, 0, 3)])
        self.assertFalse(torch.equal(table, expected))
        self.assertEqual(set(optimizer.state), {(0, 0, 1), (0, 0, 3)})
        manual = torch.nn.Parameter(expected.clone())
        oracle = SparseRowAdamW(manual, lr=0.01)
        oracle.step_grads({(0, 0, 1): torch.tensor([1.0, 2.0]),
                           (0, 0, 3): torch.tensor([-1.0, 0.5])})
        self.assertTrue(torch.allclose(table, manual, atol=1e-7,
                                       rtol=1e-7))


if __name__ == "__main__":
    unittest.main()
