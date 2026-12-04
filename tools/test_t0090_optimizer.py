"""T0090 compact sparse optimizer transactions and FP64 AdamW oracle."""
from __future__ import annotations

import copy
import unittest

import torch

from splot.conditional_memory import (ConditionalMemory, MemoryConfig,
                                      SparseRowAdamW)


def strict_memory(**kw):
    values = dict(d=8, heads=1, rows=16, row_dim=4, strict_handles=True)
    values.update(kw)
    return ConditionalMemory(MemoryConfig(**values))


class HandleTests(unittest.TestCase):
    def test_missing_nonfinite_and_zero_gradient_are_distinct(self):
        model = strict_memory()
        hidden = torch.randn(1, 3, 8)
        rows = torch.tensor([[[1], [2]], [[3], [4]], [[5], [6]]]).reshape(
            1, 3, 2, 1)
        mask = torch.ones_like(rows, dtype=torch.bool)
        out = model(hidden, rows, mask)
        handle = model.pending_handle
        with torch.no_grad():
            model(hidden, rows, mask)
        self.assertIs(model.pending_handle, handle)
        out.square().mean().backward()
        with self.assertRaises(RuntimeError):
            model.compact_row_grads()
        key = (0, 0)
        gathered = handle.gathers[key][3]
        real = gathered.grad.detach().clone()
        gathered.grad = None
        with self.assertRaises(RuntimeError):
            model.compact_row_grads(handle)
        self.assertFalse(handle.consumed)
        self.assertIs(model.pending_handle, handle)
        gathered.grad = real
        gathered.grad[0] = float("nan")
        with self.assertRaises(FloatingPointError):
            model.compact_row_grads(handle)
        self.assertFalse(handle.consumed)
        for item in handle.gathers.values():
            item[3].grad = torch.zeros_like(item[3].grad)
        grads = model.compact_row_grads(handle)
        self.assertTrue(grads.groups)
        self.assertTrue(all(not bool(torch.any(group.grad))
                            for group in grads.groups))
        optimizer = SparseRowAdamW(model.table, lr=0.01)
        prepared = optimizer.prepare(grads)
        self.assertEqual(prepared.selected_rows, 0)
        self.assertEqual(prepared.zero_rows, 6)
        optimizer.apply(prepared)
        self.assertEqual(optimizer.inventory()["rows"], 0)
        model.clear_compact_grads(handle)

    def test_duplicate_addresses_reduce_to_one_row(self):
        model = strict_memory()
        hidden = torch.randn(1, 4, 8)
        rows = torch.full((1, 4, 2, 1), 3, dtype=torch.long)
        mask = torch.ones_like(rows, dtype=torch.bool)
        out = model(hidden, rows, mask)
        handle = model.pending_handle
        out.square().mean().backward()
        grads = model.compact_row_grads(handle)
        self.assertEqual(set(grads), {(0, 0, 3), (1, 0, 3)})
        self.assertEqual(len(grads), 2)
        self.assertTrue(torch.isfinite(grads[(0, 0, 3)]).all())
        model.clear_compact_grads(handle)

    def test_stale_handle_after_new_forward_is_rejected(self):
        model = strict_memory()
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
        counts = {}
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
                counts[key] = counts.get(key, 0) + 1
                mh = m / (1 - 0.9 ** counts[key])
                vh = v / (1 - 0.999 ** counts[key])
                expected = initial[key] - 0.01 * mh / (vh.sqrt() + 1e-8)
                initial[key] = expected
        for key in manual_m:
            self.assertTrue(torch.allclose(table.data[key], initial[key],
                                           atol=1e-12, rtol=1e-12), key)
            self.assertTrue(torch.allclose(optimizer.state[key]["m"],
                                           manual_m[key], atol=1e-14,
                                           rtol=1e-14))
            self.assertTrue(torch.allclose(optimizer.state[key]["v"],
                                           manual_v[key], atol=1e-14,
                                           rtol=1e-14))
            self.assertEqual(optimizer.state[key]["step"], counts[key])
        self.assertNotIn((0, 0, 3), optimizer.state)
        self.assertEqual(set(optimizer.state), set(manual_m))

    def test_prepare_is_nonmutating_and_apply_is_single_use(self):
        table = torch.nn.Parameter(torch.zeros(1, 1, 4, 2))
        optimizer = SparseRowAdamW(table, lr=0.01)
        grads = {(0, 0, 1): torch.tensor([1.0, 2.0]),
                 (0, 0, 3): torch.tensor([-1.0, 0.5])}
        before = table.detach().clone()
        prepared = optimizer.prepare(grads)
        self.assertTrue(torch.equal(table, before))
        self.assertEqual(optimizer.inventory()["rows"], 0)
        optimizer.apply(prepared)
        self.assertFalse(torch.equal(table, before))
        with self.assertRaises(RuntimeError):
            optimizer.apply(prepared)
        self.assertEqual(set(optimizer.state), {(0, 0, 1), (0, 0, 3)})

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
        # Existing bad state must prevent a later group's update.
        optimizer.state[(0, 0, 2)] = {
            "m": torch.zeros(2), "v": torch.full((2,), -1.0), "step": 1}
        with self.assertRaises(Exception):
            optimizer.step_grads({(0, 0, 1): torch.ones(2),
                                  (0, 0, 2): torch.ones(2)})
        self.assertTrue(torch.equal(table, before))
        # Nonfinite existing moments are rejected before mutation.
        optimizer.state[(0, 0, 2)] = {
            "m": torch.full((2,), float("nan")), "v": torch.zeros(2),
            "step": 1}
        with self.assertRaises(FloatingPointError):
            optimizer.step_grads({(0, 0, 1): torch.ones(2)})
        self.assertTrue(torch.equal(table, before))

    def test_invalid_config_and_state_roundtrip(self):
        with self.assertRaises(ValueError):
            SparseRowAdamW(torch.nn.Parameter(torch.zeros(2, 2)))
        table = torch.nn.Parameter(torch.zeros(1, 1, 3, 2))
        optimizer = SparseRowAdamW(table, lr=0.01)
        state = optimizer.state_dict()
        self.assertEqual(state["format"], "splot-sparse-row-adamw-v2")
        state["groups"]["0,0"] = {
            "ids": torch.tensor([1]),
            "m": torch.zeros(1, 2), "v": torch.zeros(1, 2),
            "step": torch.tensor([1])}
        loaded = SparseRowAdamW(table, lr=0.01).load_state_dict(state)
        self.assertEqual(set(loaded.state), {(0, 0, 1)})
        state["groups"]["0,0"]["m"] = torch.zeros(1, 2, dtype=torch.float64)
        with self.assertRaises(ValueError):
            SparseRowAdamW(table, lr=0.01).load_state_dict(state)
        state = optimizer.state_dict()
        state["groups"]["0,0"] = {
            "ids": torch.tensor([2, 1]),
            "m": torch.zeros(2, 2), "v": torch.zeros(2, 2),
            "step": torch.tensor([1, 1])}
        with self.assertRaises(ValueError):
            SparseRowAdamW(table, lr=0.01).load_state_dict(state)
        state = optimizer.state_dict()
        state["groups"]["0,0"] = {
            "ids": torch.tensor([1]),
            "m": torch.zeros(1, 2), "v": torch.full((1, 2), -1.0),
            "step": torch.tensor([1])}
        with self.assertRaises(FloatingPointError):
            SparseRowAdamW(table, lr=0.01).load_state_dict(state)
        # Legacy attempt-001 row-dict state remains loadable.
        legacy = {
            "shape": (1, 1, 3, 2), "lr": 0.01, "betas": (0.9, 0.999),
            "eps": 1e-8, "weight_decay": 0.0, "skip_zero_grad": True,
            "rows": {"(0, 0, 1)": {
                "m": torch.zeros(2), "v": torch.zeros(2), "step": 1}}}
        loaded = SparseRowAdamW(table, lr=0.01).load_state_dict(legacy)
        self.assertEqual(set(loaded.state), {(0, 0, 1)})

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
