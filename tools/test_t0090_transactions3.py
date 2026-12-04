"""T0090 attempt-003 versioned sparse transactions and finite guards."""
from __future__ import annotations

import unittest

import torch

from splot.conditional_memory import (PREPARED_STEP_VERSION, SparseRowAdamW,
                                      merge_compact_row_gradients,
                                      CompactRowGradientGroup,
                                      CompactRowGradients)


def optimizer():
    table = torch.nn.Parameter(torch.zeros(2, 1, 8, 4))
    return table, SparseRowAdamW(table, lr=0.01)


def grads(row=1, value=1.0):
    return {(0, 0, row): torch.full((4,), value)}


class VersionedTransactionTests(unittest.TestCase):
    def test_prepare_is_versioned_and_single_use(self):
        table, opt = optimizer()
        first = opt.prepare(grads(1))
        self.assertEqual(first.version, PREPARED_STEP_VERSION)
        self.assertEqual(first.transaction_id, 1)
        self.assertIs(opt.outstanding, first)
        second = opt.prepare(grads(2))
        self.assertTrue(first.stale)
        self.assertIs(opt.outstanding, second)
        with self.assertRaises(RuntimeError):
            opt.apply(first)
        opt.apply(second)
        self.assertIsNone(opt.outstanding)
        with self.assertRaises(RuntimeError):
            opt.apply(second)
        self.assertEqual(opt.generation, 1)

    def test_staged_mutation_and_live_table_mutation_are_rejected(self):
        table, opt = optimizer()
        prepared = opt.prepare(grads())
        before = table.detach().clone()
        prepared.groups[0].updated.add_(1.0)
        with self.assertRaises(RuntimeError):
            opt.apply(prepared)
        self.assertTrue(torch.equal(table, before))
        self.assertEqual(opt.state, {})

        prepared = opt.prepare(grads())
        with torch.no_grad():
            table[0, 0, 0, 0] += 1
        with self.assertRaises(RuntimeError):
            opt.apply(prepared)
        self.assertEqual(opt.state, {})

    def test_finite_gradient_overflow_and_previous_stale_prepare(self):
        table, opt = optimizer()
        first = opt.prepare(grads(1))
        before = table.detach().clone()
        with self.assertRaises(FloatingPointError):
            opt.prepare({(0, 0, 2): torch.full((4,), 1e38)})
        self.assertTrue(torch.equal(table, before))
        self.assertIs(opt.outstanding, first)
        self.assertFalse(first.stale)
        opt.apply(first)
        self.assertFalse(torch.equal(table, before))

        before = table.detach().clone()
        with self.assertRaises(FloatingPointError):
            opt.prepare({(0, 0, 3): torch.full((4,), float("nan"))})
        self.assertIsNone(opt.outstanding)
        self.assertTrue(torch.equal(table, before))

    def test_reload_and_legacy_state_mutation_invalidate_prepare(self):
        table, opt = optimizer()
        prepared = opt.prepare(grads())
        opt.load_state_dict(opt.state_dict())
        with self.assertRaises(RuntimeError):
            opt.apply(prepared)

        prepared = opt.prepare(grads())
        opt.state[(0, 0, 7)] = {"m": torch.zeros(4), "v": torch.zeros(4),
                                "step": 1}
        with self.assertRaises(RuntimeError):
            opt.apply(prepared)

    def test_v2_and_v1_legacy_state_load(self):
        table, opt = optimizer()
        opt.step_grads(grads())
        current = opt.state_dict()
        v2 = dict(current)
        v2["format"] = "splot-sparse-row-adamw-v2"
        v2.pop("generation", None)
        v2.pop("transaction_version", None)
        loaded = SparseRowAdamW(table, lr=0.01).load_state_dict(v2)
        self.assertEqual(set(loaded.state), {(0, 0, 1)})
        v3_loaded = SparseRowAdamW(table, lr=0.01).load_state_dict(current)
        self.assertEqual(v3_loaded.inventory()["generation"],
                         opt.inventory()["generation"])
        self.assertEqual(v3_loaded.inventory()["transactions"],
                         opt.inventory()["transactions"])

        v1 = {
            "shape": (2, 1, 8, 4), "lr": 0.01, "betas": (0.9, 0.999),
            "eps": 1e-8, "weight_decay": 0.0, "skip_zero_grad": True,
            "rows": {"(0, 0, 1)": {
                "m": torch.zeros(4), "v": torch.zeros(4), "step": 1}}}
        loaded = SparseRowAdamW(table, lr=0.01).load_state_dict(v1)
        self.assertEqual(set(loaded.state), {(0, 0, 1)})

    def test_apply_is_atomic_across_groups(self):
        table, opt = optimizer()
        prepared = opt.prepare({(0, 0, 1): torch.ones(4),
                                (1, 0, 2): torch.ones(4) * 2})
        before = table.detach().clone()
        prepared.groups[1].new_v[0, 0] = -1.0
        with self.assertRaises((RuntimeError, FloatingPointError)):
            opt.apply(prepared)
        self.assertTrue(torch.equal(table, before))
        self.assertEqual(opt.state, {})


class CompactMergeTests(unittest.TestCase):
    def test_duplicate_rows_reduce_deterministically(self):
        first = CompactRowGradients((
            CompactRowGradientGroup(0, 0, torch.tensor([1, 3]),
                                    torch.tensor([[1.0, 2.0],
                                                  [3.0, 4.0]])),
            CompactRowGradientGroup(1, 0, torch.tensor([2]),
                                    torch.tensor([[5.0, 6.0]])),
        ))
        second = CompactRowGradients((
            CompactRowGradientGroup(0, 0, torch.tensor([1, 2]),
                                    torch.tensor([[10.0, 20.0],
                                                  [30.0, 40.0]])),
            CompactRowGradientGroup(1, 0, torch.tensor([0]),
                                    torch.tensor([[7.0, 8.0]])),
        ))
        merged = merge_compact_row_gradients([first, second])
        reverse = merge_compact_row_gradients([second, first])
        self.assertTrue(torch.equal(merged.groups[0].rows,
                                    torch.tensor([1, 2, 3])))
        self.assertTrue(torch.equal(merged.groups[0].grad,
                                    reverse.groups[0].grad))
        self.assertTrue(torch.equal(
            merged.groups[0].grad,
            torch.tensor([[11.0, 22.0], [30.0, 40.0], [3.0, 4.0]])))
        self.assertEqual(len(merged), 5)

    def test_empty_and_absent_groups(self):
        empty = CompactRowGradients(())
        merged = merge_compact_row_gradients([empty, empty])
        self.assertEqual(len(merged), 0)
        self.assertEqual(merged.groups, ())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
