"""T0075 trainable memory, sparse optimizer and address-state tests.

Runs on hosted CPU CI; no local torch under the blocked Mac gate.
"""
import copy
import json
import math
import unittest

import torch
import torch.nn.functional as F

from splot.conditional_memory import (ConditionalMemory, MemoryConfig,
                                      SparseRowAdamW)
from t0074_ngram import NgramAddresser, NgramConfig, NgramError


def small_config(**kw):
    values = dict(d=8, orders=(2, 3), heads=1, rows=32, row_dim=8,
                  init_std=0.02)
    values.update(kw)
    return MemoryConfig(**values)


def address_tensors(tokens, config):
    docs = [0] * len(tokens)
    positions = list(range(len(tokens)))
    valid = [True] * len(tokens)
    addresser = NgramAddresser(NgramConfig(
        tokenizer_sha256="a" * 64, orders=config.orders, heads=config.heads,
        rows_per_head=config.rows, row_dim=config.row_dim, seed=7,
        vocab_size=64))
    rows = addresser.process_chunk(tokens, docs, positions, valid)
    tensor = torch.full((1, len(tokens), len(config.orders), config.heads), -1,
                        dtype=torch.long)
    mask = torch.zeros_like(tensor, dtype=torch.bool)
    for t, item in enumerate(rows):
        for oi, order in enumerate(config.orders):
            values = item[str(order)]
            if values:
                for head, row in enumerate(values):
                    tensor[0, t, oi, head] = row
                    mask[0, t, oi, head] = True
    return tensor, mask


def sequence_task(seed=0, repeats=4):
    g = torch.Generator().manual_seed(seed)
    keys = list(range(8, 16))
    tokens = [1] + keys * repeats
    base = torch.randn(16, 8, generator=g)
    residual = torch.randn(16, 8, generator=g) * 0.5
    hidden = base[torch.tensor(tokens)]
    target = hidden + residual[torch.tensor(tokens)]
    rows, mask = address_tensors(tokens, small_config())
    return hidden[None], target[None], rows, mask


def make_model(seed=0):
    torch.manual_seed(seed)
    model = ConditionalMemory(small_config())
    with torch.no_grad():
        model.table.zero_()
        model.W_mem.weight.zero_()
        model.W_mem.weight[:, :8] = torch.eye(8)
        model.W_mem.weight[:, 8:] = torch.eye(8)
        model.W_gate.weight.zero_()
        model.W_gate.bias.fill_(2.0)
    return model


class ModuleTests(unittest.TestCase):
    def test_shapes_identity_and_parameter_count(self):
        model = make_model()
        h = torch.randn(1, 4, 8)
        rows = torch.full((1, 4, 2, 1), -1, dtype=torch.long)
        mask = torch.zeros_like(rows, dtype=torch.bool)
        out = model(h, rows, mask)
        self.assertTrue(torch.equal(out, h))
        self.assertEqual(model.config.K, 16)
        self.assertEqual(model.table_parameter_count(), 2 * 1 * 32 * 8)
        self.assertLess(model.parameter_count(), 100_000)

    def test_missing_mask_and_valid_row_zero(self):
        model = make_model()
        with torch.no_grad():
            model.table.zero_()
            model.table[0, 0, 0] = 1.0
        h = torch.zeros(1, 2, 8)
        rows = torch.zeros((1, 2, 2, 1), dtype=torch.long)
        valid = torch.zeros((1, 2, 2, 1), dtype=torch.bool)
        valid[0, 0, :, 0] = True
        out = model(h, rows, valid)
        # Only the first position contributes two orders/head rows; second is
        # missing and must be exact zero residual.
        self.assertTrue(torch.equal(out[0, 1], h[0, 1]))
        self.assertFalse(torch.equal(out[0, 0], h[0, 0]))

    def test_selected_row_gradients_and_duplicate_accumulation(self):
        model = make_model()
        h = torch.zeros(1, 2, 8)
        rows = torch.full((1, 2, 2, 1), 2, dtype=torch.long)
        valid = torch.ones_like(rows, dtype=torch.bool)
        loss = model(h, rows, valid).sum()
        loss.backward()
        selected = model.selected_rows(rows, valid)
        self.assertEqual(selected, {(0, 0, 2), (1, 0, 2)})
        grads = model.compact_row_grads()
        self.assertEqual(set(grads), selected)
        self.assertTrue(torch.all(grads[(0, 0, 2)] != 0))
        self.assertTrue(torch.all(grads[(1, 0, 2)] != 0))
        self.assertNotIn((0, 0, 0), grads)
        model.clear_compact_grads()

    def test_real_nano_mini_module_counts(self):
        nano = ConditionalMemory(MemoryConfig(d=384, heads=4, rows=4096,
                                              row_dim=32))
        mini = ConditionalMemory(MemoryConfig(d=768, heads=4, rows=4096,
                                              row_dim=32))
        self.assertEqual(nano.table_parameter_count(), 1_048_576)
        self.assertEqual(nano.parameter_count(), 1_147_649)
        self.assertEqual(mini.parameter_count(), 1_246_721)
        self.assertEqual(nano.config.K, 256)
        print("T0075_MODULE " + json.dumps({
            "nano_table": nano.table_parameter_count(),
            "nano_total": nano.parameter_count(),
            "mini_table": mini.table_parameter_count(),
            "mini_total": mini.parameter_count(),
            "K": nano.config.K}, sort_keys=True))

    def test_future_address_perturbation_does_not_change_prefix(self):
        tokens = [1, 10, 11, 12, 13, 14]
        rows = NgramAddresser(NgramConfig(
            tokenizer_sha256="a" * 64, heads=1, rows_per_head=32, row_dim=8,
            vocab_size=64))
        prefix = rows.process_chunk(tokens[:4], [0] * 4, list(range(4)), [True] * 4)
        rows2 = NgramAddresser(NgramConfig(
            tokenizer_sha256="a" * 64, heads=1, rows_per_head=32, row_dim=8,
            vocab_size=64))
        extended = rows2.process_chunk(tokens, [0] * 6, list(range(6)), [True] * 6)
        self.assertEqual(prefix, extended[:4])


class AddressStateTests(unittest.TestCase):
    def config(self):
        return NgramConfig(tokenizer_sha256="a" * 64, heads=1, rows_per_head=32,
                           row_dim=8, vocab_size=64)

    def test_tampered_state_rejected(self):
        a = NgramAddresser(self.config())
        a.process_chunk([1, 10, 11], [0] * 3, [0, 1, 2], [True] * 3)
        state = a.export_state()
        for key, value in (("history_sha256", "0" * 64),
                           ("position", 99), ("ended", True),
                           ("config_id", "0" * 64)):
            bad = copy.deepcopy(state); bad[key] = value
            with self.assertRaises(NgramError):
                NgramAddresser(self.config()).resume_state(bad)

    def test_transactional_chunk_rollback(self):
        a = NgramAddresser(self.config())
        a.process_chunk([1, 10, 11], [0] * 3, [0, 1, 2], [True] * 3)
        before = a.export_state()
        before_stats = copy.deepcopy(a.stats())
        with self.assertRaises(NgramError):
            a.process_chunk([12, 13], [0, 0], [5, 6], [True, True])
        self.assertEqual(a.export_state(), before)
        self.assertEqual(a.stats(), before_stats)

    def test_pad_inside_document_and_content_after_eos(self):
        a = NgramAddresser(self.config())
        with self.assertRaises(NgramError):
            a.process_chunk([1, 10, 11, 0, 12],
                            [0, 0, 0, -1, 0],
                            [0, 1, 2, 0, 4],
                            [True, True, True, False, True])
        b = NgramAddresser(self.config())
        b.process_chunk([1, 10, 2], [0] * 3, [0, 1, 2], [True] * 3)
        with self.assertRaises(NgramError):
            b.process_chunk([12], [0], [3], [True])

    def test_bos_only_at_zero_and_chunk_partition(self):
        a = NgramAddresser(self.config())
        rows = a.process_chunk([1, 10, 1, 11], [0] * 4, [0, 1, 2, 3], [True] * 4)
        self.assertIsNone(rows[2]["2"])
        self.assertIsNone(rows[2]["3"])
        full = NgramAddresser(self.config()).process_chunk(
            [1, 10, 11, 12, 13], [0] * 5, list(range(5)), [True] * 5)
        first = a = NgramAddresser(self.config())
        head = first.process_chunk([1, 10, 11], [0] * 3, [0, 1, 2], [True] * 3)
        rest = NgramAddresser(self.config()).resume_state(first.export_state()).process_chunk(
            [12, 13], [0, 0], [3, 4], [True, True])
        self.assertEqual(head + rest, full)


class SparseOptimizerTests(unittest.TestCase):
    def test_per_row_adamw_matches_independent_oracle(self):
        torch.manual_seed(3)
        table = torch.nn.Parameter(torch.randn(2, 1, 4, 3))
        table.grad = torch.randn_like(table)
        initial = table.detach().clone()
        grad = table.grad.detach().clone()
        touched = [(0, 0, 1), (0, 0, 2), (1, 0, 1)]
        opt = SparseRowAdamW(table, lr=0.01, betas=(0.9, 0.999), eps=1e-8)
        opt.step(touched)
        m = {key: torch.zeros(3) for key in touched}
        v = {key: torch.zeros(3) for key in touched}
        expected = initial.clone()
        for key in sorted(touched):
            g = grad[key]
            m[key] = 0.9 * m[key] + 0.1 * g
            v[key] = 0.999 * v[key] + 0.001 * g * g
            mh = m[key] / (1 - 0.9)
            vh = v[key] / (1 - 0.999)
            expected[key] = initial[key] - 0.01 * mh / (vh.sqrt() + 1e-8)
        for key in touched:
            self.assertTrue(torch.allclose(table.data[key], expected[key],
                                           atol=1e-7, rtol=1e-6))
        self.assertEqual(set(opt.state), set(touched))
        self.assertTrue(torch.equal(table.data[0, 0, 0], initial[0, 0, 0]))

    def test_absent_and_zero_grad_policy(self):
        table = torch.nn.Parameter(torch.zeros(1, 1, 3, 2))
        table.grad = torch.zeros_like(table)
        opt = SparseRowAdamW(table, lr=0.1)
        opt.step([(0, 0, 1)])
        self.assertEqual(opt.state, {})
        table.grad[(0, 0, 2)] = 1.0
        opt.step([(0, 0, 2)])
        self.assertIn((0, 0, 2), opt.state)
        self.assertNotIn((0, 0, 1), opt.state)

    def test_sparse_state_rejects_mismatch(self):
        table = torch.nn.Parameter(torch.zeros(1, 1, 3, 2))
        opt = SparseRowAdamW(table)
        state = opt.state_dict()
        with self.assertRaises(ValueError):
            SparseRowAdamW(torch.nn.Parameter(torch.zeros(1, 1, 3, 3))).load_state_dict(state)
        with self.assertRaises(ValueError):
            SparseRowAdamW(table, lr=0.2).load_state_dict(state)


class LearningAndResumeTests(unittest.TestCase):
    def _train(self, model, optimizer, steps, hidden, target, rows, mask):
        losses = []
        for _ in range(steps):
            model.zero_grad(set_to_none=True)
            out = model(hidden, rows, mask)
            loss = F.mse_loss(out, target)
            loss.backward()
            optimizer.step_grads(model.compact_row_grads())
            model.clear_compact_grads()
            losses.append(float(loss.detach()))
        return losses

    def test_synthetic_learning_two_seeds_and_no_memory_control(self):
        report = []
        for seed in (0, 1):
            hidden, target, rows, mask = sequence_task(seed)
            model = make_model(seed)
            opt = SparseRowAdamW(model.table, lr=0.2)
            initial = float(F.mse_loss(model(hidden, rows, mask), target).detach())
            model.clear_compact_grads()
            losses = self._train(model, opt, 32, hidden, target, rows, mask)
            no_memory = float(F.mse_loss(hidden, target))
            self.assertLess(losses[-1], initial * 0.8, (seed, initial, losses[-1]))
            self.assertLess(losses[-1], no_memory, (seed, losses[-1], no_memory))
            self.assertTrue(math.isfinite(losses[-1]))
            report.append({"seed": seed, "initial_mse": initial,
                           "no_memory_mse": no_memory, "final_mse": losses[-1],
                           "updates": 32, "touched_rows": len(opt.state)})
        print("T0075_SYNTHETIC " + json.dumps(report, sort_keys=True))

    def test_exact_two_plus_two_resume(self):
        seed = 4
        hidden, target, rows, mask = sequence_task(seed)
        full = make_model(seed)
        opt_full = SparseRowAdamW(full.table, lr=0.05)
        self._train(full, opt_full, 4, hidden, target, rows, mask)
        first = make_model(seed)
        opt_first = SparseRowAdamW(first.table, lr=0.05)
        self._train(first, opt_first, 2, hidden, target, rows, mask)
        model_state = {k: v.detach().clone() for k, v in first.state_dict().items()}
        opt_state = opt_first.state_dict()
        resumed = make_model(seed)
        resumed.load_state_dict(model_state)
        opt_resumed = SparseRowAdamW(resumed.table, lr=0.05).load_state_dict(opt_state)
        self._train(resumed, opt_resumed, 2, hidden, target, rows, mask)
        for key in full.state_dict():
            self.assertTrue(torch.equal(full.state_dict()[key],
                                        resumed.state_dict()[key]), key)
        self.assertEqual(set(opt_full.state), set(opt_resumed.state))
        for key in opt_full.state:
            for field in ("m", "v"):
                self.assertTrue(torch.equal(opt_full.state[key][field],
                                            opt_resumed.state[key][field]))
            self.assertEqual(opt_full.state[key]["step"],
                             opt_resumed.state[key]["step"])


if __name__ == "__main__":
    unittest.main()
