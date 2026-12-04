"""T0091 actual-model cache, M0 transaction and checkpoint compatibility tests."""
from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path

import torch

from splot.conditional_memory import MemoryRowState
from splot.moe import SparseFFN
from t0091_common import (build_baseline, build_m0, build_optimizers,
                          load_checkpoint, make_bilingual_packed_batch,
                          save_checkpoint, train_step)
from t0091_oracle import reference_forward, untied_weights
from test_t0090_model import tiny_config


def tiny_router_config():
    config = tiny_config()
    config["pass_routers"] = 2
    return config


class RouterCacheTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_router_config()
        self.model = build_m0(self.config, seed=11)
        self.model.eval()
        self.inputs, _ = make_bilingual_packed_batch(24, 1, vocab=64, seed=8)

    def test_full_chunk_token_and_route_identity(self):
        input_ids, docs, positions, valid = self.inputs
        with torch.no_grad():
            for block in self.model.core:
                block.moe.router.weight.mul_(8)
                block.moe.pass_router.weight.mul_(8)
            full = self.model(input_ids, docs, positions, valid, loops=2,
                              readouts=(1, 2))
            chunks = []
            cache = None
            for low, high in ((0, 7), (7, 16), (16, 24)):
                out = self.model(input_ids[:, low:high], docs[:, low:high],
                                 positions[:, low:high], valid[:, low:high],
                                 loops=2, readouts=(1, 2), cache=cache,
                                 use_cache=True)
                cache = out.cache
                chunks.append(out)
            tokens = []
            cache = None
            for index in range(input_ids.shape[1]):
                out = self.model(input_ids[:, index:index + 1],
                                 docs[:, index:index + 1],
                                 positions[:, index:index + 1],
                                 valid[:, index:index + 1], loops=2,
                                 readouts=(1, 2), cache=cache, use_cache=True)
                cache = out.cache
                tokens.append(out)
        for depth in (1, 2):
            expected = full.logits[depth]
            chunked = torch.cat([out.logits[depth] for out in chunks], 1)
            tokenized = torch.cat([out.logits[depth] for out in tokens], 1)
            self.assertLess(float((expected - chunked).abs().max()), 1e-6,
                            depth)
            self.assertLess(float((expected - tokenized).abs().max()), 1e-6,
                            depth)
        for key, route in full.routing:
            table = torch.full((*input_ids.shape, 2), -1, dtype=torch.long)
            table.reshape(-1, 2)[route.indices] = route.selected
            part = dict(chunks[0].routing)[key]
            self.assertTrue(torch.equal(
                table[:, :7][valid[:, :7]], part.selected), key)
        for key, route in full.routing:
            expected = torch.full((*input_ids.shape, 2), -1,
                                  dtype=torch.long)
            expected.reshape(-1, 2)[route.indices] = route.selected
            parts = dict(chunks[1].routing)[key]
            mask = valid[:, 7:16]
            self.assertTrue(torch.equal(expected[:, 7:16][mask],
                                        parts.selected), key)

    def test_eos_document_reset_and_future_perturbation(self):
        input_ids, docs, positions, valid = self.inputs
        with torch.no_grad():
            full = self.model(input_ids, docs, positions, valid, loops=2,
                              readouts=(2,))
            prefix = self.model(input_ids[:, :-1], docs[:, :-1],
                                positions[:, :-1], valid[:, :-1], loops=2,
                                readouts=(2,), use_cache=True)
            final = self.model(input_ids[:, -1:], docs[:, -1:],
                               positions[:, -1:], valid[:, -1:], loops=2,
                               readouts=(2,), cache=prefix.cache,
                               use_cache=True)
            fresh = self.model(input_ids[:, -9:], docs[:, -9:],
                               positions[:, -9:], valid[:, -9:], loops=2,
                               readouts=(2,), use_cache=True)
        self.assertLess(float((final.logits[2][:, 0]
                               - fresh.logits[2][:, -1]).abs().max()), 2e-5)
        self.assertLess(float((final.logits[2][:, 0]
                               - full.logits[2][:, -1]).abs().max()), 2e-5)
        mutated = input_ids.clone()
        mutated[:, -1] = (mutated[:, -1] + 1) % 64
        with torch.no_grad():
            left = self.model(input_ids, docs, positions, valid, loops=2,
                              readouts=(2,))
            right = self.model(mutated, docs, positions, valid, loops=2,
                               readouts=(2,))
        self.assertLess(float((left.logits[2][:, :-1]
                               - right.logits[2][:, :-1]).abs().max()), 1e-7)

    def test_cache_rejections_leave_source_cache_unchanged(self):
        input_ids, docs, positions, valid = self.inputs
        with torch.no_grad():
            prefix = self.model(input_ids[:, :-1], docs[:, :-1],
                                positions[:, :-1], valid[:, :-1], loops=2,
                                readouts=(2,), use_cache=True)
        cache = prefix.cache
        other = build_m0(self.config, seed=12)
        other.eval()
        with self.assertRaises(ValueError):
            with torch.no_grad():
                other(input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
                      valid[:, -1:], loops=2, readouts=(2,), cache=cache,
                      use_cache=True)
        bad_algorithm = dataclasses.replace(
            cache, base=dataclasses.replace(cache.base,
                                            algorithm="chunk64"))
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=bad_algorithm,
                           use_cache=True)
        bad_depth = dataclasses.replace(cache.base, loops=1)
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=dataclasses.replace(
                               cache, base=bad_depth), use_cache=True)
        bad_config = dataclasses.replace(
            cache, memory=dataclasses.replace(cache.memory,
                                              config_id="0" * 64))
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=bad_config, use_cache=True)
        malformed = dataclasses.replace(
            cache, memory=dataclasses.replace(cache.memory,
                                              rows=(object(),)))
        before = tuple(cache.memory.rows)
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=malformed, use_cache=True)
        self.assertEqual(tuple(cache.memory.rows), before)
        bad_row = dataclasses.replace(
            cache.memory, rows=(MemoryRowState(document=99, position=3,
                                               history=((1, 0),)),))
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=dataclasses.replace(
                               cache, memory=bad_row), use_cache=True)


class MemoryCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_router_config()
        self.inputs, self.labels = make_bilingual_packed_batch(
            24, 1, vocab=64, seed=15)

    def test_clone_preserves_first_m0_transaction_exactly(self):
        shared = build_m0(self.config, seed=21, pass_routers=1)
        candidate = build_m0(self.config, seed=21, pass_routers=2)
        left_base, left_sparse, _ = build_optimizers(shared, self.config)
        right_base, right_sparse, _ = build_optimizers(candidate, self.config)
        left = train_step(shared, left_base, left_sparse, 0, self.config,
                          seed=21, clip=1e9)
        right = train_step(candidate, right_base, right_sparse, 0,
                           self.config, seed=21, clip=1e9)
        self.assertEqual(left["loss"], right["loss"])
        self.assertEqual(left["selected_rows"], right["selected_rows"])
        left_state = shared.state_dict()
        right_state = candidate.state_dict()
        for key in left_state:
            if ".moe.router." in key or ".moe.pass_router." in key:
                # Router gradients differ by construction: the shared arm
                # sends both passes through router 1.
                continue
            self.assertTrue(torch.equal(left_state[key], right_state[key]),
                            key)
        self.assertTrue(torch.equal(shared.memory.table,
                                    candidate.memory.table))
        self.assertEqual(left_sparse.state_dict()["groups"].keys(),
                         right_sparse.state_dict()["groups"].keys())
        self.assertEqual(left["memory_stats"]["lookups"],
                         right["memory_stats"]["lookups"])
        self.assertEqual(candidate.pass_routers, 2)

    def test_pending_handle_prepare_commit_and_no_extra_table_update(self):
        model = build_m0(self.config, seed=22)
        base, sparse, _ = build_optimizers(model, self.config)
        base.zero_grad(set_to_none=True)
        from splot.mtp import training_objective
        objective = training_objective(
            model, self.inputs, self.labels, mode="A2", loops=2)
        handle = model.memory.pending_handle
        self.assertIsNotNone(handle)
        objective.total.backward()
        grads = model.memory.compact_row_grads(handle)
        prepared = sparse.prepare(grads)
        table_before = model.memory.table.detach().clone()
        base.step()
        sparse.apply(prepared)
        model.memory.clear_compact_grads(handle)
        self.assertFalse(torch.equal(table_before, model.memory.table))
        self.assertEqual(model.memory.pending_handle, None)
        self.assertEqual(sparse.inventory()["rows"], len(grads))
        # The second table mutation requires a new forward transaction.
        with self.assertRaises((RuntimeError, ValueError)):
            sparse.apply(prepared)

    def test_r3_rejection_preserves_prior_memory_handle(self):
        model = build_m0(self.config, seed=24)
        out = model(*self.inputs, loops=2, readouts=(2,))
        handle = model.memory.pending_handle
        self.assertIsNotNone(handle)
        with self.assertRaises(ValueError):
            model(*self.inputs, loops=3, readouts=(3,))
        self.assertIs(model.memory.pending_handle, handle)
        out.logits[2].sum().backward()
        grads = model.memory.compact_row_grads(handle)
        self.assertGreater(len(grads), 0)
        model.memory.abort_compact_grads(handle)

    def test_checkpoint_roundtrip_and_baseline_rejection(self):
        model = build_m0(self.config, seed=23)
        base, sparse, _ = build_optimizers(model, self.config)
        train_step(model, base, sparse, 0, self.config, seed=23)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, base, sparse, 1, self.config)
            payload = load_checkpoint(path)
            other = build_m0(payload["config"], seed=99)
            other.load_state_dict(payload["model"])
            base2, sparse2, _ = build_optimizers(other, payload["config"])
            base2.load_state_dict(payload["base_optimizer"])
            sparse2.load_state_dict(payload["sparse_optimizer"])
        for (name, left), (name2, right) in zip(
                model.state_dict().items(), other.state_dict().items()):
            self.assertEqual(name, name2)
            self.assertTrue(torch.equal(left, right), name)
        self.assertTrue(torch.equal(model.memory.table, other.memory.table))
        self.assertEqual(other.pass_routers, 2)
        shared = build_m0(self.config, seed=25, pass_routers=1)
        with self.assertRaises(RuntimeError):
            shared.load_state_dict(payload["model"])


class FastDecodeTests(unittest.TestCase):
    def test_b1_selected_dispatch_matches_reference_both_passes(self):
        torch.manual_seed(31)
        module = SparseFFN(8, 12, experts=8, topk=2, std=0.02).double()
        module.enable_pass_router()
        with torch.no_grad():
            module.pass_router.weight.add_(
                torch.randn_like(module.pass_router.weight))
        module.eval()
        module.enable_fast_decode()
        x = torch.randn(1, 1, 8, dtype=torch.float64)
        valid = torch.ones(1, 1, dtype=torch.bool)
        weights = untied_weights(module)
        for pass_id in (1, 2):
            with torch.no_grad():
                y, route = module(x, valid, pass_id=pass_id)
                expected, ref_route = reference_forward(
                    x, valid, weights, pass_id=pass_id)
            self.assertTrue(torch.equal(route.selected,
                                        ref_route["selected"]))
            torch.testing.assert_close(y, expected, atol=1e-12, rtol=1e-12)
            self.assertEqual(module.fast_decode_stats()["fast_calls"],
                             1 if pass_id == 1 else 2)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
