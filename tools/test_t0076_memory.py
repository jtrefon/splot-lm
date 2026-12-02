"""T0076 compact sparse and integrated memory tests. Hosted CPU only."""
import copy
import json
import math
import unittest

import torch

from splot.conditional_memory import ConditionalMemory, MemoryConfig, SparseRowAdamW
from splot.memory_lm import MemoryMTPLM
from splot.mtp import MTPLM, training_objective
from splot.recurrent import RecurrentConfig
from splot.dense import DenseConfig, ntp_loss
from data_fixture import Document, pack
from t0074_ngram import NgramAddresser, NgramConfig
from test_t0075_memory import make_model, small_config, sequence_task


def tiny_lm_config():
    return RecurrentConfig(
        dense=DenseConfig(vocab_size=264, width=32, layers=8, q_heads=4,
                          kv_heads=2, head_dim=8, intermediate=64),
        prelude=2, core=4, coda=2, max_loops=1, default_loops=1)


def tiny_memory_config():
    return MemoryConfig(d=32, orders=(2, 3), heads=1, rows=64, row_dim=8,
                        init_std=0.02)


def address_rows(tokens, docs, positions, valid, *, rows=64):
    addr = NgramAddresser(NgramConfig(
        tokenizer_sha256="a" * 64, orders=(2, 3), heads=1,
        rows_per_head=rows, row_dim=8, vocab_size=264))
    batch = addr.process_chunk(tokens, docs, positions, valid)
    rid = torch.full((1, len(tokens), 2, 1), -1, dtype=torch.int64)
    mask = torch.zeros((1, len(tokens), 2, 1), dtype=torch.bool)
    for t, item in enumerate(batch):
        for oi, order in enumerate((2, 3)):
            values = item[str(order)]
            if values:
                rid[0, t, oi, 0] = values[0]
                mask[0, t, oi, 0] = True
    return rid, mask


def block_tensors(block):
    ids = tuple(torch.tensor([block[k]], dtype=torch.long)
                for k in ("input_ids", "document_ids", "position_ids"))
    valid = torch.tensor([block["valid"]], dtype=torch.bool)
    labels = {1: torch.tensor([block["labels"][1]], dtype=torch.long),
              2: torch.tensor([block["labels"][2]], dtype=torch.long)}
    return ids, valid, labels


class CompactTests(unittest.TestCase):
    def test_missing_orders_and_all_missing_real_projection_shape(self):
        model = ConditionalMemory(MemoryConfig(d=32, heads=2, rows=8, row_dim=4))
        h = torch.randn(1, 3, 32)
        rows = torch.full((1, 3, 2, 2), -1, dtype=torch.long)
        self.assertTrue(torch.equal(model(h, rows), h))
        model.clear_compact_grads()
        rows[0, 1, 0, 0] = 0
        out = model(h, rows)
        self.assertEqual(out.shape, h.shape)
        self.assertTrue(torch.equal(out[0, 0], h[0, 0]))
        self.assertTrue(torch.equal(out[0, 2], h[0, 2]))
        out.sum().backward()
        self.assertIsNone(model.table.grad)
        self.assertEqual(set(model.compact_row_grads()), {(0, 0, 0)})
        model.clear_compact_grads()

    def test_compact_gradient_is_selected_only(self):
        model = make_model()
        h, target, rows, mask = sequence_task(0)
        out = model(h, rows, mask)
        loss = ((out - target) ** 2).mean()
        loss.backward()
        self.assertIsNone(model.table.grad)
        grads = model.compact_row_grads()
        self.assertTrue(grads)
        self.assertLessEqual(len(grads), int(mask.sum()))
        for key, grad in grads.items():
            self.assertIsInstance(key, tuple)
            self.assertTrue(torch.isfinite(grad).all())
        model.clear_compact_grads()

    def test_sparse_step_vectors_match_per_row_oracle(self):
        torch.manual_seed(11)
        table = torch.nn.Parameter(torch.randn(1, 1, 4, 3))
        grads = {(0, 0, 1): torch.randn(3), (0, 0, 3): torch.randn(3)}
        opt = SparseRowAdamW(table, lr=0.01)
        initial = table.detach().clone()
        opt.step_grads(grads)
        expected = initial.clone()
        m = {key: torch.zeros(3) for key in grads}
        v = {key: torch.zeros(3) for key in grads}
        for key in sorted(grads):
            g = grads[key]
            m[key] = 0.9 * m[key] + 0.1 * g
            v[key] = 0.999 * v[key] + 0.001 * g * g
            expected[key] = initial[key] - 0.01 * (m[key] / 0.1) / ((v[key] / 0.001).sqrt() + 1e-8)
        for key in grads:
            self.assertTrue(torch.allclose(table.data[key], expected[key], atol=1e-7))
        self.assertTrue(torch.equal(table.data[0, 0, 0], initial[0, 0, 0]))
        self.assertEqual(set(opt.state), set(grads))

    def test_invalid_grads_are_atomic(self):
        table = torch.nn.Parameter(torch.zeros(1, 1, 3, 2))
        opt = SparseRowAdamW(table)
        before = table.detach().clone()
        with self.assertRaises(Exception):
            opt.step_grads({(0, 0, 1): torch.full((2,), float("nan"))})
        self.assertTrue(torch.equal(table, before))
        self.assertEqual(opt.state, {})
        with self.assertRaises(Exception):
            opt.step_grads({(0, 0, 9): torch.ones(2)})
        self.assertTrue(torch.equal(table, before))


class IntegrationTests(unittest.TestCase):
    def test_default_disabled_integration_matches_base(self):
        cfg = tiny_lm_config()
        torch.manual_seed(21)
        base = MTPLM(cfg)
        torch.manual_seed(21)
        mem = MemoryMTPLM(cfg, tiny_memory_config())
        base.eval(); mem.eval()
        x, valid, labels = block_tensors(pack([
            Document("d1", "g1", "en", "education", "a short synthetic text")], 32)[0])
        with torch.no_grad():
            a = base(*x, valid, loops=1, readouts=(1,), offset2_depths=(1,))
            b = mem(*x, valid, loops=1, readouts=(1,), offset2_depths=(1,))
        self.assertTrue(torch.allclose(a.logits[1], b.logits[1], atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(a.offset2[1], b.offset2[1], atol=1e-6, rtol=1e-5))

    def test_memory_gradient_flow_and_default_off_identity(self):
        cfg = tiny_lm_config()
        torch.manual_seed(22)
        model = MemoryMTPLM(cfg, tiny_memory_config())
        x, valid, labels = block_tensors(pack([
            Document("d1", "g1", "en", "education", "a short synthetic text")], 32)[0])
        tokens = x[0][0].tolist(); docs = x[1][0].tolist(); pos = x[2][0].tolist()
        rid, mask = address_rows(tokens, docs, pos, valid[0].tolist())
        out = model(*x, valid, loops=1, readouts=(1,), offset2_depths=(1,),
                    memory_rows=rid, memory_valid=mask)
        loss = ntp_loss(out.logits[1], labels[1])
        loss.backward()
        self.assertIsNone(model.memory.table.grad)
        grads = model.memory.compact_row_grads()
        self.assertTrue(grads)
        self.assertIsNotNone(model.memory.W_mem.weight.grad)
        self.assertIsNotNone(model.memory.W_gate.weight.grad)
        model.memory.clear_compact_grads()

    def test_recurrent_cache_parity_and_owner_rejection(self):
        cfg = tiny_lm_config()
        torch.manual_seed(24)
        model = MemoryMTPLM(cfg, tiny_memory_config()).eval()
        x, valid, _ = block_tensors(pack([
            Document("c1", "g1", "en", "education", "cache parity text")], 32)[0])
        with torch.no_grad():
            plain = model(*x, valid, loops=1, readouts=(1,), offset2_depths=(1,))
            cached = model(*x, valid, loops=1, readouts=(1,), offset2_depths=(1,),
                           use_cache=True)
        self.assertIsNotNone(cached.cache)
        self.assertTrue(torch.allclose(plain.logits[1], cached.logits[1],
                                       atol=1e-5, rtol=1e-4))
        other = MemoryMTPLM(cfg, tiny_memory_config()).eval()
        with self.assertRaises(ValueError):
            with torch.no_grad():
                other(*x, valid, loops=1, readouts=(1,), offset2_depths=(1,),
                      use_cache=True, cache=cached.cache)

    def test_address_json_roundtrip_and_cache_rejection(self):
        a = NgramAddresser(NgramConfig(tokenizer_sha256="a" * 64, heads=1,
                                       rows_per_head=32, row_dim=8, vocab_size=64))
        first = a.process_chunk([1, 10, 11, 12], [0] * 4, [0, 1, 2, 3], [True] * 4)
        state = json.loads(json.dumps(a.export_state()))
        b = NgramAddresser(NgramConfig(tokenizer_sha256="a" * 64, heads=1,
                                       rows_per_head=32, row_dim=8, vocab_size=64))
        b.resume_state(state)
        rest = b.process_chunk([13, 14], [0, 0], [4, 5], [True, True])
        full = NgramAddresser(NgramConfig(tokenizer_sha256="a" * 64, heads=1,
                                          rows_per_head=32, row_dim=8, vocab_size=64)).process_chunk(
            [1, 10, 11, 12, 13, 14], [0] * 6, list(range(6)), [True] * 6)
        self.assertEqual(first + rest, full)
        bad = copy.deepcopy(state); bad["config"]["heads"] = 2
        with self.assertRaises(Exception):
            b.resume_state(bad)

    def test_tiny_integrated_mtp_learning_and_held_documents(self):
        train_docs = [
            Document("t1", "g1", "en", "education", "the cat sat on the mat"),
            Document("t2", "g1", "en", "education", "the dog sat on the log"),
            Document("t3", "g2", "en", "education", "a cat saw a dog"),
            Document("t4", "g2", "en", "education", "a dog saw a cat"),
        ]
        held_docs = [
            Document("h1", "h1", "en", "education", "the cat saw a log"),
            Document("h2", "h1", "en", "education", "a dog sat on the mat"),
        ]
        train_blocks = [b for b in pack(train_docs, 32) if b["valid"][0]]
        held_blocks = [b for b in pack(held_docs, 32) if b["valid"][0]]
        self.assertTrue(train_blocks and held_blocks)
        cfg = tiny_lm_config()
        torch.manual_seed(23)
        model = MemoryMTPLM(cfg, tiny_memory_config())
        sparse = SparseRowAdamW(model.memory.table, lr=0.05)
        dense = torch.optim.AdamW([model.memory.W_mem.weight,
                                   model.memory.W_gate.weight], lr=0.01)
        losses = []
        for step in range(32):
            block = train_blocks[step % len(train_blocks)]
            x, valid, labels = block_tensors(block)
            tokens = x[0][0].tolist(); docs = x[1][0].tolist(); pos = x[2][0].tolist()
            rid, mask = address_rows(tokens, docs, pos, valid[0].tolist())
            model.zero_grad(set_to_none=True)
            out = model(*x, valid, loops=1, readouts=(1,), offset2_depths=(1,),
                        memory_rows=rid, memory_valid=mask)
            loss = ntp_loss(out.logits[1], labels[1]) + 0.1 * ntp_loss(
                out.offset2[1], labels[2])
            self.assertTrue(bool(torch.isfinite(loss)))
            loss.backward()
            sparse.step_grads(model.memory.compact_row_grads())
            dense.step()
            model.memory.clear_compact_grads()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], losses[0], (losses[0], losses[-1]))
        held = []
        with torch.no_grad():
            for block in held_blocks:
                x, valid, labels = block_tensors(block)
                tokens = x[0][0].tolist(); docs = x[1][0].tolist(); pos = x[2][0].tolist()
                rid, mask = address_rows(tokens, docs, pos, valid[0].tolist())
                out = model(*x, valid, loops=1, readouts=(1,), offset2_depths=(1,),
                            memory_rows=rid, memory_valid=mask)
                held.append(float((ntp_loss(out.logits[1], labels[1]) +
                                   0.1 * ntp_loss(out.offset2[1], labels[2])).detach()))
        self.assertTrue(all(math.isfinite(value) for value in held))
        print("T0076_LM " + json.dumps({"train_initial": losses[0],
                                        "train_final": losses[-1],
                                        "held": held, "steps": 32,
                                        "parameters": model.parameter_count()},
                                       sort_keys=True))


if __name__ == "__main__":
    unittest.main()
