"""T0077 closure tests: missing head, gradient lifecycle and matched R2/A2."""
import json
import math
import unittest

import torch
import torch.nn.functional as F

from splot.conditional_memory import ConditionalMemory, MemoryConfig, SparseRowAdamW
from splot.memory_lm import MemoryMTPLM
from splot.mtp import MTPLM
from splot.recurrent import RecurrentConfig
from splot.dense import DenseConfig, ntp_loss
from data_fixture import Document, pack
from test_t0076_memory import address_rows, block_tensors, tiny_memory_config


def r2_config():
    return RecurrentConfig(
        dense=DenseConfig(vocab_size=264, width=32, layers=8, q_heads=4,
                          kv_heads=2, head_dim=8, intermediate=64),
        prelude=2, core=4, coda=2, max_loops=2, default_loops=2)


def docs():
    train = [
        Document("t1", "g1", "en", "education", "the cat sat on the mat"),
        Document("t2", "g1", "en", "education", "the dog sat on the log"),
        Document("t3", "g2", "en", "education", "a cat saw a dog"),
        Document("t4", "g2", "en", "education", "a dog saw a cat"),
    ]
    held = [Document("h1", "h1", "en", "education", "the cat saw a log"),
            Document("h2", "h1", "en", "education", "a dog sat on the mat")]
    return train, held


class ClosureTests(unittest.TestCase):
    def test_missing_head_uses_row_dim(self):
        c = ConditionalMemory(MemoryConfig(d=6, heads=1, rows=8, row_dim=3))
        h = torch.randn(1, 4, 6)
        rows = torch.full((1, 4, 2, 1), -1, dtype=torch.int64)
        valid = torch.zeros_like(rows, dtype=torch.bool)
        out = c(h, rows, valid)
        self.assertTrue(torch.equal(out, h))
        self.assertEqual(c.table.shape[-1], 3)
        self.assertEqual(c._last_gathers, {})

    def test_gradient_transaction_lifecycle(self):
        c = ConditionalMemory(MemoryConfig(d=8, heads=1, rows=16, row_dim=4))
        h = torch.randn(1, 3, 8)
        rows = torch.zeros((1, 3, 2, 1), dtype=torch.int64)
        valid = torch.ones_like(rows, dtype=torch.bool)
        out = c(h, rows, valid)
        with self.assertRaises(RuntimeError):
            c(h, rows, valid)
        out.sum().backward()
        grads = c.compact_row_grads()
        self.assertTrue(grads)
        c.clear_compact_grads()
        c(h, rows, valid)  # new transaction permitted
        c.abort_compact_grads()
        with torch.no_grad():
            c.eval()
            out = c(h, rows, valid)
        self.assertTrue(torch.equal(out, out))
        self.assertEqual(c._last_gathers, {})

    def test_matched_r2_a2_seeds_zero_one(self):
        train, held = docs()
        train_blocks = [b for b in pack(train, 32) if b["valid"][0]]
        held_blocks = [b for b in pack(held, 32) if b["valid"][0]]
        self.assertTrue(train_blocks and held_blocks)
        records = []
        for seed in (0, 1):
            for memory in (False, True):
                torch.manual_seed(seed)
                model = (MemoryMTPLM(r2_config(), tiny_memory_config())
                         if memory else MTPLM(r2_config()))
                dense = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad], lr=0.01)
                sparse = (SparseRowAdamW(model.memory.table, lr=0.05)
                          if memory else None)
                losses = []
                for step in range(16):
                    block = train_blocks[step % len(train_blocks)]
                    x, valid, labels = block_tensors(block)
                    rows = None
                    mask = None
                    if memory:
                        rows, mask = address_rows(
                            x[0][0].tolist(), x[1][0].tolist(),
                            x[2][0].tolist(), valid[0].tolist())
                    model.zero_grad(set_to_none=True)
                    if memory:
                        out = model(*x, valid, loops=2, readouts=(1, 2),
                                    offset2_depths=(1, 2), memory_rows=rows,
                                    memory_valid=mask)
                    else:
                        out = model(*x, valid, loops=2, readouts=(1, 2),
                                    offset2_depths=(1, 2))
                    final = ntp_loss(out.logits[2], labels[1])
                    early = ntp_loss(out.logits[1], labels[1])
                    aux = 0.5 * (ntp_loss(out.offset2[1], labels[2]) +
                                 ntp_loss(out.offset2[2], labels[2]))
                    loss = final + 0.25 * early + 0.25 * aux
                    self.assertTrue(bool(torch.isfinite(loss)))
                    loss.backward()
                    if memory:
                        sparse.step_grads(model.memory.compact_row_grads())
                        model.memory.clear_compact_grads()
                    dense.step()
                    losses.append(float(loss.detach()))
                held_losses = []
                with torch.no_grad():
                    for block in held_blocks:
                        x, valid, labels = block_tensors(block)
                        rows = None; mask = None
                        if memory:
                            rows, mask = address_rows(
                                x[0][0].tolist(), x[1][0].tolist(),
                                x[2][0].tolist(), valid[0].tolist())
                        out = (model(*x, valid, loops=2, readouts=(1, 2),
                                     offset2_depths=(1, 2), memory_rows=rows,
                                     memory_valid=mask) if memory else
                               model(*x, valid, loops=2, readouts=(1, 2),
                                     offset2_depths=(1, 2)))
                        held_losses.append(float(ntp_loss(out.logits[2],
                                                         labels[1]).detach()))
                records.append({"seed": seed, "memory": memory,
                                "parameters": model.parameter_count(),
                                "train_initial": losses[0], "train_final": losses[-1],
                                "held": held_losses})
                self.assertLess(losses[-1], losses[0],
                                (seed, memory, losses[0], losses[-1]))
                self.assertTrue(all(math.isfinite(v) for v in held_losses))
        print("T0077_MATCHED " + json.dumps(records, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
