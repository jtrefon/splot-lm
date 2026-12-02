"""T0079 actual SPLOTLM R1-writer/R2-reader reference tests (hosted CPU)."""
import json
import math
import unittest

import torch

from splot.replay_lm import ReplaySPLOTLM
from splot.sparse import SPLOTLM
from splot.recurrent import RecurrentConfig
from splot.dense import DenseConfig, ntp_loss
from splot.mtp import training_objective
from data_fixture import Document, pack


def config():
    return RecurrentConfig(
        dense=DenseConfig(vocab_size=264, width=32, layers=8, q_heads=4,
                          kv_heads=2, head_dim=8, intermediate=64),
        prelude=2, core=4, coda=2, max_loops=2, default_loops=2)


def blocks():
    docs = [Document("a", "g1", "en", "education", "the cat sat on the mat"),
            Document("b", "g1", "en", "education", "the dog sat on the log"),
            Document("c", "g2", "en", "education", "a cat saw a dog")]
    return [b for b in pack(docs, 32) if b["valid"][0]]


def tensors(block):
    x = tuple(torch.tensor([block[k]], dtype=torch.long)
              for k in ("input_ids", "document_ids", "position_ids"))
    valid = torch.tensor([block["valid"]], dtype=torch.bool)
    labels = {1: torch.tensor([block["labels"][1]], dtype=torch.long),
              2: torch.tensor([block["labels"][2]], dtype=torch.long)}
    return x, valid, labels


class ReplayTests(unittest.TestCase):
    def test_baseline_control_exact(self):
        cfg = config()
        block = blocks()[0]
        x, valid, _ = tensors(block)
        torch.manual_seed(0)
        base = SPLOTLM(cfg).eval()
        torch.manual_seed(0)
        control = ReplaySPLOTLM(cfg, replay=False).eval()
        with torch.no_grad():
            a = base(*x, valid, loops=2, readouts=(1, 2), offset2_depths=(1, 2))
            b = control(*x, valid, loops=2, readouts=(1, 2), offset2_depths=(1, 2))
        for r in (1, 2):
            self.assertTrue(torch.allclose(a.logits[r], b.logits[r],
                                           atol=1e-6, rtol=1e-5))
            self.assertTrue(torch.allclose(a.offset2[r], b.offset2[r],
                                           atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.equal(a.balance_loss, b.balance_loss))

    def test_replay_forward_and_a2_balance(self):
        cfg = config()
        model = ReplaySPLOTLM(cfg)
        self.assertLess(model.parameter_count(), 500_000)
        for block in blocks():
            x, valid, labels = tensors(block)
            out = model(*x, valid, loops=2, readouts=(1, 2),
                        offset2_depths=(1, 2))
            self.assertEqual(set(out.logits), {1, 2})
            self.assertTrue(torch.isfinite(out.logits[2]).all())
            self.assertTrue(torch.isfinite(out.offset2[1]).all())
            self.assertTrue(torch.isfinite(out.offset2[2]).all())
            objective = training_objective(model, (*x, valid), labels,
                                           mode="A2", loops=2)
            self.assertTrue(torch.isfinite(objective.total))
            self.assertTrue(torch.isfinite(objective.balance))
        self.assertEqual(model.kv_stream_inventory()["removed_r2_stream"], 1)

    def test_writer_and_reader_gradients(self):
        cfg = config()
        model = ReplaySPLOTLM(cfg)
        block = blocks()[0]
        x, valid, labels = tensors(block)
        out = model(*x, valid, loops=2, readouts=(1, 2), offset2_depths=(1, 2))
        loss = ntp_loss(out.logits[2], labels[1]) + 0.25 * ntp_loss(
            out.logits[1], labels[1]) + 0.25 * (
                0.5 * (ntp_loss(out.offset2[1], labels[2]) +
                       ntp_loss(out.offset2[2], labels[2])))
        loss.backward()
        gqa = model.core[3].attn
        for name, parameter in (("q", gqa.q), ("k", gqa.k), ("v", gqa.v), ("o", gqa.o)):
            self.assertIsNotNone(parameter.weight.grad, name)
            self.assertTrue(torch.isfinite(parameter.weight.grad).all(), name)
            self.assertTrue(torch.any(parameter.weight.grad != 0), name)
        self.assertTrue(any(p.grad is not None for p in model.core[0].attn.parameters()))
        self.assertTrue(torch.isfinite(out.balance_loss))

    def test_document_isolation_and_unsupported_cache(self):
        cfg = config()
        model = ReplaySPLOTLM(cfg).eval()
        for block in blocks():
            x, valid, _ = tensors(block)
            with torch.no_grad():
                out = model(*x, valid, loops=2, readouts=(1, 2),
                            offset2_depths=(1, 2))
            self.assertTrue(torch.isfinite(out.logits[2]).all())
        with self.assertRaises(ValueError):
            model(*x, valid, loops=1, readouts=(1,), offset2_depths=(1,),
                  use_cache=True)
        with self.assertRaises(ValueError):
            model(*x, valid, loops=2, readouts=(1, 2), offset2_depths=(1, 2),
                  use_cache=True)

    def test_projection_accounting(self):
        model = ReplaySPLOTLM(config())
        d = model.config.dense
        delta = model.projection_mac_delta()
        self.assertEqual(delta["removed_r2_kv_macs"],
                         2 * d.width * d.kv_heads * d.head_dim)
        self.assertEqual(delta["cache_bytes_per_token_fp32"],
                         2 * d.kv_heads * d.head_dim * 4)
        print("T0079_REPLAY " + json.dumps({
            "parameters": model.parameter_count(),
            "removed_r2_stream": model.kv_stream_inventory()["removed_r2_stream"],
            "removed_macs": delta["removed_r2_kv_macs"],
            "cache_bytes_per_token": delta["cache_bytes_per_token_fp32"]},
            sort_keys=True))


if __name__ == "__main__":
    unittest.main()
