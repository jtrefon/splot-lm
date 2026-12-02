"""CPU oracle for T0072 opt-in B1/T1 selected-expert dispatch."""
from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot.dense import DenseConfig
from splot.moe import SparseFFN
from splot.recurrent import RecurrentConfig
from splot.sparse import SPLOTLM


def route_equal(a, b):
    return (torch.equal(a.indices, b.indices)
            and torch.equal(a.selected, b.selected)
            and torch.allclose(a.probabilities, b.probabilities, atol=1e-6, rtol=1e-6)
            and torch.allclose(a.weights, b.weights, atol=1e-6, rtol=1e-6))


def call_counts(module, x, valid, no_grad=True):
    counts = Counter()
    handles = [expert.register_forward_hook(
        lambda m, i, o, e=index: counts.update([e]))
        for index, expert in enumerate(module.experts)]
    try:
        context = torch.no_grad() if no_grad else torch.enable_grad()
        with context:
            out, route = module(x, valid)
    finally:
        for handle in handles:
            handle.remove()
    return out, route, counts


class SparseDispatchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.module = SparseFFN(8, 16, experts=8, topk=2)
        self.module.eval()
        self.x = torch.randn(1, 1, 8)
        self.valid = torch.ones(1, 1, dtype=torch.bool)

    def reference(self, x=None, valid=None):
        self.module.disable_fast_decode()
        return call_counts(self.module, self.x if x is None else x,
                           self.valid if valid is None else valid)

    def fast(self, x=None, valid=None):
        self.module.enable_fast_decode()
        self.module.reset_fast_decode_stats()
        return call_counts(self.module, self.x if x is None else x,
                           self.valid if valid is None else valid)

    def test_exact_route_weights_output_and_selected_calls(self):
        ref_out, ref_route, ref_calls = self.reference()
        fast_out, fast_route, fast_calls = self.fast()
        self.assertTrue(torch.equal(ref_out, fast_out))
        self.assertTrue(route_equal(ref_route, fast_route))
        self.assertEqual(set(fast_calls), set(ref_calls))
        self.assertEqual(len(fast_calls), 2)
        stats = self.module.fast_decode_stats()
        self.assertEqual(stats["fast_calls"], 1)
        self.assertEqual(stats["selected_experts"], 2)
        self.assertEqual(stats["selected_id_reads"], 1)

    def test_tie_router(self):
        with torch.no_grad():
            self.module.router.weight.zero_()
        ref_out, ref_route, _ = self.reference()
        fast_out, fast_route, _ = self.fast()
        self.assertTrue(torch.equal(ref_out, fast_out))
        self.assertTrue(route_equal(ref_route, fast_route))

    def test_invalid_mask_and_fallbacks(self):
        invalid = torch.zeros(1, 1, dtype=torch.bool)
        ref_out, ref_route, ref_calls = self.reference(valid=invalid)
        fast_out, fast_route, fast_calls = self.fast(valid=invalid)
        self.assertTrue(torch.equal(ref_out, fast_out))
        self.assertTrue(route_equal(ref_route, fast_route))
        self.assertEqual(len(ref_calls), 0)
        self.assertEqual(len(fast_calls), 0)
        # T2/T3 and noncontiguous fallback exactly.
        for shape in ((1, 2, 8), (1, 3, 8)):
            x = torch.randn(*shape)
            valid = torch.ones(shape[:2], dtype=torch.bool)
            r, _, _ = self.reference(x=x, valid=valid)
            f, _, _ = self.fast(x=x, valid=valid)
            self.assertTrue(torch.equal(r, f))
            self.assertEqual(self.module.fast_decode_stats()["fallback_calls"], 1)
            self.assertIn("not_b1t1", self.module.fast_decode_stats()["fallback_reasons"])
        base = torch.randn(1, 1, 16)
        x = base[..., ::2]
        r, _, _ = self.reference(x=x)
        f, _, _ = self.fast(x=x)
        self.assertTrue(torch.equal(r, f))
        self.assertIn("layout", self.module.fast_decode_stats()["fallback_reasons"])

    def test_training_and_grad_fallback(self):
        self.module.train()
        self.module.disable_fast_decode()
        with torch.no_grad():
            ref_out, _ = self.module(self.x, self.valid)
        self.module.enable_fast_decode(); self.module.reset_fast_decode_stats()
        with torch.no_grad():
            fast_out, _ = self.module(self.x, self.valid)
        self.assertTrue(torch.equal(ref_out, fast_out))
        self.assertIn("training", self.module.fast_decode_stats()["fallback_reasons"])
        self.module.eval()
        self.module.disable_fast_decode()
        ref_out, _ = self.module(self.x, self.valid)
        self.module.enable_fast_decode(); self.module.reset_fast_decode_stats()
        fast_out, _ = self.module(self.x, self.valid)
        self.assertTrue(torch.equal(ref_out, fast_out))
        self.assertIn("grad_enabled", self.module.fast_decode_stats()["fallback_reasons"])

    def test_tiny_splot_multiple_pools_depth_and_cache(self):
        torch.manual_seed(19)
        dense = DenseConfig(vocab_size=64, width=16, layers=8, q_heads=2,
                            kv_heads=1, head_dim=4, intermediate=32,
                            eps=1e-5, init_std=.02, rope_theta=10000)
        config = RecurrentConfig(dense=dense, prelude=2, core=4, coda=2,
                                 max_loops=4, default_loops=2,
                                 gdn_algorithm="scan")
        model = SPLOTLM(config, expert_intermediate=16)
        model.eval()
        x = torch.tensor([[7]], dtype=torch.long)
        doc = torch.zeros_like(x)
        pos = torch.zeros_like(x)
        valid = torch.ones_like(x, dtype=torch.bool)

        def run(fast):
            model.enable_sparse_fast_decode() if fast else model.disable_sparse_fast_decode()
            model.reset_sparse_fast_decode_stats()
            with torch.no_grad():
                out = model(x, doc, pos, valid, loops=2, readouts=(1, 2),
                            offset2_depths=(1,), use_cache=True)
            return out, model.sparse_fast_decode_stats()

        ref, _ = run(False)
        fast, stats = run(True)
        self.assertTrue(torch.equal(ref.logits[2], fast.logits[2]))
        self.assertEqual(len(stats), 4)
        for value in stats.values():
            self.assertEqual(value["fast_calls"], 2)
            self.assertEqual(value["fallback_calls"], 0)
        # Invalid T2 prefill uses reference fallback in all pools.
        x2 = torch.tensor([[7, 8]], dtype=torch.long)
        model.disable_sparse_fast_decode()
        with torch.no_grad():
            ref2 = model(x2, torch.zeros_like(x2), torch.arange(2)[None, :],
                         torch.ones_like(x2, dtype=torch.bool), loops=2,
                         readouts=(1, 2), offset2_depths=(1,), use_cache=True)
        model.enable_sparse_fast_decode()
        with torch.no_grad():
            fast2 = model(x2, torch.zeros_like(x2), torch.arange(2)[None, :],
                          torch.ones_like(x2, dtype=torch.bool), loops=2,
                          readouts=(1, 2), offset2_depths=(1,), use_cache=True)
        self.assertTrue(torch.equal(ref2.logits[2], fast2.logits[2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
