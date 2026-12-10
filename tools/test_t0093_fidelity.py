"""Focused tests for T0093 paired fidelity metrics and paired attention."""
from __future__ import annotations

import unittest

import torch

from splot.long_context import (E4M3Codebook, PackedKVCache,
                                dense_gqa_attention)
from t0093_fidelity import (ARM_SPECS, _attention_metrics, _logit_metrics,
                            _paired_attention_and_codec)
from t0093_precision import _moe_forward_override
from splot import DenseConfig, RecurrentConfig
from splot.sparse import SPLOTLM
from pathlib import Path as _Path
import json as _json


def make_cache(dtype="bf16", T=37, heads=2, dim=64, page=8):
    codebook = E4M3Codebook("cpu")
    torch.manual_seed(21)
    k = torch.randn(T, heads, dim)
    v = torch.randn(T, heads, dim)
    cache = PackedKVCache(object(), dtype, kv_heads=heads, head_dim=dim,
                          device="cpu", page_size=page, capacity=T,
                          codebook=codebook)
    cache.append(k, v, torch.arange(T), torch.zeros(T, dtype=torch.long))
    return cache, codebook


class ForcedRoutingTests(unittest.TestCase):
    def test_forced_override_identity(self):
        config = _json.loads(
            (_Path(__file__).resolve().parents[1]
             / "configs/experiments/splot-nano-v16384-fp32-chunk64.json"
             ).read_text())
        dense = DenseConfig(**config["dense"])
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        torch.manual_seed(42)
        model = SPLOTLM(recurrence,
                        expert_intermediate=config["expert_intermediate"])
        model.eval()
        block = model.core[0]
        torch.manual_seed(43)
        x = torch.randn(1, 8, dense.width)
        valid = torch.ones(1, 8, dtype=torch.bool)
        with torch.no_grad():
            left, route = block.moe(x, valid, pass_id=1)
            right, _ = _moe_forward_override(
                block.moe, x, valid, 1,
                {"selected": route.selected, "weights": route.weights})
            indices, _ = _moe_forward_override(
                block.moe, x, valid, 1,
                {"selected": route.selected})
        self.assertTrue(torch.equal(left, right))
        self.assertTrue(torch.equal(left, indices))


class PairedAttentionTests(unittest.TestCase):
    def test_bf16_paired_matches_dense_across_key_tiles(self):
        cache, codebook = make_cache("bf16")
        torch.manual_seed(22)
        q = torch.randn(37, 6, 64)
        pos = torch.arange(37)
        doc = torch.zeros(37, dtype=torch.long)
        valid = torch.ones(37, dtype=torch.bool)
        dense = dense_gqa_attention(q, cache, pos, doc, valid)
        for key_tile in (7, 16, 64):
            paired, codec = _paired_attention_and_codec(
                cache, q, pos, pos, doc, ARM_SPECS["bf16"], codebook,
                key_tile)
            self.assertLess((paired - dense).abs().max().item(), 2e-5,
                            key_tile)
            self.assertLess(codec["normalized_rmse"], 1e-6)

    def test_group32_paired_error_is_codec_scale(self):
        cache, codebook = make_cache("bf16")
        torch.manual_seed(23)
        q = torch.randn(37, 6, 64)
        pos = torch.arange(37)
        doc = torch.zeros(37, dtype=torch.long)
        paired, codec = _paired_attention_and_codec(
            cache, q, pos, pos, doc, ARM_SPECS["fp8g32"], codebook, 8)
        self.assertLess(codec["normalized_rmse"], 0.1)
        self.assertTrue(torch.isfinite(paired).all())

    def test_attention_metrics_identical_and_shifted(self):
        torch.manual_seed(24)
        reference = torch.randn(5, 3, 64)
        metrics = _attention_metrics(reference, reference.clone())
        self.assertEqual(metrics["normalized_rmse"], 0.0)
        self.assertAlmostEqual(metrics["min_cosine"], 1.0, places=6)
        self.assertEqual(metrics["zero_heads"], 0)
        shifted = reference.clone()
        shifted[:, 0, :] = 0.0
        metrics = _attention_metrics(reference, shifted)
        self.assertGreater(metrics["normalized_rmse"], 0.0)
        self.assertEqual(metrics["zero_heads"], 1)

    def test_logit_metrics(self):
        torch.manual_seed(25)
        reference = torch.randn(1, 16)
        metrics = _logit_metrics(reference, reference.clone())
        self.assertEqual(metrics["normalized_rmse"], 0.0)
        self.assertEqual(metrics["top1"], 1.0)
        self.assertEqual(metrics["top10_overlap"], 1.0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
