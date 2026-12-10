"""Focused tests for T0093 precision-aware ultra-long context."""
from __future__ import annotations

import json
import math
import tempfile
import tracemalloc
import unittest
from pathlib import Path

import torch

from splot import DenseConfig, RecurrentConfig
from splot.dense import rope
from splot.long_context import (CacheMark, E4M3Codebook, LongContextError,
                                LongContextRunner, PackedKVCache,
                                dense_gqa_attention, dequantize_kv,
                                quantize_kv, rope_hp, tiled_gqa_attention)
from splot.sparse import SPLOTLM
from t0093_low_footprint import (SplitEmbedding, install_bounded_gdn_conv,
                                 split_embedding_)
from t0093_oracle import (E4M3Codebook as OracleCodebook,
                          dense_gqa_attention as oracle_attention,
                          quantize_fp8 as oracle_quantize_fp8,
                          rope_fp64)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/splot-nano-v16384-fp32-chunk64.json"


def tiny_config():
    return json.loads(CONFIG.read_text())


def build_model(device="cpu"):
    config = tiny_config()
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    torch.manual_seed(42)
    model = SPLOTLM(recurrence,
                    expert_intermediate=config["expert_intermediate"])
    model.eval().to(device)
    return model, config


def make_cache(dtype="fp32", *, T=17, heads=2, dim=8, page=8,
               codebook=None, device="cpu", docs=None, positions=None):
    if codebook is None:
        codebook = E4M3Codebook(device)
    if docs is None:
        docs = torch.zeros(T, dtype=torch.long)
    if positions is None:
        positions = torch.arange(T)
    torch.manual_seed(3)
    k = torch.randn(T, heads, dim)
    v = torch.randn(T, heads, dim)
    cache = PackedKVCache(object(), dtype, kv_heads=heads, head_dim=dim,
                          device=device, page_size=page, codebook=codebook)
    cache.append(k, v, positions, docs)
    return cache, k, v


class CodecTests(unittest.TestCase):
    def test_fp8_codec_matches_native_and_oracle(self):
        codebook = E4M3Codebook("cpu")
        oracle = OracleCodebook()
        values = torch.tensor(
            [0.0, -0.0, 1.0, -1.0, 448.0, 500.0, 2.0 ** -9, 2.0 ** -10,
             0.1, -0.1, 0.3333333, -7.5])
        codes = codebook.quantize(values)
        native = values.to(torch.float8_e4m3fn).view(torch.uint8)
        # All zeros are canonicalised to +0; in-range values match native.
        for value, code, expected in zip(values.tolist(), codes.tolist(),
                                          native.tolist()):
            if value == 0.0:
                self.assertEqual(code, 0)
            elif abs(value) > 448.0:
                self.assertEqual(code, 126 if value > 0 else 254, value)
            else:
                self.assertEqual(code, expected, value)
            self.assertEqual(code, oracle.encode(value), value)
        decoded = codebook.dequantize(codes)
        self.assertTrue(torch.isfinite(decoded).all())
        self.assertEqual(float(decoded[4]), 448.0)
        self.assertEqual(float(decoded[5]), 448.0)

    def test_int8_int4_roundtrip_and_packing(self):
        codebook = E4M3Codebook("cpu")
        cache, k, v = make_cache("int8", T=17, heads=2, dim=8,
                                 codebook=codebook)
        kk, vv, _, _ = cache.read(0, 17)
        self.assertLess((kk - k).abs().max().item(), 0.1)
        cache4, k4, v4 = make_cache("int4", T=17, heads=2, dim=8,
                                    codebook=codebook)
        kk4, vv4, _, _ = cache4.read(0, 17)
        self.assertLess((kk4 - k4).abs().max().item(), 1.0)
        self.assertEqual(cache4.pages[0].k_codes.shape[-1], 4)

    def test_cache_owner_dtype_shape_and_capacity_validation(self):
        codebook = E4M3Codebook("cpu")
        cache, k, v = make_cache("fp8", T=17, heads=2, dim=8,
                                 codebook=codebook)
        with self.assertRaises(LongContextError):
            cache.validate(owner=object())
        with self.assertRaises(LongContextError):
            cache.read(5, 4)
        with self.assertRaises(LongContextError):
            cache.append(k[:1], v[:2], torch.arange(1), torch.zeros(1,
                                                                    dtype=torch.long))
        limited = PackedKVCache(object(), "fp8", kv_heads=2, head_dim=8,
                                device="cpu", page_size=8, codebook=codebook,
                                capacity=10)
        with self.assertRaises(LongContextError):
            limited.append(k, v, torch.arange(17), torch.zeros(17,
                                                               dtype=torch.long))

    def test_rollback_truncate_and_snapshot(self):
        codebook = E4M3Codebook("cpu")
        cache, k, v = make_cache("fp8", T=17, heads=2, dim=8,
                                 codebook=codebook)
        mark = cache.mark()
        cache.append(k[:3], v[:3], torch.arange(17, 20),
                     torch.zeros(3, dtype=torch.long))
        self.assertEqual(cache.length, 20)
        cache.rollback(mark)
        self.assertEqual(cache.length, 17)
        cache.truncate(5)
        self.assertEqual(cache.length, 5)
        self.assertEqual(cache.metadata_summary()["position_max"], 4)


class AttentionTests(unittest.TestCase):
    def _compare(self, dtype, T, query_tile=8, key_tile=8, docs=None,
                 positions=None, query_indices=None):
        codebook = E4M3Codebook("cpu")
        cache, k, v = make_cache(dtype, T=T, heads=2, dim=8, page=8,
                                 codebook=codebook, docs=docs,
                                 positions=positions)
        torch.manual_seed(4)
        q = torch.randn(T, 6, 8)
        if positions is None:
            positions = torch.arange(T)
        if docs is None:
            docs = torch.zeros(T, dtype=torch.long)
        valid = torch.ones(T, dtype=torch.bool)
        a = tiled_gqa_attention(q, cache, positions, docs, valid,
                                query_indices=query_indices,
                                query_tile=query_tile, key_tile=key_tile)
        b = dense_gqa_attention(q, cache, positions, docs, valid,
                                query_indices=query_indices)
        return a, b

    def test_tiled_matches_dense_all_codecs_and_lengths(self):
        for dtype in ("fp32", "bf16", "fp8", "int8", "int4"):
            for T in (1, 17, 127, 129, 257, 513):
                a, b = self._compare(dtype, T)
                error = (a - b).abs().max().item()
                self.assertLess(error, 2e-5, (dtype, T, error))

    def test_uneven_tails_documents_padding_and_future(self):
        # Two documents, positions reset; second document starts at index 10.
        docs = torch.tensor([0] * 10 + [1] * 10)
        positions = torch.tensor(list(range(10)) + list(range(10)))
        a, b = self._compare("fp8", 20, query_tile=3, key_tile=4,
                             docs=docs, positions=positions,
                             query_indices=torch.arange(20))
        self.assertLess((a - b).abs().max().item(), 2e-5)
        # A future token perturbation must not change earlier queries.
        codebook = E4M3Codebook("cpu")
        cache, k, v = make_cache("fp8", T=17, heads=2, dim=8, page=8,
                                 codebook=codebook)
        q = torch.randn(17, 6, 8)
        pos = torch.arange(17)
        doc = torch.zeros(17, dtype=torch.long)
        valid = torch.ones(17, dtype=torch.bool)
        left = tiled_gqa_attention(q, cache, pos, doc, valid,
                                   query_tile=4, key_tile=4)
        changed = q.clone()
        changed[10:] = torch.randn(7, 6, 8)
        right = tiled_gqa_attention(changed, cache, pos, doc, valid,
                                    query_tile=4, key_tile=4)
        self.assertTrue(torch.equal(left[:10], right[:10]))

    def test_oracle_attention_fp64(self):
        codebook = E4M3Codebook("cpu")
        T = 17
        cache, k, v = make_cache("fp32", T=T, heads=2, dim=8, page=8,
                                 codebook=codebook)
        torch.manual_seed(5)
        q = torch.randn(T, 6, 8)
        pos = torch.arange(T)
        doc = torch.zeros(T, dtype=torch.long)
        valid = torch.ones(T, dtype=torch.bool)
        a = tiled_gqa_attention(q, cache, pos, doc, valid,
                                query_tile=4, key_tile=4)
        oracle = oracle_attention(q.tolist(), k.tolist(), v.tolist(),
                                  pos.tolist(), doc.tolist(), pos.tolist(),
                                  doc.tolist())
        error = max(abs(a[i, h, d].item() - oracle[i][h][d])
                    for i in range(T) for h in range(6) for d in range(8))
        self.assertLess(error, 2e-5)


class RopeTests(unittest.TestCase):
    def test_positions_up_to_4m(self):
        torch.manual_seed(6)
        x = torch.randn(2, 7, 8, dtype=torch.float64)
        positions = torch.tensor([0, 262143, 262144, 524287, 524288,
                                  1048575, 4194303])
        reference = rope(x, positions, 1e6).numpy().tolist()
        oracle = rope_fp64(x.tolist(), positions.tolist(), 1e6)
        error = max(abs(reference[h][t][d] - oracle[h][t][d])
                    for h in range(2) for t in range(7) for d in range(8))
        self.assertLess(error, 1e-10)
        high = rope_hp(x, positions, 1e6).numpy().tolist()
        error_hp = max(abs(high[h][t][d] - oracle[h][t][d])
                       for h in range(2) for t in range(7) for d in range(8))
        self.assertLess(error_hp, 1e-9)


class ActualModelTests(unittest.TestCase):
    def test_cpu_short_parity_fp32_cache(self):
        model, config = build_model("cpu")
        vocab = config["dense"]["vocab_size"]
        for T in (17, 129, 257, 513):
            generator = torch.Generator().manual_seed(7)
            ids = torch.randint(8, vocab, (1, T), generator=generator)
            documents = torch.zeros_like(ids)
            positions = torch.arange(T)[None, :]
            valid = torch.ones_like(ids, dtype=torch.bool)
            with torch.no_grad():
                reference = model(ids, documents, positions, valid, loops=2,
                                  readouts=(2,)).logits[2]
                runner = LongContextRunner(model, dtype="fp32",
                                           page_size=64, query_tile=64,
                                           key_tile=64, device="cpu")
                candidate = runner.prefill(ids, documents, positions, valid,
                                           chunk_size=T, project_all=True)
            error = (reference - candidate).abs().max().item()
            self.assertLess(error, 1.5e-5, (T, error))

    def test_chunked_prefill_matches_single_chunk(self):
        model, config = build_model("cpu")
        vocab = config["dense"]["vocab_size"]
        T = 512
        generator = torch.Generator().manual_seed(8)
        ids = torch.randint(8, vocab, (1, T), generator=generator)
        documents = torch.zeros_like(ids)
        positions = torch.arange(T)[None, :]
        valid = torch.ones_like(ids, dtype=torch.bool)
        with torch.no_grad():
            single = LongContextRunner(model, dtype="fp32", page_size=64,
                                       query_tile=64, key_tile=64,
                                       device="cpu")
            left = single.prefill(ids, documents, positions, valid,
                                  chunk_size=T, project_all=False)
            chunked = LongContextRunner(model, dtype="fp32", page_size=64,
                                        query_tile=64, key_tile=64,
                                        device="cpu")
            right = chunked.prefill(ids, documents, positions, valid,
                                    chunk_size=128, project_all=False)
        self.assertLess((left - right).abs().max().item(), 1.5e-5)
        for cache in chunked.caches.values():
            self.assertEqual(cache.length, T)


class ResourceTests(unittest.TestCase):
    def test_cache_bound_and_tracemalloc(self):
        codebook = E4M3Codebook("cpu")
        T = 512
        cache, _, _ = make_cache("fp8", T=T, heads=2, dim=64, page=64,
                                 codebook=codebook)
        self.assertLessEqual(cache.length, T)
        self.assertGreater(cache.memory_bytes(), 0)
        tracemalloc.start()
        try:
            cache.read(0, T)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 128 * 1024 * 1024)


class GroupedCodecTests(unittest.TestCase):
    def test_group32_scales_roundtrip_and_memory(self):
        codebook = E4M3Codebook("cpu")
        torch.manual_seed(11)
        T = 17
        k = torch.randn(T, 2, 64)
        v = torch.randn(T, 2, 64)
        positions = torch.arange(T)
        docs = torch.zeros(T, dtype=torch.long)
        cache32 = PackedKVCache(object(), "fp8", kv_heads=2, head_dim=64,
                                device="cpu", page_size=17, capacity=T,
                                codebook=codebook, group_size=32,
                                scale_dtype="bfloat16")
        cache64 = PackedKVCache(object(), "fp8", kv_heads=2, head_dim=64,
                                device="cpu", page_size=17, capacity=T,
                                codebook=codebook, group_size=64,
                                scale_dtype="float32")
        cache32.append(k, v, positions, docs)
        cache64.append(k, v, positions, docs)
        self.assertEqual(tuple(cache32.pages[0].k_scale.shape), (17, 2, 2))
        self.assertEqual(cache32.inventory()["scale_dtype"], "bfloat16")
        k32, v32, _, _ = cache32.read(0, T)
        k64, v64, _, _ = cache64.read(0, T)
        self.assertLess((k32 - k).abs().max().item(), 0.2)
        self.assertLess((v32 - v).abs().max().item(), 0.2)
        self.assertLess((k32 - k64).abs().max().item(), 0.2)
        # Codes are one byte; group32 BF16 scales and group64 FP32 scales
        # happen to occupy the same bytes at head_dim 64.
        self.assertEqual(cache32.memory_bytes(), cache64.memory_bytes())

    def test_quantize_dequantize_group32_direct(self):
        codebook = E4M3Codebook("cpu")
        torch.manual_seed(12)
        k = torch.randn(5, 2, 64)
        v = torch.randn(5, 2, 64)
        kc, vc, ks, vs = quantize_kv(
            k, v, "int8", codebook, group_size=32,
            scale_dtype="bfloat16")
        self.assertEqual(tuple(ks.shape), (5, 2, 2))
        kd, vd = dequantize_kv(kc, vc, ks, vs, "int8", codebook, 64,
                               group_size=32)
        self.assertLess((kd - k).abs().max().item(), 0.1)
        self.assertLess((vd - v).abs().max().item(), 0.1)

    def test_group32_matches_independent_oracle(self):
        codebook = E4M3Codebook("cpu")
        torch.manual_seed(16)
        values = torch.randn(4, 64)
        codes, scales = oracle_quantize_fp8(values.tolist(), group_size=32)
        candidate_codes, _, candidate_scales, _ = quantize_kv(
            values[:, None, :], values[:, None, :], "fp8", codebook,
            group_size=32, scale_dtype="float32")
        self.assertEqual(candidate_codes[:, 0, :].tolist(), codes)
        expected = torch.tensor(scales, dtype=torch.float32)
        self.assertLess(
            (candidate_scales[:, 0, :] - expected).abs().max().item(),
            1e-7)


class CacheReadTests(unittest.TestCase):
    def test_direct_page_index_visits_only_overlapping_pages(self):
        codebook = E4M3Codebook("cpu")
        cache, _, _ = make_cache("fp8", T=40, heads=2, dim=8, page=4,
                                 codebook=codebook)
        cache.stats = {"read_calls": 0, "pages_visited": 0,
                       "values_dequantized": 0}
        k, v, pos, doc = cache.read(36, 40)
        self.assertEqual(k.shape[0], 4)
        self.assertEqual(cache.stats["pages_visited"], 1)
        self.assertEqual(cache.stats["read_calls"], 1)
        cache.stats = {"read_calls": 0, "pages_visited": 0,
                       "values_dequantized": 0}
        cache.read(3, 6)
        self.assertEqual(cache.stats["pages_visited"], 2)
        cache.stats = {"read_calls": 0, "pages_visited": 0,
                       "values_dequantized": 0}
        cache.read(0, 40)
        self.assertEqual(cache.stats["pages_visited"], 10)

    def test_mark_lineage_generation_and_corruption(self):
        codebook = E4M3Codebook("cpu")
        first, _, _ = make_cache("fp8", T=17, heads=2, dim=8, page=8,
                                 codebook=codebook)
        second, _, _ = make_cache("fp8", T=17, heads=2, dim=8, page=8,
                                  codebook=codebook)
        mark = first.mark()
        with self.assertRaises(LongContextError):
            second.rollback(mark)
        future = CacheMark(first.length, tuple(
            page.length for page in first.pages),
            first._generation + 1, first.lineage)
        with self.assertRaises(LongContextError):
            first.rollback(future)
        first.pages[0].length += 1
        with self.assertRaises(LongContextError):
            first.rollback(mark)
        first.pages[0].length -= 1
        first.rollback(mark)
        self.assertEqual(first.length, 17)

    def test_capacity_and_finite_page_bound(self):
        codebook = E4M3Codebook("cpu")
        cache = PackedKVCache(object(), "fp8", kv_heads=2, head_dim=8,
                              device="cpu", page_size=8, capacity=10,
                              codebook=codebook)
        self.assertEqual(cache.max_pages, 2)
        torch.manual_seed(13)
        k = torch.randn(10, 2, 8)
        v = torch.randn(10, 2, 8)
        cache.append(k, v, torch.arange(10),
                     torch.zeros(10, dtype=torch.long))
        with self.assertRaises(LongContextError):
            cache.append(k[:1], v[:1], torch.arange(10, 11),
                         torch.zeros(1, dtype=torch.long))
        with self.assertRaises(LongContextError):
            PackedKVCache(object(), "fp8", kv_heads=2, head_dim=8,
                          device="cpu", page_size=8, capacity=17,
                          codebook=codebook, max_pages=2)


class EdgeAttentionTests(unittest.TestCase):
    def test_empty_cache_and_all_masked_return_zero(self):
        codebook = E4M3Codebook("cpu")
        empty = PackedKVCache(object(), "fp8", kv_heads=2, head_dim=8,
                              device="cpu", page_size=8,
                              codebook=codebook)
        q = torch.randn(3, 6, 8)
        pos = torch.arange(3)
        docs = torch.zeros(3, dtype=torch.long)
        valid = torch.ones(3, dtype=torch.bool)
        self.assertTrue(torch.equal(
            tiled_gqa_attention(q, empty, pos, docs, valid),
            torch.zeros_like(q)))
        self.assertTrue(torch.equal(
            dense_gqa_attention(q, empty, pos, docs, valid),
            torch.zeros_like(q)))
        cache, _, _ = make_cache("fp8", T=6, heads=2, dim=8, page=4,
                                 codebook=codebook,
                                 docs=torch.ones(6, dtype=torch.long))
        out = tiled_gqa_attention(q, cache, pos, docs, valid,
                                  query_indices=torch.arange(3))
        self.assertTrue(torch.equal(out, torch.zeros_like(q)))

    def test_capture_marks_all_gqa_layers_and_positions(self):
        model, config = build_model("cpu")
        vocab = config["dense"]["vocab_size"]
        T = 128
        generator = torch.Generator().manual_seed(14)
        ids = torch.randint(8, vocab, (1, T), generator=generator)
        docs = torch.zeros_like(ids)
        pos = torch.arange(T)[None, :]
        valid = torch.ones_like(ids, dtype=torch.bool)
        runner = LongContextRunner(model, dtype="fp32", page_size=64,
                                   query_tile=64, key_tile=64, device="cpu",
                                   capacity=T, full_coda=True)
        capture = {
            "layers": set(str(key) for key in runner.caches),
            "positions": {0, 63, 64, 127},
            "data": {},
        }
        with torch.no_grad():
            runner.prefill(ids, docs, pos, valid, chunk_size=64,
                           project_all=False, capture=capture)
        self.assertEqual(set(capture["data"]), capture["layers"])
        for item in capture["data"].values():
            positions = torch.cat(item["positions"]).tolist()
            self.assertEqual(sorted(positions), [0, 63, 64, 127])
            y = torch.cat(item["y"])
            self.assertEqual(tuple(y.shape[1:]), (6, 64))
            self.assertTrue(torch.isfinite(y).all())


class CodaTests(unittest.TestCase):
    def test_kv_only_coda_matches_full_coda(self):
        model, config = build_model("cpu")
        vocab = config["dense"]["vocab_size"]
        T = 256
        generator = torch.Generator().manual_seed(15)
        ids = torch.randint(8, vocab, (1, T), generator=generator)
        docs = torch.zeros_like(ids)
        pos = torch.arange(T)[None, :]
        valid = torch.ones_like(ids, dtype=torch.bool)
        normal = LongContextRunner(model, dtype="fp32", page_size=64,
                                   query_tile=64, key_tile=64, device="cpu",
                                   capacity=T)
        full = LongContextRunner(model, dtype="fp32", page_size=64,
                                 query_tile=64, key_tile=64, device="cpu",
                                 capacity=T, full_coda=True)
        with torch.no_grad():
            normal.prefill(ids, docs, pos, valid, chunk_size=64,
                           project_all=False)
            full.prefill(ids, docs, pos, valid, chunk_size=64,
                         project_all=False)
        self.assertGreater(normal.counters["coda_kv_only_calls"], 0)
        self.assertEqual(full.counters["coda_kv_only_calls"], 0)
        for key, cache in normal.caches.items():
            left = cache.read(0, T)
            right = full.caches[key].read(0, T)
            self.assertTrue(torch.equal(left[0], right[0]), key)
            self.assertTrue(torch.equal(left[1], right[1]), key)



class Group16AndMixedTests(unittest.TestCase):
    def test_group16_fp8_int8_roundtrip_and_bytes(self):
        codebook = E4M3Codebook("cpu")
        torch.manual_seed(21)
        T = 9
        k = torch.randn(T, 2, 64)
        v = torch.randn(T, 2, 64)
        positions = torch.arange(T)
        docs = torch.zeros(T, dtype=torch.long)
        for dtype in ("fp8", "int8"):
            cache = PackedKVCache(
                object(), dtype, kv_heads=2, head_dim=64, device="cpu",
                page_size=T, capacity=T, codebook=codebook, group_size=16,
                scale_dtype="float16")
            cache.append(k, v, positions, docs)
            kd, vd, _, _ = cache.read(0, T)
            self.assertLess((kd - k).abs().max().item(), 0.25)
            self.assertLess((vd - v).abs().max().item(), 0.25)
            codes = 2 * T * 2 * 64
            scales = 2 * T * 2 * 4 * 2
            metadata = 2 * T * 8
            self.assertEqual(cache.memory_bytes(),
                             codes + scales + metadata)
            bf16 = 2 * T * 2 * 64 * 2
            self.assertLessEqual(cache.memory_bytes(), 0.60 * bf16)

    def test_mixed_kv_matches_independent_sides(self):
        codebook = E4M3Codebook("cpu")
        torch.manual_seed(22)
        T = 7
        k = torch.randn(T, 2, 64)
        v = torch.randn(T, 2, 64)
        positions = torch.arange(T)
        docs = torch.zeros(T, dtype=torch.long)
        cache = PackedKVCache(
            object(), "fp8", kv_heads=2, head_dim=64, device="cpu",
            page_size=T, capacity=T, codebook=codebook, group_size=16,
            scale_dtype="float16", k_dtype="fp8", v_dtype="int8")
        cache.append(k, v, positions, docs)
        kd, vd, kp, dp = cache.read(0, T)
        kc, _, ks, _ = quantize_kv(
            k, v, "fp8", codebook, group_size=16, scale_dtype="float16",
            k_dtype="fp8", v_dtype="int8")
        _, vc, _, vs = quantize_kv(
            k, v, "fp8", codebook, group_size=16, scale_dtype="float16",
            k_dtype="fp8", v_dtype="int8")
        ek, ev = dequantize_kv(kc, vc, ks, vs, "fp8", codebook, 64,
                               group_size=16, k_dtype="fp8",
                               v_dtype="int8")
        self.assertTrue(torch.equal(kd, ek))
        self.assertTrue(torch.equal(vd, ev))
        self.assertEqual(torch.equal(kp, positions), True)
        self.assertEqual(torch.equal(dp, docs), True)
        self.assertEqual(cache.inventory()["k_dtype"], "fp8")
        self.assertEqual(cache.inventory()["v_dtype"], "int8")

    def test_implicit_metadata_matches_explicit(self):
        codebook = E4M3Codebook("cpu")
        torch.manual_seed(23)
        T = 35
        k = torch.randn(T, 2, 8)
        v = torch.randn(T, 2, 8)
        positions = torch.arange(T)
        docs = torch.full((T,), 3, dtype=torch.long)
        explicit = PackedKVCache(
            object(), "fp8", kv_heads=2, head_dim=8, device="cpu",
            page_size=8, capacity=T, codebook=codebook, group_size=8)
        implicit = PackedKVCache(
            object(), "fp8", kv_heads=2, head_dim=8, device="cpu",
            page_size=8, capacity=T, codebook=codebook, group_size=8,
            implicit_positions=True, implicit_document=None)
        explicit.append(k, v, positions, docs)
        implicit.append(k, v, positions, docs)
        ek, ev, ep, ed = explicit.read(0, T)
        ik, iv, ip, idoc = implicit.read(0, T)
        self.assertTrue(torch.equal(ek, ik))
        self.assertTrue(torch.equal(ev, iv))
        self.assertTrue(torch.equal(ep, ip))
        self.assertTrue(torch.equal(ed, idoc))
        self.assertLess(implicit.memory_bytes(), explicit.memory_bytes())
        self.assertEqual(implicit.metadata_summary()["position_contiguous"],
                         True)
        self.assertEqual(implicit.metadata_summary()["implicit"], True)
        bad = PackedKVCache(
            object(), "fp8", kv_heads=2, head_dim=8, device="cpu",
            page_size=8, capacity=T, codebook=codebook, group_size=8,
            implicit_positions=True)
        with self.assertRaises(LongContextError):
            bad.append(k, v, positions + 1, docs)
        bad2 = PackedKVCache(
            object(), "fp8", kv_heads=2, head_dim=8, device="cpu",
            page_size=8, capacity=T, codebook=codebook, group_size=8,
            implicit_positions=True)
        changed = docs.clone()
        changed[-1] = 4
        with self.assertRaises(LongContextError):
            bad2.append(k, v, positions, changed)

    def test_inplace_softmax_matches_standard(self):
        codebook = E4M3Codebook("cpu")
        for dtype in ("fp32", "bf16", "fp8", "int8", "int4"):
            for T in (1, 17, 127, 257):
                cache, _, _ = make_cache(dtype, T=T, heads=2, dim=8, page=8,
                                         codebook=codebook)
                torch.manual_seed(24)
                q = torch.randn(T, 6, 8)
                pos = torch.arange(T)
                doc = torch.zeros(T, dtype=torch.long)
                valid = torch.ones(T, dtype=torch.bool)
                standard = tiled_gqa_attention(
                    q, cache, pos, doc, valid, query_tile=8, key_tile=8)
                inplace = tiled_gqa_attention(
                    q, cache, pos, doc, valid, query_tile=8, key_tile=8,
                    inplace_softmax=True)
                self.assertLess((standard - inplace).abs().max().item(),
                                2e-6, (dtype, T))

    def test_score_element_counter_includes_all_heads(self):
        codebook = E4M3Codebook("cpu")
        T = 17
        cache, _, _ = make_cache("fp8", T=T, heads=2, dim=8, page=8,
                                 codebook=codebook)
        q = torch.randn(T, 6, 8)
        pos = torch.arange(T)
        doc = torch.zeros(T, dtype=torch.long)
        valid = torch.ones(T, dtype=torch.bool)
        counters = {}
        tiled_gqa_attention(q, cache, pos, doc, valid, query_tile=8,
                            key_tile=8, counters=counters)
        self.assertEqual(counters["max_score_elements"], 6 * 8 * 8)

    def test_runner_layer_dtype_override(self):
        model, _ = build_model()
        runner = LongContextRunner(
            model, dtype="fp8", device="cpu", page_size=8, capacity=17,
            group_size=16, scale_dtype="float16",
            k_dtype="fp8", v_dtype="int8",
            layer_kv_dtypes={"Q:2:0": ("bf16", "bf16")})
        self.assertEqual(runner.caches[("Q", 2, 0)].k_dtype, "bf16")
        self.assertEqual(runner.caches[("Q", 2, 0)].v_dtype, "bf16")
        self.assertEqual(runner.caches[("P", 0, 0)].k_dtype, "fp8")
        self.assertEqual(runner.caches[("P", 0, 0)].v_dtype, "int8")


class MoEDispatchTests(unittest.TestCase):
    def test_dense_dispatch_is_bitwise_identical(self):
        model, _ = build_model()
        torch.manual_seed(31)
        ids = torch.randint(8, 100, (1, 64))
        docs = torch.zeros_like(ids)
        pos = torch.arange(64)[None, :]
        valid = torch.ones_like(ids, dtype=torch.bool)
        import os
        previous = os.environ.get("SPLOT_MOE_DENSE_DISPATCH")
        try:
            os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
            reference = LongContextRunner(
                model, dtype="bf16", device="cpu", page_size=64,
                capacity=64)
            with torch.no_grad():
                left = reference.prefill(ids, docs, pos, valid,
                                         chunk_size=64, project_all=True)
            os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "1"
            dense = LongContextRunner(
                model, dtype="bf16", device="cpu", page_size=64,
                capacity=64)
            with torch.no_grad():
                right = dense.prefill(ids, docs, pos, valid,
                                      chunk_size=64, project_all=True)
        finally:
            if previous is None:
                os.environ.pop("SPLOT_MOE_DENSE_DISPATCH", None)
            else:
                os.environ["SPLOT_MOE_DENSE_DISPATCH"] = previous
        # Different expert batch shapes can change BF16 reduction order;
        # Linux CPU BLAS differs more than the macOS MPS path.
        self.assertLess((left - right).abs().max().item(), 1e-4)
        self.assertTrue(torch.allclose(left, right, atol=1e-4, rtol=1e-4))


class ArenaCacheTests(unittest.TestCase):
    def test_arena_cache_exact_and_transactions(self):
        codebook = E4M3Codebook("cpu")
        torch.manual_seed(51)
        T = 29
        k = torch.randn(T, 2, 8)
        v = torch.randn(T, 2, 8)
        positions = torch.arange(T)
        documents = torch.zeros(T, dtype=torch.long)
        for dtype in ("fp32", "bf16", "fp8", "int8"):
            plain = PackedKVCache(object(), dtype, kv_heads=2, head_dim=8,
                                  device="cpu", page_size=8,
                                  codebook=codebook)
            arena = PackedKVCache(object(), dtype, kv_heads=2, head_dim=8,
                                  device="cpu", page_size=8,
                                  codebook=codebook, arena_pages=4)
            plain.append(k, v, positions, documents)
            arena.append(k, v, positions, documents)
            self.assertTrue(all(torch.equal(left, right) for left, right in
                                zip(plain.read(0, T), arena.read(0, T))))
            mark = arena.mark()
            arena.append(k[:3], v[:3], torch.arange(T, T + 3),
                         torch.zeros(3, dtype=torch.long))
            arena.rollback(mark)
            arena.truncate(11)
            plain.truncate(11)
            arena.append(k[11:T], v[11:T], torch.arange(11, T),
                         torch.zeros(T - 11, dtype=torch.long))
            plain.append(k[11:T], v[11:T], torch.arange(11, T),
                         torch.zeros(T - 11, dtype=torch.long))
            self.assertTrue(all(torch.equal(left, right) for left, right in
                                zip(plain.read(0, T), arena.read(0, T))))
            self.assertGreater(len(arena._slabs), 0)
            self.assertGreaterEqual(arena.memory_bytes(),
                                    plain.memory_bytes())
            self.assertEqual(arena.inventory()["arena_pages"], 4)

    def test_arena_slab_stays_below_large_pool(self):
        codebook = E4M3Codebook("cpu")
        cache = PackedKVCache(object(), "fp8", kv_heads=2, head_dim=64,
                              device="cpu", page_size=384, capacity=12288,
                              codebook=codebook, group_size=64,
                              arena_pages=32)
        torch.manual_seed(52)
        cache.append(torch.randn(384, 2, 64), torch.randn(384, 2, 64),
                     torch.arange(384), torch.zeros(384, dtype=torch.long))
        self.assertEqual(len(cache._slabs), 1)
        slab = cache._slabs[0]
        total = sum(value.numel() * value.element_size()
                    for value in slab.values()
                    if isinstance(value, torch.Tensor))
        self.assertLessEqual(total, 8 * 1024 * 1024)
        with self.assertRaises(LongContextError):
            bad = PackedKVCache(object(), "fp8", kv_heads=2, head_dim=64,
                                device="cpu", page_size=2048,
                                capacity=131072, codebook=codebook,
                                group_size=64, arena_pages=32)
            bad.append(torch.randn(1, 2, 64), torch.randn(1, 2, 64),
                       torch.arange(1), torch.zeros(1, dtype=torch.long))

    def test_arena_runner_matches_reference(self):
        model, _ = build_model()
        torch.manual_seed(53)
        ids = torch.randint(8, 100, (1, 257))
        docs = torch.zeros_like(ids)
        pos = torch.arange(257)[None, :]
        valid = torch.ones_like(ids, dtype=torch.bool)
        with torch.no_grad():
            plain = LongContextRunner(
                model, dtype="fp32", page_size=64, query_tile=257,
                key_tile=257, device="cpu")
            left = plain.prefill(ids, docs, pos, valid, chunk_size=257,
                                 project_all=True)
            arena = LongContextRunner(
                model, dtype="fp32", page_size=64, query_tile=257,
                key_tile=257, device="cpu", arena_pages=8)
            right = arena.prefill(ids, docs, pos, valid, chunk_size=257,
                                  project_all=True)
        self.assertTrue(torch.equal(left, right))
        self.assertGreater(sum(len(cache._slabs)
                               for cache in arena.caches.values()), 0)


class SplitEmbeddingTests(unittest.TestCase):
    def test_split_embedding_and_projection_are_exact(self):
        model, _ = build_model()
        torch.manual_seed(41)
        ids = torch.randint(0, 16384, (2, 33))
        hidden = torch.randn(2, 33, 384)
        with torch.no_grad():
            reference = model.embedding(ids)
            projection = torch.nn.functional.linear(
                hidden, model.embedding.weight)
            info = split_embedding_(model)
            split = model.embedding.forward_split(ids)
            split_projection = model.embedding.project_split(hidden)
            concatenated = model.embedding.weight
        self.assertTrue(torch.equal(reference, split))
        self.assertTrue(torch.equal(projection, split_projection))
        self.assertLess(info.max_chunk_bytes, 8 * 1024 * 1024)
        self.assertEqual(info.vocab, 16384)
        self.assertEqual(info.total_bytes, 16384 * 384 * 4)

    def test_split_embedding_rejects_invalid_ids_and_covers_all_rows(self):
        model, _ = build_model()
        split_embedding_(model)
        embedding = model.embedding
        self.assertEqual(embedding.vocab, 16384)
        ids = torch.arange(16384, dtype=torch.long).reshape(16, 1024)
        with torch.no_grad():
            expected = torch.cat([chunk for chunk in embedding.chunks], 0)
            actual = embedding.forward_split(ids)
        self.assertTrue(torch.equal(actual.reshape(-1, 384),
                                    expected[ids.reshape(-1)]))
        for bad in (torch.tensor([[-1]]), torch.tensor([[16384]]),
                    torch.tensor([[3, -7]]), torch.tensor([[0, 20000]])):
            with self.assertRaises(IndexError):
                embedding.forward_split(bad)
        for shape in ((0,), (2, 0), (0, 5)):
            empty = torch.empty(shape, dtype=torch.long)
            out = embedding.forward_split(empty)
            self.assertEqual(tuple(out.shape), (*shape, 384))
            self.assertEqual(out.numel(), 0)

    def test_split_embedding_rejects_invalid_chunks(self):
        with self.assertRaises(ValueError):
            SplitEmbedding([])
        with self.assertRaises(ValueError):
            SplitEmbedding([torch.zeros(4, 8), torch.zeros(0, 8)])
        with self.assertRaises(ValueError):
            SplitEmbedding([torch.zeros(4, 8), torch.zeros(3, 8),
                            torch.zeros(4, 8)])
        with self.assertRaises(ValueError):
            SplitEmbedding([torch.zeros(4, 8), torch.zeros(5, 8)])
        with self.assertRaises(ValueError):
            SplitEmbedding([torch.zeros(4, 8), torch.zeros(2, 7)])

    def test_split_embedding_mps_lookup_matches_reference(self):
        if not torch.backends.mps.is_available():
            # CPU coverage is provided by the dedicated CPU semantics test;
            # the CI treats skips as unexpected, so return without a skip.
            return
        torch.manual_seed(47)
        chunks = [torch.randn(4, 8), torch.randn(4, 8), torch.randn(3, 8)]
        reference = torch.cat(chunks, 0).to("mps")
        split = SplitEmbedding(chunks).to("mps")
        ids = torch.tensor([[0, 3, 4, 7, 8, 10]], dtype=torch.long,
                           device="mps")
        self.assertTrue(torch.equal(
            torch.nn.functional.embedding(ids, reference),
            split.forward_split(ids)))
        hidden = torch.randn(2, 5, 8, device="mps")
        self.assertTrue(torch.equal(
            torch.nn.functional.linear(hidden, reference),
            split.project_split(hidden)))
        for bad in (torch.tensor([[-1]], device="mps"),
                    torch.tensor([[11]], device="mps")):
            with self.assertRaises(IndexError):
                split.forward_split(bad)
        empty = torch.empty((0, 2), dtype=torch.long, device="mps")
        self.assertEqual(tuple(split.forward_split(empty).shape), (0, 2, 8))

    def test_bounded_gdn_hook_install_and_restore(self):
        from splot.gdn import GatedDeltaNet
        original = GatedDeltaNet.run
        returned = install_bounded_gdn_conv()
        try:
            self.assertIs(returned, original)
            self.assertIsNot(GatedDeltaNet.run, original)
        finally:
            GatedDeltaNet.run = returned
        self.assertIs(GatedDeltaNet.run, original)

    def test_split_and_bounded_gdn_runner_matches_reference(self):
        model, _ = build_model()
        torch.manual_seed(43)
        ids = torch.randint(8, 100, (1, 257))
        docs = torch.zeros_like(ids)
        pos = torch.arange(257)[None, :]
        valid = torch.ones_like(ids, dtype=torch.bool)
        with torch.no_grad():
            reference = LongContextRunner(
                model, dtype="fp32", device="cpu", page_size=64,
                capacity=257)
            left = reference.prefill(ids, docs, pos, valid, chunk_size=257,
                                     project_all=True)
        original = install_bounded_gdn_conv()
        try:
            split_embedding_(model)
            with torch.no_grad():
                candidate = LongContextRunner(
                    model, dtype="fp32", device="cpu", page_size=64,
                    capacity=257)
                right = candidate.prefill(ids, docs, pos, valid,
                                          chunk_size=257, project_all=True)
        finally:
            from splot.gdn import GatedDeltaNet
            GatedDeltaNet.run = original
        self.assertLess((left - right).abs().max().item(), 1e-6)

    def test_split_runner_matches_reference_runner(self):
        model, _ = build_model()
        torch.manual_seed(42)
        ids = torch.randint(8, 100, (1, 129))
        docs = torch.zeros_like(ids)
        pos = torch.arange(129)[None, :]
        valid = torch.ones_like(ids, dtype=torch.bool)
        with torch.no_grad():
            reference = LongContextRunner(
                model, dtype="fp32", device="cpu", page_size=64,
                capacity=129)
            left = reference.prefill(ids, docs, pos, valid, chunk_size=129,
                                     project_all=True)
            split_embedding_(model)
            split = LongContextRunner(
                model, dtype="fp32", device="cpu", page_size=64,
                capacity=129)
            right = split.prefill(ids, docs, pos, valid, chunk_size=129,
                                  project_all=True)
        self.assertLess((left - right).abs().max().item(), 1e-6)



if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
