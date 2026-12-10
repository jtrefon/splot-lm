#!/usr/bin/env python3
"""Focused T0094 retention-cache semantics tests."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot.long_context import (E4M3Codebook, PackedKVCache,  # noqa: E402
                                tiled_gqa_attention)
from splot.retention import (RetentionCache, RetentionError,  # noqa: E402
                             retained_gqa_attention)

HEADS = 2
DIM = 64
GROUP = 64


def _randn(*shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator)


def _data(tokens, seed=0):
    generator = torch.Generator().manual_seed(seed)
    k = torch.randn(tokens, HEADS, DIM, generator=generator)
    v = torch.randn(tokens, HEADS, DIM, generator=generator)
    positions = torch.arange(tokens)
    documents = torch.zeros(tokens, dtype=torch.long)
    return k, v, positions, documents


def _cache(owner, dtype="int8", page_size=128, v_dtype=None, bounds=False):
    return RetentionCache(
        owner, dtype, kv_heads=HEADS, head_dim=DIM, device="cpu",
        page_size=page_size, codebook=E4M3Codebook("cpu"),
        group_size=GROUP, scale_dtype="float16", k_dtype=dtype,
        v_dtype=dtype if v_dtype is None else v_dtype,
        store_bounds=bounds)


class ZeroEvictionParityTest(unittest.TestCase):
    def test_bitwise_attention_matches_packed_baseline(self):
        owner = object()
        base = PackedKVCache(
            owner, "int8", kv_heads=HEADS, head_dim=DIM, device="cpu",
            page_size=2048, codebook=E4M3Codebook("cpu"), group_size=GROUP,
            scale_dtype="float16", k_dtype="int8", v_dtype="bf16",
            implicit_positions=False)
        retained = _cache(owner, page_size=2048, v_dtype="bf16")
        k, v, positions, documents = _data(700, seed=4)
        for start in (0, 300, 600):
            end = min(start + 300, 700)
            base.append(k[start:end], v[start:end], positions[start:end],
                        documents[start:end])
            retained.append(k[start:end], v[start:end], positions[start:end],
                            documents[start:end])
        queries = _randn(11, 6, DIM, seed=9)
        query_positions = torch.arange(80, 91)
        query_documents = torch.zeros(11, dtype=torch.long)
        valid = torch.ones(11, dtype=torch.bool)
        expected = tiled_gqa_attention(
            queries, base, query_positions, query_documents, valid,
            query_tile=4, key_tile=257)
        actual = retained_gqa_attention(
            queries, retained, query_positions, query_documents, valid,
            query_tile=4, key_tile=257)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(retained.retained_tokens(), 700)
        self.assertEqual(retained.logical_bytes(),
                         base.logical_bytes())

    def test_tiled_key_order_uses_absolute_positions(self):
        owner = object()
        cache = _cache(owner)
        k, v, positions, documents = _data(520, seed=2)
        for start in range(0, 520, 130):
            end = min(start + 130, 520)
            cache.append(k[start:end], v[start:end], positions[start:end],
                         documents[start:end])
        queries = _randn(32, 6, DIM, seed=3)
        query_positions = torch.arange(430, 462)
        query_documents = torch.zeros(32, dtype=torch.long)
        valid = torch.ones(32, dtype=torch.bool)
        reference = retained_gqa_attention(
            queries, cache, query_positions, query_documents, valid,
            query_tile=8, key_tile=97)
        manual = retained_gqa_attention(
            queries, cache, query_positions, query_documents, valid,
            query_tile=32, key_tile=4096)
        self.assertLess(float((reference - manual).abs().max()), 2e-5)


class RetentionTransactionTest(unittest.TestCase):
    def test_snapshot_pins_eviction_and_rollback(self):
        owner = object()
        cache = _cache(owner)
        k, v, positions, documents = _data(400, seed=5)
        cache.append(k, v, positions, documents)
        mark = cache.mark()
        ids = [page.page_id for page in cache.pages]
        cache.evict_pages(ids[:2])
        self.assertEqual(cache.retained_tokens(), 400 - 2 * 128)
        self.assertGreater(cache.memory_bytes(), 0)
        cache.rollback(mark)
        self.assertEqual(cache.retained_tokens(), 400)
        self.assertTrue(all(not page.evicted for page in cache.pages))

    def test_eviction_after_commit_is_irreversible(self):
        owner = object()
        cache = _cache(owner)
        k, v, positions, documents = _data(300, seed=6)
        cache.append(k, v, positions, documents)
        mark = cache.mark()
        ids = [page.page_id for page in cache.pages]
        cache.evict_pages(ids[:1])
        cache.release(mark)
        cache.reclaim()
        with self.assertRaises(RetentionError):
            cache.rollback(mark)

    def test_append_after_holes_and_truncate(self):
        owner = object()
        cache = _cache(owner)
        k, v, positions, documents = _data(300, seed=7)
        cache.append(k, v, positions, documents)
        cache.evict_pages([cache.pages[1].page_id])
        self.assertEqual(cache.reclaim(), 1)
        extra_k, extra_v, extra_pos, extra_doc = _data(400, seed=8)
        cache.append(extra_k[300:400], extra_v[300:400],
                     extra_pos[300:400], extra_doc[300:400])
        self.assertEqual(cache.length, 400)
        positions_live = cache.retained_positions()
        self.assertFalse(bool((positions_live == 200).any()))
        cache.truncate(340)
        self.assertEqual(cache.length, 340)
        self.assertTrue(bool((cache.retained_positions() < 340).all()))

    def test_token_eviction_and_physical_compaction(self):
        owner = object()
        cache = _cache(owner)
        k, v, positions, documents = _data(256, seed=10)
        cache.append(k, v, positions, documents)
        before = cache.resident_bytes()
        page = cache.pages[0]
        keep = torch.zeros(page.positions.numel(), dtype=torch.bool)
        keep[:8] = True
        removed = cache.evict_tokens([page.page_id], keep)
        self.assertEqual(removed, page.positions.numel() - 8)
        pre_compact = cache.resident_bytes()
        cache.compact_pages([page.page_id])
        after = cache.resident_bytes()
        self.assertLess(after, pre_compact)
        self.assertLess(after, before)
        self.assertEqual(cache.retained_tokens(), 256 - removed)

    def test_split_preserves_all_tokens_and_positions(self):
        owner = object()
        cache = _cache(owner)
        k, v, positions, documents = _data(160, seed=11)
        cache.append(k, v, positions, documents)
        page = cache.pages[0]
        mask = torch.zeros(page.positions.numel(), dtype=torch.bool)
        mask[20:60] = True
        new_pages = cache.split_off(page.page_id, mask)
        self.assertEqual(cache.retained_tokens(), 160)
        self.assertEqual(sum(item.positions.numel() for item in new_pages), 40)
        self.assertEqual(page.positions.numel(), 20)
        all_positions = cache.retained_positions()
        self.assertTrue(torch.equal(all_positions.sort().values,
                                    torch.arange(160)))

    def test_demotion_shrinks_codes_and_is_finite(self):
        owner = object()
        cache = _cache(owner)
        k, v, positions, documents = _data(256, seed=12)
        cache.append(k, v, positions, documents)
        before = cache.resident_bytes()
        queries = _randn(5, 6, DIM, seed=13)
        query_positions = torch.arange(200, 205)
        docs = torch.zeros(5, dtype=torch.long)
        valid = torch.ones(5, dtype=torch.bool)
        exact = retained_gqa_attention(
            queries, cache, query_positions, docs, valid,
            query_tile=5, key_tile=1024)
        cache.demote_pages([page.page_id for page in cache.pages],
                           k=True, v=True)
        after = cache.resident_bytes()
        self.assertLess(after, before * 0.75)
        approximate = retained_gqa_attention(
            queries, cache, query_positions, docs, valid,
            query_tile=5, key_tile=1024)
        self.assertTrue(torch.isfinite(approximate).all())
        cosine = torch.nn.functional.cosine_similarity(
            exact.flatten(), approximate.flatten(), dim=0)
        self.assertGreater(float(cosine), 0.95)

    def test_sensitive_bf16_v_demotion_requires_explicit_arm(self):
        owner = object()
        cache = _cache(owner, v_dtype="bf16")
        k, v, positions, documents = _data(128, seed=14)
        cache.append(k, v, positions, documents)
        with self.assertRaises(RetentionError):
            cache.demote_pages([cache.pages[0].page_id], k=True, v=True)
        cache.demote_pages([cache.pages[0].page_id], k=True, v=False)
        self.assertEqual(cache.pages[0].k_dtype, "int4")
        self.assertEqual(cache.pages[0].v_dtype, "bf16")

    def test_bounded_summary_not_attention_matrix(self):
        owner = object()
        cache = _cache(owner)
        k, v, positions, documents = _data(256, seed=15)
        cache.append(k, v, positions, documents)
        per_page = [page.storage_bytes() for page in cache.pages]
        self.assertLess(max(per_page), 64 * 1024)
        self.assertTrue(all(page.mean_key is not None
                            for page in cache.pages))
        self.assertTrue(all(page.key_min is None for page in cache.pages))


class MaskAndDocumentTest(unittest.TestCase):
    def test_document_isolation_and_all_masked_rows(self):
        owner = object()
        cache = _cache(owner)
        k, v, positions, documents = _data(256, seed=16)
        documents[128:] = 1
        cache.append(k, v, positions, documents)
        queries = _randn(2, 6, DIM, seed=17)
        query_positions = torch.tensor([150, 127])
        query_documents = torch.tensor([1, 1])
        valid = torch.ones(2, dtype=torch.bool)
        output = retained_gqa_attention(
            queries, cache, query_positions, query_documents, valid,
            query_tile=2, key_tile=1024)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.allclose(output[1], torch.zeros(DIM)))
        isolated = torch.zeros(1, dtype=torch.long)
        output_doc1 = retained_gqa_attention(
            queries[0:1], cache, query_positions[0:1], isolated,
            valid[0:1], query_tile=1, key_tile=1024)
        self.assertTrue(torch.isfinite(output_doc1).all())

    def test_zero_length_cache_read(self):
        owner = object()
        cache = _cache(owner)
        k, v, pos, doc = cache.read(0, 0)
        self.assertEqual(k.shape[0], 0)
        self.assertEqual(cache.retained_positions().numel(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
