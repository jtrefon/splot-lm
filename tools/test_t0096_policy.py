#!/usr/bin/env python3
"""Focused T0096 precision-first retention policy tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from splot.long_context import E4M3Codebook  # noqa: E402
from splot.retention import RetentionCache  # noqa: E402
from t0094_policy import UACRConfig  # noqa: E402
from t0096_policy import (ARMS, PrecisionError, apply_precision_budget,  # noqa: E402
                          scratch_bound)


def build(length=1024, page=128, v_dtype="int8", k_dtype="int8"):
    cache = RetentionCache(
        object(), k_dtype, kv_heads=2, head_dim=16, device="cpu",
        page_size=page, codebook=E4M3Codebook("cpu"), group_size=8,
        scale_dtype="float16", k_dtype=k_dtype, v_dtype=v_dtype)
    for start in range(0, length, page):
        end = min(start + page, length)
        cache.append(torch.randn(end - start, 2, 16),
                     torch.randn(end - start, 2, 16),
                     torch.arange(start, end),
                     torch.zeros(end - start, dtype=torch.long))
    return cache


class PolicyTests(unittest.TestCase):
    def test_scratch_bound_scales_with_page(self):
        small = build(length=32, page=16)
        large = build(length=128, page=128)
        self.assertGreater(scratch_bound(large), scratch_bound(small))
        self.assertGreater(scratch_bound(small), 0)

    def test_zero_budget_is_noop_only_when_within_cap(self):
        cache = build(length=64, page=16)
        record = apply_precision_budget(
            cache, cache.resident_bytes(), ARMS["demote_evict"])
        self.assertTrue(record["full"])
        self.assertTrue(record["admissible"])
        self.assertEqual(record["resident_after"],
                         record["resident_before"])

    def test_demote_only_records_infeasibility_without_eviction(self):
        cache = build(length=256, page=16)
        cap = int(cache.resident_bytes() * 0.25)
        record = apply_precision_budget(
            cache, cap, ARMS["demote"], config=UACRConfig(), stream_seed=61)
        self.assertFalse(record["admissible"])
        self.assertFalse(record["within_cap"])
        self.assertEqual(record["reason"], "demotion_only_insufficient")
        self.assertEqual(record["evicted_pages"], [])
        self.assertEqual(record["retained_tokens"], 256)

    def test_demote_evict_reaches_cap_and_counts_all_bytes(self):
        cache = build(length=512, page=32)
        cap = int(cache.resident_bytes() * 0.5)
        record = apply_precision_budget(
            cache, cap, ARMS["demote_evict"], config=UACRConfig(),
            stream_seed=61, decision=3)
        self.assertTrue(record["admissible"])
        self.assertTrue(record["within_cap"])
        self.assertLessEqual(record["resident_after"], cap)
        self.assertGreater(len(record["demoted_pages"]), 0)
        breakdown = cache.breakdown()
        self.assertEqual(breakdown["resident_bytes"], cache.resident_bytes())
        self.assertGreaterEqual(breakdown["total_bytes"],
                                breakdown["resident_bytes"])
        self.assertGreaterEqual(record["peak_kv_bytes_after"],
                                record["resident_after"])

    def test_token_compaction_retains_at_least_page_eviction(self):
        page_cache = build(length=512, page=32)
        token_cache = build(length=512, page=32)
        cap = int(page_cache.resident_bytes() * 0.3)
        page = apply_precision_budget(
            page_cache, cap, ARMS["demote_evict"], config=UACRConfig(),
            stream_seed=61)
        token = apply_precision_budget(
            token_cache, cap, ARMS["demote_token"], config=UACRConfig(),
            stream_seed=61)
        self.assertTrue(page["admissible"])
        self.assertTrue(token["admissible"])
        self.assertGreaterEqual(token["retained_tokens"], page["retained_tokens"])
        self.assertGreater(len(token["token_compacted_pages"]), 0)

    def test_sensitive_bf16_v_is_protected_by_default(self):
        cache = build(length=256, page=16, v_dtype="bf16", k_dtype="bf16")
        cap = int(cache.resident_bytes() * 0.75)
        record = apply_precision_budget(
            cache, cap, ARMS["demote_evict"], config=UACRConfig(),
            stream_seed=61)
        self.assertTrue(record["admissible"])
        for page in cache.pages:
            if not page.evicted:
                self.assertEqual(page.v_dtype, "bf16")
        sensitive = build(length=256, page=16, v_dtype="bf16",
                          k_dtype="bf16")
        arm = ARMS["sensitive_demote_evict"]
        record = apply_precision_budget(
            sensitive, int(sensitive.resident_bytes() * 0.25), arm,
            config=UACRConfig(), stream_seed=61)
        self.assertTrue(record["admissible"])
        self.assertTrue(any(page.v_dtype == "int4" for page in sensitive.pages
                            if not page.evicted))

    def test_protected_over_cap_is_inadmissible(self):
        cache = build(length=128, page=16)
        before = cache.resident_bytes()
        record = apply_precision_budget(
            cache, 1, ARMS["demote_evict"], config=UACRConfig(),
            stream_seed=61)
        self.assertFalse(record["admissible"])
        self.assertFalse(record["within_cap"])
        self.assertEqual(record["evicted_pages"], [])
        self.assertEqual(record["retained_tokens"], 128)
        self.assertGreaterEqual(cache.resident_bytes(), 0)

    def test_positions_and_documents_remain_absolute(self):
        cache = build(length=256, page=16)
        cap = int(cache.resident_bytes() * 0.3)
        apply_precision_budget(
            cache, cap, ARMS["demote_token"], config=UACRConfig(),
            stream_seed=61)
        positions = []
        for page in cache.pages:
            if page.evicted:
                continue
            live = page.positions[page.live]
            positions.extend(int(value) for value in live)
            self.assertTrue(bool((page.documents == 0).all()))
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(len(positions), len(set(positions)))
        self.assertTrue(all(0 <= value < 256 for value in positions))

    def test_deterministic_ties(self):
        first = build(length=128, page=16)
        second = build(length=128, page=16)
        # Same deterministic contents -> same scores and decisions.
        state = torch.get_rng_state()
        torch.set_rng_state(state)
        records = []
        for cache in (first, second):
            records.append(apply_precision_budget(
                cache, int(cache.resident_bytes() * 0.5),
                ARMS["demote_evict"], config=UACRConfig(a_value=0.0,
                b_uncertainty=0.0, c_recent=0.0, d_recurrence=0.0,
                e_salience=0.0), stream_seed=7, decision=2))
        self.assertEqual(records[0]["evicted_pages"],
                         records[1]["evicted_pages"])
        self.assertEqual(records[0]["demoted_pages"],
                         records[1]["demoted_pages"])

    def test_unknown_arm_is_rejected(self):
        with self.assertRaises(PrecisionError):
            from t0096_policy import arm_for
            arm_for("not-an-arm")


if __name__ == "__main__":
    unittest.main()
