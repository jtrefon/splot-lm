#!/usr/bin/env python3
"""Focused T0094 policy, budget and trace tests."""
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
from t0094_policy import (UACRConfig, apply_budget, apply_demotion,  # noqa: E402
                          page_features, partition_pages, protect_tokens,
                          recent_tokens, score_pages)
from t0094_traces import _metrics, make_trace, run_arm, run_reference  # noqa: E402


def _cache(tokens, plant=None, page_size=128):
    generator = torch.Generator().manual_seed(21)
    k = torch.randn(tokens, 2, 64, generator=generator) * 0.35
    v = torch.randn(tokens, 2, 64, generator=generator) * 0.35
    if plant is not None:
        direction = torch.randn(2, 64, generator=generator)
        direction = direction / direction.norm(dim=-1, keepdim=True)
        k[plant] = direction * 12.0
        v[plant] = direction * 12.0
    cache = RetentionCache(
        object(), "int8", kv_heads=2, head_dim=64, device="cpu",
        page_size=page_size, codebook=E4M3Codebook("cpu"), group_size=64,
        scale_dtype="float16", k_dtype="int8", v_dtype="int8")
    cache.append(k, v, torch.arange(tokens),
                 torch.zeros(tokens, dtype=torch.long))
    return cache


class BudgetTest(unittest.TestCase):
    def test_budget_cap_and_protected_tokens(self):
        cache = _cache(1024, plant=300)
        cap = cache.resident_bytes() // 4
        record = apply_budget(cache, cap, "uacr",
                              config=UACRConfig(a_value=0, b_uncertainty=0,
                                                c_recent=0, d_recurrence=0,
                                                e_salience=1.0),
                              stream_seed=42, cache_key="C/1/0")
        self.assertTrue(record["admissible"])
        self.assertLessEqual(cache.resident_bytes(), cap)
        self.assertTrue(bool(record["evicted_pages"]))
        live = cache.retained_positions()
        for position in range(4):
            self.assertTrue(bool((live == position).any()))
        recent = recent_tokens(cache.length)
        for position in range(cache.length - recent, cache.length):
            self.assertTrue(bool((live == position).any()))
        plant_page = [page for page in cache.pages
                      if page.start <= 300 < page.end][0]
        self.assertTrue(bool(plant_page.live[300 - plant_page.start]))

    def test_page_split_keeps_nonprotected_tokens(self):
        cache = _cache(192, plant=40)
        protect_tokens(cache, 4, recent=32)
        self.assertTrue(bool((cache.retained_positions() == 40).any()))
        cap = cache.resident_bytes() // 2
        apply_budget(cache, cap, "uacr", stream_seed=1, cache_key="P/0/0",
                     config=UACRConfig(a_value=0, b_uncertainty=0,
                                       c_recent=0, d_recurrence=0,
                                       e_salience=1.0), token_fallback=True)
        live = cache.retained_positions()
        self.assertTrue(bool((live == 40).any()))

    def test_random_policy_is_deterministic(self):
        one = _cache(512)
        two = _cache(512)
        config = UACRConfig()
        apply_budget(one, one.resident_bytes() // 2, "random", stream_seed=9,
                     decision=3, cache_key="C/1/0", config=config)
        apply_budget(two, two.resident_bytes() // 2, "random", stream_seed=9,
                     decision=3, cache_key="C/1/0", config=config)
        self.assertEqual(sorted(one.retained_positions().tolist()),
                         sorted(two.retained_positions().tolist()))

    def test_salience_score_prefers_rare_page(self):
        cache = _cache(512, plant=300)
        protected, candidates = partition_pages(cache, 4, recent=32)
        scores = score_pages(
            cache, candidates, "uacr",
            config=UACRConfig(a_value=0, b_uncertainty=0, c_recent=0,
                              d_recurrence=0, e_salience=1.0))
        best = candidates[max(range(len(candidates)),
                              key=lambda index: scores[index])]
        self.assertLessEqual(best.start, 300)
        self.assertLess(300, best.end)
        features = page_features(cache, best)
        self.assertGreater(features["salience"], 8.0)

    def test_demotion_meets_cap_without_eviction(self):
        cache = _cache(512)
        cap = int(cache.resident_bytes() * 0.65)
        tokens_before = cache.retained_tokens()
        record = apply_demotion(cache, cap, "uacr", config=UACRConfig(),
                                stream_seed=3, cache_key="C/1/0")
        self.assertTrue(record["admissible"])
        self.assertLessEqual(cache.resident_bytes(), cap)
        self.assertEqual(cache.retained_tokens(), tokens_before)
        self.assertTrue(record["demoted_pages"])


class TraceTest(unittest.TestCase):
    def test_trace_is_deterministic_for_seed(self):
        one = make_trace("delayed_rare_key", 1024, 42)
        two = make_trace("delayed_rare_key", 1024, 42)
        self.assertTrue(torch.equal(one["lanes"][0]["keys"],
                                    two["lanes"][0]["keys"]))
        self.assertEqual(one["probes"], two["probes"])
        other = make_trace("delayed_rare_key", 1024, 43)
        self.assertFalse(torch.equal(one["lanes"][0]["keys"],
                                     other["lanes"][0]["keys"]))

    def test_probes_are_future_chunk_boundaries(self):
        trace = make_trace("topic_switch_aba", 1024, 42)
        self.assertTrue(all(position % trace["chunk_size"] == 0
                            for position in trace["probes"]))
        self.assertTrue(all(position < trace["length"]
                            for position in trace["probes"]))
        self.assertTrue(max(trace["probes"]) > max(trace["plant_positions"]))

    def test_full_reference_matches_zero_retention(self):
        trace = make_trace("delayed_rare_key", 1024, 42)
        reference = run_reference(trace)
        arm = run_arm(trace, "sliding", 10.0, seed=42)
        probe = max(trace["probes"])
        for lane in range(3):
            expected = reference["probes"][lane][probe]["y"]
            actual = arm["probes"][probe][lane]["y"]
            self.assertLess(float((actual - expected).abs().max()), 1e-5)

    def test_fmm_is_zero_when_everything_is_retained(self):
        trace = make_trace("delayed_rare_key", 1024, 42)
        reference = run_reference(trace)
        probe = max(trace["probes"])
        lane = 0
        item = reference["probes"][lane][probe]
        all_live = torch.ones(trace["length"], dtype=torch.bool)
        metrics = _metrics(item["y"], item["y"], item["probs"],
                           item["positions"], item["documents"], all_live, 0,
                           trace["probe_plants"].get(probe, []),
                           trace["logits_matrix"], trace["route_matrix"])
        self.assertEqual(metrics["fmm_mean"], 0.0)
        self.assertEqual(metrics["planted_recall"], 1.0)
        none_live = torch.zeros(trace["length"], dtype=torch.bool)
        metrics = _metrics(item["y"], item["y"], item["probs"],
                           item["positions"], item["documents"], none_live, 0,
                           trace["probe_plants"].get(probe, []),
                           trace["logits_matrix"], trace["route_matrix"])
        self.assertGreater(metrics["fmm_mean"], 0.9)

    def test_multi_document_has_no_cross_document_mass(self):
        trace = make_trace("multi_document", 1024, 42)
        reference = run_reference(trace)
        for lane in reference["probes"]:
            for probe in reference["probes"][lane]:
                item = reference["probes"][lane][probe]
                document = int(trace["documents"][probe])
                wrong = item["documents"] != document
                mass = float((item["probs"] * wrong[None, :].to(
                    item["probs"].dtype)).sum())
                self.assertLess(mass, 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
