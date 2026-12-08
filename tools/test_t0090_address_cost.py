"""Focused tests for the T0090/010 exact bounded causal-address adapter."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tracemalloc
import unittest
from pathlib import Path

import torch

from splot.conditional_memory import CausalMemoryAddresser
from t0090_address_cost import (
    BOS_ID, CACHE_CAPACITIES, COLLISION_ROWS, EOS_ID, MAX_CACHE_CAPACITY,
    MAX_FIXTURE_BYTES, PAD_ID, POOL, PREDECLARED_GATE, RES_ID,
    AddressCostError, BoundedAddressCache, CachedCausalAddresser,
    address_digest, addressing_id, build_workload, memory_config,
    row_zero_fixture, to_tensors,
)
from t0090_address_cost_reference import (
    LruCounter, ScalarConfig, advance as oracle_advance,
)

ROOT = Path(__file__).resolve().parents[1]


def scalar_config(config):
    return ScalarConfig(
        orders=config.orders, heads=config.heads, rows=config.rows,
        seed=config.seed, vocab_size=config.vocab_size,
        special_ids=config.special_ids, bos_id=config.bos_id,
        eos_id=config.eos_id, allow_bos_sentinel=config.allow_bos_sentinel)


def reference_run(config, work, previous=None):
    if previous is None:
        previous = (None,) * work["batch"]
    addresser = CausalMemoryAddresser(config)
    return addresser.advance(work["tokens"], work["documents"],
                             work["positions"], work["valid"],
                             previous=previous)


def candidate_run(config, work, capacity, previous=None):
    if previous is None:
        previous = (None,) * work["batch"]
    adapter = CachedCausalAddresser(config, capacity)
    return adapter.advance(work["tokens"], work["documents"],
                           work["positions"], work["valid"],
                           previous=previous)


def state_fields(states):
    return tuple((state.document, state.position, tuple(state.history),
                  bool(state.ended)) for state in states)


def assert_same(test, left, right, label=""):
    test.assertTrue(torch.equal(left[0], right[0]), f"{label} rows")
    test.assertTrue(torch.equal(left[1], right[1]), f"{label} mask")
    test.assertEqual(state_fields(left[2]), state_fields(right[2]),
                     f"{label} states")
    test.assertEqual(left[3], right[3], f"{label} stats")


def oracle_compare(test, config, work, previous=None):
    if previous is None:
        previous = (None,) * work["batch"]
    rows, mask, states, stats = oracle_advance(
        scalar_config(config), work["tokens"], work["documents"],
        work["positions"], work["valid"], previous=previous)
    ref = reference_run(config, work, previous=previous)
    test.assertEqual(rows, ref[0].tolist(), "oracle rows")
    test.assertEqual(mask, ref[1].tolist(), "oracle mask")
    test.assertEqual(([state.document for state in states],
                      [state.position for state in states],
                      [tuple(state.history) for state in states],
                      [state.ended for state in states]),
                     ([state.document for state in ref[2]],
                      [state.position for state in ref[2]],
                      [tuple(state.history) for state in ref[2]],
                      [state.ended for state in ref[2]]), "oracle states")
    test.assertEqual(stats, ref[3], "oracle stats")
    return ref


class OracleTest(unittest.TestCase):
    def test_scalar_oracle_matches_actual_repetitive(self):
        config = memory_config(0)
        work = build_workload("repetitive", 1, 128, 0)
        oracle_compare(self, config, work)

    def test_scalar_oracle_matches_actual_mixed_collisions(self):
        config = memory_config(1, COLLISION_ROWS)
        work = build_workload("mixed", 2, 128, 1)
        oracle_compare(self, config, work)


class CandidateParityTest(unittest.TestCase):
    def test_list_parity(self):
        config = memory_config(0)
        work = build_workload("mixed", 2, 128, 0)
        ref = reference_run(config, work)
        cand = candidate_run(config, work, 256)
        assert_same(self, ref, cand)

    def test_tensor_parity(self):
        config = memory_config(2)
        work = build_workload("mixed", 8, 128, 2)
        tensors = to_tensors(work)
        prev = (None,) * work["batch"]
        ref = CausalMemoryAddresser(config).advance_tensors(
            tensors["input_ids"], tensors["document_ids"],
            tensors["position_ids"], tensors["valid"], previous=prev)
        adapter = CachedCausalAddresser(config, 4096)
        cand = adapter.advance_tensors(
            tensors["input_ids"], tensors["document_ids"],
            tensors["position_ids"], tensors["valid"], previous=prev)
        assert_same(self, ref, cand)

    def test_capacity_sweep_parity(self):
        config = memory_config(0)
        work = build_workload("repetitive", 2, 128, 0)
        ref = reference_run(config, work)
        for capacity in CACHE_CAPACITIES:
            adapter = CachedCausalAddresser(config, capacity)
            first = adapter.advance(work["tokens"], work["documents"],
                                    work["positions"], work["valid"],
                                    previous=(None,) * 2)
            second = adapter.advance(work["tokens"], work["documents"],
                                    work["positions"], work["valid"],
                                    previous=(None,) * 2)
            assert_same(self, ref, first, f"cap{capacity} first")
            assert_same(self, ref, second, f"cap{capacity} second")
            snapshot = adapter.cache_snapshot()
            self.assertEqual(snapshot["entries"],
                             0 if capacity == 0 else min(capacity, snapshot["misses"]))
            self.assertEqual(snapshot["hits"] + snapshot["misses"],
                             2 * second[3]["lookups"])

    def test_collision_rows_stats(self):
        config = memory_config(0, COLLISION_ROWS)
        work = build_workload("mixed", 2, 128, 0)
        ref = reference_run(config, work)
        cand = candidate_run(config, work, 4096)
        assert_same(self, ref, cand)
        self.assertGreater(ref[3]["collisions"], 0)

    def test_odd_partial_chunks(self):
        config = memory_config(1)
        work = build_workload("mixed", 2, 130, 1)
        ref = reference_run(config, work)
        adapter = CachedCausalAddresser(config, 4096)
        rows, mask, states = chunked(adapter, work, [(0, 1), (1, 64), (64, 130)])
        self.assertTrue(torch.equal(rows, ref[0]))
        self.assertTrue(torch.equal(mask, ref[1]))
        self.assertEqual(state_fields(states), state_fields(ref[2]))

    def test_tokenwise_equals_full(self):
        config = memory_config(0)
        work = build_workload("repetitive", 1, 32, 0)
        ref = reference_run(config, work)
        adapter = CachedCausalAddresser(config, 4096)
        rows, mask, states = chunked(
            adapter, work, [(index, index + 1) for index in range(32)])
        self.assertTrue(torch.equal(rows, ref[0]))
        self.assertTrue(torch.equal(mask, ref[1]))
        self.assertEqual(state_fields(states), state_fields(ref[2]))

    def test_chunked_reference_parity_and_additivity(self):
        config = memory_config(0)
        work = build_workload("mixed", 2, 128, 0)
        full = reference_run(config, work)
        splits = [(0, 37), (37, 91), (91, 128)]
        ref_chunks = chunked(CausalMemoryAddresser(config), work, splits)
        cand_chunks = chunked(CachedCausalAddresser(config, 256), work, splits)
        self.assertTrue(torch.equal(ref_chunks[0], cand_chunks[0]))
        self.assertTrue(torch.equal(ref_chunks[1], cand_chunks[1]))
        self.assertEqual(state_fields(ref_chunks[2]),
                         state_fields(cand_chunks[2]))
        self.assertTrue(torch.equal(ref_chunks[0], full[0]))
        total_lookups = sum(item[3]["lookups"] for item in
                            chunk_stats(CausalMemoryAddresser(config), work, splits))
        total_missing = sum(item[3]["missing"] for item in
                            chunk_stats(CausalMemoryAddresser(config), work, splits))
        self.assertEqual(total_lookups, full[3]["lookups"])
        self.assertEqual(total_missing, full[3]["missing"])


def chunk_stats(engine, work, splits):
    batch, width = work["batch"], work["width"]
    previous = (None,) * batch
    out = []
    for low, high in splits:
        indices = [row * width + offset
                   for row in range(batch) for offset in range(low, high)]
        rows, mask, states, stats = engine.advance(
            [work["tokens"][i] for i in indices],
            [work["documents"][i] for i in indices],
            [work["positions"][i] for i in indices],
            [work["valid"][i] for i in indices], previous=previous)
        previous = states
        out.append((rows, mask, states, stats))
    return out


def chunked(engine, work, splits):
    parts = chunk_stats(engine, work, splits)
    return (torch.cat([part[0] for part in parts], dim=1),
            torch.cat([part[1] for part in parts], dim=1),
            parts[-1][2])


class CausalBoundaryTest(unittest.TestCase):
    def test_bos_eos_pad_and_other_special(self):
        config = memory_config(0)
        tokens = [BOS_ID, POOL[0], RES_ID, POOL[1], EOS_ID,
                  BOS_ID, POOL[2], POOL[3], PAD_ID, BOS_ID, POOL[4]]
        docs = [0, 0, 0, 0, 0, 1, 1, 1, -1, 2, 2]
        positions = [0, 1, 2, 3, 4, 0, 1, 2, 0, 0, 1]
        valid = [True, True, True, True, True, True, True, True, False,
                 True, True]
        work = {"tokens": tokens, "documents": docs, "positions": positions,
                "valid": valid, "batch": 1, "width": len(tokens)}
        ref = reference_run(config, work)
        cand = candidate_run(config, work, 128)
        assert_same(self, ref, cand)
        rows, mask, states, _ = cand
        self.assertFalse(bool(mask[0, 0].any()))       # BOS
        self.assertFalse(bool(mask[0, 2].any()))       # RES breaks history
        self.assertFalse(bool(mask[0, 4].any()))       # EOS
        self.assertFalse(bool(mask[0, 8].any()))       # PAD
        self.assertFalse(bool(mask[0, 9].any()))       # new-doc BOS
        self.assertFalse(bool(rows[0, 4].ge(0).any()))
        self.assertEqual(states[0].document, 2)
        self.assertEqual(states[0].position, 1)
        self.assertEqual(tuple(states[0].history),
                         ((BOS_ID, 0), (POOL[4], 1)))

    def test_multiple_documents_share_address_not_history(self):
        config = memory_config(0)
        doc = [BOS_ID, POOL[0], POOL[1], EOS_ID]
        tokens = doc + doc
        work = {"tokens": tokens,
                "documents": [0, 0, 0, 0, 1, 1, 1, 1],
                "positions": [0, 1, 2, 3, 0, 1, 2, 3],
                "valid": [True] * len(tokens), "batch": 1,
                "width": len(tokens)}
        cand = candidate_run(config, work, 128)
        rows = cand[0]
        self.assertTrue(torch.equal(rows[0, 2], rows[0, 6]))
        alone = {"tokens": doc, "documents": [0, 0, 0, 0],
                 "positions": [0, 1, 2, 3], "valid": [True] * 4,
                 "batch": 1, "width": 4}
        cand_alone = candidate_run(config, alone, 128)
        self.assertTrue(torch.equal(rows[0, 2], cand_alone[0][0, 2]))
        ref = reference_run(config, work)
        assert_same(self, ref, cand)

    def test_changed_future_prefix_invariant(self):
        config = memory_config(0)
        work = build_workload("repetitive", 1, 128, 0)
        changed = dict(work)
        changed["tokens"] = list(work["tokens"])
        original = work["tokens"][100]
        replacement = POOL[10] if original != POOL[10] else POOL[11]
        changed["tokens"][100] = replacement
        prefix = {key: (value[:100] if isinstance(value, list) else value)
                  for key, value in work.items()}
        prefix["width"] = 100
        changed_prefix = {key: (value[:100] if isinstance(value, list) else value)
                          for key, value in changed.items()}
        changed_prefix["width"] = 100
        adapter = CachedCausalAddresser(config, 4096)
        left = adapter.advance(prefix["tokens"], prefix["documents"],
                               prefix["positions"], prefix["valid"],
                               previous=(None,))
        right = adapter.advance(changed_prefix["tokens"],
                                changed_prefix["documents"],
                                changed_prefix["positions"],
                                changed_prefix["valid"],
                                previous=(None,))
        self.assertTrue(torch.equal(left[0], right[0]))
        self.assertTrue(torch.equal(left[1], right[1]))
        self.assertEqual(state_fields(left[2]), state_fields(right[2]))
        full = reference_run(config, work)
        self.assertTrue(torch.equal(left[0], full[0][:, :100]))

    def test_row_zero_is_valid_not_missing(self):
        config = memory_config(0)
        fixture = row_zero_fixture(config)
        work = {key: fixture[key] for key in
                ("tokens", "documents", "positions", "valid")}
        work["batch"] = 1
        work["width"] = len(fixture["tokens"])
        ref = reference_run(config, work)
        cand = candidate_run(config, work, 4096)
        assert_same(self, ref, cand)
        found = fixture["found"]
        order_index = config.orders.index(found["order"])
        self.assertEqual(int(ref[0][0, fixture["target_index"], order_index,
                                     found["head"]]), 0)
        self.assertTrue(bool(ref[1][0, fixture["target_index"], order_index,
                                     found["head"]]))
        self.assertEqual(int(ref[0][0, 0, 0, 0]), -1)
        self.assertFalse(bool(ref[1][0, 0, 0, 0]))

    def test_padding_tail_resets_state(self):
        config = memory_config(0)
        work = build_workload("repetitive", 1, 64, 0)
        for index in range(54, 64):
            work["valid"][index] = False
            work["documents"][index] = -1
            work["positions"][index] = 0
        cand = candidate_run(config, work, 128)
        self.assertIsNone(cand[2][0].document)
        self.assertFalse(bool(cand[1][0, 54:].any()))
        ref = reference_run(config, work)
        assert_same(self, ref, cand)


class CacheTest(unittest.TestCase):
    def test_counters_match_independent_lru(self):
        config = memory_config(0)
        work = build_workload("unique", 2, 128, 0)
        trace = []
        previous = (None,) * 2
        for _ in range(2):
            oracle_advance(scalar_config(config), work["tokens"],
                           work["documents"], work["positions"],
                           work["valid"], previous=previous, trace=trace)
        for capacity in (0, 256, 4096):
            model = LruCounter(capacity)
            for key in trace:
                model.access(key)
            adapter = CachedCausalAddresser(config, capacity)
            for _ in range(2):
                adapter.advance(work["tokens"], work["documents"],
                                work["positions"], work["valid"],
                                previous=(None,) * 2)
            snapshot = adapter.cache_snapshot()
            self.assertEqual(model.counts(), {
                "hits": snapshot["hits"], "misses": snapshot["misses"],
                "evictions": snapshot["evictions"],
                "entries": snapshot["entries"]}, f"capacity {capacity}")

    def test_adversarial_cyclic_thrash(self):
        capacity = 256
        keys = [(2, index % 4, (index,)) for index in range(capacity + 1)]
        model = LruCounter(capacity)
        cache = BoundedAddressCache(capacity)
        for _ in range(10):
            for key in keys:
                self.assertEqual(cache.access(key), model.access(key))
        self.assertEqual(cache.hits, 0)
        self.assertEqual(model.hits, 0)
        self.assertEqual(cache.hits, model.hits)
        self.assertEqual(cache.misses, model.misses)
        self.assertEqual(cache.evictions, model.evictions)
        repeat = BoundedAddressCache(capacity)
        for _ in range(10):
            for key in keys:
                repeat.access(key)
        self.assertEqual(repeat.snapshot(), cache.snapshot())

    def test_warmth_independence(self):
        config = memory_config(0)
        work = build_workload("mixed", 2, 128, 0)
        other = build_workload("unique", 2, 128, 1)
        base = address_digest(*candidate_run(config, work, 0))
        empty = address_digest(*candidate_run(config, work, 4096))
        adapter = CachedCausalAddresser(config, 4096)
        adapter.advance(other["tokens"], other["documents"],
                        other["positions"], other["valid"],
                        previous=(None,) * 2)
        unrelated = address_digest(*adapter.advance(
            work["tokens"], work["documents"], work["positions"],
            work["valid"], previous=(None,) * 2))
        warm = CachedCausalAddresser(config, 4096)
        warm.advance(work["tokens"], work["documents"], work["positions"],
                     work["valid"], previous=(None,) * 2)
        same = address_digest(*warm.advance(
            work["tokens"], work["documents"], work["positions"],
            work["valid"], previous=(None,) * 2))
        self.assertEqual(base, empty)
        self.assertEqual(base, unrelated)
        self.assertEqual(base, same)

    def test_config_rebind_and_instance_independence(self):
        first = memory_config(0)
        second = memory_config(1)
        work = build_workload("repetitive", 1, 128, 0)
        self.assertNotEqual(addressing_id(first), addressing_id(second))
        self.assertNotEqual(addressing_id(first),
                            addressing_id(memory_config(0, COLLISION_ROWS)))
        cache = BoundedAddressCache(64)
        cache.bind(addressing_id(first))
        cache.access(("k",))
        self.assertEqual(cache.snapshot()["entries"], 1)
        self.assertTrue(cache.bind(addressing_id(second)))
        self.assertEqual(cache.snapshot()["entries"], 0)
        self.assertEqual(cache.snapshot()["hits"], 0)
        left = CachedCausalAddresser(first, 256)
        right = CachedCausalAddresser(second, 256)
        left_result = left.advance(work["tokens"], work["documents"],
                                   work["positions"], work["valid"],
                                   previous=(None,))
        self.assertEqual(right.cache_snapshot()["hits"], 0)
        self.assertEqual(right.cache_snapshot()["misses"], 0)
        right_result = right.advance(work["tokens"], work["documents"],
                                     work["positions"], work["valid"],
                                     previous=(None,))
        assert_same(self, reference_run(first, work), left_result)
        assert_same(self, reference_run(second, work), right_result)
        self.assertFalse(hasattr(left, "table"))
        self.assertFalse(hasattr(right, "causal_state"))
        self.assertIsNot(left.cache._data, right.cache._data)

    def test_capacity_validation(self):
        for value in (-1, 1.5, True, MAX_CACHE_CAPACITY + 1, "16"):
            with self.assertRaises(AddressCostError):
                BoundedAddressCache(value)
        self.assertEqual(BoundedAddressCache(0).capacity, 0)

    def test_partial_failure_does_not_change_later_output(self):
        config = memory_config(0)
        work = build_workload("mixed", 1, 64, 0)
        adapter = CachedCausalAddresser(config, 256)
        bad = {"tokens": [BOS_ID, POOL[0], POOL[1], EOS_ID, POOL[2]],
               "documents": [0, 0, 0, 0, 0],
               "positions": [0, 1, 2, 3, 4],
               "valid": [True] * 5}
        with self.assertRaises(AddressCostError):
            adapter.advance(bad["tokens"], bad["documents"], bad["positions"],
                            bad["valid"], previous=(None,))
        result = adapter.advance(work["tokens"], work["documents"],
                                 work["positions"], work["valid"],
                                 previous=(None,))
        assert_same(self, reference_run(config, work), result)


class InputValidationTest(unittest.TestCase):
    def _both_raise(self, tokens, docs, positions, valid, previous_number=1):
        config = memory_config(0)
        actual = CausalMemoryAddresser(config)
        with self.assertRaises(ValueError):
            actual.advance(tokens, docs, positions, valid,
                           previous=(None,) * previous_number)
        candidate = CachedCausalAddresser(config, 64)
        with self.assertRaises(AddressCostError):
            candidate.advance(tokens, docs, positions, valid,
                              previous=(None,) * previous_number)

    def test_invalid_inputs(self):
        self._both_raise([], [], [], [])
        self._both_raise([1, 20000], [0, 0], [0, 1], [True, True])
        self._both_raise((1,), [0], [0], [True])
        self._both_raise([1, 3], [0], [0, 1], [True, True])
        self._both_raise([1, 3], [0, 0], [0, 1], [True])
        self._both_raise([1, 3], [0, 0], [0, 1], [True, False])
        self._both_raise([1, 3], [0, 1], [0, 2], [True, True])
        self._both_raise([1, 3], [0, 0], [0, 2], [True, True])
        self._both_raise([1, 3], [-1, 0], [0, 1], [True, True])
        self._both_raise([1, 3], [0, 0], [1, 2], [True, True])
        self._both_raise([1, 3], [0, 0], [0, 1], [1, 1])
        self._both_raise([1, 3, 4], [0, 0, 0], [0, 1, 2], [True, True, True],
                         previous_number=2)

    def test_invalid_tensor_inputs(self):
        config = memory_config(0)
        work = build_workload("repetitive", 2, 32, 0)
        tensors = to_tensors(work)
        adapter = CachedCausalAddresser(config, 64)
        actual = CausalMemoryAddresser(config)
        for field, transform in (
                ("input_ids", lambda value: value.to(torch.int32)),
                ("valid", lambda value: value.to(torch.long)),
                ("document_ids", lambda value: value[:, :10]),
        ):
            item = dict(tensors)
            item[field] = transform(item[field])
            for engine in (actual, adapter):
                with self.assertRaises(ValueError):
                    engine.advance_tensors(
                        item["input_ids"], item["document_ids"],
                        item["position_ids"], item["valid"],
                        previous=(None,) * 2)


class DeterminismAndResourceTest(unittest.TestCase):
    def test_deterministic_in_process_and_fresh_process(self):
        config = memory_config(0)
        work = build_workload("mixed", 1, 128, 0)
        adapter = CachedCausalAddresser(config, 4096)
        first = address_digest(*adapter.advance(
            work["tokens"], work["documents"], work["positions"],
            work["valid"], previous=(None,)))
        first_snapshot = adapter.cache_snapshot()
        second = address_digest(*adapter.advance(
            work["tokens"], work["documents"], work["positions"],
            work["valid"], previous=(None,)))
        self.assertEqual(first, second)
        script = (
            "import json\n"
            "from t0090_address_cost import *\n"
            "cfg=memory_config(0)\n"
            "w=build_workload('mixed',1,128,0)\n"
            "a=CachedCausalAddresser(cfg,4096)\n"
            "r=a.advance(w['tokens'],w['documents'],w['positions'],w['valid'],previous=(None,))\n"
            "print(json.dumps({'digest':address_digest(*r),'cache':a.cache_snapshot()},sort_keys=True))\n")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            str(ROOT / item) for item in ("src", "tools")),
            PYTHONHASHSEED="0")
        output = subprocess.check_output(
            [sys.executable, "-c", script], cwd=str(ROOT), env=env, text=True)
        payload = json.loads(output.strip().splitlines()[-1])
        self.assertEqual(payload["digest"], second)
        self.assertEqual(payload["cache"], first_snapshot)

    def test_resource_cap_and_no_model_allocation(self):
        config = memory_config(0)
        tracemalloc.start()
        work = build_workload("mixed", 8, 512, 0)
        tensors = to_tensors(work)
        adapter = CachedCausalAddresser(config, 16384)
        adapter.advance_tensors(
            tensors["input_ids"], tensors["document_ids"],
            tensors["position_ids"], tensors["valid"],
            previous=(None,) * 8)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertLess(peak, MAX_FIXTURE_BYTES)
        estimate = adapter.cache.estimate_bytes()
        self.assertLess(estimate, MAX_FIXTURE_BYTES)
        self.assertFalse(hasattr(adapter, "table"))
        self.assertEqual(adapter.cache.capacity, 16384)
        self.assertTrue(PREDECLARED_GATE["reduction_required"] == 0.20)
        self.assertTrue(PREDECLARED_GATE["unique_regression_limit"] == 0.10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
