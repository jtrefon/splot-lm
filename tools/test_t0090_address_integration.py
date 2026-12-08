"""Focused tests for T0090/012 exact opt-in actual-M0 address integration."""
from __future__ import annotations

import copy
import json
import tracemalloc
import unittest
from pathlib import Path

import torch

from splot import DenseConfig, RecurrentConfig
from splot.conditional_memory import (CausalMemoryAddresser, ConditionalMemory,
                                      MemoryConfig)
from splot.conditional_memory_opt import (AddressAdapterError,
                                          BoundedRowAddressCache,
                                          OptimizedCausalMemoryAddresser,
                                          address_namespace)
from splot.mtp import training_objective
from splot.splot_memory import SPLOTMemoryLM
from t0090_address_cost import (RES_ID, SHAPES, SEEDS, WORKLOADS,
                                address_digest, build_workload,
                                memory_config, row_zero_fixture)
from t0090_address_cost_reference import (ScalarConfig, advance as oracle_advance)
from t0090_address_integration_common import (build_optimizers,
                                               build_tiny_model,
                                               build_trainer,
                                               make_microbatches,
                                               memory_config as tiny_memory,
                                               tiny_config)
from t0090_common import model_digest, optimizer_digest
from t0091_common import make_bilingual_packed_batch

ROOT = Path(__file__).resolve().parents[1]


def scalar_config(config):
    return ScalarConfig(
        orders=config.orders, heads=config.heads, rows=config.rows,
        seed=config.seed, vocab_size=config.vocab_size,
        special_ids=config.special_ids, bos_id=config.bos_id,
        eos_id=config.eos_id, allow_bos_sentinel=config.allow_bos_sentinel)


def state_fields(states):
    return tuple((state.document, state.position, tuple(state.history),
                  bool(state.ended)) for state in states)


def assert_exact(test, reference, candidate, label=""):
    test.assertTrue(torch.equal(reference[0], candidate[0]), f"{label} rows")
    test.assertTrue(torch.equal(reference[1], candidate[1]), f"{label} mask")
    test.assertEqual(state_fields(reference[2]), state_fields(candidate[2]),
                     f"{label} states")
    test.assertEqual(reference[3], candidate[3], f"{label} stats")


def reference_run(config, work, previous=None):
    if previous is None:
        previous = (None,) * work["batch"]
    return CausalMemoryAddresser(config).advance(
        work["tokens"], work["documents"], work["positions"],
        work["valid"], previous=previous)


def adapter_run(config, work, capacity, previous=None):
    if previous is None:
        previous = (None,) * work["batch"]
    adapter = OptimizedCausalMemoryAddresser(config, capacity)
    return adapter.advance(
        work["tokens"], work["documents"], work["positions"],
        work["valid"], previous=previous), adapter


class DefaultReferenceTests(unittest.TestCase):
    def test_default_constructor_still_uses_reference_addresser(self):
        config = tiny_config()
        dense = DenseConfig(**config["dense"])
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        model = SPLOTMemoryLM(
            recurrence, expert_intermediate=config["expert_intermediate"],
            memory_config=tiny_memory(config))
        self.assertIs(type(model.memory_addresser), CausalMemoryAddresser)
        self.assertIsNone(model.address_cache_stats())
        self.assertNotIn("cache", " ".join(model.state_dict()).lower())

    def test_adapter_constructor_requires_matching_config(self):
        config = tiny_config()
        dense = DenseConfig(**config["dense"])
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        cfg = tiny_memory(config)
        other = MemoryConfig(**{**cfg.__dict__, "rows": cfg.rows + 1})
        with self.assertRaises(ValueError):
            SPLOTMemoryLM(recurrence,
                          expert_intermediate=config["expert_intermediate"],
                          memory_config=cfg,
                          addresser=OptimizedCausalMemoryAddresser(other, 8))
        with self.assertRaises(ValueError):
            SPLOTMemoryLM(recurrence,
                          expert_intermediate=config["expert_intermediate"],
                          memory_config=None,
                          addresser=OptimizedCausalMemoryAddresser(cfg, 8))

    def test_adapter_does_not_change_state_dict_or_parameter_count(self):
        config = tiny_config()
        reference = build_tiny_model(config, seed=11)
        adapter = build_tiny_model(config, seed=11, capacity=4096)
        self.assertEqual(list(reference.state_dict()),
                         list(adapter.state_dict()))
        for key in reference.state_dict():
            self.assertTrue(torch.equal(reference.state_dict()[key],
                                        adapter.state_dict()[key]), key)
        self.assertEqual(reference.parameter_count(), adapter.parameter_count())
        self.assertEqual(reference.memory_addresser.config_id,
                         adapter.memory_addresser.config_id)
        self.assertEqual(model_digest(reference), model_digest(adapter))
        self.assertEqual(reference.memory_config.digest(),
                         adapter.memory_config.digest())


class MatrixParityTests(unittest.TestCase):
    def test_full_010_matrix_actual_and_independent_oracle(self):
        cells = 0
        for seed in SEEDS:
            for rows in (4096, 64):
                config = memory_config(seed, rows)
                for label, batch, width in SHAPES:
                    for workload in WORKLOADS:
                        work = build_workload(workload, batch, width, seed)
                        reference = reference_run(config, work)
                        oracle = oracle_advance(
                            scalar_config(config), work["tokens"],
                            work["documents"], work["positions"],
                            work["valid"],
                            previous=(None,) * work["batch"])
                        self.assertEqual(oracle[0], reference[0].tolist(),
                                         (seed, rows, label, workload,
                                          "oracle rows"))
                        self.assertEqual(oracle[1], reference[1].tolist(),
                                         (seed, rows, label, workload,
                                          "oracle mask"))
                        self.assertEqual(state_fields(oracle[2]),
                                         state_fields(reference[2]),
                                         (seed, rows, label, workload,
                                          "oracle states"))
                        self.assertEqual(oracle[3], reference[3],
                                         (seed, rows, label, workload,
                                          "oracle stats"))
                        for capacity in (0, 256, 4096):
                            candidate, _ = adapter_run(
                                config, work, capacity)
                            assert_exact(
                                self, reference, candidate,
                                (seed, rows, label, workload, capacity))
                        cells += 1
        self.assertEqual(cells, 72)


class CausalBoundaryTests(unittest.TestCase):
    def test_specials_multidocument_padding_and_row_zero(self):
        config = memory_config(0)
        cases = [
            ("bos_content_eos", [1, 10, 11, 12, 2], [0] * 5,
             list(range(5)), [True] * 5),
            ("two_documents", [1, 10, 11, 2, 1, 20, 21, 22],
             [0] * 4 + [1] * 4, list(range(4)) + list(range(4)),
             [True] * 8),
            ("trailing_padding", [1, 10, 11, 0, 0],
             [0, 0, 0, -1, -1], [0, 1, 2, 0, 0],
             [True, True, True, False, False]),
            ("control_break", [1, 10, RES_ID, 12, 2],
             [0] * 5, list(range(5)), [True] * 5),
        ]
        for name, tokens, docs, positions, valid in cases:
            work = {"name": name, "tokens": tokens, "documents": docs,
                    "positions": positions, "valid": valid, "batch": 1}
            reference = reference_run(config, work)
            for capacity in (0, 256, 4096):
                candidate, _ = adapter_run(config, work, capacity)
                assert_exact(self, reference, candidate, (name, capacity))
        fixture = row_zero_fixture(config)
        work = {"name": "row_zero", "tokens": fixture["tokens"],
                "documents": fixture["documents"],
                "positions": fixture["positions"],
                "valid": fixture["valid"], "batch": 1}
        reference = reference_run(config, work)
        target = fixture["target_index"]
        self.assertTrue(bool(reference[1][0, target, 0, 0]))
        self.assertEqual(int(reference[0][0, target, 0, 0]), 0)
        self.assertFalse(bool(reference[1][0, 0, 0, 0]))
        for capacity in (0, 256, 4096):
            candidate, _ = adapter_run(config, work, capacity)
            assert_exact(self, reference, candidate, ("row_zero", capacity))

    def test_noalias_and_collision_fixtures(self):
        config = memory_config(2)
        work = build_workload("repetitive", 1, 128, 2)
        reference = reference_run(config, work)
        candidate, adapter = adapter_run(config, work, 4096)
        assert_exact(self, reference, candidate, "noalias")
        self.assertEqual(reference[3]["collisions"], 0)
        self.assertGreater(reference[3]["unique_keys"], 0)
        # The true no-alias fixture from /010: 200 keys, 200 identities.
        noalias = build_workload("repetitive", 1, 128, 2)
        rows, mask, _, stats = adapter.advance(
            noalias["tokens"], noalias["documents"], noalias["positions"],
            noalias["valid"], previous=(None,))
        identities = {(order, head, int(rows[0, time, oi, head]))
                      for time in range(rows.shape[1])
                      for oi, order in enumerate(config.orders)
                      for head in range(config.heads)
                      if bool(mask[0, time, oi, head])}
        self.assertEqual(stats["collisions"], 0)
        self.assertEqual(stats["unique_keys"], 200)
        self.assertEqual(len(identities), 200)
        # Required 64-row collision stress.
        collision_config = memory_config(2, 64)
        collision_work = build_workload("mixed", 2, 128, 2)
        reference = reference_run(collision_config, collision_work)
        candidate, _ = adapter_run(collision_config, collision_work, 4096)
        assert_exact(self, reference, candidate, "collisions")
        self.assertGreater(reference[3]["collisions"], 0)

    def test_full_chunk_tokenwise_and_changed_future(self):
        config = memory_config(1)
        work = build_workload("mixed", 1, 128, 1)
        full = reference_run(config, work)
        adapter = OptimizedCausalMemoryAddresser(config, 4096)
        chunks = [(0, 1), (1, 63), (63, 128)]
        head = (None,)
        pieces = []
        for start, stop in chunks:
            part = adapter.advance(
                work["tokens"][start:stop],
                work["documents"][start:stop],
                work["positions"][start:stop],
                work["valid"][start:stop], previous=head)
            pieces.append(part)
            head = part[2]
        stitched_rows = torch.cat([part[0][:, :] for part in pieces], dim=1)
        stitched_mask = torch.cat([part[1][:, :] for part in pieces], dim=1)
        self.assertTrue(torch.equal(full[0], stitched_rows))
        self.assertTrue(torch.equal(full[1], stitched_mask))
        self.assertEqual(state_fields(full[2]), state_fields(head))
        tokenwise = OptimizedCausalMemoryAddresser(config, 4096)
        head = (None,)
        rows = []
        for index in range(128):
            part = tokenwise.advance(
                [work["tokens"][index]], [work["documents"][index]],
                [work["positions"][index]], [work["valid"][index]],
                previous=head)
            rows.append(part[0])
            head = part[2]
        self.assertTrue(torch.equal(
            full[0], torch.cat(rows, dim=1)))
        changed = dict(work)
        changed["tokens"] = list(work["tokens"])
        changed["tokens"][100] = 9 if changed["tokens"][100] != 9 else 10
        changed_run = reference_run(config, changed)
        differing = (full[0] != changed_run[0]).any(dim=(2, 3)).any(dim=0)
        indices = torch.nonzero(differing).flatten().tolist()
        self.assertEqual(indices[0], 100)

    def test_cache_warmth_does_not_change_addresses(self):
        config = memory_config(0)
        work = build_workload("mixed", 1, 128, 0)
        reference = reference_run(config, work)
        digests = set()
        for capacity in (0, 256, 4096):
            for warmth in ("empty", "same", "unrelated"):
                adapter = OptimizedCausalMemoryAddresser(config, capacity)
                if warmth == "same":
                    adapter.advance(
                        work["tokens"], work["documents"],
                        work["positions"], work["valid"],
                        previous=(None,))
                elif warmth == "unrelated":
                    other = build_workload("unique", 1, 128, 99)
                    adapter.advance(
                        other["tokens"], other["documents"],
                        other["positions"], other["valid"],
                        previous=(None,))
                candidate = adapter.advance(
                    work["tokens"], work["documents"], work["positions"],
                    work["valid"], previous=(None,))
                assert_exact(self, reference, candidate,
                             (capacity, warmth))
                digests.add(address_digest(*candidate))
        self.assertEqual(len(digests), 1)


class InputValidationTests(unittest.TestCase):
    def test_list_and_tensor_validation_matches_fail_closed_reference(self):
        config = memory_config(0)
        work = build_workload("repetitive", 1, 64, 0)
        adapter = OptimizedCausalMemoryAddresser(config, 256)
        adapter.advance(work["tokens"], work["documents"],
                        work["positions"], work["valid"],
                        previous=(None,))
        snapshot = adapter.cache_snapshot()
        bad_calls = [
            dict(tokens="", docs=[], positions=[], valid=[]),
            dict(tokens=[1, 2], docs=[0], positions=[0, 1], valid=[True, True]),
            dict(tokens=[1, 2], docs=[0, 0], positions=[0, 1], valid=[True, True],
                 previous=(None, None)),
            dict(tokens=[1, 99999], docs=[0, 0], positions=[0, 1],
                 valid=[True, True], previous=(None,)),
            dict(tokens=[1, 2], docs=[0, 0], positions=[0, 1],
                 valid=[True, True], previous=(object(),)),
        ]
        for kwargs in bad_calls:
            previous = kwargs.pop("previous", (None,))
            with self.assertRaises(ValueError, msg=str(kwargs)):
                adapter.advance(kwargs["tokens"], kwargs["docs"],
                                kwargs["positions"], kwargs["valid"],
                                previous=previous)
            self.assertEqual(adapter.cache_snapshot(), snapshot)

    def test_previous_batch_is_checked_against_actual_tensor_batch(self):
        config = memory_config(0, 64)
        inputs, _ = make_bilingual_packed_batch(32, 2, vocab=64, seed=3)
        # The flattened token count is divisible by one previous row, which is
        # exactly the malformed case the reference reshape would accept.
        reference = CausalMemoryAddresser(config)
        reference.accepted = None
        try:
            reference.advance_tensors(*inputs, previous=(None,))
            reference.accepted = True
        except ValueError:
            reference.accepted = False
        adapter = OptimizedCausalMemoryAddresser(config, 64)
        with self.assertRaises(AddressAdapterError):
            adapter.advance_tensors(*inputs, previous=(None,))
        self.assertEqual(adapter.cache_snapshot()["entries"], 0)
        # The correct batch length is accepted and exact.
        expected = CausalMemoryAddresser(config).advance_tensors(
            *inputs, previous=(None, None))
        got = adapter.advance_tensors(*inputs, previous=(None, None))
        assert_exact(self, expected, got, "correct batch")

    def test_tensor_shape_dtype_device_validation(self):
        config = memory_config(0, 64)
        inputs, _ = make_bilingual_packed_batch(32, 1, vocab=64, seed=4)
        adapter = OptimizedCausalMemoryAddresser(config, 64)
        snapshot = adapter.cache_snapshot()
        cases = [
            (inputs[0], inputs[1][:, :-1], inputs[2], inputs[3]),
            (inputs[0].float(), inputs[1], inputs[2], inputs[3]),
            (inputs[0], inputs[1].to(torch.int32), inputs[2], inputs[3]),
            (inputs[0], inputs[1], inputs[2], inputs[3].to(torch.long)),
            (inputs[0][0], inputs[1], inputs[2], inputs[3]),
        ]
        for args in cases:
            with self.assertRaises(ValueError):
                adapter.advance_tensors(*args, previous=(None,))
            self.assertEqual(adapter.cache_snapshot(), snapshot)

    def test_noncanonical_config_and_capacity_are_rejected(self):
        with self.assertRaises(ValueError):
            OptimizedCausalMemoryAddresser(
                MemoryConfig(orders=(2,)), 8)
        with self.assertRaises(ValueError):
            OptimizedCausalMemoryAddresser(memory_config(0), -1)
        with self.assertRaises(ValueError):
            OptimizedCausalMemoryAddresser(memory_config(0), 65537)
        with self.assertRaises(ValueError):
            BoundedRowAddressCache(1.5)

    def test_cache_namespace_and_independent_instances(self):
        config0 = memory_config(0)
        config1 = memory_config(1)
        self.assertNotEqual(address_namespace(config0),
                            address_namespace(config1))
        first = OptimizedCausalMemoryAddresser(config0, 4096)
        second = OptimizedCausalMemoryAddresser(config1, 4096)
        work0 = build_workload("mixed", 1, 128, 0)
        work1 = build_workload("mixed", 1, 128, 1)
        first.advance(work0["tokens"], work0["documents"],
                      work0["positions"], work0["valid"], previous=(None,))
        second.advance(work1["tokens"], work1["documents"],
                       work1["positions"], work1["valid"], previous=(None,))
        self.assertGreater(first.cache_snapshot()["entries"], 0)
        self.assertGreater(second.cache_snapshot()["entries"], 0)
        self.assertNotEqual(first.cache_snapshot()["namespace"],
                            second.cache_snapshot()["namespace"])
        # Rebinding a new namespace clears entries and counters.
        first.cache.bind(address_namespace(config1))
        self.assertEqual(first.cache_snapshot()["entries"], 0)
        self.assertEqual(first.cache_snapshot()["hits"], 0)
        self.assertEqual(first.cache_snapshot()["misses"], 0)


class CacheBoundTests(unittest.TestCase):
    def test_capacity_bound_counters_and_pure_values(self):
        config = memory_config(0)
        work = build_workload("mixed", 1, 128, 0)
        for capacity in (0, 256, 4096):
            adapter = OptimizedCausalMemoryAddresser(config, capacity)
            lookups = 0
            for _ in range(3):
                _, _, _, stats = adapter.advance(
                    work["tokens"], work["documents"], work["positions"],
                    work["valid"], previous=(None,))
                lookups += stats["lookups"]
            snapshot = adapter.cache_snapshot()
            self.assertLessEqual(snapshot["entries"], capacity)
            self.assertEqual(snapshot["hits"] + snapshot["misses"], lookups)
            inventory = adapter.cache_inventory()
            self.assertTrue(inventory["bounded"])
            self.assertTrue(inventory["values_are_ints_only"])
            self.assertGreaterEqual(inventory["estimated_bytes"], 0)
        # Capacity zero never stores entries.
        zero = OptimizedCausalMemoryAddresser(config, 0)
        zero.advance(work["tokens"], work["documents"],
                     work["positions"], work["valid"], previous=(None,))
        self.assertEqual(zero.cache_snapshot()["entries"], 0)
        self.assertEqual(zero.cache_snapshot()["hits"], 0)
        self.assertGreater(zero.cache_snapshot()["misses"], 0)

    def test_clear_cache_and_no_state_dict_or_checkpoint_cache(self):
        config = tiny_config()
        model = build_tiny_model(config, seed=0, capacity=256)
        inputs, labels = make_bilingual_packed_batch(32, 1, vocab=64, seed=0)
        model.eval()
        with torch.no_grad():
            training_objective(model, inputs, labels, mode="A2", loops=2,
                               depth_weight=.25, offset_weight=.25,
                               balance_weight=.01)
        self.assertGreater(model.address_cache_stats()["entries"], 0)
        self.assertNotIn("cache", " ".join(model.state_dict()).lower())
        self.assertFalse(any(isinstance(module, BoundedRowAddressCache)
                             for module in model.modules()))
        model.clear_address_cache()
        self.assertEqual(model.address_cache_stats()["entries"], 0)
        self.assertEqual(model.address_cache_stats()["hits"], 0)
        self.assertEqual(model.address_cache_stats()["misses"], 0)

    def test_tracemalloc_bound(self):
        config = memory_config(0)
        work = build_workload("unique", 1, 512, 0)
        adapter = OptimizedCausalMemoryAddresser(config, 4096)
        tracemalloc.start()
        try:
            adapter.advance(work["tokens"], work["documents"],
                            work["positions"], work["valid"],
                            previous=(None,))
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 128 * 1024 * 1024)
        self.assertGreater(current, 0)


class ActualComponentTests(unittest.TestCase):
    def _config(self):
        value = json.loads(
            (ROOT / "experiments/configs/T0090/config-M0.json").read_text())
        memory = value["memory"]
        memory.pop("enabled", None)
        memory["orders"] = tuple(memory["orders"])
        memory["special_ids"] = tuple(memory["special_ids"])
        return MemoryConfig(**memory)

    def test_conditional_memory_forward_backward_and_table_reads(self):
        config = self._config()
        work = build_workload("mixed", 1, 512, 0)
        reference = reference_run(config, work)
        candidate, _ = adapter_run(config, work, 4096)
        assert_exact(self, reference, candidate, "component address")
        generator = torch.Generator().manual_seed(17)
        hidden = torch.randn(1, 512, config.d, generator=generator)
        torch.manual_seed(23)
        left = ConditionalMemory(config)
        right = copy.deepcopy(left)
        left.train()
        right.train()
        out_left = left(hidden, reference[0], reference[1])
        out_right = right(hidden, candidate[0], candidate[1])
        self.assertTrue(torch.equal(out_left, out_right))
        weight = torch.linspace(-1, 1, out_left.numel()).reshape_as(out_left)
        (out_left * weight).sum().backward()
        (out_right * weight).sum().backward()
        for name in ("W_mem.weight", "W_gate.weight", "W_gate.bias"):
            self.assertTrue(torch.equal(
                left.get_parameter(name).grad,
                right.get_parameter(name).grad), name)
        left_grads = left.compact_row_grads()
        right_grads = right.compact_row_grads()
        self.assertEqual([(g.order, g.head) for g in left_grads.groups],
                         [(g.order, g.head) for g in right_grads.groups])
        for left_group, right_group in zip(left_grads.groups,
                                           right_grads.groups):
            self.assertTrue(torch.equal(left_group.rows, right_group.rows))
            self.assertTrue(torch.equal(left_group.grad, right_group.grad))
        left.release_compact_grads(committed=False)
        right.release_compact_grads(committed=False)


class IntegratedModelTests(unittest.TestCase):
    def _models(self):
        config = tiny_config()
        reference = build_tiny_model(config, seed=5)
        adapter = build_tiny_model(config, seed=5, capacity=4096)
        self.assertEqual(list(reference.state_dict()),
                         list(adapter.state_dict()))
        for key in reference.state_dict():
            self.assertTrue(torch.equal(reference.state_dict()[key],
                                        adapter.state_dict()[key]), key)
        return config, reference, adapter

    def test_forward_logits_plan_and_gradients_are_exact(self):
        config, reference, adapter = self._models()
        inputs, labels = make_bilingual_packed_batch(64, 1, vocab=64, seed=9)
        reference.eval()
        adapter.eval()
        with torch.no_grad():
            left = training_objective(
                reference, inputs, labels, mode="A2", loops=2,
                depth_weight=.25, offset_weight=.25, balance_weight=.01)
            right = training_objective(
                adapter, inputs, labels, mode="A2", loops=2,
                depth_weight=.25, offset_weight=.25, balance_weight=.01)
        self.assertTrue(torch.equal(left.total, right.total))
        self.assertTrue(torch.equal(left.final_ntp, right.final_ntp))
        self.assertTrue(torch.equal(left.offset2, right.offset2))
        plan_left = reference.build_memory_address_plan(*inputs)
        plan_right = adapter.build_memory_address_plan(*inputs)
        self.assertTrue(torch.equal(plan_left.rows, plan_right.rows))
        self.assertTrue(torch.equal(plan_left.mask, plan_right.mask))
        self.assertEqual(plan_left.stats, plan_right.stats)
        self.assertEqual(state_fields(plan_left.states),
                         state_fields(plan_right.states))
        with torch.no_grad():
            with reference.prepared_memory_address_plan(plan_left):
                planned_left = training_objective(
                    reference, inputs, labels, mode="A2", loops=2,
                    depth_weight=.25, offset_weight=.25,
                    balance_weight=.01)
            with adapter.prepared_memory_address_plan(plan_right):
                planned_right = training_objective(
                    adapter, inputs, labels, mode="A2", loops=2,
                    depth_weight=.25, offset_weight=.25,
                    balance_weight=.01)
        self.assertTrue(torch.equal(planned_left.total, planned_right.total))
        self.assertTrue(torch.equal(planned_left.final_ntp,
                                    planned_right.final_ntp))
        # Manual backward and compact row-gradient parity.
        reference.train()
        adapter.train()
        left = training_objective(reference, inputs, labels, mode="A2",
                                  loops=2, depth_weight=.25,
                                  offset_weight=.25, balance_weight=.01)
        right = training_objective(adapter, inputs, labels, mode="A2",
                                   loops=2, depth_weight=.25,
                                   offset_weight=.25, balance_weight=.01)
        left_handle = reference.memory.pending_handle
        right_handle = adapter.memory.pending_handle
        self.assertIsNotNone(left_handle)
        self.assertIsNotNone(right_handle)
        left.total.backward()
        right.total.backward()
        for (name, left_parameter), right_parameter in zip(
                reference.named_parameters(), adapter.parameters()):
            if left_parameter.grad is None:
                self.assertIsNone(right_parameter.grad, name)
            else:
                self.assertTrue(torch.equal(left_parameter.grad,
                                            right_parameter.grad), name)
        left_grads = reference.memory.compact_row_grads(left_handle)
        right_grads = adapter.memory.compact_row_grads(right_handle)
        self.assertEqual([(g.order, g.head) for g in left_grads.groups],
                         [(g.order, g.head) for g in right_grads.groups])
        for left_group, right_group in zip(left_grads.groups,
                                           right_grads.groups):
            self.assertTrue(torch.equal(left_group.rows, right_group.rows))
            self.assertTrue(torch.equal(left_group.grad, right_group.grad))
        reference.memory.release_compact_grads(left_handle, committed=False)
        adapter.memory.release_compact_grads(right_handle, committed=False)

    def test_two_training_steps_are_bit_exact(self):
        config, reference, adapter = self._models()
        left_base, left_sparse, _ = build_optimizers(reference, config)
        right_base, right_sparse, _ = build_optimizers(adapter, config)
        left_trainer = build_trainer(reference, left_base, left_sparse, config)
        right_trainer = build_trainer(adapter, right_base, right_sparse, config)
        for step in range(2):
            batches = make_microbatches(config, step=step, seed=3)
            left = left_trainer.step(batches)
            right = right_trainer.step(batches)
            self.assertEqual(left.loss, right.loss, step)
            self.assertEqual(left.final_ntp, right.final_ntp, step)
            self.assertEqual(left.selected_rows, right.selected_rows, step)
            self.assertEqual(left.table_update_norm,
                             right.table_update_norm, step)
        self.assertEqual(model_digest(reference), model_digest(adapter))
        self.assertEqual(optimizer_digest(left_base), optimizer_digest(right_base))
        self.assertEqual(optimizer_digest(left_sparse),
                         optimizer_digest(right_sparse))
        self.assertEqual(reference.memory_stats(), adapter.memory_stats())

    def test_stale_plan_is_rejected_without_side_effects(self):
        config, reference, adapter = self._models()
        inputs, _ = make_bilingual_packed_batch(64, 1, vocab=64, seed=10)
        plan = adapter.build_memory_address_plan(*inputs)
        changed = (inputs[0].clone(), inputs[1], inputs[2], inputs[3])
        changed[0][0, 3] = 9 if int(changed[0][0, 3]) != 9 else 10
        adapter.eval()
        with self.assertRaises(ValueError):
            with torch.no_grad():
                with adapter.prepared_memory_address_plan(plan):
                    adapter(*changed, loops=2, readouts=(2,),
                            offset2_depths=(2,))
        # The prior handle was never created and the cache did not change.
        self.assertIsNone(adapter.memory.pending_handle)
        before = adapter.address_cache_stats()
        with self.assertRaises(ValueError):
            adapter.build_memory_address_plan(
                inputs[0], inputs[1], inputs[2][:, :-1], inputs[3])
        self.assertEqual(adapter.address_cache_stats()["calls"],
                         before["calls"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
