"""T0090 actual SPLOT memory integration, gradients, cache and BPB oracle."""
from __future__ import annotations

import copy
import dataclasses
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from optimizers import build_optimizer, optimizer_state_inventory
from splot.conditional_memory import MemoryConfig, MemoryRowState
from splot.dense import DenseConfig
from splot.mtp import ntp_loss, training_objective
from splot.recurrent import RecurrentConfig
from splot.speculative import ModelRunner, generate
from splot.splot_memory import SPLOTMemoryLM, SPLOTMemoryCache
from splot.sparse import SPLOTLM
from t0090_common import (batch_digest, build_baseline, build_m0,
                          build_optimizers, load_checkpoint, load_config,
                          make_packed_batch, memory_config, save_checkpoint,
                          train_step)


def tiny_config():
    return {
        "dense": {
            "vocab_size": 64, "width": 16, "layers": 8, "q_heads": 2,
            "kv_heads": 1, "head_dim": 8, "intermediate": 32,
            "rope_theta": 1000000, "eps": 1e-5, "init_std": 0.02,
        },
        "recurrence": {
            "prelude": 2, "core": 4, "coda": 2, "max_loops": 2,
            "default_loops": 2, "injection": "none",
            "injection_strength": 0.1, "residual_scale": "unscaled",
            "depth_embedding": False, "gdn_algorithm": "scan",
        },
        "expert_intermediate": 16,
        "training": {
            "mode": "A2", "loops": 2, "depth_weight": 0.25,
            "offset_weight": 0.25, "balance_weight": 0.01,
            "sequence_length": 24, "batch_size": 1, "lr": 0.003,
            "weight_decay": 0.0, "seed": 0,
            "memory_lr": 0.02,
            "optimizer": {"name": "muon", "muon": {"lr": 0.003},
                          "adamw": {"lr": 0.003}},
        },
        "memory": {
            "enabled": True, "d": 16, "orders": [2, 3], "heads": 1,
            "rows": 64, "row_dim": 8, "init_std": 0.02, "seed": 0,
            "vocab_size": 64, "special_ids": [0, 1, 2, 3, 4, 5, 6, 7],
            "bos_id": 1, "eos_id": 2, "allow_bos_sentinel": True,
            "strict_handles": True,
        },
    }


def tiny_model(config=None, seed=0):
    config = tiny_config() if config is None else config
    return build_m0(config, seed=seed)


class ModelTests(unittest.TestCase):
    def test_default_off_matches_base_exactly(self):
        config = tiny_config()
        config["memory"] = {"enabled": False}
        torch.manual_seed(13)
        base = SPLOTLM(
            RecurrentConfig(dense=DenseConfig(**config["dense"]),
                            **config["recurrence"]),
            expert_intermediate=config["expert_intermediate"])
        torch.manual_seed(13)
        wrapper = SPLOTMemoryLM(
            RecurrentConfig(dense=DenseConfig(**config["dense"]),
                            **config["recurrence"]),
            expert_intermediate=config["expert_intermediate"])
        base.eval()
        wrapper.eval()
        inputs, _ = make_packed_batch(24, 1, vocab=64, seed=2)
        with torch.no_grad():
            left = base(*inputs, loops=2, readouts=(2,))
            right = wrapper(*inputs, loops=2, readouts=(2,))
        self.assertTrue(torch.equal(left.logits[2], right.logits[2]))
        self.assertEqual(set(base.state_dict()), set(wrapper.state_dict()))

    def test_actual_inventory_common_tensors_and_partition(self):
        config = load_config(
            Path(__file__).resolve().parents[1]
            / "configs/experiments/splot-nano-v16384-m0.json")
        torch.manual_seed(0)
        base = build_baseline(config, seed=0)
        torch.manual_seed(0)
        model = build_m0(config, seed=0)
        self.assertEqual(sum(p.numel() for p in base.parameters()),
                         36763620)
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         37911269)
        left = base.state_dict()
        right = model.state_dict()
        shared = [key for key in set(left) & set(right)
                  if not key.startswith("memory.")]
        self.assertEqual(len(shared), 198)
        for key in shared:
            self.assertTrue(torch.equal(left[key], right[key]), key)
        self.assertEqual(model.memory.table_parameter_count(), 1048576)
        optimizer, policy = build_optimizer(model, config["training"])
        self.assertEqual(policy["partition"]["groups"]["frozen"]["count"], 1)
        self.assertEqual(policy["partition"]["groups"]["frozen"]["entries"][0]
                         ["role"], "memory_table")
        names = {entry["name"] for group in ("muon", "adamw")
                 for entry in policy["partition"]["groups"][group]["entries"]}
        self.assertNotIn("memory.table", names)
        self.assertIn("memory.W_mem.weight", names)
        self.assertIn("memory.W_gate.weight", names)
        self.assertIn("memory.W_gate.bias", names)
        self.assertEqual(optimizer_state_inventory(optimizer)["total"]["bytes"],
                         0)

    def test_packed_a2_gradients_and_handle_commit(self):
        config = tiny_config()
        model = tiny_model(config)
        inputs, labels = make_packed_batch(24, 1, vocab=64, seed=4)
        objective = training_objective(
            model, inputs, labels, mode="A2", loops=2)
        handle = model.memory.pending_handle
        self.assertIsNotNone(handle)
        objective.total.backward()
        self.assertIsNone(model.memory.table.grad)
        grads = model.memory.compact_row_grads(handle)
        self.assertTrue(grads)
        for name in ("W_mem.weight", "W_gate.weight", "W_gate.bias"):
            parameter = getattr(model.memory, name.split(".")[0])
            gradient = parameter.weight.grad if name.endswith("weight") \
                else parameter.bias.grad
            self.assertIsNotNone(gradient, name)
            self.assertTrue(torch.isfinite(gradient).all(), name)
        for name, parameter in model.named_parameters():
            if name.startswith("memory.table"):
                continue
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertIsNone(model.memory.table.grad)
        model.memory.clear_compact_grads(handle)

    def test_native_base_and_separate_table_updates(self):
        config = tiny_config()
        model = tiny_model(config, seed=5)
        base, sparse, policy = build_optimizers(model, config)
        table_before = model.memory.table.detach().clone()
        base_w = model.memory.W_mem.weight.detach().clone()
        row = train_step(model, base, sparse, 0, config, seed=5)
        self.assertGreater(row["selected_rows"], 0)
        self.assertFalse(torch.equal(table_before, model.memory.table))
        self.assertFalse(torch.equal(base_w, model.memory.W_mem.weight))
        self.assertIsNone(model.memory.table.grad)
        self.assertTrue(sparse.state)
        self.assertTrue(all(torch.isfinite(value["m"]).all()
                            for value in sparse.state.values()))
        self.assertEqual(policy["name"], "muon")

    def test_bpb_oracle_matches_manual_logit_and_label_mass(self):
        config = tiny_config()
        model = tiny_model(config, seed=6)
        model.eval()
        inputs, labels = make_packed_batch(24, 1, vocab=64, seed=7)
        with torch.no_grad():
            out = model(*inputs, loops=2, readouts=(2,))
        logits = out.logits[2]
        target = labels[1]
        mask = target.ne(-100)
        manual_nll = F.log_softmax(logits.double(), dim=-1).gather(
            -1, target.clamp_min(0).unsqueeze(-1)).squeeze(-1)[mask].neg()
        nll_sum = float(manual_nll.sum())
        token_count = int(mask.sum())
        bytes_total = token_count  # authored synthetic one byte per target
        bpb = nll_sum / (bytes_total * math.log(2))
        self.assertEqual(token_count, int(target.ne(-100).sum()))
        self.assertTrue(math.isfinite(bpb))
        self.assertAlmostEqual(
            nll_sum, float(ntp_loss(logits, target) * token_count),
            delta=1e-4)
        labels2 = labels[2]
        self.assertTrue(labels2.ne(-100).any())


class TransactionOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_config()
        self.model = tiny_model(self.config, seed=21)
        self.inputs, _ = make_packed_batch(24, 1, vocab=64, seed=5)

    def test_prior_handle_survives_no_grad_success_failure_and_rejection(self):
        self.model.train()
        out = self.model(*self.inputs, loops=2, readouts=(2,))
        handle = self.model.memory.pending_handle
        self.assertIsNotNone(handle)
        with torch.no_grad():
            self.model(*self.inputs, loops=2, readouts=(2,))
        self.assertIs(self.model.memory.pending_handle, handle)
        with self.assertRaises(RuntimeError):
            self.model(*self.inputs, loops=2, readouts=(2,))
        self.assertIs(self.model.memory.pending_handle, handle)
        bad = (self.inputs[0], self.inputs[1], self.inputs[2][:, :-1],
               self.inputs[3])
        with self.assertRaises(ValueError):
            self.model(*bad, loops=2, readouts=(2,))
        self.assertIs(self.model.memory.pending_handle, handle)
        real = self.model.memory.forward
        def fail_after_memory(*args, **kwargs):
            real(*args, **kwargs)
            raise RuntimeError("post-memory failure")
        self.model.memory.forward = fail_after_memory
        with self.assertRaises(RuntimeError):
            with torch.no_grad():
                self.model(*self.inputs, loops=2, readouts=(2,))
        self.assertIs(self.model.memory.pending_handle, handle)
        self.model.memory.forward = real
        out.logits[2].sum().backward()
        grads = self.model.memory.compact_row_grads(handle)
        self.assertGreater(len(grads), 0)
        self.model.memory.abort_compact_grads(handle)
        self.assertIsNone(self.model.memory.pending_handle)
        self.model(*self.inputs, loops=2, readouts=(2,))
        self.assertIsNotNone(self.model.memory.pending_handle)
        self.model.memory.abort_compact_grads(
            self.model.memory.pending_handle)

    def test_failed_training_forward_aborts_only_its_own_handle(self):
        model = tiny_model(self.config, seed=22)
        model.train()
        real = model.memory.forward
        def fail_after_memory(*args, **kwargs):
            real(*args, **kwargs)
            raise RuntimeError("post-memory failure")
        model.memory.forward = fail_after_memory
        with self.assertRaises(RuntimeError):
            model(*self.inputs, loops=2, readouts=(2,))
        self.assertIsNone(model.memory.pending_handle)
        self.assertEqual(model.memory.transaction_stats()["aborted"], 1)
        model.memory.forward = real
        model(*self.inputs, loops=2, readouts=(2,))
        self.assertIsNotNone(model.memory.pending_handle)
        model.memory.abort_compact_grads(model.memory.pending_handle)

    def test_sparse_failure_leaves_table_moments_and_handle(self):
        model = tiny_model(self.config, seed=23)
        base, sparse, _ = build_optimizers(model, self.config)
        inputs, labels = make_packed_batch(24, 1, vocab=64, seed=6)
        objective = training_objective(model, inputs, labels, mode="A2",
                                       loops=2)
        handle = model.memory.pending_handle
        objective.total.backward()
        grads = model.memory.compact_row_grads(handle)
        table_before = model.memory.table.detach().clone()
        group = grads.groups[0]
        group.grad[0] = float("nan")
        with self.assertRaises(FloatingPointError):
            sparse.prepare(grads)
        self.assertTrue(torch.equal(table_before, model.memory.table))
        self.assertEqual(sparse.inventory()["rows"], 0)
        self.assertIs(model.memory.pending_handle, handle)
        model.memory.abort_compact_grads(handle)
        self.assertIsNone(model.memory.pending_handle)
        model(*inputs, loops=2, readouts=(2,))
        self.assertIsNotNone(model.memory.pending_handle)
        model.memory.abort_compact_grads(model.memory.pending_handle)

    def test_checkpoint_stores_counters_not_presentation_stats(self):
        model = tiny_model(self.config, seed=25)
        base, sparse, _ = build_optimizers(model, self.config)
        model._memory_stats["lookups"] = 7
        model.memory.restore_transaction_stats({"committed": 3})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, base, sparse, 0, self.config)
            payload = load_checkpoint(path)
        self.assertEqual(payload["memory_stats"]["lookups"], 7)
        self.assertNotIn("transaction_stats", payload["memory_stats"])
        self.assertEqual(payload["memory_transaction_stats"]["committed"], 3)
        other = tiny_model(self.config, seed=26)
        restored = other.restore_memory_counters({
            **payload["memory_stats"], "table_parameters": 1,
            "transaction_stats": {"committed": 1}})
        self.assertEqual(restored["lookups"], 7)
        self.assertNotIn("transaction_stats", other.memory_counters())
        other.memory.restore_transaction_stats(
            payload["memory_transaction_stats"])
        self.assertEqual(other.memory.transaction_stats()["committed"], 3)

    def test_actual_strict_model_rejects_missing_expected_gradient(self):
        model = tiny_model(self.config, seed=24)
        objective = training_objective(model, *make_packed_batch(
            24, 1, vocab=64, seed=7), mode="A2", loops=2)
        handle = model.memory.pending_handle
        objective.total.backward()
        key = sorted(handle.gathers)[0]
        gathered = handle.gathers[key][3]
        saved = gathered.grad.detach().clone()
        gathered.grad = None
        with self.assertRaises(RuntimeError):
            model.memory.compact_row_grads(handle)
        self.assertFalse(handle.consumed)
        gathered.grad = saved
        grads = model.memory.compact_row_grads(handle)
        self.assertGreater(len(grads), 0)
        model.memory.abort_compact_grads(handle)


class AddressPlanTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_config()
        self.model = tiny_model(self.config, seed=31)
        self.model.eval()
        self.inputs, _ = make_packed_batch(24, 1, vocab=64, seed=9)

    def test_plan_is_exact_reusable_and_mutation_rejected(self):
        with torch.no_grad():
            regular = self.model(*self.inputs, loops=2, readouts=(2,))
            plan = self.model.build_memory_address_plan(*self.inputs)
            planned = self.model(*self.inputs, loops=2, readouts=(2,),
                                 address_plan=plan)
            reused = self.model(*self.inputs, loops=2, readouts=(2,),
                                address_plan=plan)
        self.assertTrue(torch.equal(regular.logits[2], planned.logits[2]))
        self.assertTrue(torch.equal(planned.logits[2], reused.logits[2]))
        self.assertGreater(plan.transfer_bytes, 0)
        self.assertGreater(plan.metadata_bytes, 0)
        plan.rows[0, 0, 0, 0] = 0
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(*self.inputs, loops=2, readouts=(2,),
                           address_plan=plan)

    def test_plan_fingerprint_mismatch_and_cache_continuation(self):
        input_ids, docs, positions, valid = self.inputs
        with torch.no_grad():
            full = self.model(input_ids, docs, positions, valid, loops=2,
                              readouts=(2,))
            prefix = self.model(input_ids[:, :-1], docs[:, :-1],
                                positions[:, :-1], valid[:, :-1], loops=2,
                                readouts=(2,), use_cache=True)
            plan = self.model.build_memory_address_plan(
                input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
                valid[:, -1:], previous_rows=prefix.cache.memory.rows)
            final = self.model(input_ids[:, -1:], docs[:, -1:],
                               positions[:, -1:], valid[:, -1:], loops=2,
                               readouts=(2,), cache=prefix.cache,
                               use_cache=True, address_plan=plan)
        self.assertLess(float((final.logits[2][:, 0]
                               - full.logits[2][:, -1]).abs().max()), 2e-5)
        other = make_packed_batch(24, 1, vocab=64, seed=10)[0]
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(*other, loops=2, readouts=(2,),
                           address_plan=plan)
        foreign = tiny_model(self.config, seed=32)
        foreign_plan = foreign.build_memory_address_plan(
            *make_packed_batch(24, 1, vocab=64, seed=9)[0])
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(*self.inputs, loops=2, readouts=(2,),
                           address_plan=foreign_plan)

    def test_plan_mismatch_preserves_prior_pending_handle(self):
        self.model.train()
        out = self.model(*self.inputs, loops=2, readouts=(2,))
        handle = self.model.memory.pending_handle
        self.model.eval()
        plan = self.model.build_memory_address_plan(*self.inputs)
        other = make_packed_batch(24, 1, vocab=64, seed=11)[0]
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(*other, loops=2, readouts=(2,),
                           address_plan=plan)
        self.assertIs(self.model.memory.pending_handle, handle)
        out.logits[2].sum().backward()
        self.model.memory.abort_compact_grads(handle)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_config()
        self.model = tiny_model(self.config, seed=11)
        self.model.eval()
        self.inputs, _ = make_packed_batch(24, 1, vocab=64, seed=8)

    def test_continuation_document_reset_and_future(self):
        input_ids, docs, positions, valid = self.inputs
        with torch.no_grad():
            full = self.model(input_ids, docs, positions, valid, loops=2,
                              readouts=(2,))
            prefix = self.model(input_ids[:, :-1], docs[:, :-1],
                                positions[:, :-1], valid[:, :-1], loops=2,
                                readouts=(2,), use_cache=True)
            final = self.model(input_ids[:, -1:], docs[:, -1:],
                               positions[:, -1:], valid[:, -1:], loops=2,
                               readouts=(2,), cache=prefix.cache,
                               use_cache=True)
        self.assertLess(float((final.logits[2][:, 0]
                               - full.logits[2][:, -1]).abs().max()), 2e-5)
        with torch.no_grad():
            fresh_doc = self.model(
                input_ids[:, -9:], torch.full((1, 9), 99, dtype=torch.long),
                torch.arange(9).unsqueeze(0),
                torch.ones((1, 9), dtype=torch.bool), loops=2, readouts=(2,),
                use_cache=True)
            reset = self.model(
                input_ids[:, -9:], torch.full((1, 9), 99, dtype=torch.long),
                torch.arange(9).unsqueeze(0),
                torch.ones((1, 9), dtype=torch.bool), loops=2, readouts=(2,),
                cache=prefix.cache, use_cache=True)
        self.assertLess(float((reset.logits[2]
                               - fresh_doc.logits[2]).abs().max()), 2e-5)
        mutated = input_ids.clone()
        mutated[:, -1] = (mutated[:, -1] + 1) % 64
        with torch.no_grad():
            left = self.model(input_ids, docs, positions, valid, loops=2,
                              readouts=(2,))
            right = self.model(mutated, docs, positions, valid, loops=2,
                               readouts=(2,))
        self.assertTrue(torch.allclose(left.logits[2][:, :-1],
                                       right.logits[2][:, :-1],
                                       atol=1e-7, rtol=1e-6))

    def test_cache_rejections_and_no_mutation(self):
        input_ids, docs, positions, valid = self.inputs
        with torch.no_grad():
            prefix = self.model(input_ids[:, :-1], docs[:, :-1],
                                positions[:, :-1], valid[:, :-1], loops=2,
                                readouts=(2,), use_cache=True)
        cache = prefix.cache
        other = tiny_model(self.config, seed=12).eval()
        with self.assertRaises(ValueError):
            with torch.no_grad():
                other(input_ids[:, -1:], docs[:, -1:], positions[:, -1:],
                      valid[:, -1:], loops=2, readouts=(2,), cache=cache,
                      use_cache=True)
        bad_dtype_states = []
        for key, states in cache.base.states:
            replaced = []
            for state in states:
                if isinstance(state, tuple):
                    replaced.append(tuple(value.double()
                                          if torch.is_tensor(value) else value
                                          for value in state))
                else:
                    replaced.append(state)
            bad_dtype_states.append((key, tuple(replaced)))
        bad_dtype = dataclasses.replace(
            cache, base=dataclasses.replace(cache.base,
                                            states=tuple(bad_dtype_states)))
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=bad_dtype, use_cache=True)
        bad_algorithm = dataclasses.replace(
            cache, base=dataclasses.replace(cache.base,
                                            algorithm="chunk64"))
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=bad_algorithm,
                           use_cache=True)
        bad_config = dataclasses.replace(
            cache, memory=dataclasses.replace(cache.memory,
                                              config_id="0" * 64))
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=bad_config, use_cache=True)
        malformed = dataclasses.replace(
            cache, memory=dataclasses.replace(cache.memory,
                                              rows=(object(),)))
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=malformed, use_cache=True)
        bad_row = dataclasses.replace(
            cache.memory, rows=(MemoryRowState(document=99, position=3,
                                               history=((1, 0),)),))
        bad_memory = dataclasses.replace(cache, memory=bad_row)
        before = tuple(cache.memory.rows)
        with self.assertRaises(ValueError):
            with torch.no_grad():
                self.model(input_ids[:, -1:], docs[:, -1:],
                           positions[:, -1:], valid[:, -1:], loops=2,
                           readouts=(2,), cache=bad_memory, use_cache=True)
        self.assertEqual(tuple(cache.memory.rows), before)

    def test_speculative_rejection_and_eos_cache(self):
        target = tiny_model(self.config, seed=11)
        shallow = tiny_model(self.config, seed=12)
        target.eval()
        shallow.eval()
        result = generate(ModelRunner(target, 2), ModelRunner(shallow, 2),
                          [8, 9, 10], 3, strategy="D1", draft_length=2,
                          greedy=True, eos=None)
        self.assertGreaterEqual(result.rejected, 1)
        committed = [8, 9, 10] + list(result.tokens)
        with torch.no_grad():
            tokens = torch.tensor([committed])
            fresh = target(tokens, torch.zeros_like(tokens),
                           torch.arange(len(committed)).unsqueeze(0),
                           torch.ones_like(tokens, dtype=torch.bool),
                           loops=2, readouts=(2,), use_cache=True)
        self.assertEqual(result.target.length, len(committed))
        self.assertLess(float((result.target.next_logits
                               - fresh.logits[2][0, -1].double()).abs().max()),
                        2e-5)
        probe = generate(ModelRunner(target, 2), ModelRunner(target, 2),
                         [8, 9, 10], 2, strategy="D1", draft_length=1,
                         greedy=True, eos=None)
        eos = int(probe.tokens[0])
        ended = generate(ModelRunner(target, 2), ModelRunner(target, 2),
                         [8, 9, 10], 2, strategy="D1", draft_length=1,
                         greedy=True, eos=eos)
        self.assertTrue(ended.tokens)
        self.assertEqual(ended.tokens[-1], eos)
        self.assertEqual(ended.target.length, 3 + len(ended.tokens))


if __name__ == "__main__":
    unittest.main()
