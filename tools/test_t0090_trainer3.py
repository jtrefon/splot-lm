"""T0090 attempt-003 accumulated native M0 trainer and checkpoint tests."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import torch

from splot.conditional_memory import (CompactRowGradientGroup,
                                      CompactRowGradients, SparseRowAdamW,
                                      merge_compact_row_gradients)
from splot.m0_training import (M0Trainer, load_m0_checkpoint,
                               save_m0_checkpoint)
from splot.mtp import training_objective
from t0090_common import (build_m0, build_optimizers, make_packed_batch,
                          optimizer_digest)
from t0091_common import build_m0 as build_router_m0
from test_t0090_model import tiny_config


def micro(seed, length=24):
    return make_packed_batch(length, 1, vocab=64, seed=seed)


def clone_optimizers(model, config):
    return build_optimizers(model, config)


def manual_reference(model, base, sparse, config, batches, accumulation=2):
    base.zero_grad(set_to_none=True)
    collected = []
    losses = []
    balances = []
    for inputs, labels in batches:
        objective = training_objective(
            model, inputs, labels, mode="A2", loops=2,
            depth_weight=config["training"]["depth_weight"],
            offset_weight=config["training"]["offset_weight"],
            balance_weight=config["training"]["balance_weight"])
        (objective.total / accumulation).backward()
        handle = model.memory.pending_handle
        collected.append(model.memory.compact_row_grads(handle))
        model.memory.release_compact_grads(handle, committed=False)
        losses.append(float(objective.total.detach()))
        balances.append(float(objective.balance.detach()))
    merged = merge_compact_row_gradients(collected)
    prepared = sparse.prepare(merged)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    base.step()
    sparse.apply(prepared)
    model.memory.record_commit()
    return {"loss": sum(losses) / accumulation,
            "balance": sum(balances) / accumulation,
            "grad_norm": float(norm),
            "rows": prepared.selected_rows}


class TrainerTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_config()
        self.batches = [micro(31), micro(32)]

    def test_accumulation_matches_explicit_reference(self):
        torch.manual_seed(5)
        model = build_m0(self.config, seed=5)
        base, sparse, _ = build_optimizers(model, self.config)
        trainer = M0Trainer(model, base, sparse, accumulation=2)
        result = trainer.step(self.batches)

        torch.manual_seed(5)
        reference = build_m0(self.config, seed=5)
        ref_base, ref_sparse, _ = build_optimizers(reference, self.config)
        expected = manual_reference(reference, ref_base, ref_sparse,
                                    self.config, self.batches)
        self.assertAlmostEqual(result.loss, expected["loss"], places=6)
        self.assertAlmostEqual(result.balance, expected["balance"], places=6)
        self.assertAlmostEqual(result.base_grad_norm, expected["grad_norm"],
                               places=6)
        self.assertEqual(result.selected_rows, expected["rows"])
        for (name, left), (name2, right) in zip(
                model.state_dict().items(), reference.state_dict().items()):
            self.assertEqual(name, name2)
            self.assertTrue(torch.equal(left, right), name)
        self.assertTrue(torch.equal(model.memory.table,
                                    reference.memory.table))
        self.assertEqual(optimizer_digest(base), optimizer_digest(ref_base))
        self.assertEqual(optimizer_digest(sparse),
                         optimizer_digest(ref_sparse))

    def test_duplicate_rows_across_microbatches_reduce_exactly(self):
        torch.manual_seed(6)
        model = build_m0(self.config, seed=6)
        base, sparse, _ = build_optimizers(model, self.config)
        captured = {}
        original = sparse.prepare

        def capture(grads):
            captured["grads"] = grads
            return original(grads)

        sparse.prepare = capture
        same = micro(33)
        result = M0Trainer(model, base, sparse,
                           accumulation=2).step([same, same])
        merged = captured["grads"]
        self.assertEqual(result.selected_rows, len(merged))
        for group in merged.groups:
            self.assertTrue(torch.all(group.rows[1:] > group.rows[:-1]))
        self.assertEqual(sparse.inventory()["generation"], 1)
        self.assertEqual(sparse.inventory()["transactions"], 1)

    def test_nonfinite_microbatch_does_not_commit_any_state(self):
        torch.manual_seed(7)
        model = build_m0(self.config, seed=7)
        base, sparse, _ = build_optimizers(model, self.config)
        model_before = {key: value.clone()
                        for key, value in model.state_dict().items()}
        table_before = model.memory.table.detach().clone()
        trainer = M0Trainer(model, base, sparse, accumulation=2)
        real = trainer._objective
        calls = {"count": 0}

        def poison(inputs, labels):
            calls["count"] += 1
            objective = real(inputs, labels)
            if calls["count"] == 2:
                objective = copy.copy(objective)
                object.__setattr__(objective, "total",
                                   objective.total.detach() * float("nan"))
            return objective

        trainer._objective = poison
        with self.assertRaises(FloatingPointError):
            trainer.step(self.batches)
        self.assertTrue(torch.equal(model.memory.table, table_before))
        for key, value in model_before.items():
            self.assertTrue(torch.equal(model.state_dict()[key], value), key)
        self.assertEqual(sparse.inventory()["rows"], 0)
        self.assertEqual(model.memory.transaction_stats()["committed"], 0)
        self.assertEqual(model.memory.transaction_stats()["released"], 1)
        self.assertIsNone(model.memory.pending_handle)
        self.assertIsNone(sparse.outstanding)

    def test_no_grad_eval_between_microbatches_and_second_forward_reject(self):
        torch.manual_seed(8)
        model = build_m0(self.config, seed=8)
        base, sparse, _ = build_optimizers(model, self.config)
        seen = []

        def evaluate(trainer, index):
            model.eval()
            with torch.no_grad():
                model(*self.batches[0][0], loops=2, readouts=(2,))
            seen.append(index)

        result = M0Trainer(model, base, sparse,
                           accumulation=2).step(
                               self.batches, between_microbatches=evaluate)
        self.assertEqual(seen, [0, 1])
        self.assertGreater(result.selected_rows, 0)

        # An outstanding prior training handle rejects a new accumulation.
        model.train()
        model(*self.batches[0][0], loops=2, readouts=(2,))
        handle = model.memory.pending_handle
        self.assertIsNotNone(handle)
        with self.assertRaises(RuntimeError):
            M0Trainer(model, base, sparse,
                      accumulation=2).step(self.batches)
        self.assertIs(model.memory.pending_handle, handle)
        model.memory.abort_compact_grads(handle)

    def test_single_sparse_update_matches_one_fp64_oracle_step(self):
        torch.manual_seed(9)
        model = build_m0(self.config, seed=9)
        base, sparse, _ = build_optimizers(model, self.config)
        captured = {}
        original = sparse.prepare

        def capture(grads):
            captured["grads"] = grads
            return original(grads)

        sparse.prepare = capture
        table_before = model.memory.table.detach().clone()
        M0Trainer(model, base, sparse, accumulation=2).step(self.batches)
        self.assertEqual(sparse.inventory()["transactions"], 1)
        self.assertEqual(sparse.inventory()["generation"], 1)
        # Independent single-step application on a cloned table.
        oracle_table = torch.nn.Parameter(table_before.clone())
        oracle = SparseRowAdamW(
            oracle_table, lr=sparse.lr, betas=sparse.betas, eps=sparse.eps,
            weight_decay=sparse.weight_decay)
        oracle.step_grads(captured["grads"])
        self.assertTrue(torch.equal(model.memory.table, oracle_table))
        self.assertEqual(oracle.inventory()["rows"],
                         sparse.inventory()["rows"])

    def test_fp64_duplicate_microbatch_rows_match_manual_adamw(self):
        torch.manual_seed(10)
        table = torch.nn.Parameter(torch.randn(1, 1, 4, 3,
                                               dtype=torch.float64))
        initial = table.detach().clone()
        first = CompactRowGradients((
            CompactRowGradientGroup(0, 0, torch.tensor([1, 2]),
                                    torch.randn(2, 3, dtype=torch.float64)),))
        second = CompactRowGradients((
            CompactRowGradientGroup(0, 0, torch.tensor([1, 3]),
                                    torch.randn(2, 3, dtype=torch.float64)),))
        merged = merge_compact_row_gradients([first, second])
        optimizer = SparseRowAdamW(table, lr=0.01)
        optimizer.step_grads(merged)
        manual = {}
        for group in (first, second):
            for row, grad in zip(group.groups[0].rows.tolist(),
                                 group.groups[0].grad):
                manual.setdefault(row, torch.zeros_like(grad)).add_(grad)
        for row, grad in manual.items():
            m = 0.1 * grad
            v = 0.001 * grad * grad
            m_hat = m / 0.1
            v_hat = v / 0.001
            expected = initial[0, 0, row] - 0.01 * m_hat / (
                v_hat.sqrt() + 1e-8)
            self.assertTrue(torch.allclose(table[0, 0, row], expected,
                                           atol=1e-12, rtol=1e-12))

    def test_router_configurations_and_checkpoint_boundary(self):
        for pass_routers in (1, 2):
            config = tiny_config()
            config["pass_routers"] = pass_routers
            torch.manual_seed(11 + pass_routers)
            model = build_router_m0(config, seed=11 + pass_routers,
                                    pass_routers=pass_routers)
            base, sparse, _ = build_optimizers(model, config)
            trainer = M0Trainer(model, base, sparse, accumulation=2)
            result = trainer.step(self.batches)
            self.assertGreater(result.selected_rows, 0)
            if pass_routers == 2:
                for block in model.core:
                    self.assertIsNotNone(block.moe.pass_router.weight.grad)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "checkpoint.pt"
                save_m0_checkpoint(
                    path, model, base, sparse, step=1, config=config,
                    accumulation=2, data_cursor={"step": 1, "micro": 2})
                expectations = dict(
                    config=config, expected_step=1,
                    expected_cursor={"step": 1, "micro": 2},
                    expected_schedule=None,
                    expected_policy=trainer.policy(),
                    expected_optimizer_identity=trainer.optimizer_identity(),
                    expected_topology=trainer.topology_identity())
                payload = load_m0_checkpoint(path, model, base, sparse,
                                             **expectations)
                self.assertEqual(payload["step"], 1)
                self.assertEqual(payload["accumulation"], 2)
                self.assertEqual(payload["data_cursor"],
                                 {"step": 1, "micro": 2})
                # Exact in-place restore is idempotent for this state.
                before = model.state_dict()
                load_m0_checkpoint(path, model, base, sparse, **expectations)
                for key in before:
                    self.assertTrue(torch.equal(before[key],
                                                model.state_dict()[key]), key)


    def test_partial_window_counts_and_empty_label_policy(self):
        torch.manual_seed(14)
        model = build_m0(self.config, seed=14)
        base, sparse, _ = build_optimizers(model, self.config)
        trainer = M0Trainer(model, base, sparse, accumulation=2)
        one = self.batches[0]
        with torch.no_grad():
            reference = training_objective(
                model, one[0], one[1], mode="A2", loops=2,
                depth_weight=self.config["training"]["depth_weight"],
                offset_weight=self.config["training"]["offset_weight"],
                balance_weight=self.config["training"]["balance_weight"])
        result = trainer.step([one], final_window=True)
        self.assertEqual(result.window_microbatches, 1)
        self.assertEqual(result.accumulation, 2)
        self.assertTrue(result.partial_window)
        self.assertAlmostEqual(result.loss, float(reference.total), places=6)
        self.assertEqual(result.ntp_count, int(reference.ntp_count))
        self.assertEqual(result.offset2_count, int(reference.offset2_count))
        self.assertAlmostEqual(result.count_weighted_final_ntp,
                               float(reference.final_ntp), places=6)

        # Uneven label counts: optimizer loss is the mean of actual objective
        # values, while count-weighted NTP is reported separately.
        uneven = [copy.deepcopy(self.batches[0]), copy.deepcopy(self.batches[1])]
        uneven[1][1][1][:, :10] = -100
        torch.manual_seed(15)
        model = build_m0(self.config, seed=15)
        base, sparse, _ = build_optimizers(model, self.config)
        references = []
        with torch.no_grad():
            for inputs, labels in uneven:
                references.append(training_objective(
                    model, inputs, labels, mode="A2", loops=2,
                    depth_weight=self.config["training"]["depth_weight"],
                    offset_weight=self.config["training"]["offset_weight"],
                    balance_weight=self.config["training"]["balance_weight"]))
        result = M0Trainer(model, base, sparse,
                           accumulation=2).step(uneven)
        self.assertAlmostEqual(result.loss, sum(
            float(item.total) for item in references) / 2, places=6)
        expected_weighted = sum(
            float(item.final_ntp) * int(item.ntp_count)
            for item in references) / sum(int(item.ntp_count)
                                          for item in references)
        self.assertAlmostEqual(result.count_weighted_final_ntp,
                               expected_weighted, places=6)
        self.assertEqual(result.micro_ntp_counts,
                         tuple(int(item.ntp_count) for item in references))

        empty = copy.deepcopy(self.batches[0])
        empty[1][1].fill_(-100)
        with self.assertRaises(ValueError):
            M0Trainer(model, base, sparse, accumulation=2).step(
                [empty, self.batches[1]])

    def test_poison_after_partial_commit_and_trusted_recovery(self):
        torch.manual_seed(16)
        model = build_m0(self.config, seed=16)
        base, sparse, _ = build_optimizers(model, self.config)
        trainer = M0Trainer(model, base, sparse, accumulation=2)
        trainer.step(self.batches)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "committed.pt"
            trainer.save_checkpoint(path, step=1, config=self.config)
            before = {key: value.clone()
                      for key, value in model.state_dict().items()}
            real_apply = sparse.apply

            def fail_apply(prepared):
                raise RuntimeError("simulated device failure")

            sparse.apply = fail_apply
            with self.assertRaises(RuntimeError):
                trainer.step(self.batches)
            self.assertTrue(trainer.poisoned)
            with self.assertRaises(RuntimeError):
                trainer.save_checkpoint(path, step=2, config=self.config)
            sparse.apply = real_apply
            payload = trainer.recover_from_checkpoint(
                path, config=self.config, expected_step=1,
                expected_cursor=None, expected_schedule=None)
            self.assertFalse(trainer.poisoned)
            self.assertEqual(payload["step"], 1)
            for key, value in before.items():
                self.assertTrue(torch.equal(model.state_dict()[key], value),
                                key)

    def test_trusted_prior_recovery_after_sparse_generation_advance(self):
        torch.manual_seed(18)
        model = build_m0(self.config, seed=18)
        base, sparse, _ = build_optimizers(model, self.config)
        trainer = M0Trainer(model, base, sparse, accumulation=2)
        trainer.step(self.batches)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "committed.pt"
            trainer.save_checkpoint(path, step=1, config=self.config)
            before = {key: value.clone()
                      for key, value in model.state_dict().items()}
            real_apply = sparse.apply

            def apply_then_fail(prepared):
                real_apply(prepared)
                raise RuntimeError("simulated post-commit device failure")

            sparse.apply = apply_then_fail
            with self.assertRaises(RuntimeError):
                trainer.step(self.batches)
            self.assertTrue(trainer.poisoned)
            sparse.apply = real_apply
            with self.assertRaises(ValueError):
                trainer.recover_from_checkpoint(
                    path, config=self.config, expected_step=1,
                    expected_cursor=None, expected_schedule=None)
            self.assertTrue(trainer.poisoned)
            payload = trainer.recover_from_checkpoint(
                path, config=self.config, expected_step=1,
                expected_cursor=None, expected_schedule=None,
                recovery_kind="trusted_prior")
            self.assertFalse(trainer.poisoned)
            self.assertTrue(payload["identity_exact"])
            for key, value in before.items():
                self.assertTrue(torch.equal(model.state_dict()[key], value),
                                key)

    def test_device_rng_and_checkpoint_fail_closed(self):
        import random
        torch.manual_seed(17)
        model = build_m0(self.config, seed=17)
        base, sparse, _ = build_optimizers(model, self.config)
        trainer = M0Trainer(model, base, sparse, accumulation=2)
        trainer.step(self.batches)
        torch.manual_seed(1234)
        random.seed(1234)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            trainer.save_checkpoint(path, step=1, config=self.config)
            cpu_rng = torch.get_rng_state().clone()
            py_rng = random.getstate()
            mps_rng = (torch.mps.get_rng_state().clone()
                       if torch.backends.mps.is_available() else None)
            torch.manual_seed(999)
            random.seed(999)
            if torch.backends.mps.is_available():
                torch.mps.manual_seed(999)
            expectations = dict(
                config=self.config, expected_step=1, expected_cursor=None,
                expected_schedule=None, expected_policy=trainer.policy(),
                expected_optimizer_identity=trainer.optimizer_identity(),
                expected_topology=trainer.topology_identity())
            payload = load_m0_checkpoint(path, model, base, sparse,
                                         **expectations)
            self.assertFalse(payload["device_rng_migrated"])
            self.assertTrue(payload["identity_exact"])
            self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
            self.assertEqual(random.getstate(), py_rng)
            raw = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(raw["device_rng"]["device_type"], "cpu")
            self.assertIsNone(raw["device_rng"]["mps"])

            missing = dict(raw)
            missing.pop("device_rng")
            torch.save(missing, path)
            with self.assertRaises(ValueError):
                load_m0_checkpoint(path, model, base, sparse,
                                   **expectations)
            legacy = dict(missing)
            legacy["schema"] = "splot-m0-checkpoint-v3"
            legacy["version"] = 3
            torch.save(legacy, path)
            migrated = load_m0_checkpoint(
                path, model, base, sparse, config=self.config,
                allow_legacy=True)
            self.assertTrue(migrated["device_rng_migrated"])
            wrong = dict(self.config)
            wrong["training"] = dict(wrong["training"], sequence_length=25)
            with self.assertRaises(ValueError):
                load_m0_checkpoint(path, model, base, sparse, config=wrong)

    def test_checkpoint_rejects_open_handle_or_outstanding_prepare(self):
        torch.manual_seed(13)
        model = build_m0(self.config, seed=13)
        base, sparse, _ = build_optimizers(model, self.config)
        model.train()
        model(*self.batches[0][0], loops=2, readouts=(2,))
        handle = model.memory.pending_handle
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            with self.assertRaises(RuntimeError):
                save_m0_checkpoint(path, model, base, sparse, step=0,
                                   config=self.config, accumulation=2)
            model.memory.abort_compact_grads(handle)
            prepared = sparse.prepare({(0, 0, 1): torch.ones(model.memory.config.row_dim)})
            with self.assertRaises(RuntimeError):
                save_m0_checkpoint(path, model, base, sparse, step=0,
                                   config=self.config, accumulation=2)
            with self.assertRaises(RuntimeError):
                M0Trainer(model, base, sparse,
                          accumulation=2).step(self.batches)
            self.assertIs(sparse.outstanding, prepared)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
