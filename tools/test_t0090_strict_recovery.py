"""T0090 attempt-005 strict checkpoint identity and fail-closed recovery tests."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from optimizers import build_optimizer
from splot.allocation_control import SPLOTCapacityLM
from splot.m0_training import (M0Trainer, _digest, load_m0_checkpoint,
                               load_native_checkpoint, save_m0_checkpoint,
                               save_native_checkpoint)
from t0090_common import build_m0, build_optimizers, make_packed_batch
from test_t0090_model import tiny_config


def _hash_value(value, digest):
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.numpy().tobytes())
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            digest.update(str(key).encode())
            _hash_value(value[key], digest)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _hash_value(item, digest)
    else:
        digest.update(repr(value).encode())


def state_hash(model, base, sparse):
    digest = hashlib.sha256()
    _hash_value(model.state_dict(), digest)
    _hash_value(base.state_dict(), digest)
    _hash_value(sparse.state_dict() if sparse is not None else None, digest)
    _hash_value(getattr(model, "memory_counters", lambda: None)(), digest)
    memory = getattr(model, "memory", None)
    _hash_value(memory.transaction_stats() if memory is not None else None,
                digest)
    _hash_value(torch.get_rng_state(), digest)
    _hash_value(random.getstate(), digest)
    if torch.backends.mps.is_available():
        _hash_value(torch.mps.get_rng_state(), digest)
    return digest.hexdigest()


def make_checkpoint(config, *, accumulation=2):
    torch.manual_seed(11)
    model = build_m0(config, seed=11)
    base, sparse, _ = build_optimizers(model, config)
    trainer = M0Trainer(model, base, sparse, accumulation=accumulation,
                        mode="A2", loops=2, depth_weight=0.25,
                        offset_weight=0.25, balance_weight=0.01)
    batches = [make_packed_batch(24, 1, vocab=64, seed=12),
               make_packed_batch(24, 1, vocab=64, seed=13)]
    if accumulation == 2:
        trainer.step(batches)
    else:
        trainer.step(batches + batches, final_window=False)
    path = Path(tempfile.mkdtemp()) / "checkpoint.pt"
    schedule = {"name": "strict-test", "order": "step-major", "seed": 0}
    trainer.save_checkpoint(path, step=1, config=config,
                            data_cursor={"next_step": 1},
                            schedule_identity=schedule)
    return path, model, base, sparse, trainer, schedule


def target_trainer(config, *, accumulation=2):
    torch.manual_seed(21)
    model = build_m0(config, seed=21)
    base, sparse, _ = build_optimizers(model, config)
    trainer = M0Trainer(model, base, sparse, accumulation=accumulation,
                        mode="A2", loops=2, depth_weight=0.25,
                        offset_weight=0.25, balance_weight=0.01)
    return model, base, sparse, trainer


class StrictM0CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_config()
        self.path, self.source, self.source_base, self.source_sparse, \
            self.source_trainer, self.schedule = make_checkpoint(self.config)
        self.model, self.base, self.sparse, self.trainer = target_trainer(
            self.config)

    def load(self, path=None, **overrides):
        values = dict(
            path=path or self.path, model=self.model,
            base_optimizer=self.base, sparse_optimizer=self.sparse,
            config=self.config, expected_step=1,
            expected_cursor={"next_step": 1},
            expected_schedule=self.schedule,
            expected_policy=self.trainer.policy(),
            expected_optimizer_identity=self.trainer.optimizer_identity(),
            expected_topology=self.trainer.topology_identity())
        values.update(overrides)
        return load_m0_checkpoint(**values)

    def assert_rejected_unchanged(self, **overrides):
        before = state_hash(self.model, self.base, self.sparse)
        with self.assertRaises((ValueError, RuntimeError)):
            self.load(**overrides)
        self.assertEqual(before,
                         state_hash(self.model, self.base, self.sparse))

    def test_exact_identity_and_accumulation_mismatch(self):
        payload = self.load()
        self.assertTrue(payload["identity_exact"])
        self.assertFalse(payload["device_rng_migrated"])
        self.assertEqual(payload["step"], 1)

        a4_model, a4_base, a4_sparse, a4 = target_trainer(
            self.config, accumulation=4)
        before = state_hash(a4_model, a4_base, a4_sparse)
        with self.assertRaises(ValueError):
            load_m0_checkpoint(
                self.path, a4_model, a4_base, a4_sparse, config=self.config,
                expected_step=1, expected_cursor={"next_step": 1},
                expected_schedule=self.schedule,
                expected_policy=a4.policy(),
                expected_optimizer_identity=a4.optimizer_identity(),
                expected_topology=a4.topology_identity())
        self.assertEqual(before, state_hash(a4_model, a4_base, a4_sparse))

    def test_policy_cursor_schedule_topology_and_optimizer_mismatch(self):
        policy = copy.deepcopy(self.trainer.policy())
        policy["depth_weight"] += 1.0
        self.assert_rejected_unchanged(expected_policy=policy)
        policy = copy.deepcopy(self.trainer.policy())
        policy["base_clip"] = 0.5
        self.assert_rejected_unchanged(expected_policy=policy)
        policy = copy.deepcopy(self.trainer.policy())
        policy["mode"] = "A0"
        self.assert_rejected_unchanged(expected_policy=policy)
        self.assert_rejected_unchanged(expected_cursor={"next_step": 9})
        self.assert_rejected_unchanged(
            expected_schedule={"name": "different", "order": "step-major",
                               "seed": 0})
        self.assert_rejected_unchanged(expected_step=2)
        identity = copy.deepcopy(self.trainer.optimizer_identity())
        identity["settings"]["muon"]["lr"] = 0.1
        self.assert_rejected_unchanged(expected_optimizer_identity=identity)
        topology = copy.deepcopy(self.trainer.topology_identity())
        topology["pass_routers"] = 2
        self.assert_rejected_unchanged(expected_topology=topology)
        topology = copy.deepcopy(self.trainer.topology_identity())
        topology["dense"]["width"] = 32
        self.assert_rejected_unchanged(expected_topology=topology)

    def _write_payload(self, payload, name):
        path = self.path.parent / name
        torch.save(payload, path)
        return path

    def test_omitted_and_explicit_none_expectations(self):
        before = state_hash(self.model, self.base, self.sparse)
        omitted = [
            ("config",), ("expected_step",), ("expected_cursor",),
            ("expected_schedule",), ("expected_policy",),
            ("expected_optimizer_identity",), ("expected_topology",)]
        for (name,) in omitted:
            values = dict(
                path=self.path, model=self.model,
                base_optimizer=self.base, sparse_optimizer=self.sparse,
                config=self.config, expected_step=1,
                expected_cursor={"next_step": 1},
                expected_schedule=self.schedule,
                expected_policy=self.trainer.policy(),
                expected_optimizer_identity=self.trainer.optimizer_identity(),
                expected_topology=self.trainer.topology_identity())
            values.pop(name)
            with self.assertRaises(ValueError):
                load_m0_checkpoint(**values)
            self.assertEqual(before,
                             state_hash(self.model, self.base, self.sparse),
                             name)
        with self.assertRaises(ValueError):
            self.load(expected_cursor=None)
        with self.assertRaises(ValueError):
            self.load(expected_schedule=None)
        self.assertEqual(before,
                         state_hash(self.model, self.base, self.sparse))
        with self.assertRaises(TypeError):
            load_m0_checkpoint(
                self.path, self.model, self.base, self.sparse,
                prevalidated=torch.load(self.path, map_location="cpu",
                                        weights_only=True))
        none_path = self.path.parent / "none-cursor.pt"
        self.source_trainer.save_checkpoint(
            none_path, step=2, config=self.config)
        fresh = target_trainer(self.config)
        loaded = fresh[3].recover_from_checkpoint(
            none_path, config=self.config, expected_step=2,
            expected_cursor=None, expected_schedule=None)
        self.assertTrue(loaded["identity_exact"])
        self.assertIsNone(loaded["data_cursor"])
        self.assertIsNone(loaded["schedule_identity"])

    def test_python_rng_and_nested_tensor_corruption_rejected(self):
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        cases = []
        bad = copy.deepcopy(payload)
        bad["python_rng"] = (2, tuple([0] * 625), None)
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["python_rng"] = (3, tuple([0] * 624), None)
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["python_rng"] = (3, tuple([0] * 625), "not-a-float-or-none")
        cases.append(bad)
        bad = copy.deepcopy(payload)
        adamw = bad["base_optimizer"]["adamw"]["state"]
        key = next(iter(adamw))
        adamw[key]["exp_avg"] = adamw[key]["exp_avg"].clone()
        adamw[key]["exp_avg"].view(-1)[0] = float("nan")
        cases.append(bad)
        bad = copy.deepcopy(payload)
        key = next(iter(bad["sparse_optimizer"]["groups"]))
        group = bad["sparse_optimizer"]["groups"][key]
        group["m"] = group["m"].clone()
        group["m"].view(-1)[0] = float("inf")
        cases.append(bad)
        bad = copy.deepcopy(payload)
        group = bad["sparse_optimizer"]["groups"][key]
        group["v"] = group["v"].clone()
        group["v"].view(-1)[0] = -1.0
        cases.append(bad)
        before = state_hash(self.model, self.base, self.sparse)
        for index, value in enumerate(cases):
            path = self._write_payload(value, f"tensor-bad-{index}.pt")
            with self.assertRaises(ValueError):
                self.load(path=path)
            self.assertEqual(before,
                             state_hash(self.model, self.base, self.sparse),
                             index)

    def test_optimizer_nested_state_tamper_with_unchanged_identity(self):
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        cases = []
        bad = copy.deepcopy(payload)
        bad["base_optimizer"]["muon"]["param_groups"][0]["lr"] = 0.5
        cases.append(bad)
        bad = copy.deepcopy(payload)
        adamw = bad["base_optimizer"]["adamw"]
        key = next(iter(adamw["state"]))
        adamw["state"][key]["exp_avg"] = adamw["state"][key]["exp_avg"][:-1]
        cases.append(bad)
        bad = copy.deepcopy(payload)
        adamw = bad["base_optimizer"]["adamw"]
        adamw["param_groups"][0]["params"] = list(
            reversed(adamw["param_groups"][0]["params"]))
        cases.append(bad)
        bad = copy.deepcopy(payload)
        adamw = bad["base_optimizer"]["adamw"]
        key = next(iter(adamw["state"]))
        adamw["state"][key]["step"] = adamw["state"][key]["step"].reshape(1, 1)
        cases.append(bad)
        before = state_hash(self.model, self.base, self.sparse)
        for index, value in enumerate(cases):
            path = self._write_payload(value, f"optimizer-bad-{index}.pt")
            with self.assertRaises(ValueError):
                self.load(path=path)
            self.assertEqual(before,
                             state_hash(self.model, self.base, self.sparse),
                             index)

    def test_inconsistent_duplicated_identity_rejected(self):
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        cases = []
        bad = copy.deepcopy(payload)
        bad["policy"]["mode"] = "A9"
        bad["policy_sha256"] = _digest(bad["policy"])
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["policy"]["base_clip"] = -1.0
        bad["policy_sha256"] = _digest(bad["policy"])
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["data_cursor"] = ["not", "a", "dict"]
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["data_cursor"] = {"next_step": complex(1, 2)}
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["optimizer_identity"]["settings"]["muon"]["lr"] = 0.5
        bad["optimizer_identity_sha256"] = _digest(
            bad["optimizer_identity"])
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["topology"]["pass_routers"] = 3
        bad["topology_sha256"] = _digest(bad["topology"])
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["sparse_identity"]["rows"] += 1
        cases.append(bad)
        before = state_hash(self.model, self.base, self.sparse)
        for index, value in enumerate(cases):
            path = self._write_payload(value, f"identity-bad-{index}.pt")
            with self.assertRaises((ValueError, TypeError)):
                self.load(path=path)
            self.assertEqual(before,
                             state_hash(self.model, self.base, self.sparse),
                             index)

    def test_sparse_groups_settings_and_counters_fail_closed(self):
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        key = next(iter(payload["sparse_optimizer"]["groups"]))
        cases = []
        bad = copy.deepcopy(payload)
        group = bad["sparse_optimizer"]["groups"][key]
        group["ids"] = (torch.flip(group["ids"], (0,))
                        if group["ids"].numel() > 1
                        else torch.cat([group["ids"], group["ids"]]))
        cases.append(bad)
        bad = copy.deepcopy(payload)
        group = bad["sparse_optimizer"]["groups"][key]
        group["ids"] = group["ids"].clone()
        group["ids"][0] = int(bad["sparse_optimizer"]["shape"][2])
        cases.append(bad)
        bad = copy.deepcopy(payload)
        group = bad["sparse_optimizer"]["groups"][key]
        group["m"] = group["m"][:-1]
        cases.append(bad)
        bad = copy.deepcopy(payload)
        group = bad["sparse_optimizer"]["groups"][key]
        group["step"] = group["step"].clone()
        group["step"][0] = -1
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["sparse_optimizer"]["generation"] = -1
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["sparse_optimizer"]["transactions"] = -1
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["sparse_optimizer"]["selected_rows_last"] = -1
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["sparse_optimizer"]["lr"] += 1.0
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["sparse_optimizer"]["groups"]["9,9"] = copy.deepcopy(
            bad["sparse_optimizer"]["groups"][key])
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["sparse_optimizer"]["groups"][key].pop("m")
        cases.append(bad)
        before = state_hash(self.model, self.base, self.sparse)
        for index, value in enumerate(cases):
            path = self._write_payload(value, f"sparse-bad-{index}.pt")
            with self.assertRaises(ValueError):
                self.load(path=path)
            self.assertEqual(before,
                             state_hash(self.model, self.base, self.sparse),
                             index)

    def test_memory_counters_and_schema_pairing_fail_closed(self):
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        cases = []
        bad = copy.deepcopy(payload)
        bad["memory_stats"].pop(next(iter(bad["memory_stats"])))
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["memory_stats"][next(iter(bad["memory_stats"]))] = -1
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["memory_transaction_stats"].pop(
            next(iter(bad["memory_transaction_stats"])))
        cases.append(bad)
        bad = copy.deepcopy(payload)
        bad["memory_transaction_stats"][
            next(iter(bad["memory_transaction_stats"]))] = -1
        cases.append(bad)
        before = state_hash(self.model, self.base, self.sparse)
        for index, value in enumerate(cases):
            path = self._write_payload(value, f"counter-bad-{index}.pt")
            with self.assertRaises(ValueError):
                self.load(path=path)
            self.assertEqual(before,
                             state_hash(self.model, self.base, self.sparse),
                             index)
        pairing = copy.deepcopy(payload)
        pairing["schema"] = "splot-m0-checkpoint-v3"
        pairing["version"] = 4
        path = self._write_payload(pairing, "pairing-bad.pt")
        with self.assertRaises(ValueError):
            self.load(path=path, allow_legacy=True)
        self.assertEqual(before,
                         state_hash(self.model, self.base, self.sparse))

    def test_malformed_payload_and_device_rng_fail_closed(self):
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        cases = []
        missing = copy.deepcopy(payload); missing.pop("policy"); cases.append(missing)
        missing = copy.deepcopy(payload); missing.pop("optimizer_identity"); cases.append(missing)
        missing = copy.deepcopy(payload); missing.pop("topology"); cases.append(missing)
        missing = copy.deepcopy(payload); missing.pop("device_rng"); cases.append(missing)
        bad = copy.deepcopy(payload); bad["device_rng"]["device_type"] = "mps"; cases.append(bad)
        bad = copy.deepcopy(payload); bad["device_rng"]["cuda"] = [torch.zeros(5056, dtype=torch.uint8)]; cases.append(bad)
        bad = copy.deepcopy(payload); bad["device_rng"]["mps"] = torch.zeros(44, dtype=torch.uint8); cases.append(bad)
        bad = copy.deepcopy(payload); bad["torch_rng"] = torch.zeros(10, dtype=torch.uint8); cases.append(bad)
        bad = copy.deepcopy(payload); bad["sparse_identity"]["rows"] += 1; cases.append(bad)
        bad = copy.deepcopy(payload)
        key = next(iter(bad["model"]))
        bad["model"][key] = torch.zeros_like(bad["model"][key])[:-1]
        cases.append(bad)
        before = state_hash(self.model, self.base, self.sparse)
        for index, value in enumerate(cases):
            path = self.path.parent / f"bad-{index}.pt"
            torch.save(value, path)
            with self.assertRaises((ValueError, RuntimeError)):
                self.load(path=path)
            self.assertEqual(before,
                             state_hash(self.model, self.base, self.sparse),
                             index)

    def test_legacy_migration_is_explicit_and_unqualified(self):
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        legacy = copy.deepcopy(payload)
        legacy["schema"] = "splot-m0-checkpoint-v4"
        legacy["version"] = 4
        for key in ("policy", "optimizer_identity", "topology",
                    "device_rng", "sparse_identity", "policy_sha256",
                    "optimizer_identity_sha256", "topology_sha256",
                    "schedule_identity"):
            legacy.pop(key, None)
        path = self.path.parent / "legacy-v4.pt"
        torch.save(legacy, path)
        with self.assertRaises(ValueError):
            self.load(path=path)
        migrated = load_m0_checkpoint(
            path, self.model, self.base, self.sparse, config=self.config,
            expected_step=1, expected_cursor={"next_step": 1},
            allow_legacy=True)
        self.assertFalse(migrated["identity_exact"])
        self.assertTrue(migrated["device_rng_migrated"])
        self.assertIn("unqualified", migrated["migration"])

    def test_preflight_rejection_does_not_poison(self):
        with self.assertRaises(ValueError):
            self.trainer.recover_from_checkpoint(
                self.path, config=self.config, expected_step=2,
                expected_cursor={"next_step": 1},
                expected_schedule=self.schedule)
        self.assertFalse(self.trainer.poisoned)



    def test_recovery_failure_poisons_until_trusted_recovery(self):
        original = self.model.load_state_dict
        calls = {"count": 0}

        def fail(state_dict, *args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("simulated mutation failure")
            return original(state_dict, *args, **kwargs)

        self.model.load_state_dict = fail
        with self.assertRaises(RuntimeError):
            self.trainer.recover_from_checkpoint(
                self.path, config=self.config, expected_step=1,
                expected_cursor={"next_step": 1},
                expected_schedule=self.schedule)
        self.assertTrue(self.trainer.poisoned)
        with self.assertRaises(RuntimeError):
            self.trainer.save_checkpoint(
                self.path.parent / "poisoned.pt", step=1,
                config=self.config, data_cursor={"next_step": 1},
                schedule_identity=self.schedule)
        payload = self.trainer.recover_from_checkpoint(
            self.path, config=self.config, expected_step=1,
            expected_cursor={"next_step": 1},
            expected_schedule=self.schedule)
        self.assertFalse(self.trainer.poisoned)
        self.assertTrue(payload["identity_exact"])


class StrictNativeCheckpointTests(unittest.TestCase):
    def _native_model(self, config, seed):
        from splot import DenseConfig, RecurrentConfig
        dense = DenseConfig(**config["dense"])
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        torch.manual_seed(seed)
        model = SPLOTCapacityLM(
            recurrence, expert_intermediate=config["expert_intermediate"])
        base, _ = build_optimizer(model, config["training"])
        trainer = M0Trainer(model, base, None, accumulation=2, loops=2)
        return model, base, trainer

    def test_native_omitted_and_explicit_none_expectations(self):
        config = tiny_config()
        config.pop("memory", None)
        model, base, trainer = self._native_model(config, 51)
        batch = make_packed_batch(24, 1, vocab=64, seed=52)
        trainer.step([batch, batch])
        path = Path(tempfile.mkdtemp()) / "native-none.pt"
        trainer.save_checkpoint(path, step=1, config=config)
        other, other_base, other_trainer = self._native_model(config, 53)
        before = state_hash(other, other_base, None)
        with self.assertRaises(ValueError):
            load_native_checkpoint(path, other, other_base, config=config)
        self.assertEqual(before, state_hash(other, other_base, None))
        full = dict(
            config=config, expected_step=1, expected_cursor=None,
            expected_schedule=None, expected_policy=other_trainer.policy(),
            expected_optimizer_identity=other_trainer.optimizer_identity(),
            expected_topology=other_trainer.topology_identity())
        loaded = load_native_checkpoint(path, other, other_base, **full)
        self.assertTrue(loaded["identity_exact"])
        self.assertIsNone(loaded["data_cursor"])
        self.assertIsNone(loaded["schedule_identity"])
        with self.assertRaises(TypeError):
            load_native_checkpoint(
                path, other, other_base, config=config,
                prevalidated=torch.load(path, map_location="cpu",
                                        weights_only=True))
        cursor_path = path.parent / "native-cursor.pt"
        trainer.save_checkpoint(
            cursor_path, step=1, config=config,
            data_cursor={"next_step": 1},
            schedule_identity={"name": "native"})
        with self.assertRaises(ValueError):
            load_native_checkpoint(
                cursor_path, other, other_base,
                **dict(full, expected_cursor=None, expected_schedule=None))

    def test_native_strict_identity_and_legacy(self):
        config = tiny_config()
        config.pop("memory", None)
        from splot import DenseConfig, RecurrentConfig
        dense = DenseConfig(**config["dense"])
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        torch.manual_seed(31)
        model = SPLOTCapacityLM(
            recurrence, expert_intermediate=config["expert_intermediate"])
        base, _ = build_optimizer(model, config["training"])
        trainer = M0Trainer(model, base, None, accumulation=2, loops=2)
        batch = make_packed_batch(24, 1, vocab=64, seed=32)
        trainer.step([batch, batch])
        schedule = {"name": "native-strict", "order": "step-major"}
        path = Path(tempfile.mkdtemp()) / "native.pt"
        trainer.save_checkpoint(path, step=1, config=config,
                                data_cursor={"next_step": 1},
                                schedule_identity=schedule)
        torch.manual_seed(41)
        other = SPLOTCapacityLM(
            recurrence, expert_intermediate=config["expert_intermediate"])
        other_base, _ = build_optimizer(other, config["training"])
        other_trainer = M0Trainer(other, other_base, None, accumulation=2,
                                  loops=2)
        before = state_hash(other, other_base, None)
        policy = copy.deepcopy(other_trainer.policy())
        policy["accumulation"] = 4
        with self.assertRaises(ValueError):
            load_native_checkpoint(
                path, other, other_base, config=config, expected_step=1,
                expected_cursor={"next_step": 1},
                expected_schedule=schedule, expected_policy=policy,
                expected_optimizer_identity=other_trainer.optimizer_identity(),
                expected_topology=other_trainer.topology_identity())
        self.assertEqual(before, state_hash(other, other_base, None))
        payload = load_native_checkpoint(
            path, other, other_base, config=config, expected_step=1,
            expected_cursor={"next_step": 1},
            expected_schedule=schedule,
            expected_policy=other_trainer.policy(),
            expected_optimizer_identity=other_trainer.optimizer_identity(),
            expected_topology=other_trainer.topology_identity())
        self.assertTrue(payload["identity_exact"])

        raw = torch.load(path, map_location="cpu", weights_only=True)
        legacy = copy.deepcopy(raw)
        legacy["schema"] = "splot-native-checkpoint-v1"
        legacy["version"] = 1
        for key in ("policy", "optimizer_identity", "topology",
                    "device_rng", "policy_sha256",
                    "optimizer_identity_sha256", "topology_sha256",
                    "schedule_identity"):
            legacy.pop(key, None)
        legacy_path = path.parent / "legacy-native.pt"
        torch.save(legacy, legacy_path)
        with self.assertRaises(ValueError):
            load_native_checkpoint(legacy_path, other, other_base,
                                   config=config)
        migrated = load_native_checkpoint(
            legacy_path, other, other_base, config=config,
            allow_legacy=True)
        self.assertFalse(migrated["identity_exact"])
        self.assertTrue(migrated["device_rng_migrated"])
        pairing = copy.deepcopy(legacy)
        pairing["schema"] = "splot-native-checkpoint-v2"
        pairing_path = path.parent / "pairing-native.pt"
        torch.save(pairing, pairing_path)
        before_pairing = state_hash(other, other_base, None)
        with self.assertRaises(ValueError):
            load_native_checkpoint(pairing_path, other, other_base,
                                   config=config, allow_legacy=True)
        self.assertEqual(before_pairing,
                         state_hash(other, other_base, None))


if torch.backends.mps.is_available():
    class MPSStrictTests(unittest.TestCase):
        def test_mps_active_device_rng_roundtrip(self):
            config = tiny_config()
            torch.manual_seed(61)
            model = build_m0(config, seed=61).to("mps")
            base, sparse, _ = build_optimizers(model, config)
            trainer = M0Trainer(model, base, sparse, accumulation=2, loops=2)
            batches = [make_packed_batch(24, 1, vocab=64, seed=62),
                       make_packed_batch(24, 1, vocab=64, seed=63)]
            batches = [(tuple(tensor.to("mps") for tensor in inputs),
                        {key: value.to("mps") for key, value in labels.items()})
                       for inputs, labels in batches]
            trainer.step(batches)
            schedule = {"name": "mps-strict", "order": "step-major"}
            path = Path(tempfile.mkdtemp()) / "mps.pt"
            trainer.save_checkpoint(path, step=1, config=config,
                                    data_cursor={"next_step": 1},
                                    schedule_identity=schedule)
            raw = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(raw["device_rng"]["device_type"], "mps")
            self.assertIsNotNone(raw["device_rng"]["mps"])
            other = build_m0(config, seed=64).to("mps")
            other_base, other_sparse, _ = build_optimizers(other, config)
            other_trainer = M0Trainer(other, other_base, other_sparse,
                                      accumulation=2, loops=2)
            before = torch.mps.get_rng_state().clone()
            torch.mps.manual_seed(999)
            payload = other_trainer.recover_from_checkpoint(
                path, config=config, expected_step=1,
                expected_cursor={"next_step": 1},
                expected_schedule=schedule)
            self.assertTrue(payload["identity_exact"])
            self.assertFalse(payload["device_rng_migrated"])
            self.assertFalse(torch.equal(torch.mps.get_rng_state(), before))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
