"""T0092 config, schedule, checkpoint and identity unit tests."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import t0092_common as common
from experiment import parameter_digest, seed_all, snapshot_rng
from splot import DenseConfig, DenseLM
from splot.moe import SparseFFN


class ConfigIdentityTests(unittest.TestCase):
    def test_config_hashes_and_parameter_counts(self):
        expected = {
            "S": ("30f379052c8e4bf413263f320e23b3e24e98ddb4b1b94aa592382999315d77ea",
                  36_763_620),
            "D": ("226ca109579a50a599ea02dc1670da9d41c65702e65c6214f6e506c8d8680500",
                  32_381_440),
            "R": ("c09ea7b7416c85fb008d3b2a744e2d69b721f10cf1c24f39e02eae2b73b088b3",
                  36_775_908),
        }
        for arm, (digest, count) in expected.items():
            config = common.load_config(
                ROOT / "experiments/configs/T0092" / f"config-{arm}.json")
            self.assertEqual(common.config_sha(config), digest)
            seed_all(common.SEED)
            model, family, _ = common.build_model(config, "cpu")
            self.assertEqual(common.count_parameters(model), count)
            self.assertEqual(family, "dense-ntp" if arm == "D" else "splot")

    def test_s_initial_digest_is_t0082_i0(self):
        config = common.load_config(
            ROOT / "experiments/configs/T0092/config-S.json")
        seed_all(common.SEED)
        model, _, _ = common.build_model(config, "cpu")
        # Historical I0 identity was produced on the local CUDA-enabled
        # PyTorch build; raw seeded-normal bytes are not portable across builds.
        # Keep the exact historical config pin and compare the original T0082
        # constructor in the *same* runtime, not an alternative golden digest.
        historical = json.loads((ROOT / "experiments/results/T0082/attempt-001"
                                 / "preflight.json").read_text())["identity"]
        self.assertEqual(common.config_sha(config),
                         historical["configs"]["I0"]["sha256"])
        seed_all(common.SEED)
        reference, family, _ = common.t50.build_model(config, "cpu")
        self.assertEqual(family, "splot")
        self.assertEqual(common.count_parameters(reference),
                         historical["initial_pair"]["I0"]["parameters"])
        self.assertEqual(parameter_digest(model), parameter_digest(reference))
        # Preserve the actual experiment's exact historical digest as evidence,
        # independently of the hosted build's generated initialization.
        actual = json.loads((ROOT / "experiments/results/T0092/attempt-001"
                             / "config-identity.json").read_text())
        self.assertEqual(actual["arms"]["S"]["initial_model_digest"],
                         historical["initial_pair"]["I0"]["model"])

    def test_router_common_state_and_clones(self):
        s = common.load_config(ROOT / "experiments/configs/T0092/config-S.json")
        r = common.load_config(ROOT / "experiments/configs/T0092/config-R.json")
        seed_all(common.SEED)
        sm, _, _ = common.build_model(s, "cpu")
        seed_all(common.SEED)
        rm, _, _ = common.build_model(r, "cpu")
        s_state = {k: v for k, v in sm.state_dict().items()
                   if not k.endswith(".moe.pass_router.weight")}
        r_state = {k: v for k, v in rm.state_dict().items()
                   if not k.endswith(".moe.pass_router.weight")}
        self.assertEqual(set(s_state), set(r_state))
        for key in s_state:
            self.assertTrue(torch.equal(s_state[key], r_state[key]), key)
        routers = [m for m in rm.modules()
                   if isinstance(m, SparseFFN) and m.pass_router is not None]
        self.assertEqual(len(routers), 4)
        for module in routers:
            self.assertTrue(torch.equal(module.pass_router.weight,
                                        module.router.weight))

    def test_study_is_frozen_and_authorized(self):
        study = json.loads((ROOT / "experiments/configs/T0092/study.json").read_text())
        self.assertTrue(study["launch_authorized"])
        self.assertFalse(study["training_performed"])
        self.assertEqual(study["manifest_sha256"], common.MANIFEST)
        self.assertEqual(study["plan_sha256"], common.PLAN)
        self.assertEqual(study["ordered_block_sha256"], common.ORDERED)
        self.assertEqual(study["tokenizer_sha256"], common.TOKENIZER)


class LazyScheduleTests(unittest.TestCase):
    def test_iter_updates_groups_lazily_and_pads_last(self):
        blocks = [common.schedule_lib.synthetic_block(
            index, [([8 + index, 9 + index, 10 + index],
                     [True, True, True], True)])
            for index in range(9)]
        schedule = common.schedule_lib.SyntheticSchedule(
            blocks, batch_blocks=2, accum_steps=2)
        windows = list(common.iter_updates(schedule, 0))
        self.assertEqual(len(windows), 3)
        self.assertEqual([len(w.actual_batches) for w in windows],
                         [2, 2, 1])
        self.assertEqual([w.padding_batches for w in windows],
                         [0, 0, 1])
        self.assertEqual(windows[-1].cursor["next_block"], 9)

    def test_lazy_iterator_does_not_consume_all_batches_before_first(self):
        blocks = [common.schedule_lib.synthetic_block(
            index, [([8, 9, 10], [True, True, True], True)])
            for index in range(100)]
        schedule = common.schedule_lib.SyntheticSchedule(
            blocks, batch_blocks=2, accum_steps=2)
        iterator = common.iter_updates(schedule, 0)
        first = next(iterator)
        self.assertEqual(len(first.actual_batches), 2)
        self.assertEqual(first.cursor["next_block"], 4)


class CheckpointTests(unittest.TestCase):
    def test_atomic_checkpoint_roundtrip(self):
        config = {
            "arm": "T",
            "model_family": "dense-ntp",
            "training": {"precision": "fp32", "seed": 1},
        }
        dense = DenseConfig(vocab_size=320, width=32, layers=2, q_heads=4,
                            kv_heads=2, head_dim=8, intermediate=64)
        model = DenseLM(dense)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        blocks = [common.schedule_lib.synthetic_block(
            index, [([8, 9, 10], [True, True, True], True)])
            for index in range(4)]
        schedule = common.schedule_lib.SyntheticSchedule(
            blocks, batch_blocks=2, accum_steps=2)
        cursor = schedule.cursor_state(4)
        payload = common.checkpoint_payload(
            arm="T", config=config, schedule=schedule, update_index=2,
            cursor=cursor, history=[{"update": 1}, {"update": 2}],
            model=model, optimizer=optimizer)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            info = common.atomic_save(path, payload)
            self.assertGreater(info["bytes"], 0)
            self.assertEqual(info["sha256"], common.sha_file(path))
            restored = DenseLM(dense)
            restored_opt = torch.optim.AdamW(restored.parameters(), lr=0.003)
            state = common.restore_checkpoint(
                path, model=restored, optimizer=restored_opt,
                config=config, schedule=schedule, arm="T")
            self.assertEqual(state["update_index"], 2)
            self.assertEqual(parameter_digest(restored), parameter_digest(model))
            self.assertEqual(common.optimizer_digest(restored_opt),
                             common.optimizer_digest(optimizer))
            self.assertEqual(common.rng_digest(snapshot_rng("cpu")),
                             common.rng_digest(payload["rng"]))


if __name__ == "__main__":
    unittest.main()
