#!/usr/bin/env python3
"""T0090 attempt-005 actual-shape strict checkpoint identity (no training)."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import tempfile
from pathlib import Path

import torch

from optimizers import build_optimizer
from splot import DenseConfig, RecurrentConfig
from splot.allocation_control import SPLOTCapacityLM
from splot.m0_training import M0Trainer, load_m0_checkpoint, load_native_checkpoint
from t0090_common import build_optimizers
from t0091_common import build_m0


def _hash_state(value, digest):
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.numpy().tobytes())
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            digest.update(str(key).encode())
            _hash_state(value[key], digest)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _hash_state(item, digest)
    else:
        digest.update(repr(value).encode())


def _state_digest(value):
    digest = hashlib.sha256()
    _hash_state(value, digest)
    return digest.hexdigest()


def _hash(model, base, sparse):
    digest = hashlib.sha256()
    _hash_state(model.state_dict(), digest)
    _hash_state(base.state_dict(), digest)
    _hash_state(sparse.state_dict() if sparse is not None else None, digest)
    return digest.hexdigest()


def run(config, c0_config):
    schedule = {"name": "actual-identity", "order": "step-major"}
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        torch.manual_seed(0)
        m0 = build_m0(config, seed=0, pass_routers=2)
        base, sparse, _ = build_optimizers(m0, config)
        trainer = M0Trainer(m0, base, sparse, accumulation=2, loops=2)
        path = directory / "m0.pt"
        trainer.save_checkpoint(path, step=0, config=config,
                                data_cursor={"next_step": 0},
                                schedule_identity=schedule)
        torch.manual_seed(1)
        target = build_m0(config, seed=1, pass_routers=2)
        target_base, target_sparse, _ = build_optimizers(target, config)
        target_trainer = M0Trainer(target, target_base, target_sparse,
                                   accumulation=2, loops=2)
        payload = target_trainer.recover_from_checkpoint(
            path, config=config, expected_step=0,
            expected_cursor={"next_step": 0},
            expected_schedule=schedule)
        m0_exact = payload["identity_exact"]
        model_exact = all(torch.equal(value, target.state_dict()[key])
                          for key, value in m0.state_dict().items())
        base_exact = (_state_digest(base.state_dict())
                      == _state_digest(target_base.state_dict()))
        sparse_exact = (_state_digest(sparse.state_dict())
                        == _state_digest(target_sparse.state_dict()))
        before = _hash(target, target_base, target_sparse)
        mismatch = False
        bad = copy.deepcopy(target_trainer.policy())
        bad["base_clip"] = 0.5
        try:
            load_m0_checkpoint(
                path, target, target_base, target_sparse, config=config,
                expected_step=0, expected_cursor={"next_step": 0},
                expected_schedule=schedule, expected_policy=bad,
                expected_optimizer_identity=target_trainer.optimizer_identity(),
                expected_topology=target_trainer.topology_identity())
        except ValueError:
            mismatch = _hash(target, target_base, target_sparse) == before
        del m0, base, sparse, trainer
        torch.manual_seed(0)
        recurrence = RecurrentConfig(
            dense=DenseConfig(**c0_config["dense"]),
            **c0_config["recurrence"])
        c0 = SPLOTCapacityLM(
            recurrence,
            expert_intermediate=c0_config["expert_intermediate"],
            pass_routers=1,
            hidden1=c0_config["control"]["hidden1"],
            hidden2=c0_config["control"]["hidden2"])
        c0_base, _ = build_optimizer(c0, c0_config["training"])
        c0_trainer = M0Trainer(c0, c0_base, None, accumulation=2, loops=2)
        c0_path = directory / "c0.pt"
        c0_trainer.save_checkpoint(
            c0_path, step=0, config=c0_config,
            data_cursor={"next_step": 0}, schedule_identity=schedule)
        torch.manual_seed(1)
        torch.manual_seed(1)
        c0_target = SPLOTCapacityLM(
            recurrence,
            expert_intermediate=c0_config["expert_intermediate"],
            pass_routers=1,
            hidden1=c0_config["control"]["hidden1"],
            hidden2=c0_config["control"]["hidden2"])
        c0_target_base, _ = build_optimizer(c0_target,
                                            c0_config["training"])
        c0_target_trainer = M0Trainer(c0_target, c0_target_base, None,
                                      accumulation=2, loops=2)
        c0_payload = c0_target_trainer.recover_from_checkpoint(
            c0_path, config=c0_config, expected_step=0,
            expected_cursor={"next_step": 0},
            expected_schedule=schedule)
        c0_exact = c0_payload["identity_exact"] and all(
            torch.equal(value, c0_target.state_dict()[key])
            for key, value in c0.state_dict().items())
    checks = {
        "m0_identity_exact": m0_exact,
        "m0_model_exact": model_exact,
        "m0_base_exact": base_exact,
        "m0_sparse_exact": sparse_exact,
        "m0_policy_mismatch_rejected_atomic": mismatch,
        "c0_identity_exact": c0_exact,
    }
    return {"checks": checks, "all_passed": all(checks.values()),
            "parameter_count_m0": sum(p.numel() for p in c0.parameters())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--c0-config", required=True, type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    result = run(json.loads(args.config.read_text()),
                 json.loads(args.c0_config.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
