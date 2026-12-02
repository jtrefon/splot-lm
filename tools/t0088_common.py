"""Shared T0088 actual-Nano model, optimizer and checkpoint helpers."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch

from optimizers import (assert_optimizer_state_finite, build_optimizer,
                        optimizer_state_inventory)
from splot import DenseConfig, RecurrentConfig, SPLOTLM
from splot.mtp import training_objective
from splot.stable_delta_lm import StableDeltaLM
from t0080_common import make_batch, model_digest, rng_digest


def load_config(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text())
    required = {"dense", "recurrence", "expert_intermediate", "training"}
    if not isinstance(value, dict) or not required <= set(value):
        raise ValueError("invalid T0088 config")
    return value


def build_stable(config: dict, *, seed: int = 0,
                 device: str = "cpu") -> StableDeltaLM:
    torch.manual_seed(seed)
    random.seed(seed)
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    model = StableDeltaLM(
        recurrence, expert_intermediate=config["expert_intermediate"])
    return model.to(device)


def build_baseline(config: dict, *, seed: int = 0,
                   device: str = "cpu") -> SPLOTLM:
    torch.manual_seed(seed)
    random.seed(seed)
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    model = SPLOTLM(recurrence,
                    expert_intermediate=config["expert_intermediate"])
    return model.to(device)


def _digest_value(value, digest) -> None:
    if isinstance(value, torch.Tensor):
        digest.update(b"tensor")
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(value, dict):
        digest.update(b"dict")
        for key in sorted(value, key=str):
            digest.update(str(key).encode("utf-8"))
            _digest_value(value[key], digest)
    elif isinstance(value, (list, tuple)):
        digest.update(b"seq")
        for item in value:
            _digest_value(item, digest)
    else:
        digest.update(repr(value).encode("utf-8"))


def optimizer_digest(optimizer) -> str:
    digest = hashlib.sha256()
    _digest_value(optimizer.state_dict(), digest)
    return digest.hexdigest()


def train_step(model, optimizer, step: int, config: dict, *,
               seed: int = 0, clip: float = 1.0) -> dict:
    model.train()
    inputs, labels = make_batch(step, config, seed=seed)
    optimizer.zero_grad(set_to_none=True)
    objective = training_objective(
        model, inputs, labels, mode=config["training"]["mode"],
        loops=config["training"]["loops"],
        depth_weight=config["training"]["depth_weight"],
        offset_weight=config["training"]["offset_weight"],
        balance_weight=config["training"]["balance_weight"])
    if not bool(torch.isfinite(objective.total)):
        raise FloatingPointError(f"non-finite objective at step {step}")
    objective.total.backward()
    finite = all(parameter.grad is None
                 or bool(torch.isfinite(parameter.grad).all())
                 for parameter in model.parameters())
    if not finite:
        raise FloatingPointError(f"non-finite gradient at step {step}")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()
    assert_optimizer_state_finite(optimizer, stage=f"step {step}")
    return {
        "step": step,
        "loss": float(objective.total.detach()),
        "final_ntp": float(objective.final_ntp.detach()),
        "offset2": float(objective.offset2.detach()),
        "balance": float(objective.balance.detach()),
        "grad_norm": float(norm),
    }


def summarize(model, optimizer, losses: list[dict], step: int,
              policy: dict, config: dict) -> dict:
    inventory = optimizer_state_inventory(optimizer)
    return {
        "step": step,
        "losses": losses,
        "model_digest": model_digest(model),
        "optimizer_digest": optimizer_digest(optimizer),
        "rng_digest": rng_digest(),
        "parameter_count": sum(parameter.numel()
                               for parameter in model.parameters()),
        "optimizer_policy": policy,
        "optimizer_inventory": inventory,
        "config": config,
    }


def save_checkpoint(path: str | Path, model, optimizer, step: int,
                    config: dict) -> None:
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "step": step,
        "config": config,
    }, path)


def load_checkpoint(path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"model", "optimizer", "torch_rng", "python_rng", "step",
                "config"}
    if not isinstance(payload, dict) or not required <= set(payload):
        raise ValueError("invalid T0088 checkpoint")
    torch.set_rng_state(payload["torch_rng"])
    random.setstate(payload["python_rng"])
    return payload
