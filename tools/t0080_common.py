"""Shared T0080 tiny-model, deterministic-batch and digest helpers."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch

from splot import DenseConfig, RecurrentConfig, SPLOTLM
from splot.mtp import training_objective
from splot.stable_delta_lm import StableDeltaLM


TINY_CONFIG = {
    "dense": {
        "vocab_size": 64,
        "width": 16,
        "layers": 8,
        "q_heads": 2,
        "kv_heads": 1,
        "head_dim": 8,
        "intermediate": 32,
        "rope_theta": 1000000,
        "eps": 1e-5,
        "init_std": 0.02,
    },
    "recurrence": {
        "prelude": 2,
        "core": 4,
        "coda": 2,
        "max_loops": 2,
        "default_loops": 2,
        "injection": "none",
        "injection_strength": 0.1,
        "residual_scale": "unscaled",
        "depth_embedding": False,
        "gdn_algorithm": "scan",
    },
    "expert_intermediate": 16,
    "training": {
        "mode": "A2",
        "loops": 2,
        "depth_weight": 0.25,
        "offset_weight": 0.25,
        "balance_weight": 0.01,
        "sequence_length": 16,
        "batch_size": 2,
        "lr": 0.003,
        "seed": 0,
    },
}


def _config_dict(config: dict | None = None, *, algorithm: str | None = None) -> dict:
    value = json.loads(json.dumps(TINY_CONFIG if config is None else config))
    if algorithm is not None:
        value["recurrence"]["gdn_algorithm"] = algorithm
    return value


def build_stable(config: dict | None = None, *, seed: int = 0,
                 algorithm: str | None = None,
                 device: str = "cpu") -> StableDeltaLM:
    value = _config_dict(config, algorithm=algorithm)
    torch.manual_seed(seed)
    random.seed(seed)
    dense = DenseConfig(**value["dense"])
    recurrence = RecurrentConfig(dense=dense, **value["recurrence"])
    model = StableDeltaLM(recurrence,
                          expert_intermediate=value["expert_intermediate"])
    return model.to(device)


def build_baseline(config: dict | None = None, *, seed: int = 0,
                   device: str = "cpu") -> SPLOTLM:
    value = _config_dict(config)
    torch.manual_seed(seed)
    random.seed(seed)
    dense = DenseConfig(**value["dense"])
    recurrence = RecurrentConfig(dense=dense, **value["recurrence"])
    model = SPLOTLM(recurrence,
                    expert_intermediate=value["expert_intermediate"])
    return model.to(device)


def make_batch(step: int, config: dict | None = None,
               *, seed: int = 0) -> tuple[tuple[torch.Tensor, ...], dict]:
    value = _config_dict(config)
    training = value["training"]
    batch = int(training["batch_size"])
    length = int(training["sequence_length"])
    vocab = int(value["dense"]["vocab_size"])
    generator = torch.Generator().manual_seed(seed * 100003 + step)
    input_ids = torch.randint(8, vocab, (batch, length), generator=generator)
    document_ids = torch.arange(length).unsqueeze(0).repeat(batch, 1) // 8
    position_ids = torch.arange(length).unsqueeze(0).repeat(batch, 1) % 8
    valid = torch.ones((batch, length), dtype=torch.bool)
    labels = {}
    labels[1] = torch.roll(input_ids, shifts=-1, dims=1)
    labels[1][:, -1] = -100
    labels[2] = torch.roll(input_ids, shifts=-2, dims=1)
    labels[2][:, -1:] = -100
    return (input_ids, document_ids, position_ids, valid), labels


def loss_for(model, inputs, labels, config: dict | None = None):
    value = _config_dict(config)["training"]
    return training_objective(
        model, inputs, labels, mode=value["mode"], loops=value["loops"],
        depth_weight=value["depth_weight"],
        offset_weight=value["offset_weight"],
        balance_weight=value["balance_weight"])


def train_step(model, optimizer, step: int, config: dict | None = None,
               *, seed: int = 0, clip: float = 1.0) -> dict:
    model.train()
    inputs, labels = make_batch(step, config, seed=seed)
    optimizer.zero_grad(set_to_none=True)
    objective = loss_for(model, inputs, labels, config)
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
    return {
        "step": step,
        "loss": float(objective.total.detach()),
        "final_ntp": float(objective.final_ntp.detach()),
        "offset2": float(objective.offset2.detach()),
        "balance": float(objective.balance.detach()),
        "grad_norm": float(norm),
    }


def tensor_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def model_digest(model) -> str:
    return tensor_digest(model.state_dict())


def optimizer_digest(optimizer) -> str:
    digest = hashlib.sha256()
    state = optimizer.state_dict()
    digest.update(json.dumps(state.get("param_groups"), sort_keys=True,
                             separators=(",", ":")).encode("utf-8"))
    for parameter_id in sorted(state.get("state", {})):
        entry = state["state"][parameter_id]
        digest.update(str(parameter_id).encode("ascii"))
        for key in sorted(entry):
            value = entry[key]
            if isinstance(value, torch.Tensor):
                digest.update(key.encode("utf-8"))
                digest.update(str(tuple(value.shape)).encode("ascii"))
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            else:
                digest.update(f"{key}={value}".encode("utf-8"))
    return digest.hexdigest()


def rng_digest() -> str:
    digest = hashlib.sha256()
    digest.update(torch.get_rng_state().numpy().tobytes())
    digest.update(repr(random.getstate()).encode("utf-8"))
    return digest.hexdigest()


def save_checkpoint(path: str | Path, model, optimizer, step: int,
                    config: dict | None = None) -> None:
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "step": step,
        "config": _config_dict(config),
    }, path)


def load_checkpoint(path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"model", "optimizer", "torch_rng", "python_rng", "step",
                "config"}
    if not isinstance(payload, dict) or not required <= set(payload):
        raise ValueError("invalid T0080 checkpoint")
    torch.set_rng_state(payload["torch_rng"])
    random.setstate(payload["python_rng"])
    return payload


def summarize(model, optimizer, losses: list[dict], step: int) -> dict:
    return {
        "step": step,
        "losses": losses,
        "model_digest": model_digest(model),
        "optimizer_digest": optimizer_digest(optimizer),
        "rng_digest": rng_digest(),
    }
