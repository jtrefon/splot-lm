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
               seed: int = 0, clip: float = 1.0,
               device: str | None = None) -> dict:
    model.train()
    inputs, labels = make_batch(step, config, seed=seed)
    if device is not None:
        inputs = tuple(tensor.to(device) for tensor in inputs)
        labels = {key: value.to(device) for key, value in labels.items()}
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


def move_optimizer_state(optimizer, device: str) -> None:
    """Move nested Muon/AdamW moment tensors to the training device."""
    groups = ((optimizer.muon, optimizer.adamw)
              if hasattr(optimizer, "muon") and hasattr(optimizer, "adamw")
              else (optimizer,))
    for group in groups:
        for state in group.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device)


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


def make_packed_batch(length: int, batch: int, *, vocab: int = 16384,
                      seed: int = 0) -> tuple[tuple[torch.Tensor, ...], dict]:
    """Authored synthetic packed fixture with mixed documents and padding.

    Row 0 has two documents.  Row 1 (when present) has two documents followed
    by invalid padding.  Labels never cross a document boundary or padding.
    """
    if type(length) is not int or length < 34:
        raise ValueError("packed fixture needs length >= 34")
    if type(batch) is not int or batch < 1:
        raise ValueError("packed fixture needs batch >= 1")
    generator = torch.Generator().manual_seed(seed * 100003 + length * 17 + batch)
    input_ids = torch.randint(8, vocab, (batch, length), generator=generator)
    input_ids[:, -8:] = 0
    document_ids = torch.full((batch, length), -1, dtype=torch.long)
    position_ids = torch.zeros((batch, length), dtype=torch.long)
    valid = torch.zeros((batch, length), dtype=torch.bool)
    plans = [[(0, length - 9), (1, 9)]]
    if batch > 1:
        plans.append([(2, length - 17), (3, 9)])
    for row in range(batch):
        start = 0
        row_plan = plans[row] if row < len(plans) else plans[-1]
        for document, size in row_plan:
            stop = start + size
            document_ids[row, start:stop] = row * 10 + document
            position_ids[row, start:stop] = torch.arange(size)
            valid[row, start:stop] = True
            start = stop
    labels = {1: torch.full_like(input_ids, -100),
              2: torch.full_like(input_ids, -100)}
    for row in range(batch):
        for index in range(length):
            if not bool(valid[row, index]):
                continue
            for offset in (1, 2):
                target = index + offset
                if (target < length and bool(valid[row, target])
                        and int(document_ids[row, target])
                        == int(document_ids[row, index])
                        and int(position_ids[row, target])
                        == int(position_ids[row, index]) + offset):
                    labels[offset][row, index] = input_ids[row, target]
    return (input_ids, document_ids, position_ids, valid), labels


def common_state_identity(baseline, stable, *,
                          replaced_prefixes: tuple[str, ...] = (
                              "core.0.attn.", "core.1.attn.",
                              "core.2.attn.")) -> dict:
    """Compare every shared baseline/stable tensor by key, shape and value.

    Parameters under the three replaced core mixers are intentionally excluded;
    everything else (embedding, prelude/coda, GQA core, MoE, MTP heads) must be
    bitwise identical when both models are constructed from the same seed.
    """
    left = baseline.state_dict()
    right = stable.state_dict()
    shared = sorted(set(left) & set(right))
    compared = [key for key in shared
                if not any(key.startswith(prefix)
                           for prefix in replaced_prefixes)]
    shape_mismatch = []
    value_mismatch = []
    for key in compared:
        if left[key].shape != right[key].shape:
            shape_mismatch.append({
                "key": key, "baseline": list(left[key].shape),
                "stable": list(right[key].shape)})
            continue
        if not torch.equal(left[key], right[key]):
            value_mismatch.append({
                "key": key,
                "max_abs": float((left[key].float()
                                  - right[key].float()).abs().max())})
    return {
        "schema": "splot-T0088-common-init-v1",
        "shared_state_keys": len(shared),
        "compared_tensors": len(compared),
        "exact_equal_tensors": len(compared) - len(shape_mismatch)
        - len(value_mismatch),
        "compared_numel": int(sum(left[key].numel() for key in compared
                                  if left[key].shape == right[key].shape)),
        "shape_mismatches": shape_mismatch,
        "value_mismatches": value_mismatch,
        "replaced_prefixes": list(replaced_prefixes),
        "baseline_only": sorted(set(left) - set(right)),
        "stable_only": sorted(set(right) - set(left)),
        "status": "passed"
        if not shape_mismatch and not value_mismatch else "failed",
    }
