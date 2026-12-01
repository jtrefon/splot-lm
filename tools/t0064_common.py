"""Shared T0064 state, digest and update helpers."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch

import t0050_pretraining as t50
import t0052_pretraining as t52
from experiment import (assert_post_update_finite, parameter_digest,
                        restore_rng, seed_all, snapshot_rng)


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha(value):
    return hashlib.sha256(t52.canonical(value)).hexdigest()


def canonicalize_optimizer(optimizer):
    """Preserve values while giving every state tensor a canonical layout."""
    for group in ("muon", "adamw"):
        sub = getattr(optimizer, group, None)
        if sub is None:
            continue
        for entry in sub.state.values():
            for key, value in list(entry.items()):
                if torch.is_tensor(value):
                    entry[key] = value.detach().clone().contiguous()
    if not hasattr(optimizer, "muon"):
        for entry in optimizer.state.values():
            for key, value in list(entry.items()):
                if torch.is_tensor(value):
                    entry[key] = value.detach().clone().contiguous()


def build(config, device, checkpoint=None):
    seed_all(config["training"]["seed"])
    model, family, optimizer, _, objective = t52.build(config, device)
    identity = None
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        identity = state.get("identity")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        canonicalize_optimizer(optimizer)
        restore_rng(state["rng"])
    return model, family, optimizer, objective, identity


def snapshot(model, optimizer, device):
    return {
        "model": {key: value.detach().clone()
                  for key, value in model.state_dict().items()},
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "rng": snapshot_rng(device),
    }


def restore(model, optimizer, state):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    canonicalize_optimizer(optimizer)
    restore_rng(state["rng"])


def digests(model, optimizer, device):
    return {
        "model": parameter_digest(model),
        "optimizer": t52.state_digest(optimizer.state_dict()),
        "rng": t52.rng_digest(snapshot_rng(device)),
    }


def update(model, optimizer, objective, inputs, labels, device, *,
           graph_mode=False):
    if graph_mode:
        model.begin_delta_graph_step()
    try:
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        if not torch.isfinite(output.total):
            raise FloatingPointError("nonfinite objective")
        output.total.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters()
                   if p.grad is not None):
            raise FloatingPointError("nonfinite gradient")
        optimizer.step()
        t50.sync(device)
        assert_post_update_finite(model, optimizer, "update")
    except BaseException:
        if graph_mode:
            model.abort_delta_graph_step()
        raise
    if graph_mode:
        model.end_delta_graph_step()
    return float(output.total.detach())
