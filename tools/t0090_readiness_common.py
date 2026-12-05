"""T0090 attempt-004 I0/M0/C0 readiness fixtures, arms and baseline step."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from optimizers import (assert_optimizer_state_finite, build_optimizer,
                        optimizer_state_inventory)
from splot.conditional_memory import SparseRowAdamW
from splot.m0_training import M0Trainer
from splot.allocation_control import SPLOTCapacityLM
from splot.mtp import training_objective
from t0090_common import (batch_digest, build_optimizers, model_digest,
                          optimizer_digest, rng_digest, sparse_state_bytes)
from t0091_common import (_config_objects, build_baseline, build_m0,
                          load_config, make_bilingual_packed_batch,
                          memory_config)

ARMS = ("i0", "m0", "c0", "m0_router")


def arm_memory(arm: str) -> bool:
    return arm in ("m0", "m0_router")


def arm_capacity(arm: str) -> bool:
    return arm in ("c0", "c0_router")


def arm_pass_routers(arm: str) -> int:
    return 2 if arm == "m0_router" else 1


def build_arm(config: dict, arm: str, *, seed: int = 0, device: str = "cpu"):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm == "i0":
        model = build_baseline(config, seed=seed, device=device,
                               pass_routers=1)
        base, policy = build_optimizer(model, config["training"])
        return model, base, None, policy
    if arm == "c0":
        torch.manual_seed(seed)
        random.seed(seed)
        _, recurrence = _config_objects(config)
        model = SPLOTCapacityLM(
            recurrence, expert_intermediate=config["expert_intermediate"],
            pass_routers=1,
            hidden1=config.get("control", {}).get("hidden1", 543),
            hidden2=config.get("control", {}).get("hidden2", 1011)).to(device)
        base, policy = build_optimizer(model, config["training"])
        return model, base, None, policy
    model = build_m0(config, seed=seed, device=device,
                     pass_routers=arm_pass_routers(arm))
    base, sparse, policy = build_optimizers(model, config)
    return model, base, sparse, policy


def build_trainer(model, base, sparse, config, accumulation):
    return M0Trainer(
        model, base, sparse, mode=config["training"]["mode"],
        loops=config["training"]["loops"],
        depth_weight=config["training"]["depth_weight"],
        offset_weight=config["training"]["offset_weight"],
        balance_weight=config["training"]["balance_weight"],
        accumulation=accumulation, base_clip=1.0)


def make_microbatches(config: dict, *, step: int, seed: int,
                      accumulation: int, device: str = "cpu",
                      length: int | None = None, batch: int = 1):
    length = (config["training"]["sequence_length"]
              if length is None else length)
    values = []
    for index in range(accumulation):
        inputs, labels = make_bilingual_packed_batch(
            length, batch, vocab=config["dense"]["vocab_size"],
            seed=seed * 100003 + step * 1009 + index)
        values.append((tuple(tensor.to(device) for tensor in inputs),
                       {key: value.to(device)
                        for key, value in labels.items()}))
    return values


def baseline_step(model, base_optimizer, microbatches, *, mode="A2",
                  loops=2, depth_weight=0.25, offset_weight=0.25,
                  balance_weight=0.01, base_clip=1.0, timings=None):
    """Explicit I0 reference over the same microbatch/accumulation contract."""
    import time
    if timings is None:
        timings = {}
    def mark(name, start):
        timings[name] = timings.get(name, 0.0) + (time.perf_counter() - start)
    model.train()
    base_optimizer.zero_grad(set_to_none=True)
    scale = 1.0 / len(microbatches)
    losses = []
    balances = []
    finals = []
    offsets = []
    for inputs, labels in microbatches:
        started = time.perf_counter()
        objective = training_objective(
            model, inputs, labels, mode=mode, loops=loops,
            depth_weight=depth_weight, offset_weight=offset_weight,
            balance_weight=balance_weight)
        mark("forward", started)
        if not bool(torch.isfinite(objective.total)):
            raise FloatingPointError("nonfinite I0 objective")
        started = time.perf_counter()
        (objective.total * scale).backward()
        mark("backward", started)
        losses.append(float(objective.total.detach()))
        balances.append(float(objective.balance.detach()))
        finals.append(float(objective.final_ntp.detach()))
        offsets.append(float(objective.offset2.detach()))
    if not all(parameter.grad is None
               or bool(torch.isfinite(parameter.grad).all())
               for parameter in model.parameters()):
        raise FloatingPointError("nonfinite I0 accumulated gradient")
    started = time.perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), base_clip)
    mark("clip", started)
    started = time.perf_counter()
    base_optimizer.step()
    mark("base_step", started)
    assert_optimizer_state_finite(base_optimizer, "I0 accumulation")
    return {
        "loss": sum(losses) / len(losses),
        "final_ntp": sum(finals) / len(finals),
        "offset2": sum(offsets) / len(offsets),
        "balance": sum(balances) / len(balances),
        "base_grad_norm": float(norm),
        "selected_rows": 0,
        "zero_rows": 0,
        "accumulation": len(microbatches),
        "micro_losses": losses,
        "micro_balance": balances,
        "timings": timings,
    }


def summarize(model, base, sparse, losses, step, policy, config,
              accumulation):
    memory = getattr(model, "memory", None)
    return {
        "step": step,
        "losses": losses,
        "model_digest": model_digest(model),
        "optimizer_digest": optimizer_digest(base),
        "sparse_optimizer_digest": (optimizer_digest(sparse)
                                    if sparse is not None else None),
        "rng_digest": rng_digest(),
        "parameter_count": sum(parameter.numel()
                               for parameter in model.parameters()),
        "autograd_trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad),
        "optimizer_updated_parameter_count": (
            sum(parameter.numel() for parameter in model.parameters()
                if parameter.requires_grad)
            + (memory.table_parameter_count() if memory is not None else 0)),
        "table_parameter_count": (memory.table_parameter_count()
                                  if memory is not None else 0),
        "memory_config_id": (model.memory_addresser.config_id
                             if memory is not None else None),
        "memory_stats": model.memory_stats() if memory is not None else None,
        "optimizer_policy": policy,
        "optimizer_inventory": optimizer_state_inventory(base),
        "sparse_optimizer_inventory": (sparse_state_bytes(sparse)
                                       if sparse is not None else None),
        "accumulation": accumulation,
        "pass_routers": model.pass_routers,
        "config": config,
    }
