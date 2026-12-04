"""Reusable native Engram-inspired M0 training and committed checkpoint API.

This module owns the accumulation/commit boundary.  It does not generate data
and has no dependency on corpus, Linux, fast-decode or ordered-adapter paths.
Callers pass exactly ``accumulation`` pre-built microbatches per optimizer step.

All validation failures before the commit are in-memory atomic: no base or
table optimizer state is changed.  A fatal runtime/device failure during the
final base/table commit is the documented crash boundary; recovery is from the
last complete committed checkpoint written by :func:`save_m0_checkpoint`.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .conditional_memory import (CompactRowGradients, SparseRowAdamW,
                                 merge_compact_row_gradients)
from .mtp import training_objective

CHECKPOINT_VERSION = 3
OBJECTIVE_REDUCTION = "mean_microbatch"
BASE_CLIP_POLICY = "base_global_norm"
TABLE_CLIP_POLICY = "adamw_coordinate_bound"


def _state_finite(optimizer) -> bool:
    groups = ((optimizer.muon, optimizer.adamw)
              if hasattr(optimizer, "muon") and hasattr(optimizer, "adamw")
              else (optimizer,))
    for group in groups:
        for entry in group.state.values():
            if not isinstance(entry, dict):
                continue
            for value in entry.values():
                if torch.is_tensor(value) and value.is_floating_point():
                    if not bool(torch.isfinite(value).all()):
                        return False
    return True


def _move_optimizer_state(optimizer, device) -> None:
    groups = ((optimizer.muon, optimizer.adamw)
              if hasattr(optimizer, "muon") and hasattr(optimizer, "adamw")
              else (optimizer,))
    for group in groups:
        for state in group.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device)


@dataclass(frozen=True)
class TrainerResult:
    loss: float
    final_ntp: float
    offset2: float
    balance: float
    base_grad_norm: float
    selected_rows: int
    zero_rows: int
    accumulation: int
    micro_losses: tuple
    micro_balance: tuple
    objective_reduction: str = OBJECTIVE_REDUCTION
    base_clip_policy: str = BASE_CLIP_POLICY
    table_clip_policy: str = TABLE_CLIP_POLICY


class M0Trainer:
    """Native A2/M0 accumulation over one committed base+table update."""

    def __init__(self, model, base_optimizer, sparse_optimizer, *,
                 mode="A2", loops=None, depth_weight=0.25,
                 offset_weight=0.25, balance_weight=0.01, accumulation=2,
                 base_clip=1.0, table_clip=None):
        memory = getattr(model, "memory", None)
        if memory is None:
            raise ValueError("M0Trainer requires an enabled SPLOTMemoryLM")
        if not isinstance(sparse_optimizer, SparseRowAdamW):
            raise ValueError("M0Trainer requires SparseRowAdamW")
        if sparse_optimizer.table is not memory.table:
            raise ValueError("sparse optimizer belongs to another memory table")
        if mode not in ("A0", "A1", "A2"):
            raise ValueError("invalid objective mode")
        if type(accumulation) is not int or accumulation < 1:
            raise ValueError("accumulation must be a positive integer")
        if not math.isfinite(base_clip) or base_clip <= 0:
            raise ValueError("base_clip must be positive and finite")
        if table_clip is not None:
            raise ValueError(
                "table clipping is not part of the frozen trainer policy")
        self.model = model
        self.base_optimizer = base_optimizer
        self.sparse_optimizer = sparse_optimizer
        self.mode = mode
        self.loops = model.config.default_loops if loops is None else loops
        self.depth_weight = float(depth_weight)
        self.offset_weight = float(offset_weight)
        self.balance_weight = float(balance_weight)
        self.accumulation = accumulation
        self.base_clip = float(base_clip)
        self.table_clip = None

    def _objective(self, inputs, labels):
        return training_objective(
            self.model, inputs, labels, mode=self.mode, loops=self.loops,
            depth_weight=self.depth_weight,
            offset_weight=self.offset_weight,
            balance_weight=self.balance_weight)

    def step(self, microbatches, *, between_microbatches=None,
             timings=None) -> TrainerResult:
        """Run one committed update over exactly ``accumulation`` microbatches.

        Losses are the equal-weight mean of native per-microbatch objectives;
        compact table gradients are scaled by the same ``1/A`` factor and
        reduced deterministically by ``(order, head, row)``.  No base or table
        state is committed until every microbatch gradient has been validated.
        """
        if not isinstance(microbatches, (list, tuple)) \
                or len(microbatches) != self.accumulation:
            raise ValueError(
                "expected exactly accumulation microbatch (inputs, labels) pairs")
        if between_microbatches is not None and not callable(
                between_microbatches):
            raise ValueError("between_microbatches must be callable")
        if timings is not None and not isinstance(timings, dict):
            raise ValueError("timings must be a dict")
        if self.model.memory.pending_handle is not None:
            raise RuntimeError("previous memory gradient handle is open")
        if self.sparse_optimizer.outstanding is not None:
            raise RuntimeError("previous sparse prepared step is outstanding")

        def mark(name, start):
            if timings is not None:
                timings[name] = timings.get(name, 0.0) + (
                    time.perf_counter() - start)
        self.model.train()
        self.base_optimizer.zero_grad(set_to_none=True)
        scale = 1.0 / self.accumulation
        micro_losses = []
        micro_final = []
        micro_offset = []
        micro_balance = []
        batches = []
        handle = None
        try:
            for index, (inputs, labels) in enumerate(microbatches):
                self.model.train()
                started = time.perf_counter()
                objective = self._objective(inputs, labels)
                handle = self.model.memory.pending_handle
                mark("forward", started)
                if not bool(torch.isfinite(objective.total)):
                    raise FloatingPointError(
                        f"nonfinite objective at microbatch {index}")
                started = time.perf_counter()
                (objective.total * scale).backward()
                mark("backward", started)
                if handle is None:
                    raise RuntimeError("memory forward did not create a handle")
                started = time.perf_counter()
                batch = self.model.memory.compact_row_grads(handle)
                self.model.memory.release_compact_grads(handle, committed=False)
                mark("gradient_extract", started)
                handle = None
                batches.append(batch)
                micro_losses.append(float(objective.total.detach()))
                micro_final.append(float(objective.final_ntp.detach()))
                micro_offset.append(float(objective.offset2.detach()))
                micro_balance.append(float(objective.balance.detach()))
                if between_microbatches is not None:
                    with torch.no_grad():
                        between_microbatches(self, index)
                    if self.model.memory.pending_handle is not None:
                        raise RuntimeError(
                            "callback left an open memory handle")
            finite = all(
                parameter.grad is None
                or bool(torch.isfinite(parameter.grad).all())
                for parameter in self.model.parameters())
            if not finite:
                raise FloatingPointError("nonfinite accumulated base gradient")
            started = time.perf_counter()
            merged = merge_compact_row_gradients(batches)
            prepared = self.sparse_optimizer.prepare(merged)
            mark("sparse_prepare", started)
            started = time.perf_counter()
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.base_clip)
            mark("clip", started)
            started = time.perf_counter()
            self.base_optimizer.step()
            mark("base_step", started)
            started = time.perf_counter()
            self.sparse_optimizer.apply(prepared)
            mark("sparse_apply", started)
            self.model.memory.record_commit()
            if not _state_finite(self.base_optimizer):
                raise FloatingPointError("nonfinite base optimizer state")
            if not self.sparse_optimizer.inventory()["finite"]:
                raise FloatingPointError("nonfinite sparse optimizer state")
        except BaseException:
            if (handle is not None
                    and self.model.memory.pending_handle is handle):
                self.model.memory.abort_compact_grads(handle)
            raise
        return TrainerResult(
            loss=float(sum(micro_losses) / self.accumulation),
            final_ntp=float(sum(micro_final) / self.accumulation),
            offset2=float(sum(micro_offset) / self.accumulation),
            balance=float(sum(micro_balance) / self.accumulation),
            base_grad_norm=float(norm),
            selected_rows=prepared.selected_rows,
            zero_rows=prepared.zero_rows,
            accumulation=self.accumulation,
            micro_losses=tuple(micro_losses),
            micro_balance=tuple(micro_balance))


def _checkpoint_payload(model, base_optimizer, sparse_optimizer, *, step,
                        config, accumulation, data_cursor, extra):
    memory = getattr(model, "memory", None)
    if memory is None:
        raise ValueError("M0 checkpoint requires enabled memory")
    if memory.pending_handle is not None:
        raise RuntimeError("cannot checkpoint with an open gradient handle")
    if sparse_optimizer.outstanding is not None:
        raise RuntimeError("cannot checkpoint with an outstanding sparse step")
    if type(step) is not int or step < 0:
        raise ValueError("checkpoint step must be a nonnegative integer")
    payload = {
        "schema": "splot-m0-checkpoint-v3",
        "version": CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "base_optimizer": base_optimizer.state_dict(),
        "sparse_optimizer": sparse_optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": __import__("random").getstate(),
        "step": step,
        "accumulation": accumulation,
        "config": config,
        "data_cursor": data_cursor,
        "memory_config_id": model.memory_addresser.config_id,
        "memory_stats": model.memory_counters(),
        "memory_transaction_stats": memory.transaction_stats(),
        "pass_routers": model.pass_routers,
        "objective_reduction": OBJECTIVE_REDUCTION,
        "base_clip_policy": BASE_CLIP_POLICY,
        "table_clip_policy": TABLE_CLIP_POLICY,
    }
    if extra is not None:
        if not isinstance(extra, dict):
            raise ValueError("checkpoint extra must be a dict")
        payload["extra"] = extra
    return payload


def save_m0_checkpoint(path, model, base_optimizer, sparse_optimizer, *,
                       step, config, accumulation, data_cursor=None,
                       extra=None):
    """Atomically write a checkpoint only at a committed update boundary."""
    payload = _checkpoint_payload(
        model, base_optimizer, sparse_optimizer, step=step, config=config,
        accumulation=accumulation, data_cursor=data_cursor, extra=extra)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return payload


def load_m0_checkpoint(path, model, base_optimizer, sparse_optimizer, *,
                       device=None, restore_rng=True):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"schema", "version", "model", "base_optimizer",
                "sparse_optimizer", "torch_rng", "python_rng", "step",
                "accumulation", "config", "memory_config_id", "memory_stats"}
    if not isinstance(payload, dict) or not required <= set(payload):
        raise ValueError("invalid M0 checkpoint")
    if payload["schema"] != "splot-m0-checkpoint-v3" \
            or payload["version"] != CHECKPOINT_VERSION:
        raise ValueError("unsupported M0 checkpoint version")
    if payload["memory_config_id"] != model.memory_addresser.config_id:
        raise ValueError("M0 checkpoint memory config mismatch")
    if payload.get("pass_routers", 1) != model.pass_routers:
        raise ValueError("M0 checkpoint pass-router topology mismatch")
    model.load_state_dict(payload["model"])
    base_optimizer.load_state_dict(payload["base_optimizer"])
    sparse_optimizer.load_state_dict(payload["sparse_optimizer"])
    target_device = (next(model.parameters()).device
                     if device is None else torch.device(device))
    _move_optimizer_state(base_optimizer, target_device)
    model.restore_memory_counters(payload["memory_stats"])
    model.memory.restore_transaction_stats(
        payload.get("memory_transaction_stats", {}))
    if restore_rng:
        torch.set_rng_state(payload["torch_rng"])
        __import__("random").setstate(payload["python_rng"])
    return {
        "step": int(payload["step"]),
        "accumulation": int(payload["accumulation"]),
        "config": payload["config"],
        "data_cursor": payload.get("data_cursor"),
        "pass_routers": int(payload.get("pass_routers", 1)),
        "objective_reduction": payload.get("objective_reduction"),
        "base_clip_policy": payload.get("base_clip_policy"),
        "table_clip_policy": payload.get("table_clip_policy"),
        "extra": payload.get("extra"),
    }
