"""Reusable native Engram-inspired M0 training and committed checkpoint API.

This module owns the accumulation/commit boundary.  It does not generate data
and has no dependency on corpus, Linux, fast-decode or ordered-adapter paths.
Callers pass ``accumulation`` pre-built microbatches for a full window, or an
explicit shorter final window with ``final_window=True``.

All validation failures before the commit are in-memory atomic: no base or
table optimizer state is changed.  A fatal runtime/device failure during the
final base/table commit is the documented crash boundary; recovery is from the
last complete committed checkpoint written by :func:`save_m0_checkpoint`.
"""
from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .conditional_memory import (CompactRowGradients, SparseRowAdamW,
                                 merge_compact_row_gradients)
from .mtp import training_objective

CHECKPOINT_VERSION = 4
CHECKPOINT_SCHEMA = "splot-m0-checkpoint-v4"
LEGACY_CHECKPOINT_SCHEMA = "splot-m0-checkpoint-v3"
LEGACY_CHECKPOINT_VERSION = 3
OBJECTIVE_REDUCTION = "mean_microbatch"
BASE_CLIP_POLICY = "base_global_norm"
TABLE_CLIP_POLICY = "no_table_gradient_clip"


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
    window_microbatches: int
    partial_window: bool
    ntp_count: int
    offset2_count: int
    count_weighted_final_ntp: float
    count_weighted_offset2: float | None
    micro_losses: tuple
    micro_final_ntp: tuple
    micro_offset2: tuple
    micro_balance: tuple
    micro_ntp_counts: tuple
    micro_offset2_counts: tuple
    table_update_norm: float
    table_update_max_abs: float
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
            if sparse_optimizer is not None:
                raise ValueError("memory-free model requires sparse_optimizer=None")
        else:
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
        self._poisoned = False
        self._poison_reason = None

    def _objective(self, inputs, labels):
        return training_objective(
            self.model, inputs, labels, mode=self.mode, loops=self.loops,
            depth_weight=self.depth_weight,
            offset_weight=self.offset_weight,
            balance_weight=self.balance_weight)

    @property
    def poisoned(self):
        return self._poisoned

    def _check_ready(self):
        if self._poisoned:
            raise RuntimeError(
                f"trainer poisoned by partial commit: {self._poison_reason}")
        memory = getattr(self.model, "memory", None)
        if memory is not None and memory.pending_handle is not None:
            raise RuntimeError("previous memory gradient handle is open")
        if self.sparse_optimizer is not None \
                and self.sparse_optimizer.outstanding is not None:
            raise RuntimeError("previous sparse prepared step is outstanding")

    def _validate_microbatch(self, labels, index):
        if not isinstance(labels, dict) or 1 not in labels:
            raise ValueError(f"microbatch {index} lacks NTP labels")
        mask = labels[1]
        if not torch.is_tensor(mask) or not bool(mask.ne(-100).any()):
            raise ValueError(
                f"microbatch {index} has no NTP target; empty batches are rejected")
        if self.mode == "A2":
            if 2 not in labels or not torch.is_tensor(labels[2]) \
                    or not bool(labels[2].ne(-100).any()):
                raise ValueError(
                    f"microbatch {index} has no offset-2 target; empty batches are rejected")

    def _all_model_parameters_finite(self):
        return all(bool(torch.isfinite(parameter).all())
                   for parameter in self.model.parameters())

    def step(self, microbatches, *, between_microbatches=None,
             timings=None, final_window=False) -> TrainerResult:
        """Run one committed update over 1..``accumulation`` microbatches.

        The optimizer step is the equal-weight mean of the actual microbatches
        present.  A shorter final window must be requested explicitly with
        ``final_window=True``; no padding sample or silent denominator is used.
        All microbatches must contain at least one NTP target and, for A2, one
        offset-2 target.
        """
        if not isinstance(microbatches, (list, tuple)) or not microbatches:
            raise ValueError("microbatches must be a nonempty list or tuple")
        window = len(microbatches)
        if window > self.accumulation:
            raise ValueError("microbatch count exceeds accumulation target")
        if window < self.accumulation and not final_window:
            raise ValueError(
                "short accumulation window requires final_window=True")
        if between_microbatches is not None and not callable(
                between_microbatches):
            raise ValueError("between_microbatches must be callable")
        if timings is not None and not isinstance(timings, dict):
            raise ValueError("timings must be a dict")
        self._check_ready()

        def mark(name, start):
            if timings is not None:
                timings[name] = timings.get(name, 0.0) + (
                    time.perf_counter() - start)

        if not self._all_model_parameters_finite():
            raise FloatingPointError("nonfinite model parameter before step")
        self.model.train()
        self.base_optimizer.zero_grad(set_to_none=True)
        scale = 1.0 / window
        micro_losses = []
        micro_final = []
        micro_offset = []
        micro_balance = []
        micro_ntp_counts = []
        micro_offset_counts = []
        batches = []
        handle = None
        base_mutated = False
        sparse_mutated = False
        try:
            for index, (inputs, labels) in enumerate(microbatches):
                self._validate_microbatch(labels, index)
                self.model.train()
                started = time.perf_counter()
                objective = self._objective(inputs, labels)
                memory = getattr(self.model, "memory", None)
                handle = None if memory is None else memory.pending_handle
                mark("forward", started)
                if not bool(torch.isfinite(objective.total)):
                    raise FloatingPointError(
                        f"nonfinite objective at microbatch {index}")
                if objective.ntp_count < 1 or (
                        self.mode == "A2" and objective.offset2_count < 1):
                    raise ValueError(
                        f"microbatch {index} objective has no counted targets")
                started = time.perf_counter()
                (objective.total * scale).backward()
                mark("backward", started)
                if memory is not None:
                    if handle is None:
                        raise RuntimeError(
                            "memory forward did not create a handle")
                    started = time.perf_counter()
                    batch = memory.compact_row_grads(handle)
                    memory.release_compact_grads(handle, committed=False)
                    mark("gradient_extract", started)
                    handle = None
                    batches.append(batch)
                micro_losses.append(float(objective.total.detach()))
                micro_final.append(float(objective.final_ntp.detach()))
                micro_offset.append(float(objective.offset2.detach()))
                micro_balance.append(float(objective.balance.detach()))
                micro_ntp_counts.append(int(objective.ntp_count))
                micro_offset_counts.append(int(objective.offset2_count))
                if between_microbatches is not None:
                    with torch.no_grad():
                        between_microbatches(self, index)
                    if memory is not None \
                            and memory.pending_handle is not None:
                        raise RuntimeError(
                            "callback left an open memory handle")
            if not all(
                    parameter.grad is None
                    or bool(torch.isfinite(parameter.grad).all())
                    for parameter in self.model.parameters()):
                raise FloatingPointError("nonfinite accumulated base gradient")
            if not self._all_model_parameters_finite():
                raise FloatingPointError("nonfinite model parameter before commit")
            started = time.perf_counter()
            prepared = None
            table_update_norm = 0.0
            table_update_max_abs = 0.0
            if memory is not None:
                merged = merge_compact_row_gradients(batches)
                prepared = self.sparse_optimizer.prepare(merged)
                deltas = [group.updated - group.old
                          for group in prepared.groups]
                table_update_norm = (math.sqrt(sum(
                    float((delta * delta).sum()) for delta in deltas))
                    if deltas else 0.0)
                table_update_max_abs = max(
                    (float(delta.abs().max()) for delta in deltas),
                    default=0.0)
            mark("sparse_prepare", started)
            started = time.perf_counter()
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.base_clip,
                error_if_nonfinite=True)
            if not math.isfinite(float(norm)):
                raise FloatingPointError("nonfinite global gradient norm")
            if not all(
                    parameter.grad is None
                    or bool(torch.isfinite(parameter.grad).all())
                    for parameter in self.model.parameters()):
                raise FloatingPointError("nonfinite clipped base gradient")
            mark("clip", started)
            started = time.perf_counter()
            base_mutated = True
            self.base_optimizer.step()
            mark("base_step", started)
            if memory is not None:
                started = time.perf_counter()
                sparse_mutated = True
                self.sparse_optimizer.apply(prepared)
                mark("sparse_apply", started)
                self.model.memory.record_commit()
            if not self._all_model_parameters_finite():
                raise FloatingPointError("nonfinite model parameter after commit")
            if not _state_finite(self.base_optimizer):
                raise FloatingPointError("nonfinite base optimizer state")
            if memory is not None \
                    and not self.sparse_optimizer.inventory()["finite"]:
                raise FloatingPointError("nonfinite sparse optimizer state")
        except BaseException as exc:
            memory = getattr(self.model, "memory", None)
            if (handle is not None and memory is not None
                    and memory.pending_handle is handle):
                memory.abort_compact_grads(handle)
            if base_mutated or sparse_mutated:
                self._poisoned = True
                self._poison_reason = (
                    f"partial commit after {type(exc).__name__}: {exc}")
            raise
        ntp_total = sum(micro_ntp_counts)
        offset_total = sum(micro_offset_counts)
        return TrainerResult(
            loss=float(sum(micro_losses) / window),
            final_ntp=float(sum(micro_final) / window),
            offset2=float(sum(micro_offset) / window),
            balance=float(sum(micro_balance) / window),
            base_grad_norm=float(norm),
            selected_rows=(0 if prepared is None else prepared.selected_rows),
            zero_rows=(0 if prepared is None else prepared.zero_rows),
            accumulation=self.accumulation,
            window_microbatches=window,
            partial_window=window < self.accumulation,
            ntp_count=ntp_total,
            offset2_count=offset_total,
            count_weighted_final_ntp=float(
                sum(value * count for value, count in
                    zip(micro_final, micro_ntp_counts)) / ntp_total),
            count_weighted_offset2=(float(
                sum(value * count for value, count in
                    zip(micro_offset, micro_offset_counts)) / offset_total)
                if offset_total else None),
            micro_losses=tuple(micro_losses),
            micro_final_ntp=tuple(micro_final),
            micro_offset2=tuple(micro_offset),
            micro_balance=tuple(micro_balance),
            micro_ntp_counts=tuple(micro_ntp_counts),
            micro_offset2_counts=tuple(micro_offset_counts),
            table_update_norm=table_update_norm,
            table_update_max_abs=table_update_max_abs)

    def save_checkpoint(self, path, *, step, config, data_cursor=None,
                        extra=None):
        if self._poisoned:
            raise RuntimeError(
                f"cannot checkpoint poisoned trainer: {self._poison_reason}")
        if getattr(self.model, "memory", None) is None:
            return save_native_checkpoint(
                path, self.model, self.base_optimizer, step=step,
                config=config, accumulation=self.accumulation,
                data_cursor=data_cursor, extra=extra)
        return save_m0_checkpoint(
            path, self.model, self.base_optimizer, self.sparse_optimizer,
            step=step, config=config, accumulation=self.accumulation,
            data_cursor=data_cursor, extra=extra)

    def recover_from_checkpoint(self, path, *, config=None,
                                allow_legacy_v3=False):
        if getattr(self.model, "memory", None) is None:
            payload = load_native_checkpoint(
                path, self.model, self.base_optimizer, config=config)
        else:
            payload = load_m0_checkpoint(
                path, self.model, self.base_optimizer, self.sparse_optimizer,
                config=config, allow_legacy_v3=allow_legacy_v3)
        self._poisoned = False
        self._poison_reason = None
        return payload



LEGACY_TABLE_POLICIES = ("adamw_coordinate_bound",)


def _capture_device_rng():
    cuda = []
    if torch.cuda.is_available():
        cuda = [torch.cuda.get_rng_state(index).cpu()
                for index in range(torch.cuda.device_count())]
    mps = None
    if torch.backends.mps.is_available():
        mps = torch.mps.get_rng_state().cpu()
    return {"cuda": cuda, "mps": mps}


def _validate_device_rng(value):
    if value is None:
        return {"cuda": [], "mps": None}
    if not isinstance(value, dict) or set(value) != {"cuda", "mps"}:
        raise ValueError("checkpoint device RNG structure invalid")
    cuda = value["cuda"]
    if not isinstance(cuda, list) or not all(
            torch.is_tensor(item) and item.dtype == torch.uint8
            for item in cuda):
        raise ValueError("checkpoint CUDA RNG list invalid")
    if cuda and not torch.cuda.is_available():
        raise ValueError("checkpoint has CUDA RNG but CUDA is unavailable")
    if cuda and len(cuda) != torch.cuda.device_count():
        raise ValueError("checkpoint CUDA RNG device count mismatch")
    mps = value["mps"]
    if mps is not None:
        if not torch.is_tensor(mps) or mps.dtype != torch.uint8:
            raise ValueError("checkpoint MPS RNG invalid")
        if not torch.backends.mps.is_available():
            raise ValueError("checkpoint has MPS RNG but MPS is unavailable")
    return {"cuda": cuda, "mps": mps}


def _restore_device_rng(value):
    value = _validate_device_rng(value)
    for index, state in enumerate(value["cuda"]):
        torch.cuda.set_rng_state(state, index)
    if value["mps"] is not None:
        torch.mps.set_rng_state(value["mps"])


def _validate_checkpoint_payload(payload, model, config=None,
                                 allow_legacy_v3=False):
    required = {"schema", "version", "model", "base_optimizer",
                "sparse_optimizer", "torch_rng", "python_rng", "step",
                "accumulation", "config", "memory_config_id", "memory_stats"}
    if not isinstance(payload, dict) or not required <= set(payload):
        raise ValueError("invalid M0 checkpoint")
    version = payload["version"]
    schema = payload["schema"]
    if version == LEGACY_CHECKPOINT_VERSION \
            and schema == LEGACY_CHECKPOINT_SCHEMA:
        if not allow_legacy_v3:
            raise ValueError(
                "legacy v3 checkpoint requires explicit trusted migration")
    elif version != CHECKPOINT_VERSION or schema != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported M0 checkpoint version")
    if type(payload["step"]) is not int or payload["step"] < 0:
        raise ValueError("checkpoint step invalid")
    if type(payload["accumulation"]) is not int \
            or payload["accumulation"] < 1:
        raise ValueError("checkpoint accumulation invalid")
    if config is not None and payload["config"] != config:
        raise ValueError("checkpoint config mismatch")
    if payload["memory_config_id"] != model.memory_addresser.config_id:
        raise ValueError("M0 checkpoint memory config mismatch")
    if payload.get("pass_routers", 1) != model.pass_routers:
        raise ValueError("M0 checkpoint pass-router topology mismatch")
    if payload.get("objective_reduction", OBJECTIVE_REDUCTION) \
            != OBJECTIVE_REDUCTION:
        raise ValueError("checkpoint objective reduction mismatch")
    if payload.get("base_clip_policy", BASE_CLIP_POLICY) != BASE_CLIP_POLICY:
        raise ValueError("checkpoint base clip policy mismatch")
    table_policy = payload.get("table_clip_policy", TABLE_CLIP_POLICY)
    if table_policy not in (TABLE_CLIP_POLICY, *LEGACY_TABLE_POLICIES):
        raise ValueError("checkpoint table clip policy mismatch")
    if not isinstance(payload["memory_stats"], dict):
        raise ValueError("checkpoint memory stats invalid")
    if not isinstance(payload.get("memory_transaction_stats", {}), dict):
        raise ValueError("checkpoint transaction stats invalid")
    if payload.get("data_cursor") is not None \
            and not isinstance(payload["data_cursor"], dict):
        raise ValueError("checkpoint data cursor invalid")
    sparse_state = payload["sparse_optimizer"]
    if not isinstance(sparse_state, dict) \
            or not isinstance(sparse_state.get("generation", 0), int) \
            or sparse_state.get("generation", 0) < 0:
        raise ValueError("checkpoint sparse generation invalid")
    if version == CHECKPOINT_VERSION:
        if "device_rng" not in payload:
            raise ValueError("checkpoint device RNG missing")
        _validate_device_rng(payload["device_rng"])
    else:
        payload["device_rng"] = {"cuda": [], "mps": None}
        payload["device_rng_migrated"] = True
    return payload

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
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("checkpoint accumulation must be a positive integer")
    if data_cursor is not None and not isinstance(data_cursor, dict):
        raise ValueError("checkpoint data cursor must be a dict or None")
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "version": CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "base_optimizer": base_optimizer.state_dict(),
        "sparse_optimizer": sparse_optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "device_rng": _capture_device_rng(),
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
                       device=None, restore_rng=True, config=None,
                       allow_legacy_v3=False):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    _validate_checkpoint_payload(
        payload, model, config=config, allow_legacy_v3=allow_legacy_v3)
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
        random.setstate(payload["python_rng"])
        _restore_device_rng(payload.get("device_rng"))
    return {
        "step": int(payload["step"]),
        "accumulation": int(payload["accumulation"]),
        "config": payload["config"],
        "data_cursor": payload.get("data_cursor"),
        "pass_routers": int(payload.get("pass_routers", 1)),
        "objective_reduction": payload.get("objective_reduction"),
        "base_clip_policy": payload.get("base_clip_policy"),
        "table_clip_policy": payload.get("table_clip_policy"),
        "device_rng_migrated": bool(payload.get("device_rng_migrated", False)),
        "extra": payload.get("extra"),
    }


NATIVE_CHECKPOINT_VERSION = 1
NATIVE_CHECKPOINT_SCHEMA = "splot-native-checkpoint-v1"


def _native_checkpoint_payload(model, base_optimizer, *, step, config,
                               accumulation, data_cursor, extra):
    if getattr(model, "memory", None) is not None:
        raise ValueError("native checkpoint is for memory-free models")
    if type(step) is not int or step < 0:
        raise ValueError("checkpoint step must be a nonnegative integer")
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("checkpoint accumulation must be a positive integer")
    if data_cursor is not None and not isinstance(data_cursor, dict):
        raise ValueError("checkpoint data cursor must be a dict or None")
    payload = {
        "schema": NATIVE_CHECKPOINT_SCHEMA,
        "version": NATIVE_CHECKPOINT_VERSION,
        "kind": "base",
        "model": model.state_dict(),
        "base_optimizer": base_optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "device_rng": _capture_device_rng(),
        "step": step,
        "accumulation": accumulation,
        "config": config,
        "data_cursor": data_cursor,
        "pass_routers": model.pass_routers,
        "base_clip_policy": BASE_CLIP_POLICY,
    }
    if extra is not None:
        if not isinstance(extra, dict):
            raise ValueError("checkpoint extra must be a dict")
        payload["extra"] = extra
    return payload


def save_native_checkpoint(path, model, base_optimizer, *, step, config,
                           accumulation, data_cursor=None, extra=None):
    """Atomically checkpoint an I0/C0 memory-free native trainer."""
    payload = _native_checkpoint_payload(
        model, base_optimizer, step=step, config=config,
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


def load_native_checkpoint(path, model, base_optimizer, *, device=None,
                           restore_rng=True, config=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"schema", "version", "kind", "model", "base_optimizer",
                "torch_rng", "python_rng", "device_rng", "step",
                "accumulation", "config", "pass_routers"}
    if not isinstance(payload, dict) or not required <= set(payload):
        raise ValueError("invalid native checkpoint")
    if payload["schema"] != NATIVE_CHECKPOINT_SCHEMA \
            or payload["version"] != NATIVE_CHECKPOINT_VERSION \
            or payload["kind"] != "base":
        raise ValueError("unsupported native checkpoint version")
    if getattr(model, "memory", None) is not None:
        raise ValueError("native checkpoint requires a memory-free model")
    if config is not None and payload["config"] != config:
        raise ValueError("native checkpoint config mismatch")
    if payload["pass_routers"] != model.pass_routers:
        raise ValueError("native checkpoint router topology mismatch")
    if type(payload["step"]) is not int or payload["step"] < 0:
        raise ValueError("native checkpoint step invalid")
    if type(payload["accumulation"]) is not int \
            or payload["accumulation"] < 1:
        raise ValueError("native checkpoint accumulation invalid")
    if payload.get("data_cursor") is not None \
            and not isinstance(payload["data_cursor"], dict):
        raise ValueError("native checkpoint data cursor invalid")
    if payload.get("base_clip_policy", BASE_CLIP_POLICY) != BASE_CLIP_POLICY:
        raise ValueError("native checkpoint base clip policy mismatch")
    _validate_device_rng(payload["device_rng"])
    model.load_state_dict(payload["model"])
    base_optimizer.load_state_dict(payload["base_optimizer"])
    target_device = (next(model.parameters()).device
                     if device is None else torch.device(device))
    _move_optimizer_state(base_optimizer, target_device)
    if restore_rng:
        torch.set_rng_state(payload["torch_rng"])
        random.setstate(payload["python_rng"])
        _restore_device_rng(payload["device_rng"])
    return {
        "step": int(payload["step"]),
        "accumulation": int(payload["accumulation"]),
        "config": payload["config"],
        "data_cursor": payload.get("data_cursor"),
        "pass_routers": int(payload["pass_routers"]),
        "base_clip_policy": payload.get("base_clip_policy"),
        "extra": payload.get("extra"),
    }
