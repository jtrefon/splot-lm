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

import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .conditional_memory import (CompactRowGradients, SparseRowAdamW,
                                 merge_compact_row_gradients)
from .mtp import training_objective

CHECKPOINT_VERSION = 5
CHECKPOINT_SCHEMA = "splot-m0-checkpoint-v5"
LEGACY_CHECKPOINT_VERSIONS = (3, 4)
LEGACY_CHECKPOINT_SCHEMAS = ("splot-m0-checkpoint-v3",
                             "splot-m0-checkpoint-v4")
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


def _canonical(value):
    if isinstance(value, dict):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"noncanonical checkpoint value: {type(value).__name__}")


def _digest(value):
    return hashlib.sha256(
        json.dumps(_canonical(value), sort_keys=True,
                   separators=(",", ":")).encode()).hexdigest()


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

    def policy(self):
        return {
            "mode": self.mode,
            "loops": self.loops,
            "depth_weight": self.depth_weight,
            "offset_weight": self.offset_weight,
            "balance_weight": self.balance_weight,
            "accumulation": self.accumulation,
            "base_clip": self.base_clip,
            "table_clip": self.table_clip,
            "objective_reduction": OBJECTIVE_REDUCTION,
            "base_clip_policy": BASE_CLIP_POLICY,
            "table_clip_policy": TABLE_CLIP_POLICY,
        }

    def optimizer_identity(self):
        state = self.base_optimizer.state_dict()
        if "settings" in state and "partition" in state:
            partition = state["partition"]
            return {
                "kind": type(self.base_optimizer).__name__,
                "adapter_version": state.get("adapter_version"),
                "settings": _canonical(state["settings"]),
                "partition_plan_sha256": partition.get("plan_sha256"),
                "partition_inventory_numel": partition.get("inventory_numel"),
                "partition_parameter_count": partition.get("parameter_count"),
                "partition_trainable_parameter_count":
                    partition.get("trainable_parameter_count"),
                "partition_frozen_parameter_count":
                    partition.get("frozen_parameter_count"),
            }
        groups = []
        for group in state.get("param_groups", []):
            groups.append({key: _canonical(value) for key, value in group.items()
                           if key != "params"})
        return {"kind": type(self.base_optimizer).__name__,
                "param_groups": groups}

    def topology_identity(self):
        config = self.model.config
        memory = getattr(self.model, "memory", None)
        dense = asdict(config.dense)
        return {
            "model_class": type(self.model).__name__,
            "memory": memory is not None,
            "memory_config_id": (self.model.memory_addresser.config_id
                                 if memory is not None else None),
            "pass_routers": self.model.pass_routers,
            "prelude": config.prelude,
            "core": config.core,
            "coda": config.coda,
            "max_loops": config.max_loops,
            "default_loops": config.default_loops,
            "gdn_algorithm": config.gdn_algorithm,
            "dense": dense,
            "expert_intermediate": getattr(self.model, "expert_intermediate",
                                           None),
            "control_parameters": (self.model.control_parameter_count()
                                   if hasattr(self.model, "control_parameter_count")
                                   else None),
        }

    def save_checkpoint(self, path, *, step, config, data_cursor=None,
                        schedule_identity=None, extra=None):
        if self._poisoned:
            raise RuntimeError(
                f"cannot checkpoint poisoned trainer: {self._poison_reason}")
        if getattr(self.model, "memory", None) is None:
            return save_native_checkpoint(
                path, self.model, self.base_optimizer, step=step,
                config=config, accumulation=self.accumulation,
                data_cursor=data_cursor, schedule_identity=schedule_identity,
                policy=self.policy(),
                optimizer_identity=self.optimizer_identity(),
                topology=self.topology_identity(), extra=extra)
        return save_m0_checkpoint(
            path, self.model, self.base_optimizer, self.sparse_optimizer,
            step=step, config=config, accumulation=self.accumulation,
            data_cursor=data_cursor, schedule_identity=schedule_identity,
            policy=self.policy(), optimizer_identity=self.optimizer_identity(),
            topology=self.topology_identity(), extra=extra)

    def recover_from_checkpoint(self, path, *, config, expected_step,
                                expected_cursor, expected_schedule=None,
                                allow_legacy=False):
        if getattr(self.model, "memory", None) is None:
            # Preflight is mutation-free; a rejection here must not poison.
            payload = preflight_native_checkpoint(
                path, self.model, self.base_optimizer, config=config,
                expected_step=expected_step, expected_cursor=expected_cursor,
                expected_schedule=expected_schedule,
                expected_policy=self.policy(),
                expected_optimizer_identity=self.optimizer_identity(),
                expected_topology=self.topology_identity(),
                allow_legacy=allow_legacy)
            try:
                loaded = load_native_checkpoint(
                    path, self.model, self.base_optimizer, config=config,
                    expected_step=expected_step,
                    expected_cursor=expected_cursor,
                    expected_schedule=expected_schedule,
                    expected_policy=self.policy(),
                    expected_optimizer_identity=self.optimizer_identity(),
                    expected_topology=self.topology_identity(),
                    allow_legacy=allow_legacy, prevalidated=payload)
            except BaseException:
                self._poisoned = True
                self._poison_reason = "checkpoint recovery mutation failed"
                raise
        else:
            payload = preflight_m0_checkpoint(
                path, self.model, self.base_optimizer,
                self.sparse_optimizer, config=config,
                expected_step=expected_step, expected_cursor=expected_cursor,
                expected_schedule=expected_schedule,
                expected_policy=self.policy(),
                expected_optimizer_identity=self.optimizer_identity(),
                expected_topology=self.topology_identity(),
                allow_legacy=allow_legacy)
            try:
                loaded = load_m0_checkpoint(
                    path, self.model, self.base_optimizer,
                    self.sparse_optimizer, config=config,
                    expected_step=expected_step,
                    expected_cursor=expected_cursor,
                    expected_schedule=expected_schedule,
                    expected_policy=self.policy(),
                    expected_optimizer_identity=self.optimizer_identity(),
                    expected_topology=self.topology_identity(),
                    allow_legacy=allow_legacy, prevalidated=payload)
            except BaseException:
                self._poisoned = True
                self._poison_reason = "checkpoint recovery mutation failed"
                raise
        self._poisoned = False
        self._poison_reason = None
        return loaded



LEGACY_TABLE_POLICIES = ("adamw_coordinate_bound",)


def _model_device(model):
    return next(model.parameters()).device


def _capture_device_rng(model):
    device = _model_device(model)
    cuda = []
    if device.type == "cuda":
        cuda = [torch.cuda.get_rng_state(index).cpu()
                for index in range(torch.cuda.device_count())]
    mps = None
    if device.type == "mps":
        mps = torch.mps.get_rng_state().cpu()
    return {"device_type": device.type, "cuda": cuda, "mps": mps}


def _validate_byte_state(value, expected, name):
    if not torch.is_tensor(value) or value.dtype != torch.uint8:
        raise ValueError(f"{name} RNG dtype invalid")
    if tuple(value.shape) != tuple(expected.shape):
        raise ValueError(f"{name} RNG shape/size mismatch")
    if value.numel() != expected.numel():
        raise ValueError(f"{name} RNG size mismatch")
    return value.detach().cpu()


def _validate_cpu_rng(value):
    expected = torch.get_rng_state()
    value = _validate_byte_state(value, expected, "CPU")
    generator = torch.Generator()
    try:
        generator.set_state(value)
    except Exception as exc:
        raise ValueError("CPU RNG bytes invalid") from exc


def _validate_mps_rng(value):
    if not torch.backends.mps.is_available():
        raise ValueError("checkpoint has MPS RNG but MPS is unavailable")
    expected = torch.mps.get_rng_state()
    value = _validate_byte_state(value, expected, "MPS")
    snapshot = torch.mps.get_rng_state()
    try:
        torch.mps.set_rng_state(value)
        roundtrip = torch.mps.get_rng_state()
        if not torch.equal(roundtrip, value):
            raise ValueError("MPS RNG bytes invalid")
    finally:
        torch.mps.set_rng_state(snapshot)
    return value


def _validate_cuda_rng(index, value):
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise ValueError("checkpoint CUDA RNG device unavailable")
    expected = torch.cuda.get_rng_state(index)
    value = _validate_byte_state(value, expected, f"CUDA:{index}")
    try:
        generator = torch.Generator(device=torch.device("cuda", index))
        generator.set_state(value)
    except Exception as exc:
        raise ValueError("CUDA RNG bytes invalid") from exc
    return value


def _validate_device_rng(value, model):
    device = _model_device(model)
    if not isinstance(value, dict) \
            or set(value) != {"device_type", "cuda", "mps"}:
        raise ValueError("checkpoint device RNG structure invalid")
    if value["device_type"] != device.type:
        raise ValueError("checkpoint device RNG device mismatch")
    cuda = value["cuda"]
    mps = value["mps"]
    if device.type == "cuda":
        if not isinstance(cuda, list) \
                or len(cuda) != torch.cuda.device_count():
            raise ValueError("checkpoint CUDA RNG inventory mismatch")
        cuda = [_validate_cuda_rng(index, item)
                for index, item in enumerate(cuda)]
        if mps is not None:
            raise ValueError("checkpoint has unused MPS RNG")
    elif device.type == "mps":
        if cuda != []:
            raise ValueError("checkpoint has unused CUDA RNG")
        if mps is None:
            raise ValueError("checkpoint MPS RNG missing")
        mps = _validate_mps_rng(mps)
    else:
        if cuda != [] or mps is not None:
            raise ValueError("checkpoint has unused device RNG")
    return {"device_type": device.type, "cuda": cuda, "mps": mps}


def _restore_device_rng(value, model):
    value = _validate_device_rng(value, model)
    if value["device_type"] == "cuda":
        for index, state in enumerate(value["cuda"]):
            torch.cuda.set_rng_state(state, index)
    elif value["device_type"] == "mps":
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

def _policy_from_config(config, accumulation):
    training = config.get("training", {})
    return {
        "mode": training.get("mode", "A2"),
        "loops": training.get("loops", 2),
        "depth_weight": float(training.get("depth_weight", 0.25)),
        "offset_weight": float(training.get("offset_weight", 0.25)),
        "balance_weight": float(training.get("balance_weight", 0.01)),
        "accumulation": int(accumulation),
        "base_clip": 1.0,
        "table_clip": None,
        "objective_reduction": OBJECTIVE_REDUCTION,
        "base_clip_policy": BASE_CLIP_POLICY,
        "table_clip_policy": TABLE_CLIP_POLICY,
    }


def _optimizer_identity(optimizer):
    state = optimizer.state_dict()
    if "settings" in state and "partition" in state:
        partition = state["partition"]
        return {
            "kind": type(optimizer).__name__,
            "adapter_version": state.get("adapter_version"),
            "settings": _canonical(state["settings"]),
            "partition_plan_sha256": partition.get("plan_sha256"),
            "partition_inventory_numel": partition.get("inventory_numel"),
            "partition_parameter_count": partition.get("parameter_count"),
            "partition_trainable_parameter_count":
                partition.get("trainable_parameter_count"),
            "partition_frozen_parameter_count":
                partition.get("frozen_parameter_count"),
        }
    groups = []
    for group in state.get("param_groups", []):
        groups.append({key: _canonical(value) for key, value in group.items()
                       if key != "params"})
    return {"kind": type(optimizer).__name__, "param_groups": groups}


def _topology_identity(model):
    config = model.config
    memory = getattr(model, "memory", None)
    return {
        "model_class": type(model).__name__,
        "memory": memory is not None,
        "memory_config_id": (model.memory_addresser.config_id
                             if memory is not None else None),
        "pass_routers": model.pass_routers,
        "prelude": config.prelude,
        "core": config.core,
        "coda": config.coda,
        "max_loops": config.max_loops,
        "default_loops": config.default_loops,
        "gdn_algorithm": config.gdn_algorithm,
        "dense": asdict(config.dense),
        "expert_intermediate": getattr(model, "expert_intermediate", None),
        "control_parameters": (model.control_parameter_count()
                               if hasattr(model, "control_parameter_count")
                               else None),
    }


def _sparse_identity(sparse_optimizer):
    if sparse_optimizer is None:
        return {"generation": None, "transactions": None, "rows": None,
                "bytes": None}
    inventory = sparse_optimizer.inventory()
    return {"generation": int(inventory["generation"]),
            "transactions": int(inventory["transactions"]),
            "rows": int(inventory["rows"]),
            "bytes": int(inventory["bytes"])}


def _checkpoint_payload(model, base_optimizer, sparse_optimizer, *, step,
                        config, accumulation, data_cursor, schedule_identity,
                        policy, optimizer_identity, topology, extra):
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
    if schedule_identity is not None and not isinstance(schedule_identity, dict):
        raise ValueError("checkpoint schedule identity must be a dict or None")
    if policy is None:
        policy = _policy_from_config(config, accumulation)
    if optimizer_identity is None:
        optimizer_identity = _optimizer_identity(base_optimizer)
    if topology is None:
        topology = _topology_identity(model)
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "version": CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "base_optimizer": base_optimizer.state_dict(),
        "sparse_optimizer": sparse_optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "device_rng": _capture_device_rng(model),
        "step": step,
        "accumulation": accumulation,
        "config": config,
        "data_cursor": data_cursor,
        "schedule_identity": schedule_identity,
        "policy": _canonical(policy),
        "optimizer_identity": _canonical(optimizer_identity),
        "topology": _canonical(topology),
        "sparse_identity": _sparse_identity(sparse_optimizer),
        "policy_sha256": _digest(policy),
        "optimizer_identity_sha256": _digest(optimizer_identity),
        "topology_sha256": _digest(topology),
        "memory_config_id": model.memory_addresser.config_id,
        "memory_stats": model.memory_counters(),
        "memory_transaction_stats": memory.transaction_stats(),
        "pass_routers": model.pass_routers,
    }
    if extra is not None:
        if not isinstance(extra, dict):
            raise ValueError("checkpoint extra must be a dict")
        payload["extra"] = extra
    return payload

def save_m0_checkpoint(path, model, base_optimizer, sparse_optimizer, *,
                       step, config, accumulation, data_cursor=None,
                       schedule_identity=None, policy=None,
                       optimizer_identity=None, topology=None, extra=None):
    """Atomically write a strict v5 checkpoint at a committed boundary."""
    payload = _checkpoint_payload(
        model, base_optimizer, sparse_optimizer, step=step, config=config,
        accumulation=accumulation, data_cursor=data_cursor,
        schedule_identity=schedule_identity, policy=policy,
        optimizer_identity=optimizer_identity, topology=topology, extra=extra)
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


def _validate_model_state(model, saved):
    current = model.state_dict()
    if not isinstance(saved, dict) or set(saved) != set(current):
        raise ValueError("checkpoint model state keys mismatch")
    for key, expected in current.items():
        value = saved[key]
        if not torch.is_tensor(value) or tuple(value.shape) != tuple(expected.shape) \
                or value.dtype != expected.dtype:
            raise ValueError(f"checkpoint model tensor mismatch: {key}")


def _sparse_state_identity(state):
    groups = state.get("groups", {})
    rows = sum(int(value["ids"].numel()) for value in groups.values())
    bytes_ = sum(
        int(value["m"].numel()) * int(value["m"].element_size())
        + int(value["v"].numel()) * int(value["v"].element_size())
        + int(value["step"].numel()) * int(value["step"].element_size())
        for value in groups.values())
    return {"generation": int(state.get("generation", 0)),
            "transactions": int(state.get("transactions", 0)),
            "rows": rows, "bytes": bytes_}


def _validate_sparse_state(sparse_optimizer, state):
    if not isinstance(state, dict):
        raise ValueError("checkpoint sparse state invalid")
    if state.get("shape") != sparse_optimizer._shape:
        raise ValueError("checkpoint sparse shape mismatch")
    generation = state.get("generation", 0)
    if type(generation) is not int or generation < 0:
        raise ValueError("checkpoint sparse generation invalid")
    groups = state.get("groups")
    if not isinstance(groups, dict):
        raise ValueError("checkpoint sparse groups invalid")


def _preflight_m0_checkpoint(path, model, base_optimizer, sparse_optimizer, *,
                             config, expected_step=None,
                             expected_cursor=None, expected_schedule=None,
                             expected_policy=None,
                             expected_optimizer_identity=None,
                             expected_topology=None, allow_legacy=False):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {"schema", "version", "model", "base_optimizer",
                "sparse_optimizer", "torch_rng", "python_rng", "step",
                "accumulation", "config", "memory_config_id", "memory_stats"}
    if not isinstance(payload, dict) or not required <= set(payload):
        raise ValueError("invalid M0 checkpoint")
    version = payload["version"]
    schema = payload["schema"]
    legacy = version in LEGACY_CHECKPOINT_VERSIONS \
        and schema in LEGACY_CHECKPOINT_SCHEMAS
    if legacy:
        if not allow_legacy:
            raise ValueError(
                "legacy checkpoint requires explicit trusted migration")
    elif version != CHECKPOINT_VERSION or schema != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported M0 checkpoint version")
    if type(payload["step"]) is not int or payload["step"] < 0:
        raise ValueError("checkpoint step invalid")
    if type(payload["accumulation"]) is not int or payload["accumulation"] < 1:
        raise ValueError("checkpoint accumulation invalid")
    if config is not None and payload["config"] != config:
        raise ValueError("checkpoint config mismatch")
    if payload["memory_config_id"] != model.memory_addresser.config_id:
        raise ValueError("M0 checkpoint memory config mismatch")
    if payload.get("pass_routers", 1) != model.pass_routers:
        raise ValueError("M0 checkpoint pass-router topology mismatch")
    if expected_step is not None and payload["step"] != expected_step:
        raise ValueError("checkpoint step/cursor mismatch")
    if expected_cursor is not None \
            and payload.get("data_cursor") != expected_cursor:
        raise ValueError("checkpoint data cursor mismatch")
    if expected_schedule is not None \
            and payload.get("schedule_identity") != expected_schedule:
        raise ValueError("checkpoint schedule identity mismatch")
    _validate_cpu_rng(payload["torch_rng"])
    _validate_model_state(model, payload["model"])
    _validate_sparse_state(sparse_optimizer, payload["sparse_optimizer"])
    if not isinstance(payload["memory_stats"], dict):
        raise ValueError("checkpoint memory stats invalid")
    if not isinstance(payload.get("memory_transaction_stats", {}), dict):
        raise ValueError("checkpoint transaction stats invalid")
    if payload.get("data_cursor") is not None \
            and not isinstance(payload["data_cursor"], dict):
        raise ValueError("checkpoint data cursor invalid")
    if not legacy:
        for key in ("policy", "optimizer_identity", "topology",
                    "sparse_identity", "device_rng", "policy_sha256",
                    "optimizer_identity_sha256", "topology_sha256"):
            if key not in payload:
                raise ValueError(f"checkpoint strict field missing: {key}")
        if _digest(payload["policy"]) != payload["policy_sha256"]:
            raise ValueError("checkpoint policy digest mismatch")
        if _digest(payload["optimizer_identity"]) \
                != payload["optimizer_identity_sha256"]:
            raise ValueError("checkpoint optimizer identity digest mismatch")
        if _digest(payload["topology"]) != payload["topology_sha256"]:
            raise ValueError("checkpoint topology digest mismatch")
        if expected_policy is not None \
                and payload["policy"] != _canonical(expected_policy):
            raise ValueError("checkpoint trainer policy mismatch")
        if expected_optimizer_identity is not None \
                and payload["optimizer_identity"] \
                != _canonical(expected_optimizer_identity):
            raise ValueError("checkpoint optimizer identity mismatch")
        if expected_topology is not None \
                and payload["topology"] != _canonical(expected_topology):
            raise ValueError("checkpoint topology mismatch")
        saved_sparse = _sparse_state_identity(payload["sparse_optimizer"])
        if payload["sparse_identity"] != saved_sparse:
            raise ValueError("checkpoint sparse identity inconsistent")
        current_sparse = _sparse_identity(sparse_optimizer)
        for key in ("generation", "transactions"):
            if current_sparse[key] is not None \
                    and current_sparse[key] > payload["sparse_identity"][key]:
                raise ValueError("checkpoint sparse generation regressed")
        _validate_device_rng(payload["device_rng"], model)
        payload["_identity_exact"] = True
        payload["_migrated"] = False
    else:
        payload["_identity_exact"] = False
        payload["_migrated"] = True
        payload["migration"] = (
            f"unqualified legacy v{version} migration: policy/optimizer/"
            "topology/device RNG completeness not claimed")
    return payload


def preflight_m0_checkpoint(path, model, base_optimizer, sparse_optimizer, *,
                            config, expected_step=None, expected_cursor=None,
                            expected_schedule=None, expected_policy=None,
                            expected_optimizer_identity=None,
                            expected_topology=None, allow_legacy=False):
    return _preflight_m0_checkpoint(
        path, model, base_optimizer, sparse_optimizer, config=config,
        expected_step=expected_step, expected_cursor=expected_cursor,
        expected_schedule=expected_schedule, expected_policy=expected_policy,
        expected_optimizer_identity=expected_optimizer_identity,
        expected_topology=expected_topology, allow_legacy=allow_legacy)


def load_m0_checkpoint(path, model, base_optimizer, sparse_optimizer, *,
                       device=None, restore_rng=True, config=None,
                       expected_step=None, expected_cursor=None,
                       expected_schedule=None, expected_policy=None,
                       expected_optimizer_identity=None,
                       expected_topology=None, allow_legacy=False,
                       prevalidated=None):
    payload = prevalidated if prevalidated is not None else _preflight_m0_checkpoint(
        path, model, base_optimizer, sparse_optimizer, config=config,
        expected_step=expected_step, expected_cursor=expected_cursor,
        expected_schedule=expected_schedule, expected_policy=expected_policy,
        expected_optimizer_identity=expected_optimizer_identity,
        expected_topology=expected_topology, allow_legacy=allow_legacy)
    if not payload.get("_identity_exact", False):
        # Legacy recovery may only proceed after explicit opt-in; it is never
        # reported as exact identity.
        if not allow_legacy:
            raise ValueError("unqualified legacy recovery rejected")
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
        if payload.get("_identity_exact", False):
            _restore_device_rng(payload["device_rng"], model)
    return {
        "step": int(payload["step"]),
        "accumulation": int(payload["accumulation"]),
        "config": payload["config"],
        "data_cursor": payload.get("data_cursor"),
        "schedule_identity": payload.get("schedule_identity"),
        "pass_routers": int(payload.get("pass_routers", 1)),
        "policy": payload.get("policy"),
        "optimizer_identity": payload.get("optimizer_identity"),
        "topology": payload.get("topology"),
        "sparse_identity": payload.get("sparse_identity"),
        "device_rng_migrated": bool(payload.get("_migrated", False)),
        "identity_exact": bool(payload.get("_identity_exact", False)),
        "migration": payload.get("migration"),
        "extra": payload.get("extra"),
    }

NATIVE_CHECKPOINT_VERSION = 2
NATIVE_CHECKPOINT_SCHEMA = "splot-native-checkpoint-v2"
NATIVE_LEGACY_SCHEMA = "splot-native-checkpoint-v1"


def _native_checkpoint_payload(model, base_optimizer, *, step, config,
                               accumulation, data_cursor, schedule_identity,
                               policy, optimizer_identity, topology, extra):
    if getattr(model, "memory", None) is not None:
        raise ValueError("native checkpoint is for memory-free models")
    if type(step) is not int or step < 0:
        raise ValueError("checkpoint step must be a nonnegative integer")
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("checkpoint accumulation must be a positive integer")
    if data_cursor is not None and not isinstance(data_cursor, dict):
        raise ValueError("checkpoint data cursor must be a dict or None")
    if schedule_identity is not None and not isinstance(schedule_identity, dict):
        raise ValueError("checkpoint schedule identity must be a dict or None")
    if policy is None:
        policy = _policy_from_config(config, accumulation)
    if optimizer_identity is None:
        optimizer_identity = _optimizer_identity(base_optimizer)
    if topology is None:
        topology = _topology_identity(model)
    payload = {
        "schema": NATIVE_CHECKPOINT_SCHEMA,
        "version": NATIVE_CHECKPOINT_VERSION,
        "kind": "base",
        "model": model.state_dict(),
        "base_optimizer": base_optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "device_rng": _capture_device_rng(model),
        "step": step,
        "accumulation": accumulation,
        "config": config,
        "data_cursor": data_cursor,
        "schedule_identity": schedule_identity,
        "policy": _canonical(policy),
        "optimizer_identity": _canonical(optimizer_identity),
        "topology": _canonical(topology),
        "policy_sha256": _digest(policy),
        "optimizer_identity_sha256": _digest(optimizer_identity),
        "topology_sha256": _digest(topology),
        "pass_routers": model.pass_routers,
    }
    if extra is not None:
        if not isinstance(extra, dict):
            raise ValueError("checkpoint extra must be a dict")
        payload["extra"] = extra
    return payload


def save_native_checkpoint(path, model, base_optimizer, *, step, config,
                           accumulation, data_cursor=None,
                           schedule_identity=None, policy=None,
                           optimizer_identity=None, topology=None, extra=None):
    """Atomically checkpoint a strict native I0/C0 trainer."""
    payload = _native_checkpoint_payload(
        model, base_optimizer, step=step, config=config,
        accumulation=accumulation, data_cursor=data_cursor,
        schedule_identity=schedule_identity, policy=policy,
        optimizer_identity=optimizer_identity, topology=topology, extra=extra)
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


def _preflight_native_checkpoint(path, model, base_optimizer, *, config,
                                 expected_step=None, expected_cursor=None,
                                 expected_schedule=None, expected_policy=None,
                                 expected_optimizer_identity=None,
                                 expected_topology=None, allow_legacy=False):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {"schema", "version", "kind", "model", "base_optimizer",
                "torch_rng", "python_rng", "step", "accumulation", "config",
                "pass_routers"}
    if not isinstance(payload, dict) or not required <= set(payload):
        raise ValueError("invalid native checkpoint")
    legacy = payload["schema"] == NATIVE_LEGACY_SCHEMA \
        and payload["version"] == 1
    if legacy:
        if not allow_legacy:
            raise ValueError(
                "legacy native checkpoint requires explicit migration")
    elif payload["schema"] != NATIVE_CHECKPOINT_SCHEMA \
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
    if expected_step is not None and payload["step"] != expected_step:
        raise ValueError("native checkpoint step/cursor mismatch")
    if expected_cursor is not None \
            and payload.get("data_cursor") != expected_cursor:
        raise ValueError("native checkpoint data cursor mismatch")
    if expected_schedule is not None \
            and payload.get("schedule_identity") != expected_schedule:
        raise ValueError("native checkpoint schedule identity mismatch")
    if payload.get("data_cursor") is not None \
            and not isinstance(payload["data_cursor"], dict):
        raise ValueError("native checkpoint data cursor invalid")
    _validate_cpu_rng(payload["torch_rng"])
    _validate_model_state(model, payload["model"])
    if not legacy:
        for key in ("policy", "optimizer_identity", "topology",
                    "device_rng", "policy_sha256",
                    "optimizer_identity_sha256", "topology_sha256"):
            if key not in payload:
                raise ValueError(f"native checkpoint strict field missing: {key}")
        if _digest(payload["policy"]) != payload["policy_sha256"]:
            raise ValueError("native checkpoint policy digest mismatch")
        if _digest(payload["optimizer_identity"]) \
                != payload["optimizer_identity_sha256"]:
            raise ValueError("native optimizer identity digest mismatch")
        if _digest(payload["topology"]) != payload["topology_sha256"]:
            raise ValueError("native topology digest mismatch")
        if expected_policy is not None \
                and payload["policy"] != _canonical(expected_policy):
            raise ValueError("native trainer policy mismatch")
        if expected_optimizer_identity is not None \
                and payload["optimizer_identity"] \
                != _canonical(expected_optimizer_identity):
            raise ValueError("native optimizer identity mismatch")
        if expected_topology is not None \
                and payload["topology"] != _canonical(expected_topology):
            raise ValueError("native topology mismatch")
        _validate_device_rng(payload["device_rng"], model)
        payload["_identity_exact"] = True
        payload["_migrated"] = False
    else:
        payload["_identity_exact"] = False
        payload["_migrated"] = True
        payload["migration"] = (
            "unqualified legacy native v1 migration: policy/optimizer/"
            "topology/device RNG completeness not claimed")
    return payload


def preflight_native_checkpoint(path, model, base_optimizer, *, config,
                                expected_step=None, expected_cursor=None,
                                expected_schedule=None, expected_policy=None,
                                expected_optimizer_identity=None,
                                expected_topology=None, allow_legacy=False):
    return _preflight_native_checkpoint(
        path, model, base_optimizer, config=config,
        expected_step=expected_step, expected_cursor=expected_cursor,
        expected_schedule=expected_schedule, expected_policy=expected_policy,
        expected_optimizer_identity=expected_optimizer_identity,
        expected_topology=expected_topology, allow_legacy=allow_legacy)


def load_native_checkpoint(path, model, base_optimizer, *, device=None,
                           restore_rng=True, config=None,
                           expected_step=None, expected_cursor=None,
                           expected_schedule=None, expected_policy=None,
                           expected_optimizer_identity=None,
                           expected_topology=None, allow_legacy=False,
                           prevalidated=None):
    payload = prevalidated if prevalidated is not None else _preflight_native_checkpoint(
        path, model, base_optimizer, config=config,
        expected_step=expected_step, expected_cursor=expected_cursor,
        expected_schedule=expected_schedule, expected_policy=expected_policy,
        expected_optimizer_identity=expected_optimizer_identity,
        expected_topology=expected_topology, allow_legacy=allow_legacy)
    if not payload.get("_identity_exact", False) and not allow_legacy:
        raise ValueError("unqualified legacy recovery rejected")
    model.load_state_dict(payload["model"])
    base_optimizer.load_state_dict(payload["base_optimizer"])
    target_device = (next(model.parameters()).device
                     if device is None else torch.device(device))
    _move_optimizer_state(base_optimizer, target_device)
    if restore_rng:
        torch.set_rng_state(payload["torch_rng"])
        random.setstate(payload["python_rng"])
        if payload.get("_identity_exact", False):
            _restore_device_rng(payload["device_rng"], model)
    return {
        "step": int(payload["step"]),
        "accumulation": int(payload["accumulation"]),
        "config": payload["config"],
        "data_cursor": payload.get("data_cursor"),
        "schedule_identity": payload.get("schedule_identity"),
        "pass_routers": int(payload["pass_routers"]),
        "policy": payload.get("policy"),
        "optimizer_identity": payload.get("optimizer_identity"),
        "topology": payload.get("topology"),
        "device_rng_migrated": bool(payload.get("_migrated", False)),
        "identity_exact": bool(payload.get("_identity_exact", False)),
        "migration": payload.get("migration"),
        "extra": payload.get("extra"),
    }
