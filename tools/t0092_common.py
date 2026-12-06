"""T0092 shared constants, model construction, checkpoints and schedules.

Task-owned wrapper around the existing SPLOT model, optimizer and ordered
schedule.  It does not change baseline defaults, corpus data or tokenizer.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0087_schedule5 as schedule_lib
from experiment import (assert_post_update_finite, parameter_digest,
                        restore_rng, seed_all, snapshot_rng)
from optimizers import build_optimizer, optimizer_state_inventory
from pretraining_stream import IGNORE
from splot import DenseConfig, DenseLM, RecurrentConfig, SPLOTLM

MANIFEST = "e6cd87a55c911678743074c5ae7a8a5d39e95da1f3af0e001a5435acd56af18c"
PLAN = "ed1067f10f5bfdc75fe5a141b74ef4ec6e247e5caf96dfb90e4487b0bca35b31"
ORDERED = "d2c3da0cf0c46247f85297717cd69b4534457ecef6e284809426d26d4023e169"
TOKENIZER = "4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc"
MASK = "a99b1390ead790cce8eb95ef4fd7ad38636439fd4c453cbdc7bd5df96599a798"
SEED = 42
SEQUENCE_LENGTH = 512
BATCH_BLOCKS = 8
ACCUM_STEPS = 4
CLIP = 1.0
ARMS = ("S", "D", "R")
MILESTONES = (25_000_000, 50_000_000, 100_000_000)
SCHEMA = "splot-t0092-run-v1"
CHECKPOINT_SCHEMA = "splot-t0092-checkpoint-v1"


class T0092Error(RuntimeError):
    pass


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_sha(config):
    return sha(config)


def load_config(path):
    value = load(path)
    training = value.get("training")
    if not isinstance(training, dict):
        raise T0092Error("config training block missing")
    if training.get("precision") != "fp32":
        raise T0092Error("T0092 retains FP32")
    if training.get("data") != "pretraining-stream-v4":
        raise T0092Error("T0092 requires the frozen v4 stream")
    if value.get("model_family") == "dense-ntp":
        if training.get("mode") != "A0" or training.get("loops") != 1:
            raise T0092Error("dense arm requires A0/loops1")
        if value.get("pass_routers", 1) != 1:
            raise T0092Error("dense arm cannot use pass routers")
    else:
        if training.get("mode") != "A2" or training.get("loops") != 2:
            raise T0092Error("SPLOT arms require A2/loops2")
        pass_routers = value.get("pass_routers", 1)
        if pass_routers not in (1, 2):
            raise T0092Error("pass_routers must be 1 or 2")
    return value


def build_model(config, device):
    dense = DenseConfig(**config["dense"])
    family = config.get("model_family", "splot")
    if family == "dense-ntp":
        model = DenseLM(dense)
    elif family == "splot":
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        model = SPLOTLM(recurrence,
                        expert_intermediate=config.get("expert_intermediate"),
                        pass_routers=config.get("pass_routers", 1))
    else:
        raise T0092Error(f"unsupported model family: {family}")
    return model.to(device), family, dense


def build_optimizer_and_objective(model, config):
    optimizer, policy = build_optimizer(model, config["training"])
    training = config["training"]
    if config.get("model_family") == "dense-ntp":
        objective = t50.dense_ntp_objective
    else:
        from splot.mtp import training_objective

        def objective(model, inputs, labels):
            return training_objective(
                model, inputs, labels, mode=training["mode"],
                loops=training["loops"],
                depth_weight=training["depth_weight"],
                offset_weight=training["offset_weight"],
                balance_weight=training["balance_weight"])
    return optimizer, policy, objective


def collate(blocks, device):
    return t50.collate(blocks, device)


def make_schedule(stream, plan, *, batch_blocks=BATCH_BLOCKS,
                  accum_steps=ACCUM_STEPS, max_blocks=None):
    root = getattr(stream, "root", stream)
    return schedule_lib.OrderedSchedule(
        root, MANIFEST, plan, batch_blocks=batch_blocks,
        accum_steps=accum_steps, max_blocks=max_blocks)


@dataclass(frozen=True)
class UpdateWindow:
    actual_batches: tuple
    padding_batches: int
    cursor: dict


def iter_updates(schedule, start_plan_index=0):
    """Lazy accumulation grouping; never materializes the full 200k schedule."""
    if not hasattr(schedule, "iter_batches"):
        for window in schedule.iter_accumulation(start_plan_index):
            yield UpdateWindow(tuple(window.actual_batches),
                               window.padding_batches, window.cursor)
        return
    group = []
    for batch in schedule.iter_batches(start_plan_index):
        group.append(batch)
        if len(group) == schedule.accum_steps:
            yield UpdateWindow(tuple(group), 0, group[-1].cursor)
            group = []
    if group:
        yield UpdateWindow(tuple(group),
                           schedule.accum_steps - len(group),
                           group[-1].cursor)


def configure_cuda(device, allocator_fraction):
    if torch.device(device).type != "cuda":
        return
    if not torch.cuda.is_available():
        raise T0092Error("CUDA is unavailable")
    if not 0.05 <= allocator_fraction <= 1.0:
        raise T0092Error("allocator fraction out of range")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(
        allocator_fraction, torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats(device)


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def rng_digest(state):
    return t52.rng_digest(state)


def state_digest(value):
    return t52.state_digest(value)


def optimizer_digest(optimizer):
    return state_digest(optimizer.state_dict())


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)
    return {"bytes": path.stat().st_size, "sha256": sha_file(path)}


def atomic_load(path):
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def checkpoint_payload(*, arm, config, schedule, update_index, cursor,
                       history, model, optimizer, extra=None):
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "arm": arm,
        "config_sha256": config_sha(config),
        "schedule_identity": schedule.identity,
        "update_index": int(update_index),
        "cursor": cursor,
        "history": list(history),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": snapshot_rng(next(model.parameters()).device),
        "model_digest": parameter_digest(model),
        "optimizer_digest": optimizer_digest(optimizer),
        "real_corpus_update": True,
        "training_data": "pinned_ordered_schedule",
        "test_blocks_read": False,
    }
    if extra:
        payload.update(extra)
    return payload


def restore_checkpoint(path, *, model, optimizer, config, schedule, arm):
    state = atomic_load(path)
    if not isinstance(state, dict) or state.get("schema") != CHECKPOINT_SCHEMA:
        raise T0092Error("checkpoint schema mismatch")
    if state.get("arm") != arm:
        raise T0092Error("checkpoint arm mismatch")
    if state.get("config_sha256") != config_sha(config):
        raise T0092Error("checkpoint config mismatch")
    if state.get("schedule_identity") != schedule.identity:
        raise T0092Error("checkpoint schedule identity mismatch")
    if state.get("real_corpus_update") is not True:
        raise T0092Error("checkpoint is not a real-corpus update")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"])
    return state


def append_jsonl(path, row, *, sync_now=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = canonical(row) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        if sync_now:
            handle.flush()
            os.fsync(handle.fileno())


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines() if line.strip()]


def content_targets(block):
    """Selected content positions and target byte lengths for evaluation."""
    positions = []
    byte_count = 0
    for position, selected in enumerate(block.get("content_mask", ())):
        if selected and position + 1 < SEQUENCE_LENGTH:
            positions.append(position)
            byte_count += int(block["token_byte_lengths"][position + 1])
    return positions, byte_count


def eos_positions(block):
    result = []
    for position, selected in enumerate(block.get("eos_mask", ())):
        if selected and position < SEQUENCE_LENGTH:
            result.append(position)
    return result


def finite_model_optimizer(model, optimizer, stage):
    assert_post_update_finite(model, optimizer, stage)


def count_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def count_trainable(model):
    return int(sum(parameter.numel() for parameter in model.parameters()
                   if parameter.requires_grad))


def model_inventory(model, optimizer):
    return {
        "parameters": count_parameters(model),
        "trainable": count_trainable(model),
        "optimizer": optimizer_state_inventory(optimizer),
    }


def learning_rate(config):
    optimizer = config["training"].get("optimizer", {})
    if isinstance(optimizer, dict):
        block = optimizer.get("muon") or optimizer.get("adamw") or {}
        return float(block.get("lr", config["training"].get("lr", 0.0)))
    return float(config["training"].get("lr", 0.0))


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
