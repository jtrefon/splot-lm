"""T0095 shared constants, model construction, checkpoints and identity."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0092_common as base

SEED = 42
SEQUENCE_LENGTH = 512
BATCH_BLOCKS = 8
ACCUM_STEPS = 4
CLIP = 1.0
TARGET_CONTENT_TOKENS = 2_000_000_000
MILESTONES = (100_000_000, 250_000_000, 500_000_000,
              1_000_000_000, 1_500_000_000, 2_000_000_000)
CHECKPOINT_SCHEMA = "splot-t0095-checkpoint-v1"
RUN_SCHEMA = "splot-t0095-run-v1"


class T0095Error(RuntimeError):
    pass


def load(path):
    return base.load(path)


def write(path, value):
    base.write(path, value)


def canonical(value):
    return base.canonical(value)


def sha(value):
    return base.sha(value)


def sha_file(path):
    return base.sha_file(path)


def config_sha(config):
    return base.config_sha(config)


def load_config(path):
    config = base.load_config(path)
    training = config["training"]
    if training.get("precision") != "fp32":
        raise T0095Error("T0095 retains FP32")
    if training.get("mode") != "A2" or training.get("loops") != 2:
        raise T0095Error("T0095 requires native A2 loops2")
    if config.get("model_family") != "splot":
        raise T0095Error("T0095 requires SPLOT")
    schedule = training.get("lr_schedule")
    if not isinstance(schedule, dict):
        raise T0095Error("LR schedule is missing")
    if schedule.get("kind") != "warmup_cosine":
        raise T0095Error("unexpected LR schedule")
    if schedule.get("warmup_updates") != 2_000:
        raise T0095Error("unexpected warmup")
    if schedule.get("min_fraction") != 0.1:
        raise T0095Error("unexpected minimum LR fraction")
    return config


def build_model(config, device):
    return base.build_model(config, device)


def build_optimizer_and_objective(model, config):
    return base.build_optimizer_and_objective(model, config)


def collate(blocks, device):
    return base.collate(blocks, device)


def configure_cuda(device, allocator_fraction):
    return base.configure_cuda(device, allocator_fraction)


def sync(device):
    return base.sync(device)


def finite_model_optimizer(model, optimizer, stage):
    return base.finite_model_optimizer(model, optimizer, stage)


def count_parameters(model):
    return base.count_parameters(model)


def optimizer_digest(optimizer):
    return base.optimizer_digest(optimizer)


def rng_digest(state):
    return base.rng_digest(state)


def model_inventory(model, optimizer):
    return base.model_inventory(model, optimizer)


def append_jsonl(path, row, *, sync_now=False):
    return base.append_jsonl(path, row, sync_now=sync_now)


def read_jsonl(path):
    return base.read_jsonl(path)


def learning_rate(config):
    return base.learning_rate(config)


def lr_factor(update_index, total_updates, config):
    schedule = config["training"]["lr_schedule"]
    warmup = int(schedule["warmup_updates"])
    minimum = float(schedule["min_fraction"])
    if update_index < warmup:
        return (update_index + 1) / warmup
    span = max(1, total_updates - warmup)
    progress = min(1.0, (update_index - warmup) / span)
    return minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * progress))


def apply_learning_rate(optimizer, base_lr, factor):
    for group in optimizer.param_groups:
        group["lr"] = base_lr * factor


def checkpoint_payload(*, config, schedule, update_index, cursor, history,
                       model, optimizer, extra=None):
    state = base.checkpoint_payload(
        arm="I0", config=config, schedule=schedule,
        update_index=update_index, cursor=cursor, history=history,
        model=model, optimizer=optimizer)
    state["schema"] = CHECKPOINT_SCHEMA
    state["training_data"] = "pinned_t0095_compact_schedule"
    if extra:
        state.update(extra)
    return state


def atomic_save(path, state):
    return base.atomic_save(path, state)


def atomic_load(path):
    return base.atomic_load(path)


def restore_checkpoint(path, *, model, optimizer, config, schedule):
    state = atomic_load(path)
    if not isinstance(state, dict) or state.get("schema") != CHECKPOINT_SCHEMA:
        raise T0095Error("checkpoint schema mismatch")
    if state.get("config_sha256") != config_sha(config):
        raise T0095Error("checkpoint config mismatch")
    if state.get("schedule_identity") != schedule.identity:
        raise T0095Error("checkpoint schedule identity mismatch")
    if state.get("real_corpus_update") is not True:
        raise T0095Error("checkpoint is not a real-corpus update")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    base.restore_rng(state["rng"])
    return state


def parameter_digest(model):
    return base.parameter_digest(model)


def snapshot_rng(device):
    return base.snapshot_rng(device)


def seed_all(seed):
    return base.seed_all(seed)
