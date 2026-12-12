#!/usr/bin/env python3
"""T0099 actual Nano R2 native-A2 I0 V16k trainer.

The trainer is a local research instrument, not a release model.  It freezes the
model geometry, optimizer/LR policy, seeds, tokenizer, corpus and schedule
before the first update, trains through the reviewed progressive curriculum and
writes atomic T0092 checkpoints with T0097 admission metadata.

Execution backend is chosen by measured qualification: MPS with the verified
exact grouped expert dispatch, or CPU.  Attention-block activation
checkpointing is an explicit opt-in exact recomputation used only where the
measured envelope requires it (T4096).

No checkpoint tensors, raw text or tokens are written into the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("SPLOT_MOE_GROUPED_DISPATCH", "0")
os.environ.setdefault("SPLOT_MOE_DENSE_DISPATCH", "1")
os.environ.setdefault("SPLOT_GDN_EXACT_OPT", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0092_common as t92  # noqa: E402
import t0096_checkpoint as t96  # noqa: E402
import t0097_checkpoint as cp  # noqa: E402
import t0099_pack as pack  # noqa: E402
from experiment import (assert_post_update_finite, parameter_digest,  # noqa: E402
                        restore_rng, seed_all, snapshot_rng)
from splot.dense import DenseConfig  # noqa: E402
from splot.recurrent import RecurrentConfig  # noqa: E402
from splot.sparse import SPLOTLM  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "experiments" / \
    "splot-t0099-nano-r2-i0-v16k.json"
MODEL_SEED = 42
PEAK_LR = 0.003
WARMUP_TOKENS = 5_000_000
FINAL_LR_FRACTION = 0.1
CLIP = 1.0
ARM = "T0099-I0"
CHECKPOINT_EVERY = 1_000_000


def checkpoint_interval(length):
    """Recovery interval sized to the measured per-length footprint."""
    return 1_000_000 if int(length) <= 512 else 250_000
MILESTONES = (100_000_000, 250_000_000, 500_000_000, 750_000_000,
              1_000_000_000)
CHECKPOINT_POLICY = {512: "none", 1024: "none", 2048: "full",
                     4096: "full"}
GEOMETRY = {512: (1, 16), 1024: (1, 16), 2048: (1, 16), 4096: (1, 16)}
LR_POLICY = {
    "schema": "splot-T0099-lr-policy-v1",
    "peak_lr": PEAK_LR,
    "warmup_content_tokens": WARMUP_TOKENS,
    "final_fraction": FINAL_LR_FRACTION,
    "schedule": "linear_warmup_then_cosine",
    "total_content_tokens": 1_000_000_000,
}
RESULT_SCHEMA = "splot-T0099-train-result-v1"
SHAPE_SCHEMA = "splot-T0099-shape-qualification-v1"
PREFLIGHT_SCHEMA = "splot-T0099-preflight-v1"


class TrainError(RuntimeError):
    pass


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path, row, *, sync_now=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n")
        if sync_now:
            handle.flush()
            os.fsync(handle.fileno())


def rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def device_memory(device):
    if str(device).startswith("mps") and torch.backends.mps.is_available():
        return {"current_allocated": int(torch.mps.current_allocated_memory()),
                "driver_allocated": int(torch.mps.driver_allocated_memory())}
    return {}


def sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()


# ---------------------------------------------------------------------------
# Model construction and exact activation checkpointing


class CheckpointedSPLOTLM(SPLOTLM):
    """SPLOTLM with opt-in exact attention-block recomputation.

    Only the three attention-bearing block families are recomputed (prelude,
    coda and the gated-attention core block).  The GDN core blocks and all
    expert MLPs keep their normal autograd graph.  The wrapper adds no
    parameters and is a no-op until ``activation_checkpointing`` is enabled.
    """

    def __init__(self, config, *, expert_intermediate=None, pass_routers=1):
        super().__init__(config, expert_intermediate=expert_intermediate,
                         pass_routers=pass_routers)
        self.activation_checkpointing = False
        self.activation_checkpointing_mode = "none"

    def _block_forward(self, block, x, positions, plans, previous, gamma,
                       valid, key):
        if key[0] != "C":
            y, state = block.attn(block.n1(x), positions, plans, previous)
            x = x + gamma * y
            u = block.n2(x)
            return x + gamma * block.down(
                F.silu(block.gate(u)) * block.up(u)), state, None
        y, state = block.attn(block.n1(x), positions, plans, previous)
        x = x + gamma * y
        y, route = block.moe(block.n2(x), valid,
                             pass_id=key[1] if self.pass_routers == 2 else 1)
        return x + gamma * y, state, route

    def _apply_block(self, block, x, positions, plans, previous, gamma, valid,
                     key):
        mode = getattr(self, "activation_checkpointing_mode", "none")
        if mode == "none":
            return super()._apply_block(block, x, positions, plans, previous,
                                        gamma, valid, key)
        if mode == "selective":
            selective = key[0] in ("P", "Q") or (
                key[0] == "C" and key[2] == 3)
            if not selective:
                return super()._apply_block(block, x, positions, plans,
                                            previous, gamma, valid, key)

        def fn(inp):
            return self._block_forward(block, inp, positions, plans, previous,
                                       gamma, valid, key)

        return checkpoint(fn, x, use_reentrant=False,
                          preserve_rng_state=False)


def build_model(config, device, *, activation_checkpointing="none"):
    seed_all(int(config["training"]["seed"]))
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    model = CheckpointedSPLOTLM(
        recurrence,
        expert_intermediate=config.get("expert_intermediate"),
        pass_routers=config.get("pass_routers", 1))
    mode = ("selective" if activation_checkpointing is True
            else "none" if activation_checkpointing is False
            else str(activation_checkpointing))
    if mode not in ("none", "selective", "full"):
        raise TrainError(f"unknown activation checkpointing mode: {mode}")
    model.activation_checkpointing_mode = mode
    model.activation_checkpointing = mode != "none"
    return model.to(device), "splot", dense


def stage_config(stage):
    """Frozen per-stage training configuration (full config identity)."""
    config = read_json(CONFIG_PATH)
    length = int(stage["length"])
    if length not in GEOMETRY:
        raise TrainError(f"unsupported stage length: {length}")
    micro, _accum = GEOMETRY[length]
    config["training"]["sequence_length"] = length
    config["training"]["batch_size"] = micro
    config["training"]["checkpoint_interval"] = 1
    return config


def schedule_identity(schedule, stage_index):
    stage = schedule["stages"][stage_index]
    return {
        "plan_sha256": schedule["plan_sha256"],
        "stage_index": stage_index,
        "stage": {key: stage[key] for key in
                  ("stage_index", "length", "seed",
                   "target_content_tokens", "content_tokens", "windows")},
        "position_policy": pack.POSITION_POLICY,
        "label_policy": pack.LABEL_POLICY,
        "lr_policy_sha256": digest(LR_POLICY),
    }


def zero_cursor(schedule, stage_index):
    state = {
        "plan_sha256": schedule["plan_sha256"],
        "stage_index": stage_index,
        "doc_position": 0,
        "offset": 0,
        "window_index": 0,
        "consumed_content_tokens": 0,
    }
    state["cursor_sha256"] = digest(state)
    return state


def cursor_after(schedule, stage_index, cursor, store, order_index, last,
                 window_delta, token_delta):
    entry = store.entries[last.doc_id]
    end = last.source_offset + last.target_tokens
    if end >= entry["tokens"]:
        doc_position = order_index[last.doc_id] + 1
        offset = 0
    else:
        doc_position = order_index[last.doc_id]
        offset = end
    state = {
        "plan_sha256": schedule["plan_sha256"],
        "stage_index": stage_index,
        "doc_position": doc_position,
        "offset": offset,
        "window_index": cursor["window_index"] + window_delta,
        "consumed_content_tokens":
            cursor["consumed_content_tokens"] + token_delta,
    }
    state["cursor_sha256"] = digest(state)
    return state


# ---------------------------------------------------------------------------
# Learning-rate policy


def lr_at(committed, *, total=1_000_000_000, peak=PEAK_LR,
          warmup=WARMUP_TOKENS, final_fraction=FINAL_LR_FRACTION):
    committed = max(0, int(committed))
    if committed < warmup:
        return peak * (committed + 1) / max(1, warmup)
    progress = min(1.0, (committed - warmup) / max(1, total - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak * (final_fraction + (1.0 - final_fraction) * cosine)


def set_lr(optimizer, value):
    for group in optimizer.muon.param_groups + optimizer.adamw.param_groups:
        group["lr"] = float(value)


# ---------------------------------------------------------------------------
# Checkpoints


def checkpoint_path(root: Path, cumulative: int, *, tag=None) -> Path:
    name = f"t0099-{int(cumulative):010d}"
    if tag:
        name += "-" + tag
    return Path(root) / "checkpoints" / (name + ".pt")


def prune_periodic_checkpoints(directory, keep=2):
    """Keep the newest recovery checkpoints; milestones/stages are preserved."""
    import re
    pattern = re.compile(r"^t0099-[0-9]{10}\.pt$")
    files = sorted(path for path in Path(directory).glob("t0099-*.pt")
                   if pattern.match(path.name))
    for path in files[:-keep]:
        sidecar = path.with_suffix(".json")
        path.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)


def save_checkpoint(path, *, model, optimizer, config, schedule, stage_index,
                    cursor, update_index, cumulative, history, device,
                    activation_checkpointing, extra=None):
    identity = schedule_identity(schedule, stage_index)
    payload = t92.checkpoint_payload(
        arm=ARM, config=config,
        schedule=types.SimpleNamespace(identity=identity),
        update_index=update_index, cursor=cursor,
        history=list(history)[-20:], model=model, optimizer=optimizer,
        extra={
            "config": config,
            "stage_index": stage_index,
            "cumulative_content_tokens": int(cumulative),
            "stage_content_tokens": int(cursor["consumed_content_tokens"]),
            "device": str(device),
            "activation_checkpointing": activation_checkpointing,
            "geometry": list(GEOMETRY[int(config["training"]["sequence_length"])]),
            **(extra or {}),
        })
    info = t92.atomic_save(path, payload)
    # A full admission audit builds a throwaway CPU model and is deliberately
    # deferred to a separate process so checkpointing cannot spike the live
    # training footprint or perturb the RNG stream.
    sidecar = {
        "schema": "splot-T0099-checkpoint-record-v1",
        "path": Path(path).name,
        "sha256": info["sha256"],
        "bytes": info["bytes"],
        "update_index": int(update_index),
        "cumulative_content_tokens": int(cumulative),
        "stage_index": int(stage_index),
        "stage_content_tokens": int(cursor["consumed_content_tokens"]),
        "model_digest": payload["model_digest"],
        "optimizer_digest": payload["optimizer_digest"],
        "rng_digest": t92.rng_digest(payload["rng"]),
        "config_sha256": payload["config_sha256"],
        "schedule_identity": identity,
        "cursor": cursor,
        "inspection_status": "deferred",
        "inspection_reasons": [],
        "device": str(device),
        "activation_checkpointing": activation_checkpointing,
    }
    write_json(Path(path).with_suffix(".json"), sidecar)
    prune_periodic_checkpoints(Path(path).parent, keep=2)
    return sidecar


def load_checkpoint(path, *, model, optimizer, config, schedule, stage_index,
                    cursor, mode, source_config=None):
    identity = schedule_identity(schedule, stage_index)
    detail = cp.preflight(
        path, mode=mode, source_config=source_config or config,
        destination_config=config, schedule_identity=identity,
        cursor=cursor if mode == "resume" else None, allow_fixture=False)
    if detail["status"] != "admitted":
        raise TrainError(f"checkpoint rejected: {detail['reasons']}")
    applied = cp.apply(detail, model=model, optimizer=optimizer, mode=mode)
    return detail, applied


# ---------------------------------------------------------------------------
# Batch construction and one optimizer update


def make_batches(store, index, schedule, *, stage_index, cursor, micro,
                 accum):
    stage = schedule["stages"][stage_index]
    length = stage["length"]
    seed = stage["seed"]
    target = stage["content_tokens"]
    order = pack.document_order(index, seed, split="corpus")
    order_index = {entry["doc_id"]: position
                   for position, entry in enumerate(order)}
    windows = pack.iter_stage(store, index, stage_index=stage_index,
                              length=length, seed=seed,
                              target_tokens=target, start_cursor=cursor)
    group = []
    for window in windows:
        group.append(window)
        if len(group) == micro:
            yield group, order_index
            group = []
    if group:
        yield group, order_index


def update_step(model, optimizer, objective, batches, *, device, length,
                committed_tokens, peak_lr=PEAK_LR):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    ntp_count = 0
    a2_count = 0
    final_ntp = 0.0
    early_ntp = 0.0
    offset2 = 0.0
    balance = 0.0
    content_tokens = 0
    weight = 1.0 / max(1, len(batches))
    last_cursor = None
    last_window = None
    window_delta = 0
    for group in batches:
        tensors = pack.batch_tensors(group, pad_to=length + 4)
        inputs = tuple(item.to(device) for item in tensors["inputs"])
        labels = {key: value.to(device)
                  for key, value in tensors["labels"].items()}
        output = objective(model, inputs, labels)
        loss = output.total * weight
        if not bool(torch.isfinite(output.total)):
            raise TrainError("nonfinite objective")
        loss.backward()
        total += float(output.total.detach())
        ntp_count += int(output.ntp_count)
        a2_count += int(output.offset2_count)
        final_ntp += float(output.final_ntp.detach())
        early_ntp += float(output.early_ntp.detach())
        offset2 += float(output.offset2.detach())
        balance += float(output.balance.detach())
        content_tokens += sum(window.content_tokens for window in group)
        last_window = group[-1]
        window_delta += len(group)
    grads = [parameter.grad for parameter in model.parameters()
             if parameter.grad is not None]
    if not grads or not all(bool(torch.isfinite(grad).all()) for grad in grads):
        raise TrainError("missing or nonfinite gradient")
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    if not bool(torch.isfinite(grad_norm)):
        raise TrainError("nonfinite gradient norm")
    lr = lr_at(committed_tokens, peak=peak_lr)
    set_lr(optimizer, lr)
    optimizer.step()
    assert_post_update_finite(model, optimizer, "t0099-update")
    return {
        "loss": total / max(1, len(batches)),
        "final_ntp": final_ntp / max(1, len(batches)),
        "early_ntp": early_ntp / max(1, len(batches)),
        "offset2": offset2 / max(1, len(batches)),
        "balance": balance / max(1, len(batches)),
        "ntp_count": ntp_count,
        "a2_count": a2_count,
        "content_tokens": content_tokens,
        "grad_norm": float(grad_norm),
        "lr": float(lr),
        "last_window": last_window,
        "window_delta": window_delta,
    }


# ---------------------------------------------------------------------------
# Training


STOP_REQUESTED = False


def _handle_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(json.dumps({"signal": int(signum), "stop_requested": True}),
          flush=True)


def train(args):
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    device = args.device
    schedule = read_json(args.schedule)
    store = pack.TokenStore(args.tokens)
    if schedule["tokenizer_artifact_sha256"] \
            != store.index["tokenizer_artifact_sha256"]:
        raise TrainError("schedule/token store tokenizer mismatch")
    if schedule["corpus_manifest_sha256"] \
            != store.index["corpus_manifest_sha256"]:
        raise TrainError("schedule/token store corpus mismatch")
    write_json(run_root / "lr-policy.json", LR_POLICY)

    start_stage = 0
    start_cursor = zero_cursor(schedule, 0)
    update_index = 0
    cumulative = 0
    history = []
    loaded = None
    if args.resume:
        loaded = torch.load(args.resume, map_location="cpu",
                            weights_only=True)
        start_stage = int(loaded["stage_index"])
        start_cursor = loaded["cursor"]
        update_index = int(loaded["update_index"])
        cumulative = int(loaded["cumulative_content_tokens"])
        history = list(loaded.get("history") or [])
        source_stage = start_stage
        source_config = loaded.get("config")
        if source_config is None:
            raise TrainError("resume checkpoint lacks its source config")
        mode = "resume"
    else:
        source_stage = 0
        source_config = None
        mode = None

    stage = schedule["stages"][start_stage]
    config = stage_config(stage)
    model, family, _dense = build_model(
        config, device,
        activation_checkpointing=CHECKPOINT_POLICY[int(stage["length"])])
    checkpointing = str(model.activation_checkpointing_mode)
    optimizer, policy, objective = t92.build_optimizer_and_objective(
        model, config)
    if loaded is not None:
        detail, applied = load_checkpoint(
            args.resume, model=model, optimizer=optimizer, config=config,
            schedule=schedule, stage_index=start_stage, cursor=start_cursor,
            mode=mode, source_config=source_config)
        # Validate the cursor against the previous stage traversal.
        validation = pack.validate_cursor(
            store, store.index, stage_index=start_stage,
            length=int(stage["length"]), seed=int(stage["seed"]),
            target_tokens=int(stage["content_tokens"]),
            cursor=start_cursor)
        if not validation["passed"]:
            raise TrainError(f"resume cursor rejected: {validation['checks']}")
        write_json(run_root / "resume.json",
                   {"checkpoint": str(args.resume), "detail":
                    {key: detail[key] for key in
                     ("status", "format", "model_digest_computed",
                      "strict_load", "reasons", "update_index")},
                    "applied": applied, "cursor_validation": validation})
    else:
        write_json(run_root / "init.json", {
            "model_digest": parameter_digest(model),
            "parameter_count": int(sum(p.numel()
                                       for p in model.parameters())),
            "config_sha256": t92.config_sha(config),
            "schedule_plan_sha256": schedule["plan_sha256"],
            "device": str(device),
            "activation_checkpointing": checkpointing,
            "geometry": list(GEOMETRY[int(stage["length"])]),
            "optimizer_policy": policy,
            "lr_policy_sha256": digest(LR_POLICY),
            "seed": MODEL_SEED,
        })
        initial = checkpoint_path(run_root, 0, tag="initial")
        save_checkpoint(initial, model=model, optimizer=optimizer,
                        config=config, schedule=schedule,
                        stage_index=start_stage, cursor=start_cursor,
                        update_index=0, cumulative=0, history=[],
                        device=device, activation_checkpointing=checkpointing)

    total_target = int(schedule["total_content_tokens"])
    rolling_restart = bool(getattr(args, "rolling_restart", True))
    metrics_path = run_root / "metrics.jsonl"
    heartbeat_path = run_root / "heartbeat.json"
    checkpoints_path = run_root / "checkpoints"
    checkpoints_path.mkdir(parents=True, exist_ok=True)
    last_saved = cumulative // CHECKPOINT_EVERY
    last_milestone = max([0] + [value for value in MILESTONES
                                if value <= cumulative])
    started = time.time()
    updates_this_run = 0
    stop_reason = None
    stage = schedule["stages"][start_stage]

    def commit(micro_batches):
        nonlocal cursor, cumulative, update_index, updates_this_run, last_saved, last_milestone, stop_reason
        metrics = update_step(
            model, optimizer, objective, micro_batches, device=device,
            length=length, committed_tokens=cumulative)
        last = metrics["last_window"]
        cursor = cursor_after(
            schedule, stage_index, cursor, store, order_index, last,
            metrics["window_delta"], metrics["content_tokens"])
        cumulative += metrics["content_tokens"]
        update_index += 1
        updates_this_run += 1
        elapsed = time.time() - started
        row = {
            "schema": "splot-T0099-update-v1",
            "update": update_index,
            "stage_index": stage_index,
            "length": length,
            "content_tokens": metrics["content_tokens"],
            "cumulative_content_tokens": cumulative,
            "loss": metrics["loss"],
            "final_ntp": metrics["final_ntp"],
            "early_ntp": metrics["early_ntp"],
            "offset2": metrics["offset2"],
            "balance": metrics["balance"],
            "ntp_labels": metrics["ntp_count"],
            "a2_labels": metrics["a2_count"],
            "grad_norm": metrics["grad_norm"],
            "lr": metrics["lr"],
            "throughput_tokens_per_s":
                cumulative / elapsed if elapsed else None,
            "rss_bytes": rss_bytes(),
            "device_memory": device_memory(device),
            "cursor_sha256": cursor["cursor_sha256"],
            "rng_digest": t92.rng_digest(snapshot_rng(device)),
            "elapsed_seconds": elapsed,
        }
        append_jsonl(metrics_path, row, sync_now=False)
        print(json.dumps({
            "heartbeat": "train",
            "update": update_index,
            "stage": stage_index,
            "length": length,
            "tokens": cumulative,
            "loss": round(float(row["loss"]), 6),
            "lr": row["lr"],
            "rss_mb": round(row["rss_bytes"] / 1048576, 1),
            "driver_mb": round(row["device_memory"].get(
                "driver_allocated", 0) / 1048576, 1),
        }, separators=(",", ":")), flush=True)
        history.append(row)
        heartbeat = {
            "pid": os.getpid(), "status": "running",
            "update": update_index,
            "stage_index": stage_index, "length": length,
            "cumulative_content_tokens": cumulative,
            "stage_content_tokens": cursor["consumed_content_tokens"],
            "cursor": cursor,
            "throughput_tokens_per_s": row["throughput_tokens_per_s"],
            "rss_bytes": row["rss_bytes"],
            "device_memory": row["device_memory"],
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(heartbeat_path, heartbeat)
        interval = checkpoint_interval(length)
        bucket = cumulative // interval
        periodic_saved = bucket > last_saved
        crossed = [value for value in MILESTONES
                   if last_milestone < value <= cumulative]
        if periodic_saved or crossed or STOP_REQUESTED or args.max_updates:
            tag = None
            if crossed:
                tag = "milestone-" + str(crossed[-1])
            target = checkpoint_path(run_root, cumulative, tag=tag)
            save_checkpoint(
                target, model=model, optimizer=optimizer, config=config,
                schedule=schedule, stage_index=stage_index, cursor=cursor,
                update_index=update_index, cumulative=cumulative,
                history=history, device=device,
                activation_checkpointing=checkpointing)
            last_saved = bucket
            if crossed:
                last_milestone = crossed[-1]
        if (rolling_restart and periodic_saved and not crossed
                and cumulative < total_target and not args.max_updates
                and not STOP_REQUESTED
                and not (args.max_tokens and cumulative >= args.max_tokens)):
            stop_reason = "checkpoint_restart"
        if args.max_updates and updates_this_run >= args.max_updates:
            stop_reason = "max_updates"
        if STOP_REQUESTED:
            stop_reason = "signal"
        if args.max_tokens and cumulative >= args.max_tokens:
            stop_reason = "max_tokens"

    for stage_index in range(start_stage, len(schedule["stages"])):
        stage = schedule["stages"][stage_index]
        length = int(stage["length"])
        config = stage_config(stage)
        micro, accum = GEOMETRY[length]
        cursor = start_cursor if stage_index == start_stage else \
            zero_cursor(schedule, stage_index)
        desired_checkpointing = CHECKPOINT_POLICY[length]
        model.activation_checkpointing_mode = desired_checkpointing
        model.activation_checkpointing = desired_checkpointing != "none"
        checkpointing = desired_checkpointing
        last_saved = cumulative // checkpoint_interval(length)
        order = pack.document_order(store.index, int(stage["seed"]),
                                    split="corpus")
        order_index = {entry["doc_id"]: position
                       for position, entry in enumerate(order)}
        group = []
        micro_batches = []
        for window in pack.iter_stage(
                store, store.index, stage_index=stage_index, length=length,
                seed=int(stage["seed"]),
                target_tokens=int(stage["content_tokens"]),
                start_cursor=cursor):
            group.append(window)
            if len(group) == micro:
                micro_batches.append(group)
                group = []
                if len(micro_batches) == accum:
                    commit(micro_batches)
                    micro_batches = []
                    if stop_reason:
                        break
        if not stop_reason:
            if group:
                micro_batches.append(group)
            if micro_batches:
                commit(micro_batches)
        if stop_reason:
            break
        # Stage ended at its exact content target; write a stage checkpoint.
        target = checkpoint_path(run_root, cumulative,
                                 tag=f"stage{stage_index}")
        save_checkpoint(target, model=model, optimizer=optimizer,
                        config=config, schedule=schedule,
                        stage_index=stage_index, cursor=cursor,
                        update_index=update_index, cumulative=cumulative,
                        history=history, device=device,
                        activation_checkpointing=checkpointing)
        write_json(run_root / f"stage-{stage_index}-done.json", {
            "stage_index": stage_index, "length": length,
            "content_tokens": cumulative,
            "stage_content_tokens": cursor["consumed_content_tokens"],
            "update_index": update_index,
            "window_index": cursor["window_index"],
            "checkpoint": target.name,
        })
        start_cursor = None
        if args.stop_after_stage is not None \
                and stage_index >= args.stop_after_stage:
            stop_reason = "stage_complete"
            break

    final_path = checkpoint_path(run_root, cumulative, tag="final")
    if stop_reason == "checkpoint_restart":
        periodic_path = checkpoint_path(run_root, cumulative)
        if not periodic_path.is_file():
            raise TrainError("rolling restart lacks its periodic checkpoint")
        final_path = periodic_path
    else:
        save_checkpoint(final_path, model=model, optimizer=optimizer,
                        config=config, schedule=schedule,
                        stage_index=min(len(schedule["stages"]) - 1,
                                        stage_index), cursor=cursor,
                        update_index=update_index, cumulative=cumulative,
                        history=history, device=device,
                        activation_checkpointing=checkpointing)
    result = {
        "schema": RESULT_SCHEMA,
        "status": "stopped" if stop_reason else "completed",
        "stop_reason": stop_reason,
        "device": str(device),
        "updates": update_index,
        "updates_this_run": updates_this_run,
        "cumulative_content_tokens": cumulative,
        "total_target_content_tokens": total_target,
        "elapsed_seconds": time.time() - started,
        "throughput_tokens_per_s": (cumulative /
                                    max(1e-9, time.time() - started)),
        "model_digest": parameter_digest(model),
        "optimizer_digest": t92.optimizer_digest(optimizer),
        "rng_digest": t92.rng_digest(snapshot_rng(device)),
        "final_checkpoint": final_path.name,
        "final_checkpoint_sha256": sha_file(final_path),
        "final_checkpoint_bytes": final_path.stat().st_size,
        "max_rss_bytes": rss_bytes(),
        "device_memory": device_memory(device),
        "schedule_plan_sha256": schedule["plan_sha256"],
        "activation_checkpointing": checkpointing,
        "geometry": {str(key): list(value) for key, value in GEOMETRY.items()},
        "lr_policy_sha256": digest(LR_POLICY),
    }
    write_json(run_root / "run.json", result)
    heartbeat = read_json(heartbeat_path) if heartbeat_path.is_file() else {}
    heartbeat.update({"status": result["status"],
                      "stop_reason": stop_reason,
                      "finished_utc": time.strftime(
                          "%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    write_json(heartbeat_path, heartbeat)
    print(json.dumps({key: result[key] for key in
                      ("status", "stop_reason", "updates",
                       "cumulative_content_tokens", "elapsed_seconds",
                       "throughput_tokens_per_s", "final_checkpoint",
                       "max_rss_bytes")}, indent=1))
    return 0


# ---------------------------------------------------------------------------
# Qualification


def first_batch(store, index, schedule, stage_index, *, micro_batch=1):
    stage = schedule["stages"][stage_index]
    windows = []
    for window in pack.iter_stage(
            store, index, stage_index=stage_index,
            length=int(stage["length"]), seed=int(stage["seed"]),
            target_tokens=int(stage["content_tokens"])):
        windows.append(window)
        if len(windows) >= micro_batch:
            break
    if not windows:
        raise TrainError("no windows for qualification")
    return windows


def shape_qualification(args):
    schedule = read_json(args.schedule)
    store = pack.TokenStore(args.tokens)
    stage_index = next(index for index, stage in enumerate(schedule["stages"])
                       if int(stage["length"]) == args.length)
    stage = schedule["stages"][stage_index]
    config = stage_config(stage)
    checkpointing = CHECKPOINT_POLICY.get(args.length, "none")
    micro, accum = GEOMETRY[args.length]
    device = args.device
    base_level = int(subprocess.run(
        ["sysctl", "-n", "kern.memorystatus_level"], capture_output=True,
        text=True).stdout.strip() or 100)
    started = time.time()
    model, family, _dense = build_model(
        config, device, activation_checkpointing=checkpointing)
    optimizer, policy, objective = t92.build_optimizer_and_objective(
        model, config)
    windows = first_batch(store, store.index, schedule, stage_index,
                          micro_batch=micro)
    tensors = pack.batch_tensors(windows, pad_to=args.length + 4)
    inputs = tuple(item.to(device) for item in tensors["inputs"])
    labels = {key: value.to(device)
              for key, value in tensors["labels"].items()}
    objective_value = objective(model, inputs, labels)
    if not bool(torch.isfinite(objective_value.total)):
        raise TrainError("nonfinite qualification objective")
    initial_digest = parameter_digest(model)
    objective_value.total.backward()
    grads = [parameter.grad for parameter in model.parameters()
             if parameter.grad is not None]
    finite = bool(grads) and all(bool(torch.isfinite(grad).all())
                                 for grad in grads)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    optimizer.step()
    sync(device)
    elapsed = time.time() - started
    oracle = [pack.compare_window(
        window, store.doc_tokens(window.doc_id),
        store.doc_bytes(window.doc_id)) for window in windows]
    result = {
        "schema": SHAPE_SCHEMA,
        "length": args.length,
        "device": str(device),
        "activation_checkpointing": checkpointing,
        "geometry": [micro, accum],
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "initial_parameter_digest": initial_digest,
        "parameter_digest": parameter_digest(model),
        "finite_objective": True,
        "finite_gradients": finite,
        "gradient_norm": float(norm),
        "ntp_labels": int(objective_value.ntp_count),
        "a2_labels": int(objective_value.offset2_count),
        "native_a2_present": int(objective_value.offset2_count) > 0,
        "label_oracles": all(item["passed"] for item in oracle),
        "windows": [{"doc_id": window.doc_id,
                     "source_offset": window.source_offset,
                     "target_tokens": window.target_tokens,
                     "input_length": window.input_length,
                     "final": window.final,
                     "first": window.first,
                     "ntp_labels": window.ntp_labels,
                     "a2_labels": window.a2_labels} for window in windows],
        "elapsed_seconds": elapsed,
        "tokens": sum(window.target_tokens for window in windows),
        "tokens_per_second": (sum(window.target_tokens
                                  for window in windows) / elapsed),
        "max_rss_bytes": rss_bytes(),
        "device_memory": device_memory(device),
        "memory_level_before": base_level,
        "memory_level_after": int(subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_level"],
            capture_output=True, text=True).stdout.strip() or 0),
    }
    write_json(args.out, result)
    print(json.dumps({key: result[key] for key in
                      ("length", "device", "finite_gradients",
                       "label_oracles", "ntp_labels", "a2_labels",
                       "tokens_per_second", "max_rss_bytes",
                       "activation_checkpointing")}, indent=1))
    return 0


def mini_schedule(token_root, out_path, *, lengths, updates_per_stage,
                  seeds=None):
    store = pack.TokenStore(token_root)
    schedule_path = Path(out_path)
    stages = []
    identity_stages = []
    for stage_index, length in enumerate(lengths):
        micro, accum = GEOMETRY[length]
        target = updates_per_stage * micro * accum * length
        seed = (seeds[stage_index] if seeds is not None
                else 1000 + stage_index)
        row = pack.stage_counts(
            store, store.index, stage_index=stage_index, length=length,
            seed=seed, target_tokens=target)
        stages.append(row)
        identity_stages.append({
            "stage_index": row["stage_index"], "length": row["length"],
            "seed": row["seed"],
            "target_content_tokens": row["target_content_tokens"],
            "content_tokens": row["content_tokens"],
            "windows": row["windows"],
            "documents_touched": row["documents_touched"],
            "ntp_labels": row["ntp_labels"], "a2_labels": row["a2_labels"],
            "content_bytes": row["content_bytes"]})
    identity = {
        "schema": pack.SCHEDULE_SCHEMA,
        "position_policy": pack.POSITION_POLICY,
        "label_policy": pack.LABEL_POLICY,
        "tokenizer_artifact_sha256":
            store.index["tokenizer_artifact_sha256"],
        "corpus_manifest_sha256": store.index["corpus_manifest_sha256"],
        "tokens_u16_sha256": store.index["tokens_u16_sha256"],
        "bytes_u8_sha256": store.index["bytes_u8_sha256"],
        "include_dev": False,
        "stages": identity_stages,
    }
    schedule = dict(identity)
    schedule["identity"] = identity
    schedule["stages"] = stages
    schedule["plan_sha256"] = digest(identity)
    schedule["total_content_tokens"] = sum(row["content_tokens"]
                                           for row in stages)
    schedule["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime())
    write_json(schedule_path, schedule)
    return schedule


def mini_train(args):
    """Small deterministic direct/checkpoint/resume qualification run."""
    device = args.device
    torch.set_num_threads(args.threads)
    if not Path(args.schedule).exists():
        mini_schedule(args.tokens, args.schedule, lengths=args.lengths,
                      updates_per_stage=args.updates_per_stage)
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    result = train(types.SimpleNamespace(
        tokens=args.tokens, schedule=args.schedule, run_root=run_root,
        device=device, resume=args.resume, max_updates=args.max_updates,
        max_tokens=None, threads=args.threads,
        stop_after_stage=args.stop_after_stage, rolling_restart=False))
    summary = {
        "schema": "splot-T0099-mini-result-v1",
        "status": "ok",
        "run_root": str(run_root),
        "run": read_json(run_root / "run.json"),
    }
    write_json(args.out, summary)
    return 0


def dense_dispatch_qualification(schedule, tokens, device):
    """Verify the opt-in dense MPS expert dispatch against the reference.

    Both paths run on the same model and batch without an optimizer step.  The
    dense path is admissible only if routing selects every expert and the
    logits/offset logits/gradients agree within FP32 reassociation tolerance.
    """
    import torch.nn.functional as F
    store = pack.TokenStore(tokens)
    stage = schedule["stages"][0]
    config = stage_config(stage)
    seed_all(int(config["training"]["seed"]))
    model, _, _ = build_model(config, device,
                              activation_checkpointing="none")
    optimizer, _, objective = t92.build_optimizer_and_objective(model, config)
    windows = first_batch(store, store.index, schedule, 0, micro_batch=1)
    tensors = pack.batch_tensors(windows, pad_to=int(stage["length"]) + 4)
    inputs = tuple(item.to(device) for item in tensors["inputs"])
    labels = {key: value.to(device)
              for key, value in tensors["labels"].items()}

    def run(grouped):
        os.environ["SPLOT_MOE_GROUPED_DISPATCH"] = "1" if grouped else "0"
        os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "0" if grouped else "1"
        optimizer.zero_grad(set_to_none=True)
        output = model(*inputs, loops=2, readouts=(2,),
                       offset2_depths=(2,))
        logits = output.logits[2]
        offset = output.offset2[2]
        vocab = logits.shape[-1]
        loss = (F.cross_entropy(logits.reshape(-1, vocab),
                                labels[1].reshape(-1), ignore_index=-100)
                + 0.25 * F.cross_entropy(offset.reshape(-1, vocab),
                                         labels[2].reshape(-1),
                                         ignore_index=-100))
        loss.backward()
        logits = logits.detach().float().cpu()
        offset = offset.detach().float().cpu()
        grads = {name: parameter.grad.detach().float().cpu().clone()
                 for name, parameter in model.named_parameters()
                 if parameter.grad is not None}
        selected = [route.selected.detach().cpu()
                    for _, route in output.routing]
        experts = sorted({int(value) for item in selected
                          for value in item.flatten().tolist()})
        return {"logits": logits, "offset": offset, "grads": grads,
                "selected": [item.tolist() for item in selected],
                "experts": experts}

    grouped = run(True)
    dense = run(False)
    logit_diff = float((grouped["logits"] - dense["logits"]).abs().max())
    offset_diff = float((grouped["offset"] - dense["offset"]).abs().max())
    grad_diff = 0.0
    missing = []
    for name, value in grouped["grads"].items():
        other = dense["grads"].get(name)
        if other is None:
            missing.append(name)
            continue
        grad_diff = max(grad_diff, float((value - other).abs().max()))
    routing_equal = grouped["selected"] == dense["selected"]
    all_experts = grouped["experts"] == list(range(8))
    passed = (logit_diff <= 1e-4 and offset_diff <= 1e-4
              and grad_diff <= 1e-4 and routing_equal and all_experts
              and not missing)
    return {
        "schema": "splot-T0099-dense-dispatch-check-v1",
        "batch_windows": len(windows),
        "device": str(device),
        "grouped_experts_selected": grouped["experts"],
        "all_experts_selected": all_experts,
        "routing_equal": routing_equal,
        "max_logit_abs_diff": logit_diff,
        "max_offset_logit_abs_diff": offset_diff,
        "max_grad_abs_diff": grad_diff,
        "missing_dense_grads": missing,
        "tolerance": 1e-4,
        "passed": passed,
        "limitations": ["FP32 reassociation only; no semantic routing change "
                        "and no speed claim."],
    }


def preflight(args):
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    run_root = output.parent
    schedule = read_json(args.schedule)
    results = {"schema": PREFLIGHT_SCHEMA, "checks": {}}
    # Shape qualification in fresh subprocesses.
    shape_rows = []
    scheduled_lengths = sorted({int(stage["length"])
                                for stage in schedule["stages"]})
    for length in scheduled_lengths:
        path = run_root / f"shape-{length}.json"
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--mode", "shape", "--tokens", args.tokens,
                   "--schedule", args.schedule, "--length", str(length),
                   "--device", args.device, "--out", str(path)]
        completed = subprocess.run(command, capture_output=True, text=True)
        row = read_json(path) if path.is_file() else {
            "length": length, "status": "blocked",
            "error": completed.stderr[-2000:]}
        row["exit_code"] = completed.returncode
        shape_rows.append(row)
    results["shapes"] = shape_rows
    initial_digests = {row.get("initial_parameter_digest") for row in shape_rows}
    results["initial_parameter_digests"] = sorted(
        value for value in initial_digests if value)
    dense_check = dense_dispatch_qualification(
        schedule, args.tokens, args.device)
    results["dense_dispatch"] = dense_check
    results["checks"]["dense_dispatch"] = dense_check["passed"]
    results["checks"]["shape_qualification"] = all(
        row.get("finite_gradients") and row.get("label_oracles")
        and row.get("native_a2_present") and row.get("exit_code") == 0
        and row.get("parameters") == 36_763_620
        and row.get("initial_parameter_digest") in initial_digests
        for row in shape_rows) and len(initial_digests) == 1
    # Exact 2+2 vs 4 resume at T512, fresh subprocesses.
    mini = run_root / "mini-resume-schedule.json"
    mini_schedule(args.tokens, mini, lengths=(512,), updates_per_stage=4,
                  seeds=(1000,))
    direct = run_root / "direct"
    first = run_root / "first"
    resumed = run_root / "resumed"
    common = ["--tokens", args.tokens, "--schedule", str(mini),
              "--device", args.resume_device, "--threads", str(args.threads)]
    commands = [
        (["--mode", "mini-train", "--run-root", str(direct),
          "--max-updates", "4", "--out", str(run_root / "direct.json")]
         + common),
        (["--mode", "mini-train", "--run-root", str(first),
          "--max-updates", "2", "--out", str(run_root / "first.json")]
         + common),
    ]
    exits = []
    for command in commands:
        completed = subprocess.run([sys.executable, str(Path(__file__)),
                                    *command], capture_output=True, text=True)
        exits.append(completed.returncode)
    checkpoint = sorted((first / "checkpoints").glob("t0099-*.pt"))[-1]
    resume_command = (["--mode", "mini-train", "--run-root", str(resumed),
                       "--resume", str(checkpoint), "--max-updates", "2",
                       "--out", str(run_root / "resumed.json")] + common)
    completed = subprocess.run([sys.executable, str(Path(__file__)),
                                *resume_command], capture_output=True,
                               text=True)
    exits.append(completed.returncode)
    direct_run = read_json(direct / "run.json") if (
        direct / "run.json").is_file() else {}
    resumed_run = read_json(resumed / "run.json") if (
        resumed / "run.json").is_file() else {}
    resume_exact = (
        all(code == 0 for code in exits)
        and direct_run.get("model_digest") == resumed_run.get("model_digest")
        and direct_run.get("optimizer_digest")
        == resumed_run.get("optimizer_digest")
        and direct_run.get("rng_digest") == resumed_run.get("rng_digest")
        and direct_run.get("cumulative_content_tokens")
        == resumed_run.get("cumulative_content_tokens"))
    results["resume"] = {
        "direct": direct_run, "resumed": resumed_run,
        "exits": exits, "exact": resume_exact,
        "checkpoint": checkpoint.name,
    }
    results["checks"]["committed_resume"] = resume_exact
    # Curriculum transition: 2xT512 then 2xT1024, direct vs checkpoint+resume.
    transition = run_root / "mini-transition-schedule.json"
    mini_schedule(args.tokens, transition, lengths=(512, 1024),
                  updates_per_stage=2, seeds=(2000, 3000))
    tdirect = run_root / "transition-direct"
    tfirst = run_root / "transition-first"
    tresumed = run_root / "transition-resumed"
    t_exits = []
    for run_dir, updates in ((tdirect, 4), (tfirst, 2)):
        completed = subprocess.run([
            sys.executable, str(Path(__file__)), "--mode", "mini-train",
            "--tokens", args.tokens, "--schedule", str(transition),
            "--device", args.resume_device, "--threads", str(args.threads),
            "--run-root", str(run_dir), "--max-updates", str(updates),
            "--out", str(run_dir / "result.json")], capture_output=True,
            text=True)
        t_exits.append(completed.returncode)
    tcheckpoint = sorted((tfirst / "checkpoints").glob("t0099-*.pt"))[-1]
    completed = subprocess.run([
        sys.executable, str(Path(__file__)), "--mode", "mini-train",
        "--tokens", args.tokens, "--schedule", str(transition),
        "--device", args.resume_device, "--threads", str(args.threads),
        "--run-root", str(tresumed), "--resume", str(tcheckpoint),
        "--max-updates", "2", "--out",
        str(tresumed / "result.json")], capture_output=True, text=True)
    t_exits.append(completed.returncode)
    tdirect_run = read_json(tdirect / "run.json") if (
        tdirect / "run.json").is_file() else {}
    tresumed_run = read_json(tresumed / "run.json") if (
        tresumed / "run.json").is_file() else {}
    transition_exact = (
        all(code == 0 for code in t_exits)
        and tdirect_run.get("model_digest")
        == tresumed_run.get("model_digest")
        and tdirect_run.get("optimizer_digest")
        == tresumed_run.get("optimizer_digest")
        and tdirect_run.get("rng_digest") == tresumed_run.get("rng_digest")
        and tdirect_run.get("cumulative_content_tokens")
        == tresumed_run.get("cumulative_content_tokens"))
    results["curriculum_transition"] = {
        "direct": tdirect_run, "resumed": tresumed_run,
        "exits": t_exits, "exact": transition_exact,
    }
    results["checks"]["curriculum_transition"] = transition_exact
    # Poison and stale rejection.
    poison = run_root / "poison.pt"
    poison.write_bytes(b"not a checkpoint")
    try:
        poison_detail = cp.inspect(poison, config=stage_config(
            schedule["stages"][0]))
    except cp.CheckpointError as exc:
        poison_detail = {"status": "blocked", "reasons": exc.reasons}
    wrong_config = stage_config(schedule["stages"][0])
    wrong_config["dense"]["width"] = 777
    try:
        wrong_detail = cp.preflight(
            checkpoint, mode="resume", source_config=wrong_config,
            destination_config=wrong_config, allow_fixture=False)
    except cp.CheckpointError as exc:
        wrong_detail = {"status": "blocked", "reasons": exc.reasons}
    wrong_schedule = dict(schedule_identity(schedule, 0))
    wrong_schedule["plan_sha256"] = "0" * 64
    stale_config = stage_config(schedule["stages"][0])
    try:
        stale_detail = cp.preflight(
            checkpoint, mode="resume", source_config=stale_config,
            destination_config=stale_config, schedule_identity=wrong_schedule,
            allow_fixture=False)
    except cp.CheckpointError as exc:
        stale_detail = {"status": "blocked", "reasons": exc.reasons}
    results["rejection"] = {
        "poison_status": poison_detail["status"],
        "poison_reasons": poison_detail["reasons"],
        "wrong_config_status": wrong_detail["status"],
        "wrong_config_reasons": wrong_detail["reasons"],
        "stale_schedule_status": stale_detail["status"],
        "stale_schedule_reasons": stale_detail["reasons"],
    }
    results["checks"]["checkpoint_rejection"] = (
        poison_detail["status"] == "blocked"
        and wrong_detail["status"] == "blocked"
        and stale_detail["status"] == "blocked")
    results["pass"] = all(results["checks"].values())
    results["device"] = args.device
    results["resume_device"] = args.resume_device
    write_json(output, results)
    print(json.dumps({"pass": results["pass"],
                      "checks": results["checks"]}, indent=1))
    return 0 if results["pass"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=(
        "train", "shape", "preflight", "mini-train"))
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--schedule", required=True)
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--resume-device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--stop-after-stage", type=int, default=None)
    parser.add_argument("--rolling-restart", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512])
    parser.add_argument("--updates-per-stage", type=int, default=4)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    if args.mode == "train":
        if args.run_root is None:
            parser.error("--run-root is required for train")
        return train(args)
    if args.mode == "shape":
        return shape_qualification(args)
    if args.mode == "preflight":
        return preflight(args)
    return mini_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
