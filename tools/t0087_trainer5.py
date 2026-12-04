"""Native SPLOT trainer adapter for the executable ordered schedule.

This is a synthetic-fixture qualification path only: it uses the real model,
optimizer and A2 objective, but never the real corpus for a model update.  It
supports exact accumulation boundaries, cursor checkpoints and fresh-resume
equivalence.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0087_schedule5 as schedule_lib
from experiment import (assert_post_update_finite, parameter_digest,
                        restore_rng, seed_all, snapshot_rng)
from optimizers import build_optimizer


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _start_index(schedule, cursor):
    return cursor.get("next_plan_index", cursor.get("next_block", 0))


def build(config, device):
    model, family, _ = t50.build_model(config, device)
    optimizer, policy = build_optimizer(model, config["training"])
    objective = t50.objective_for(config)
    return model, family, optimizer, policy, objective


def _checkpoint_state(model, optimizer, device, config, schedule, update_index,
                      history, cursor):
    return {
        "schema": "splot-t0087-native-checkpoint-v1",
        "config_sha256": sha(config),
        "schedule_identity": schedule.identity,
        "update_index": update_index,
        "cursor": cursor,
        "history": history,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": snapshot_rng(device),
        "model_digest": parameter_digest(model),
    }


def run(schedule, config, *, updates, device="cpu", out=None, resume=False,
        checkpoint_interval=None, initial_checkpoint=None, seed=None):
    """Run real native updates on a synthetic or ordered schedule fixture."""
    out = Path(out) if out else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    seed = config["training"]["seed"] if seed is None else int(seed)
    seed_all(seed)
    model, family, optimizer, policy, objective = build(config, device)
    if initial_checkpoint is not None:
        state = torch.load(initial_checkpoint, map_location="cpu",
                           weights_only=True)
        if "model" in state:
            model.load_state_dict(state["model"])
    model.train()
    history = []
    cursor = schedule.cursor_state(0)
    start_update = 0
    checkpoint_path = out / "checkpoint.pt" if out else None
    if resume:
        if checkpoint_path is None or not checkpoint_path.is_file():
            raise FileNotFoundError("resume checkpoint missing")
        state = torch.load(checkpoint_path, map_location="cpu",
                           weights_only=True)
        if state.get("config_sha256") != sha(config):
            raise ValueError("resume config mismatch")
        if state.get("schedule_identity") != schedule.identity:
            raise ValueError("resume schedule identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        history = list(state["history"])
        cursor = state["cursor"]
        start_update = int(state["update_index"])
        if start_update >= updates:
            raise ValueError("resume already at target update")
    rows = []
    completed = start_update
    for window in schedule.iter_accumulation(_start_index(schedule, cursor)):
        if completed >= updates:
            break
        actual = tuple(window.actual_batches)
        if not actual:
            continue
        optimizer.zero_grad(set_to_none=True)
        objectives = []
        for batch in actual:
            if not batch.actual_blocks:
                continue
            blocks = list(batch.actual_blocks)
            inputs, labels = t50.collate(blocks, device)
            output = objective(model, inputs, labels)
            if not torch.isfinite(output.total):
                raise FloatingPointError("nonfinite objective")
            (output.total / len(actual)).backward()
            objectives.append(float(output.total.detach()))
        if not objectives:
            continue
        if not all(torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters()
                   if parameter.grad is not None):
            raise FloatingPointError("nonfinite gradient")
        optimizer.step()
        completed += 1
        assert_post_update_finite(model, optimizer, f"update {completed}")
        cursor = window.cursor
        row = {
            "update": completed,
            "batches": len(actual),
            "padding_batches": window.padding_batches,
            "blocks": sum(len(batch.actual_blocks) for batch in actual),
            "padded_blocks": sum(batch.padded_blocks for batch in actual),
            "content_tokens": sum(batch.content_tokens for batch in actual),
            "ntp_labels": sum(batch.ntp_labels for batch in actual),
            "a2_labels": sum(batch.a2_labels for batch in actual),
            "content_bytes": sum(batch.content_bytes for batch in actual),
            "objective_mean": sum(objectives) / len(objectives),
            "cursor_sha256": cursor["cursor_sha256"],
            "model_digest": parameter_digest(model),
        }
        history.append(row)
        rows.append(row)
        if checkpoint_path is not None and (
                checkpoint_interval and completed % checkpoint_interval == 0):
            state = _checkpoint_state(model, optimizer, device, config,
                                      schedule, completed, history, cursor)
            torch.save(state, checkpoint_path)
    result = {
        "schema": "splot-t0087-native-trainer-v1",
        "family": family,
        "device": device,
        "precision": config["training"]["precision"],
        "optimizer": policy,
        "config_sha256": sha(config),
        "schedule_identity": schedule.identity,
        "updates": len(history),
        "new_updates": len(rows),
        "history": history,
        "final_cursor": cursor,
        "final_model_digest": parameter_digest(model),
        "fresh_start": not resume,
        "training_data": "synthetic_authored" if schedule.identity.get(
            "kind") == "synthetic" else "pinned_ordered_schedule",
        "real_corpus_update": False,
    }
    if out is not None:
        write(out / "trainer-run.json", result)
    return result


def resume_equivalence(schedule_factory, config, *, updates=2, device="cpu",
                       out=None, initial_checkpoint=None):
    """Compare uninterrupted updates with checkpoint-at-1 plus resume."""
    if updates < 2:
        raise ValueError("resume equivalence needs at least two updates")
    base = Path(out) if out else None
    if base is None:
        raise ValueError("output directory required")
    base.mkdir(parents=True, exist_ok=True)
    full = run(schedule_factory(), config, updates=updates, device=device,
               out=base / "uninterrupted",
               initial_checkpoint=initial_checkpoint)
    partial = run(schedule_factory(), config, updates=1, device=device,
                  out=base / "partial",
                  checkpoint_interval=1, initial_checkpoint=initial_checkpoint)
    resumed = run(schedule_factory(), config, updates=updates, device=device,
                  out=base / "partial", resume=True,
                  initial_checkpoint=initial_checkpoint)
    return {
        "schema": "splot-t0087-resume-equivalence-v1",
        "updates": updates,
        "model_equal": full["final_model_digest"] ==
        resumed["final_model_digest"],
        "cursor_equal": full["final_cursor"] == resumed["final_cursor"],
        "history_tail_equal": full["history"][1:] == resumed["history"][1:],
        "full_digest": full["final_model_digest"],
        "resumed_digest": resumed["final_model_digest"],
        "full_cursor": full["final_cursor"],
        "resumed_cursor": resumed["final_cursor"],
        "passed": (full["final_model_digest"] ==
                   resumed["final_model_digest"]
                   and full["final_cursor"] == resumed["final_cursor"]
                   and full["history"][1:] == resumed["history"][1:]),
    }


def synthetic_schedule():
    blocks = [
        schedule_lib.synthetic_block(0, [
            ([8, 9, 10], [True, True, True], False)]),
        schedule_lib.synthetic_block(1, [
            ([11, 12, 13, 14], [True, True, True, True], True)]),
        schedule_lib.synthetic_block(2, [
            ([15, 16, 17], [True, True, False], False)]),
        schedule_lib.synthetic_block(3, [
            ([18, 19, 20, 21], [True, True, True, True], True)]),
        schedule_lib.synthetic_block(4, [
            ([22, 23, 24], [True, True, True], False)]),
    ]
    return schedule_lib.SyntheticSchedule(blocks, batch_blocks=2,
                                          accum_steps=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    config = load(args.config)
    result = resume_equivalence(synthetic_schedule, config,
                                updates=args.updates, device=args.device,
                                out=args.out,
                                initial_checkpoint=args.checkpoint)
    write(args.out / "resume.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
