#!/usr/bin/env python3
"""T0097 actual tiny-SPLOT continuation fixture.

The fixture uses the repository's real SPLOTLM, real Muon/AdamW optimizer and
the real native A2 objective.  It is a correctness instrument, not a learned
experiment: weights are deterministic random values, traces are authored, and
no quality conclusion is drawn.  It exercises:

* forward/backward at T512/1024/2048/4096;
* finite gradients, optimizer state and parameter identity;
* strict fresh-process 2+2 resume vs uninterrupted 4;
* a deliberate 512 -> 1024 curriculum transition;
* checkpoint export/admission roundtrip with the T0097 contract.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0092_common as t92  # noqa: E402
import t0097_checkpoint as cp  # noqa: E402
import t0097_curriculum as cur  # noqa: E402
from experiment import parameter_digest, seed_all, snapshot_rng  # noqa: E402

CLIP = 1.0
UPDATES = 4
SCHEMA = "splot-T0097-train-fixture-v1"


class FixtureError(RuntimeError):
    pass


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _docs(length, count, seed):
    target = max(16, length - 2)
    documents = []
    for index in range(count):
        tokens = tuple(3 + ((seed * 31 + index * 17 + position * 13) % 200)
                       for position in range(target))
        byte_lengths = tuple(1 + ((token + position) % 3)
                             for position, token in enumerate(tokens))
        documents.append(cur.Document(
            doc_id=f"train-{length}-{index}", tokens=tokens,
            byte_lengths=byte_lengths,
            language="en" if index % 2 == 0 else "pl",
            domain="prose" if index % 2 == 0 else "reference"))
    return tuple(documents)


def training_plan(lengths=(512,), *, updates=UPDATES, seed=97,
                  transition=False):
    stages = []
    for index, length in enumerate(lengths):
        if transition and index == 1:
            target = (updates // 2) * max(16, length - 2)
        else:
            target = updates * max(16, length - 2)
        stages.append(cur.Stage(length, max(target, 16), seed + index))
    documents = []
    for index, length in enumerate(lengths):
        documents.extend(_docs(length, updates + 2, seed + index * 100))
    return cur.CurriculumPlan(tuple(documents), tuple(stages))


def _config(seed=97, sequence_length=512):
    config = cp.tiny_config()
    config["training"]["seed"] = seed
    config["training"]["sequence_length"] = sequence_length
    return config


def _build(config, device="cpu"):
    seed_all(int(config["training"]["seed"]))
    model, family, _dense = t92.build_model(config, device)
    optimizer, policy, objective = t92.build_optimizer_and_objective(
        model, config)
    return model, family, optimizer, policy, objective


def _save(path, model, optimizer, config, plan, update_index, cursor, history,
          active_stage=0):
    schedule_identity = {
        "plan_sha256": plan.identity_sha256(),
        "active_stage": int(active_stage),
        "stage": plan.stages[active_stage].identity(),
        "position_policy": cur.POSITION_POLICY,
    }
    state = {
        "schema": cp.T0092_SCHEMA,
        "arm": "FIXTURE",
        "config_sha256": t92.config_sha(config),
        "schedule_identity": schedule_identity,
        "update_index": int(update_index),
        "cursor": cursor,
        "history": list(history),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": snapshot_rng("cpu"),
        "model_digest": t92.parameter_digest(model),
        "optimizer_digest": t92.optimizer_digest(optimizer),
        "real_corpus_update": False,
        "training_data": "fixture_only",
        "test_blocks_read": False,
    }
    return t92.atomic_save(path, state)


def _step(model, optimizer, objective, tensors):
    optimizer.zero_grad(set_to_none=True)
    output = objective(model, tensors["inputs"], tensors["labels"])
    if not bool(torch.isfinite(output.total)):
        raise FixtureError("nonfinite objective")
    output.total.backward()
    grads = [parameter.grad for parameter in model.parameters()
             if parameter.grad is not None]
    if not grads or not all(bool(torch.isfinite(grad).all()) for grad in grads):
        raise FixtureError("nonfinite or missing gradient")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    if not bool(torch.isfinite(norm)):
        raise FixtureError("nonfinite gradient norm")
    optimizer.step()
    if not all(bool(torch.isfinite(parameter).all())
               for parameter in model.parameters()):
        raise FixtureError("nonfinite parameter after update")
    for group in optimizer.state_dict().get("state", {}).values():
        for value in group.values():
            if torch.is_tensor(value) and value.is_floating_point():
                if not bool(torch.isfinite(value).all()):
                    raise FixtureError("nonfinite optimizer state")
    return {
        "total": float(output.total.detach()),
        "final_ntp": float(output.final_ntp.detach()),
        "early_ntp": float(output.early_ntp.detach()),
        "offset2": float(output.offset2.detach()),
        "balance": float(output.balance.detach()),
        "ntp_count": int(output.ntp_count),
        "offset2_count": int(output.offset2_count),
        "grad_norm": float(norm),
        "finite": True,
    }


def _run_stage(model, optimizer, objective, plan, *, stage_index,
               start_window, updates, history):
    rows = []
    windows = plan.windows(stage_index)
    index = start_window
    for _ in range(updates):
        group = windows[index:index + 1]
        if not group:
            raise FixtureError("schedule exhausted")
        index += 1
        tensors = plan.tensors(group, pad_to=plan.stages[stage_index].length)
        metrics = _step(model, optimizer, objective, tensors)
        cursor = plan.cursor(stage_index, index, windows=windows)
        row = {"update": len(history) + 1,
               "stage_index": stage_index,
               "length": plan.stages[stage_index].length,
               "window_index": index - 1,
               "source_doc_id": group[0].source_doc_id,
               "content_tokens": group[0].content_tokens,
               "ntp_labels": group[0].ntp_labels,
               "a2_labels": group[0].a2_labels,
               "cursor_sha256": cursor["cursor_sha256"],
               "model_digest": parameter_digest(model),
               "optimizer_digest": t92.optimizer_digest(optimizer),
               "rng_digest": t92.rng_digest(snapshot_rng("cpu")),
               **metrics}
        history.append(row)
        rows.append(row)
    return rows, cursor, index


def _fresh(length, seed):
    config = _config(seed=seed, sequence_length=length)
    model, family, optimizer, policy, objective = _build(config)
    return config, model, family, optimizer, policy, objective


def _result(mode, family, seed, plan, history, model, optimizer, policy,
            **extra):
    payload = {
        "schema": SCHEMA, "status": "completed", "mode": mode,
        "family": family, "seed": seed,
        "plan_sha256": plan.identity_sha256(),
        "stages": [stage.identity() for stage in plan.stages],
        "updates": len(history), "history": history,
        "model_digest": parameter_digest(model),
        "optimizer_digest": t92.optimizer_digest(optimizer),
        "rng_digest": t92.rng_digest(snapshot_rng("cpu")),
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "optimizer_policy": policy,
        "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "ru_maxrss_units": "bytes on Darwin",
        "device": "cpu",
    }
    payload.update(extra)
    return payload


def _load_checkpoint(path, plan, config, model, optimizer, mode,
                     active_stage=0):
    schedule_identity = {
        "plan_sha256": plan.identity_sha256(),
        "active_stage": int(active_stage),
        "stage": plan.stages[active_stage].identity(),
        "position_policy": cur.POSITION_POLICY,
    }
    detail = cp.preflight(
        path, mode=mode, source_config=config, destination_config=config,
        schedule_identity=schedule_identity, cursor=None, allow_fixture=True)
    if detail["status"] != "admitted":
        raise FixtureError("checkpoint rejected: " + str(detail["reasons"]))
    applied = cp.apply(detail, model=model, optimizer=optimizer, mode=mode)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return detail, raw, applied


def run_direct(length, *, updates=UPDATES, seed=97, out=None):
    plan = training_plan((length,), updates=updates, seed=seed)
    config, model, family, optimizer, policy, objective = _fresh(length, seed)
    history = []
    rows, cursor, index = _run_stage(
        model, optimizer, objective, plan, stage_index=0, start_window=0,
        updates=updates, history=history)
    result = _result("direct", family, seed, plan, history, model, optimizer,
                     policy, rows=rows, final_cursor=cursor)
    if out:
        _write(out, result)
    return result


def run_checkpoint(length, *, updates=UPDATES, seed=97, checkpoint, out=None):
    plan = training_plan((length,), updates=updates, seed=seed)
    config, model, family, optimizer, policy, objective = _fresh(length, seed)
    history = []
    first = updates // 2
    rows, cursor, index = _run_stage(
        model, optimizer, objective, plan, stage_index=0, start_window=0,
        updates=first, history=history)
    info = _save(checkpoint, model, optimizer, config, plan, len(history),
                 cursor, history, active_stage=0)
    result = _result("checkpoint", family, seed, plan, history, model,
                     optimizer, policy, rows=rows, cursor=cursor,
                     checkpoint=str(checkpoint), checkpoint_info=info)
    if out:
        _write(out, result)
    return result


def run_resume(length, *, updates=UPDATES, seed=97, checkpoint, out=None):
    plan = training_plan((length,), updates=updates, seed=seed)
    config, model, family, optimizer, policy, objective = _fresh(length, seed)
    detail, raw, applied = _load_checkpoint(
        checkpoint, plan, config, model, optimizer, "resume", active_stage=0)
    plan.validate_cursor(raw["cursor"])
    history = list(raw["history"])
    remaining = updates - len(history)
    rows, cursor, index = _run_stage(
        model, optimizer, objective, plan, stage_index=0,
        start_window=raw["cursor"]["window_index"], updates=remaining,
        history=history)
    result = _result("resume", family, seed, plan, history, model, optimizer,
                     policy, rows=rows, final_cursor=cursor,
                     checkpoint=str(checkpoint), load=applied,
                     checkpoint_update_index=detail["update_index"])
    if out:
        _write(out, result)
    return result


def run_transition_direct(*, updates=UPDATES, seed=97, out=None):
    plan = training_plan((512, 1024), updates=updates, seed=seed,
                         transition=True)
    config, model, family, optimizer, policy, objective = _fresh(512, seed)
    history = []
    rows_a, cursor_a, _ = _run_stage(
        model, optimizer, objective, plan, stage_index=0, start_window=0,
        updates=updates // 2, history=history)
    rows_b, cursor_b, _ = _run_stage(
        model, optimizer, objective, plan, stage_index=1, start_window=0,
        updates=updates // 2, history=history)
    result = _result("transition-direct", family, seed, plan, history, model,
                     optimizer, policy, rows=rows_a + rows_b,
                     final_cursor=cursor_b, transition_cursor=cursor_a)
    if out:
        _write(out, result)
    return result


def run_transition_first(*, updates=UPDATES, seed=97, checkpoint, out=None):
    plan = training_plan((512, 1024), updates=updates, seed=seed,
                         transition=True)
    config, model, family, optimizer, policy, objective = _fresh(512, seed)
    history = []
    rows, cursor, _ = _run_stage(
        model, optimizer, objective, plan, stage_index=0, start_window=0,
        updates=updates // 2, history=history)
    info = _save(checkpoint, model, optimizer, config, plan, len(history),
                 cursor, history, active_stage=0)
    result = _result("transition-first", family, seed, plan, history, model,
                     optimizer, policy, rows=rows, cursor=cursor,
                     checkpoint=str(checkpoint), checkpoint_info=info)
    if out:
        _write(out, result)
    return result


def run_transition_resume(*, updates=UPDATES, seed=97, checkpoint, out=None):
    plan = training_plan((512, 1024), updates=updates, seed=seed,
                         transition=True)
    config, model, family, optimizer, policy, objective = _fresh(512, seed)
    detail, raw, applied = _load_checkpoint(
        checkpoint, plan, config, model, optimizer, "curriculum", active_stage=1)
    history = list(raw["history"])
    rows, cursor, _ = _run_stage(
        model, optimizer, objective, plan, stage_index=1, start_window=0,
        updates=updates - len(history), history=history)
    result = _result("transition-resume", family, seed, plan, history, model,
                     optimizer, policy, rows=rows, final_cursor=cursor,
                     checkpoint=str(checkpoint), load=applied,
                     checkpoint_update_index=detail["update_index"])
    if out:
        _write(out, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True,
                        choices=("direct", "checkpoint", "resume",
                                 "transition-direct", "transition-first",
                                 "transition-resume"))
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--updates", type=int, default=UPDATES)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    if args.mode == "direct":
        result = run_direct(args.length, updates=args.updates,
                            seed=args.seed, out=args.out)
    elif args.mode == "checkpoint":
        result = run_checkpoint(args.length, updates=args.updates,
                                seed=args.seed, checkpoint=args.checkpoint,
                                out=args.out)
    elif args.mode == "resume":
        result = run_resume(args.length, updates=args.updates,
                            seed=args.seed, checkpoint=args.checkpoint,
                            out=args.out)
    elif args.mode == "transition-direct":
        result = run_transition_direct(updates=args.updates, seed=args.seed,
                                       out=args.out)
    elif args.mode == "transition-first":
        result = run_transition_first(updates=args.updates, seed=args.seed,
                                      checkpoint=args.checkpoint, out=args.out)
    else:
        result = run_transition_resume(updates=args.updates, seed=args.seed,
                                       checkpoint=args.checkpoint,
                                       out=args.out)
    result["elapsed_seconds"] = time.perf_counter() - started
    _write(args.out, result)
    print(result["status"], result["mode"], result["updates"],
          result["model_digest"][:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
