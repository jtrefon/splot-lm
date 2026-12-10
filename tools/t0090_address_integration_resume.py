#!/usr/bin/env python3
"""Fresh-process exact 2+2 vs 4 resume for the T0090/012 tiny M0 model.

Modes are intentionally separate processes so cache state cannot survive a
resume accidentally.  ``second`` can start cold, pre-warm with the first-phase
batches, or pre-warm with unrelated synthetic batches.  The comparison requires
exact model, base-optimizer and sparse-optimizer identity, not a tolerance.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from t0090_address_integration_common import (
    build_optimizers, build_tiny_model, build_trainer, load_json,
    make_microbatches, run_steps, schedule_identity, summarize, tiny_config,
    write_json,
)


def _start(config, *, seed, capacity):
    model = build_tiny_model(config, seed=seed, capacity=capacity)
    base, sparse, policy = build_optimizers(model, config)
    trainer = build_trainer(model, base, sparse, config)
    return model, base, sparse, policy, trainer


def _warm(model, config, *, seed, steps, unrelated=False):
    """Populate only the computational address cache; no model state changes."""
    warm_seed = seed + 1000 if unrelated else seed
    with torch.no_grad():
        for step in range(steps):
            for inputs, _ in make_microbatches(
                    config, step=step, seed=warm_seed):
                model.memory_addresser.advance_tensors(
                    *inputs, previous=(None,) * inputs[0].shape[0])


def run_first(out: Path, config, *, steps, seed, capacity):
    model, base, sparse, policy, trainer = _start(
        config, seed=seed, capacity=capacity)
    half = steps // 2
    losses = run_steps(model, base, sparse, trainer, config,
                       start=0, end=half, seed=seed)
    trainer.save_checkpoint(
        out / "checkpoint.pt", step=half, config=config,
        data_cursor={"next_step": half},
        schedule_identity=schedule_identity(config, seed))
    summary = summarize(model, base, sparse, losses, half, policy, config)
    summary.update({"phase": "first", "seed": seed, "capacity": capacity,
                    "total_steps": steps, "device": "cpu",
                    "schedule_identity": schedule_identity(config, seed)})
    write_json(out / "first.json", summary)
    return summary


def run_second(out: Path, config, *, steps, seed, capacity, label,
               warm="cold"):
    model, base, sparse, policy, trainer = _start(
        config, seed=seed, capacity=capacity)
    payload = trainer.recover_from_checkpoint(
        out / "checkpoint.pt", config=config,
        expected_step=steps // 2,
        expected_cursor={"next_step": steps // 2},
        expected_schedule=schedule_identity(config, seed))
    if payload["step"] != steps // 2:
        raise ValueError("checkpoint cursor does not match split")
    if payload["data_cursor"] != {"next_step": steps // 2}:
        raise ValueError("checkpoint data cursor mismatch")
    prewarm = {"mode": warm, "entries_before": 0, "entries_after": 0}
    cache_before = model.address_cache_stats()
    prewarm["entries_before"] = int(cache_before["entries"])
    if warm in ("warm", "unrelated"):
        _warm(model, config, seed=seed, steps=steps // 2,
              unrelated=warm == "unrelated")
        prewarm["entries_after"] = int(model.address_cache_stats()["entries"])
    elif warm != "cold":
        raise ValueError("invalid warm mode")
    losses = run_steps(model, base, sparse, trainer, config,
                       start=steps // 2, end=steps, seed=seed)
    summary = summarize(model, base, sparse, losses, steps, policy, config)
    summary.update({
        "phase": "second", "label": label, "seed": seed,
        "capacity": capacity, "total_steps": steps, "device": "cpu",
        "cursor": {"next_step": steps},
        "checkpoint": {
            "step": payload["step"],
            "accumulation": payload.get("accumulation"),
            "data_cursor": payload.get("data_cursor"),
            "schedule_identity": payload.get("schedule_identity"),
            "identity_exact": payload.get("identity_exact", False),
        },
        "prewarm": prewarm,
    })
    write_json(out / f"second-{label}.json", summary)
    return summary


def run_direct(out: Path, config, *, steps, seed, capacity, label="direct"):
    model, base, sparse, policy, trainer = _start(
        config, seed=seed, capacity=capacity)
    losses = run_steps(model, base, sparse, trainer, config,
                       start=0, end=steps, seed=seed)
    summary = summarize(model, base, sparse, losses, steps, policy, config)
    summary.update({"phase": "direct", "label": label, "seed": seed,
                    "capacity": capacity, "total_steps": steps,
                    "device": "cpu", "cursor": {"next_step": steps}})
    write_json(out / f"{label}.json", summary)
    return summary


def _training_rows(summary):
    fields = ("step", "loss", "final_ntp", "offset2", "balance",
              "selected_rows", "zero_rows", "table_update_norm",
              "data_digest", "memory_stats")
    return {row["step"]: {key: row[key] for key in fields}
            for row in summary["losses"]}


def compare(out: Path, *, labels):
    direct = load_json(out / "direct.json")
    result = {
        "schema": "splot-T0090-012-resume-v1",
        "direct": {
            "step": direct["step"],
            "model_digest": direct["model_digest"],
            "optimizer_digest": direct["optimizer_digest"],
            "sparse_optimizer_digest": direct["sparse_optimizer_digest"],
            "rng_digest": direct["rng_digest"],
        },
        "variants": {},
    }
    all_passed = True
    for label in labels:
        path = out / f"second-{label}.json"
        if not path.exists():
            continue
        second = load_json(path)
        direct_rows = _training_rows(direct)
        second_rows = _training_rows(second)
        checks = {
            "step": direct["step"] == second["step"],
            "losses": (set(second_rows) <= set(direct_rows)
                       and all(second_rows[key] == direct_rows[key]
                               for key in second_rows)),
            "loss_coverage": (len(second_rows) == direct["step"] // 2),
            "model_digest": (direct["model_digest"]
                             == second["model_digest"]),
            "optimizer_digest": (direct["optimizer_digest"]
                                 == second["optimizer_digest"]),
            "sparse_optimizer_digest": (
                direct["sparse_optimizer_digest"]
                == second["sparse_optimizer_digest"]),
            "rng_digest": direct["rng_digest"] == second["rng_digest"],
            "memory_stats": direct["memory_stats"] == second["memory_stats"],
            "memory_config": (direct["memory_config_id"]
                              == second["memory_config_id"]),
            "checkpoint_identity": bool(
                second["checkpoint"]["identity_exact"]),
            "cursor": second["cursor"] == {"next_step": second["step"]},
            "parameters": (direct["parameter_count"]
                           == second["parameter_count"]),
        }
        passed = all(checks.values())
        all_passed = all_passed and passed
        result["variants"][label] = {
            "passed": passed,
            "checks": checks,
            "prewarm": second["prewarm"],
            "address_cache": second["address_cache"],
            "sparse_optimizer_inventory":
                second["sparse_optimizer_inventory"],
        }
    result["status"] = "passed" if all_passed and result["variants"] else "failed"
    result["limitations"] = [
        "Synthetic authored bilingual packed IDs; no corpus or quality claim.",
        "Tiny native-A2 R2 M0, FP32, CPU only; no MPS/CUDA exactness claim.",
        "Cache warmth is computational only; it is not checkpoint state.",
    ]
    write_json(out / "comparison.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", required=True,
                        choices=("first", "second", "direct", "compare"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--capacity", type=int, default=4096,
                        help="-1 keeps the reference addresser")
    parser.add_argument("--label", default=None)
    parser.add_argument("--warm", default="cold",
                        choices=("cold", "warm", "unrelated"))
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=2)
    args = parser.parse_args(argv)
    if args.steps < 2 or args.steps % 2:
        parser.error("--steps must be even and >= 2")
    torch.set_num_threads(1)
    config = tiny_config(sequence_length=args.sequence_length,
                         batch_size=args.batch,
                         accumulation=args.accumulation)
    capacity = None if args.capacity < 0 else args.capacity
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "first":
        run_first(args.out, config, steps=args.steps, seed=args.seed,
                  capacity=capacity)
    elif args.mode == "second":
        label = args.label or args.warm
        run_second(args.out, config, steps=args.steps, seed=args.seed,
                   capacity=capacity, label=label, warm=args.warm)
    elif args.mode == "direct":
        run_direct(args.out, config, steps=args.steps, seed=args.seed,
                   capacity=capacity, label=args.label or "direct")
    else:
        labels = args.label.split(",") if args.label else (
            "cold", "warm", "unrelated")
        compare(args.out, labels=labels)


if __name__ == "__main__":
    main()
