#!/usr/bin/env python3
"""T0090 attempt-003 fresh-process accumulated M0 checkpoint recovery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from optimizers import optimizer_state_inventory
from splot.m0_training import load_m0_checkpoint, save_m0_checkpoint
from t0090_readiness_common import (build_arm, build_trainer,
                                    make_microbatches, summarize)
from t0090_common import batch_digest


def _write(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _run(model, base, sparse, trainer, config, *, start, end, seed,
         accumulation):
    losses = []
    for step in range(start, end):
        batches = make_microbatches(config, step=step, seed=seed,
                                    accumulation=accumulation, device="cpu",
                                    length=config["training"]["sequence_length"])
        digest = batch_digest(
            tuple(batch[0] for batch in batches),
            {key: torch.cat([batch[1][key] for batch in batches], dim=1)
             for key in batches[0][1]})
        result = trainer.step(batches).__dict__
        losses.append({
            "step": step,
            "loss": result["loss"],
            "micro_losses": result["micro_losses"],
            "balance": result["balance"],
            "selected_rows": result["selected_rows"],
            "data_digest": digest,
            "memory_stats": (model.memory_stats()
                             if getattr(model, "memory", None) is not None
                             else None),
        })
    return losses


def _schedule(config, seed):
    return {
        "name": "t0090-authored-bilingual",
        "fixture": "bilingual-v1",
        "seed": int(seed),
        "length": int(config["training"]["sequence_length"]),
        "order": "step-major",
    }


def _start(config, seed, arm):
    model, base, sparse, policy = build_arm(
        config, arm, seed=seed, device="cpu")
    trainer = build_trainer(model, base, sparse, config,
                            config["training"]["accumulation"])
    return model, base, sparse, policy, trainer


def run_first(out, config, *, steps, seed, arm):
    model, base, sparse, policy, trainer = _start(config, seed, arm)
    accumulation = config["training"]["accumulation"]
    losses = _run(model, base, sparse, trainer, config, start=0,
                  end=steps // 2, seed=seed, accumulation=accumulation)
    trainer.save_checkpoint(
        out / "checkpoint.pt", step=steps // 2, config=config,
        data_cursor={"next_step": steps // 2},
        schedule_identity=_schedule(config, seed))
    summary = summarize(model, base, sparse, losses, steps // 2, policy,
                        config, accumulation)
    summary.update({"phase": "first", "seed": seed, "total_steps": steps,
                    "device": "cpu",
                    "schedule_identity": _schedule(config, seed)})
    _write(out / "first.json", summary)
    return summary


def run_second(out, config, *, steps, seed, arm):
    model, base, sparse, policy, trainer = _start(config, seed, arm)
    payload = trainer.recover_from_checkpoint(
        out / "checkpoint.pt", config=config,
        expected_step=steps // 2,
        expected_cursor={"next_step": steps // 2},
        expected_schedule=_schedule(config, seed))
    if payload["step"] != steps // 2:
        raise ValueError("checkpoint cursor does not match split")
    if payload["accumulation"] != config["training"]["accumulation"]:
        raise ValueError("checkpoint accumulation mismatch")
    if payload["data_cursor"] != {"next_step": steps // 2}:
        raise ValueError("checkpoint data cursor mismatch")
    accumulation = payload["accumulation"]
    losses = _run(model, base, sparse, trainer, config,
                  start=steps // 2, end=steps, seed=seed,
                  accumulation=accumulation)
    summary = summarize(model, base, sparse, losses, steps, policy, config,
                        accumulation)
    summary.update({
        "phase": "second", "seed": seed, "total_steps": steps,
        "device": "cpu", "cursor": {"next_step": steps},
        "checkpoint_accumulation": payload["accumulation"],
        "identity_exact": payload.get("identity_exact", False),
        "schedule_identity": payload.get("schedule_identity"),
        "device_rng_migrated": payload.get("device_rng_migrated", False),
        "checkpoint_metadata": {
            "step": payload["step"],
            "accumulation": payload["accumulation"],
            "data_cursor": payload["data_cursor"],
            "schedule_identity": payload.get("schedule_identity"),
            "identity_exact": payload.get("identity_exact", False),
            "device_rng_migrated": payload.get("device_rng_migrated", False)}})
    _write(out / "second.json", summary)
    return summary


def run_direct(out, config, *, steps, seed, arm):
    model, base, sparse, policy, trainer = _start(config, seed, arm)
    accumulation = config["training"]["accumulation"]
    losses = _run(model, base, sparse, trainer, config, start=0, end=steps,
                  seed=seed, accumulation=accumulation)
    summary = summarize(model, base, sparse, losses, steps, policy, config,
                        accumulation)
    summary.update({"phase": "direct", "seed": seed, "total_steps": steps,
                    "device": "cpu", "cursor": {"next_step": steps},
                    "checkpoint_accumulation": accumulation})
    _write(out / "direct.json", summary)
    return summary


def compare(out):
    direct = json.loads((out / "direct.json").read_text())
    first = json.loads((out / "first.json").read_text())
    second = json.loads((out / "second.json").read_text())
    resumed_losses = first["losses"] + second["losses"]
    first_data = [row["data_digest"] for row in first["losses"]]
    second_data = [row["data_digest"] for row in second["losses"]]
    direct_data = [row["data_digest"] for row in direct["losses"]]
    checks = {
        "step": direct["step"] == second["step"],
        "loss_count": len(direct["losses"]) == len(resumed_losses),
        "losses": direct["losses"] == resumed_losses,
        "data_order": direct_data == first_data + second_data,
        "model_digest": direct["model_digest"] == second["model_digest"],
        "optimizer_digest":
            direct["optimizer_digest"] == second["optimizer_digest"],
        "sparse_optimizer_digest":
            direct["sparse_optimizer_digest"]
            == second["sparse_optimizer_digest"],
        "rng_digest": direct["rng_digest"] == second["rng_digest"],
        "cursor": (first["step"] == len(first["losses"])
                   and second["cursor"] == {"next_step": second["step"]}
                   and direct["cursor"] == {"next_step": direct["step"]}),
        "device": direct["device"] == second["device"] == first["device"],
        "config": direct["config"] == second["config"],
        "accumulation": (direct["accumulation"] == second["accumulation"]
                         == first["accumulation"] == 2),
        "pass_routers": (direct["pass_routers"] == second["pass_routers"]
                         == first["pass_routers"]
                         and direct["pass_routers"] in (1, 2)),
        "parameter_count": (direct["parameter_count"]
                            == second["parameter_count"]),
        "partition": (direct["optimizer_policy"].get("partition")
                      == second["optimizer_policy"].get("partition")),
        "optimizer_finite": second["optimizer_inventory"]["total"]["finite"],
        "device_rng_migrated": second.get("device_rng_migrated") is False,
        "identity_exact": second.get("identity_exact") is True,
        "schedule_identity": (second.get("schedule_identity")
                              == first.get("schedule_identity")),
    }
    if second["memory_stats"] is not None:
        checks.update({
            "memory_config": (direct["memory_config_id"]
                              == second["memory_config_id"]),
            "memory_stats": direct["memory_stats"] == second["memory_stats"],
            "table_bytes": (direct["memory_stats"]["table_bytes"]
                            == second["memory_stats"]["table_bytes"]),
        })
    if second["sparse_optimizer_inventory"] is not None:
        checks.update({
            "sparse_generation": (
                second["sparse_optimizer_inventory"]["generation"] == 4),
            "sparse_transactions": (
                second["sparse_optimizer_inventory"]["transactions"] == 4),
            "sparse_finite": second["sparse_optimizer_inventory"]["finite"],
        })
    result = {
        "schema": "splot-T0090-readiness-resume-v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "direct": {key: direct[key] for key in
                   ("step", "model_digest", "optimizer_digest",
                    "sparse_optimizer_digest", "rng_digest",
                    "parameter_count", "pass_routers", "cursor")},
        "resumed": {key: second[key] for key in
                    ("step", "model_digest", "optimizer_digest",
                     "sparse_optimizer_digest", "rng_digest",
                     "parameter_count", "pass_routers", "cursor")},
        "losses": direct["losses"],
        "optimizer_policy": second["optimizer_policy"],
        "optimizer_inventory": second["optimizer_inventory"],
        "sparse_optimizer_inventory": second["sparse_optimizer_inventory"],
        "memory_stats": second["memory_stats"],
        "checkpoint": second.get("checkpoint_metadata"),
        "config": second["config"],
        "limitations": [
            "Synthetic authored bilingual packed IDs; no corpus or quality.",
            "Actual V16k shape, R2/A2+balance, native Muon/AdamW and M0.",
            "Fresh-process CPU exactness only; no MPS or CUDA exact claim.",
        ],
    }
    _write(out / "comparison.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--mode", required=True,
                        choices=("first", "second", "direct", "compare"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arm", default="m0_router")
    parser.add_argument("--sequence-length", type=int, default=128)
    args = parser.parse_args(argv)
    if args.steps < 2 or args.steps % 2:
        parser.error("--steps must be even and >= 2")
    config = json.loads(args.config.read_text())
    config["training"]["sequence_length"] = args.sequence_length
    config["training"]["batch_size"] = 1
    config["training"]["accumulation"] = 2
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "first":
        result = run_first(args.out, config, steps=args.steps,
                           seed=args.seed, arm=args.arm)
    elif args.mode == "second":
        result = run_second(args.out, config, steps=args.steps,
                            seed=args.seed, arm=args.arm)
    elif args.mode == "direct":
        result = run_direct(args.out, config, steps=args.steps,
                            seed=args.seed, arm=args.arm)
    else:
        result = compare(args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if args.mode != "compare" or result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
