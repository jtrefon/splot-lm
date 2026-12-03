#!/usr/bin/env python3
"""T0090 actual SPLOT M0 fresh-process 2+2 vs 4 checkpoint qualification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from t0090_common import (build_m0, build_optimizers, load_checkpoint,
                          load_config, move_optimizer_state, save_checkpoint,
                          summarize, train_step)


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _start(config: dict, seed: int, device: str):
    model = build_m0(config, seed=seed, device=device)
    base, sparse, policy = build_optimizers(model, config)
    return model, base, sparse, policy


def run_first(out: Path, config: dict, *, steps: int, seed: int,
              device: str) -> dict:
    model, base, sparse, policy = _start(config, seed, device)
    losses = [train_step(model, base, sparse, step, config, seed=seed,
                         device=device) for step in range(steps // 2)]
    save_checkpoint(out / "checkpoint.pt", model, base, sparse, steps // 2,
                    config)
    summary = summarize(model, base, sparse, losses, steps // 2, policy,
                        config)
    summary.update({"phase": "first", "seed": seed, "total_steps": steps,
                    "device": device})
    _write(out / "first.json", summary)
    return summary


def run_second(out: Path, config: dict, *, steps: int, seed: int,
               device: str) -> dict:
    payload = load_checkpoint(out / "checkpoint.pt")
    config = payload["config"]
    model = build_m0(config, seed=seed, device=device)
    base, sparse, policy = build_optimizers(model, config)
    model.load_state_dict(payload["model"])
    base.load_state_dict(payload["base_optimizer"])
    sparse.load_state_dict(payload["sparse_optimizer"])
    move_optimizer_state(base, device)
    if device == "mps":
        torch.mps.synchronize()
    if payload["step"] != steps // 2:
        raise ValueError("checkpoint cursor does not match split")
    if payload["memory_config_id"] != model.memory_addresser.config_id:
        raise ValueError("checkpoint memory config mismatch")
    model.restore_memory_counters(payload["memory_stats"])
    model.memory.restore_transaction_stats(
        payload["memory_transaction_stats"])
    losses = [train_step(model, base, sparse, step, config, seed=seed,
                         device=device)
              for step in range(steps // 2, steps)]
    summary = summarize(model, base, sparse, losses, steps, policy, config)
    summary.update({"phase": "second", "seed": seed, "total_steps": steps,
                    "device": device})
    _write(out / "second.json", summary)
    return summary


def run_direct(out: Path, config: dict, *, steps: int, seed: int,
               device: str) -> dict:
    model, base, sparse, policy = _start(config, seed, device)
    losses = [train_step(model, base, sparse, step, config, seed=seed,
                         device=device) for step in range(steps)]
    summary = summarize(model, base, sparse, losses, steps, policy, config)
    summary.update({"phase": "direct", "seed": seed, "total_steps": steps,
                    "device": device})
    _write(out / "direct.json", summary)
    return summary


def compare(out: Path) -> dict:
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
        "cursor": first["step"] == len(first["losses"]),
        "device": direct["device"] == second["device"] == first["device"],
        "config": direct["config"] == second["config"],
        "shape": (direct["config"]["training"]["sequence_length"]
                  == second["config"]["training"]["sequence_length"]
                  and direct["config"]["training"]["batch_size"]
                  == second["config"]["training"]["batch_size"]),
        "partition": (direct["optimizer_policy"].get("partition")
                      == second["optimizer_policy"].get("partition")),
        "memory_config": (direct["memory_config_id"]
                          == second["memory_config_id"]),
        "memory_stats": direct["memory_stats"] == second["memory_stats"],
        "table_digest": direct["memory_stats"]["table_bytes"]
        == second["memory_stats"]["table_bytes"],
        "optimizer_finite": second["optimizer_inventory"]["total"]["finite"],
        "sparse_finite": second["sparse_optimizer_inventory"]["finite"],
    }
    result = {
        "schema": "splot-T0090-resume-qualification-v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "direct": {key: direct[key] for key in
                   ("step", "model_digest", "optimizer_digest",
                    "sparse_optimizer_digest", "rng_digest",
                    "parameter_count", "trainable_parameter_count")},
        "resumed": {key: second[key] for key in
                    ("step", "model_digest", "optimizer_digest",
                     "sparse_optimizer_digest", "rng_digest",
                     "parameter_count", "trainable_parameter_count")},
        "losses": direct["losses"],
        "optimizer_policy": second["optimizer_policy"],
        "optimizer_inventory": second["optimizer_inventory"],
        "sparse_optimizer_inventory": second["sparse_optimizer_inventory"],
        "device": second["device"],
        "config": second["config"],
        "limitations": [
            "Synthetic authored packed data; no corpus training or quality.",
            "Actual V16k model shape and native A2/Muon/AdamW state.",
            "This qualifies model/table/base and sparse optimizer/RNG/cursor/"
            "data-order continuation, not convergence.",
        ],
    }
    _write(out / "comparison.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--mode", required=True,
                        choices=("first", "second", "direct", "compare"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args(argv)
    if args.steps < 2 or args.steps % 2:
        parser.error("--steps must be an even integer >= 2")
    if args.device == "mps" and not (
            torch.backends.mps.is_built()
            and torch.backends.mps.is_available()):
        print(json.dumps({"status": "blocked",
                          "reason": "MPS unavailable; no fallback"}))
        return 3
    config = load_config(args.config)
    if args.sequence_length is not None:
        config["training"]["sequence_length"] = args.sequence_length
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "first":
        result = run_first(args.out, config, steps=args.steps, seed=args.seed,
                           device=args.device)
    elif args.mode == "second":
        result = run_second(args.out, config, steps=args.steps,
                            seed=args.seed, device=args.device)
    elif args.mode == "direct":
        result = run_direct(args.out, config, steps=args.steps,
                            seed=args.seed, device=args.device)
    else:
        result = compare(args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if args.mode != "compare" or result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
