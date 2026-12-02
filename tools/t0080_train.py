#!/usr/bin/env python3
"""T0080 fresh-process 2+2 vs 4-step SPLOT A2 qualification.

Modes are deliberately separate processes:
  first   create/init model, run the first half, write checkpoint
  second  load checkpoint, restore model/optimizer/RNG/cursor, run the rest
  direct  create/init model and run all steps in one process
  compare verify direct == first+second exactly

The synthetic batches are deterministic functions of the step; this is an
execution/resume qualification, not a learning or quality experiment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from t0080_common import (build_stable, load_checkpoint, save_checkpoint,
                          summarize, train_step, TINY_CONFIG)


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _model(algorithm: str, seed: int):
    model = build_stable(seed=seed, algorithm=algorithm)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=TINY_CONFIG["training"]["lr"])
    return model, optimizer


def run_first(out: Path, *, steps: int, seed: int, algorithm: str) -> dict:
    model, optimizer = _model(algorithm, seed)
    losses = [train_step(model, optimizer, step, TINY_CONFIG, seed=seed)
              for step in range(steps // 2)]
    save_checkpoint(out / "checkpoint.pt", model, optimizer, steps // 2,
                    TINY_CONFIG)
    summary = summarize(model, optimizer, losses, steps // 2)
    summary.update({"phase": "first", "algorithm": algorithm, "seed": seed,
                    "total_steps": steps})
    _write(out / "first.json", summary)
    return summary


def run_second(out: Path, *, steps: int, seed: int, algorithm: str) -> dict:
    payload = load_checkpoint(out / "checkpoint.pt")
    config = payload["config"]
    model = build_stable(config=config, seed=seed, algorithm=algorithm)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=config["training"]["lr"])
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    if payload["step"] != steps // 2:
        raise ValueError("checkpoint cursor does not match the split point")
    losses = [train_step(model, optimizer, step, config, seed=seed)
              for step in range(steps // 2, steps)]
    summary = summarize(model, optimizer, losses, steps)
    summary.update({"phase": "second", "algorithm": algorithm, "seed": seed,
                    "total_steps": steps})
    _write(out / "second.json", summary)
    return summary


def run_direct(out: Path, *, steps: int, seed: int, algorithm: str) -> dict:
    model, optimizer = _model(algorithm, seed)
    losses = [train_step(model, optimizer, step, TINY_CONFIG, seed=seed)
              for step in range(steps)]
    summary = summarize(model, optimizer, losses, steps)
    summary.update({"phase": "direct", "algorithm": algorithm, "seed": seed,
                    "total_steps": steps})
    _write(out / "direct.json", summary)
    return summary


def compare(out: Path) -> dict:
    direct = json.loads((out / "direct.json").read_text())
    first = json.loads((out / "first.json").read_text())
    second = json.loads((out / "second.json").read_text())
    resumed_losses = first["losses"] + second["losses"]
    checks = {
        "step": direct["step"] == second["step"],
        "loss_count": len(direct["losses"]) == len(resumed_losses),
        "losses": direct["losses"] == resumed_losses,
        "model_digest": direct["model_digest"] == second["model_digest"],
        "optimizer_digest":
            direct["optimizer_digest"] == second["optimizer_digest"],
        "rng_digest": direct["rng_digest"] == second["rng_digest"],
        "cursor": first["step"] == len(first["losses"]),
    }
    result = {
        "schema": "splot-T0080-resume-qualification-v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "direct": {key: direct[key] for key in
                   ("step", "model_digest", "optimizer_digest", "rng_digest")},
        "resumed": {key: second[key] for key in
                    ("step", "model_digest", "optimizer_digest", "rng_digest")},
        "losses": direct["losses"],
        "limitations": [
            "Synthetic deterministic batches, not a corpus or learning result.",
            "CPU-only tiny model; no performance or quality claim.",
            "This qualifies model/optimizer/RNG/cursor continuation only.",
        ],
    }
    _write(out / "comparison.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", required=True,
                        choices=("first", "second", "direct", "compare"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--algorithm", choices=("scan", "chunk64"),
                        default="scan")
    args = parser.parse_args(argv)
    if args.steps < 2 or args.steps % 2:
        parser.error("--steps must be an even integer >= 2")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "first":
        result = run_first(args.out, steps=args.steps, seed=args.seed,
                           algorithm=args.algorithm)
    elif args.mode == "second":
        result = run_second(args.out, steps=args.steps, seed=args.seed,
                            algorithm=args.algorithm)
    elif args.mode == "direct":
        result = run_direct(args.out, steps=args.steps, seed=args.seed,
                            algorithm=args.algorithm)
    else:
        result = compare(args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.mode == "compare" and result["status"] != "passed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
