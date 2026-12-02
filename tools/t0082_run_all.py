"""T0082 foreground two-arm 24M ladder orchestrator."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def sup(root, deadline, stage, live, prefix, command):
    return [sys.executable, str(TOOLS / "t0066_supervisor.py"),
            "--deadline", str(int(deadline)), "--max-rss-gib", "8",
            "--start-host-available-gib", "12",
            "--min-host-available-gib", "4", "--start-gpu-free-gib", "20",
            "--min-gpu-free-gib", "4", "--max-own-gpu-gib", "16",
            "--stage", str(stage), "--liveness", str(live),
            "--stage-timeout", "120", "--owner-stop", str(root / "OWNER_STOP"),
            "--stdout", str(prefix) + ".stdout",
            "--stderr", str(prefix) + ".stderr",
            "--log", str(prefix) + ".supervisor.jsonl", "--", *command]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--preflight-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--launch-epoch", required=True, type=int)
    parser.add_argument("--hard-seconds", type=int, default=21600)
    parser.add_argument("--reserve-seconds", type=int, default=1800)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--budget-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    identity = load(args.preflight_dir / "identity.json")
    timing = load(root / "timing-I0" / "timing.json")
    p90 = timing["step_seconds"]["p90"]
    val = timing["validation_seconds"]
    ckpt = timing["checkpoint_seconds"]
    steps = identity["plan"]["steps"]
    threshold_evals = 3
    train_forecast = 2 * steps * p90 * 1.25
    eval_forecast = 2 * ((2 + threshold_evals) * val + 180 + 4 * ckpt)
    forecast = train_forecast + eval_forecast + 600
    now = int(time.time())
    remaining = args.launch_epoch + args.hard_seconds - now
    budget = {
        "schema": "splot-t0082-budget-v1",
        "launch_epoch": args.launch_epoch,
        "hard_deadline_epoch": args.launch_epoch + args.hard_seconds,
        "checked_epoch": now, "remaining_seconds": remaining,
        "reserve_seconds": args.reserve_seconds,
        "p90_step_seconds": p90, "validation_seconds": val,
        "checkpoint_seconds": ckpt, "steps": steps,
        "train_forecast_seconds": train_forecast,
        "eval_forecast_seconds": eval_forecast,
        "forecast_seconds": forecast,
        "forecast_plus_reserve": forecast + args.reserve_seconds,
        "passed": forecast + args.reserve_seconds <= remaining,
        "note": "two matched 24M arms; 25% training margin; 6/12/final full validations; panel/routing/evidence",
    }
    write(root / "budget.json", budget)
    print(json.dumps(budget, indent=2), flush=True)
    if not budget["passed"] or args.budget_only:
        raise SystemExit(0 if budget["passed"] else 1)
    result = {"schema": "splot-t0082-orchestrator-v1",
              "budget": budget, "arms": {}, "status": "running"}
    write(root / "orchestrator.json", result)
    for arm in ("I0", "I1"):
        remaining = args.launch_epoch + args.hard_seconds - int(time.time())
        if remaining < 5400 + args.reserve_seconds:
            result["status"] = "stopped_budget"
            write(root / "orchestrator.json", result)
            raise SystemExit(1)
        config = args.preflight_dir / f"config-{arm}.json"
        plan = args.preflight_dir / "plan-seed42.json"
        part1 = args.preflight_dir / "plan-part1.json"
        arm_dir = root / "arms" / arm
        stage = root / f"{arm}.stage.json"
        live = root / f"{arm}.live.json"
        started = int(time.time())
        command = [sys.executable, str(TOOLS / "t0082_train.py"),
                   "--dataset-root", str(args.dataset_root),
                   "--manifest-sha256", args.manifest_sha256,
                   "--config", str(config), "--plan", str(part1),
                   "--out", str(arm_dir), "--device", args.device,
                   "--stage", str(stage), "--liveness", str(live)]
        deadline = min(3600, remaining - args.reserve_seconds)
        proc = subprocess.run(sup(root, deadline, stage, live,
                                  root / f"{arm}-train1", command), check=False)
        result["arms"].setdefault(arm, {})["train_part1"] = {
            "exit": proc.returncode, "seconds": int(time.time()) - started,
            "deadline_seconds": deadline}
        write(root / "orchestrator.json", result)
        if proc.returncode != 0:
            result["arms"][arm]["status"] = "train_part1_failed"
            result["status"] = "failed"
            write(root / "orchestrator.json", result)
            raise SystemExit(1)
        # Preserve the 12M endpoint under a distinct name before the exact
        # continuation writes the final checkpoint.
        final = arm_dir / "checkpoint-final.pt"
        if final.is_file():
            final.rename(arm_dir / "checkpoint-part1-final.pt")
        remaining = args.launch_epoch + args.hard_seconds - int(time.time())
        started = int(time.time())
        command = [sys.executable, str(TOOLS / "t0082_continue.py"),
                   "--dataset-root", str(args.dataset_root),
                   "--manifest-sha256", args.manifest_sha256,
                   "--config", str(config), "--plan", str(plan),
                   "--checkpoint", str(arm_dir / "checkpoint-12000000.pt"),
                   "--out", str(arm_dir), "--start-step", "3060",
                   "--device", args.device,
                   "--stage", str(stage), "--liveness", str(live)]
        deadline = min(3600, remaining - args.reserve_seconds)
        proc = subprocess.run(sup(root, deadline, stage, live,
                                  root / f"{arm}-train2", command), check=False)
        result["arms"][arm]["train_part2"] = {
            "exit": proc.returncode, "seconds": int(time.time()) - started,
            "deadline_seconds": deadline}
        write(root / "orchestrator.json", result)
        if proc.returncode != 0:
            result["arms"][arm]["status"] = "train_part2_failed"
            result["status"] = "failed"
            write(root / "orchestrator.json", result)
            raise SystemExit(1)
        remaining = args.launch_epoch + args.hard_seconds - int(time.time())
        eval_started = int(time.time())
        command = [sys.executable, str(TOOLS / "t0082_eval.py"),
                   "--arm-dir", str(arm_dir), "--config", str(config),
                   "--dataset-root", str(args.dataset_root),
                   "--manifest-sha256", args.manifest_sha256,
                   "--panel", str(args.panel), "--prompts", str(
                       Path("/home/jack/splot-T0072-scratch/attempt-001/prompts.json")),
                   "--out", str(arm_dir / "eval"), "--device", args.device,
                   "--checkpoints", "6000000,12000000,final",
                   "--initial", "--stage", str(stage), "--liveness", str(live)]
        deadline = min(1800, remaining - args.reserve_seconds)
        proc = subprocess.run(sup(root, deadline, stage, live,
                                  root / f"{arm}-eval", command), check=False)
        result["arms"][arm]["eval"] = {
            "exit": proc.returncode, "seconds": int(time.time()) - eval_started,
            "deadline_seconds": deadline}
        if proc.returncode != 0:
            result["arms"][arm]["status"] = "eval_failed"
            result["status"] = "failed"
            write(root / "orchestrator.json", result)
            raise SystemExit(1)
        result["arms"][arm]["status"] = "completed"
        write(root / "orchestrator.json", result)
        print("ARM COMPLETE", arm, result["arms"][arm], flush=True)
    result["status"] = "completed"
    result["completed_epoch"] = int(time.time())
    write(root / "orchestrator.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
