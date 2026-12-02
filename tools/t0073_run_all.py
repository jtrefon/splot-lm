"""T0073 foreground six-arm orchestrator with global deadline and no retries."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ORDER = [(42, "I0"), (42, "I1"), (43, "I1"), (43, "I0"),
         (44, "I0"), (44, "I1")]


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              allow_nan=False) + "\n")
    tmp.replace(path)


def sup(base, deadline, stage, live, prefix, child):
    return [sys.executable, str(TOOLS / "t0066_supervisor.py"),
            "--deadline", str(int(deadline)),
            "--max-rss-gib", "8",
            "--start-host-available-gib", "12",
            "--min-host-available-gib", "4",
            "--start-gpu-free-gib", "20",
            "--min-gpu-free-gib", "4",
            "--max-own-gpu-gib", "16",
            "--stage", str(stage), "--liveness", str(live),
            "--stage-timeout", "120",
            "--owner-stop", str(base / "OWNER_STOP"),
            "--stdout", str(prefix) + ".stdout",
            "--stderr", str(prefix) + ".stderr",
            "--log", str(prefix) + ".supervisor.jsonl",
            "--", *child]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--preflight-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--launch-epoch", required=True, type=int)
    parser.add_argument("--hard-seconds", type=int, default=14400)
    parser.add_argument("--reserve-seconds", type=int, default=1800)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--budget-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    identity = load(args.preflight_dir / "identity.json")
    timing = {arm: load(root / f"timing-{arm}" / "timing.json")
              for arm in ("I0", "I1")}
    p90 = max(timing["I0"]["step_seconds"]["p90"],
              timing["I1"]["step_seconds"]["p90"])
    val = max(timing["I0"]["validation_seconds"],
              timing["I1"]["validation_seconds"])
    ckpt = max(timing["I0"]["checkpoint_seconds"],
               timing["I1"]["checkpoint_seconds"])
    forecasts = {}
    total = 0.0
    for seed, arm in ORDER:
        steps = identity["plans"][str(seed)]["summary"]["steps"]
        train = steps * p90 * 1.25
        eval_side = 4 * val + 120 + 3 * ckpt
        arm_total = train + eval_side
        forecasts[f"seed{seed}-{arm}"] = {
            "steps": steps, "train_forecast_seconds": train,
            "eval_forecast_seconds": eval_side,
            "arm_forecast_seconds": arm_total}
        total += arm_total
    total += 600  # handover/evidence
    now = int(time.time())
    remaining = args.launch_epoch + args.hard_seconds - now
    budget = {
        "schema": "splot-t0073-budget-v1",
        "launch_epoch": args.launch_epoch,
        "hard_deadline_epoch": args.launch_epoch + args.hard_seconds,
        "checked_epoch": now, "remaining_seconds": remaining,
        "reserve_seconds": args.reserve_seconds,
        "p90_step_seconds": p90, "validation_seconds": val,
        "checkpoint_seconds": ckpt,
        "forecast_seconds": total,
        "forecast_plus_reserve_seconds": total + args.reserve_seconds,
        "arms": forecasts,
        "passed": total + args.reserve_seconds <= remaining,
        "note": "six common 6M arms, 25% training reserve, four full validations per arm, panel/routing/natural/handover",
    }
    write(root / "budget.json", budget)
    print(json.dumps(budget, indent=2), flush=True)
    if not budget["passed"] or args.budget_only:
        raise SystemExit(0 if budget["passed"] else 1)
    result = {"schema": "splot-t0073-orchestrator-v1",
              "budget": budget, "arms": {}, "status": "running"}
    write(root / "orchestrator.json", result)
    for seed, arm in ORDER:
        arm_id = f"seed{seed}-{arm}"
        remaining = args.launch_epoch + args.hard_seconds - int(time.time())
        estimate = forecasts[arm_id]["arm_forecast_seconds"]
        if remaining < estimate + args.reserve_seconds + 120:
            result["arms"][arm_id] = {"status": "skipped_insufficient_time",
                                      "remaining_seconds": remaining,
                                      "forecast_seconds": estimate}
            result["status"] = "stopped_budget"
            write(root / "orchestrator.json", result)
            print("STOP insufficient global time", arm_id, flush=True)
            raise SystemExit(1)
        arm_dir = root / "arms" / arm_id
        config = args.preflight_dir / f"config-{arm}-seed{seed}.json"
        plan = args.preflight_dir / f"plan-seed{seed}.json"
        stage = root / f"{arm_id}.stage.json"
        live = root / f"{arm_id}.live.json"
        started = int(time.time())
        train_deadline = min(1800, remaining - args.reserve_seconds)
        command = [sys.executable, str(TOOLS / "t0073_train.py"),
                   "--dataset-root", str(args.dataset_root),
                   "--manifest-sha256", args.manifest_sha256,
                   "--config", str(config), "--plan", str(plan),
                   "--out", str(arm_dir), "--device", args.device,
                   "--stage", str(stage), "--liveness", str(live)]
        completed = subprocess.run(sup(root, train_deadline, stage, live,
                                       root / f"{arm_id}-train", command),
                                   check=False)
        result["arms"].setdefault(arm_id, {})["train"] = {
            "exit": completed.returncode, "seconds": int(time.time()) - started,
            "deadline_seconds": train_deadline}
        write(root / "orchestrator.json", result)
        if completed.returncode != 0:
            result["arms"][arm_id]["status"] = "train_failed"
            result["status"] = "failed"
            write(root / "orchestrator.json", result)
            raise SystemExit(1)
        remaining = args.launch_epoch + args.hard_seconds - int(time.time())
        eval_deadline = min(900, remaining - args.reserve_seconds)
        if eval_deadline < 180:
            result["arms"][arm_id]["status"] = "eval_insufficient_time"
            result["status"] = "stopped_budget"
            write(root / "orchestrator.json", result)
            raise SystemExit(1)
        eval_dir = arm_dir / "eval"
        command = [sys.executable, str(TOOLS / "t0073_eval.py"),
                   "--arm-dir", str(arm_dir), "--config", str(config),
                   "--dataset-root", str(args.dataset_root),
                   "--manifest-sha256", args.manifest_sha256,
                   "--panel", str(args.panel), "--prompts", str(args.prompts),
                   "--out", str(eval_dir), "--device", args.device,
                   "--checkpoints", "1000000,3000000,final",
                   "--initial", "--natural", "--skip-full-final",
                   "--stage", str(stage), "--liveness", str(live)]
        eval_started = int(time.time())
        completed = subprocess.run(sup(root, eval_deadline, stage, live,
                                       root / f"{arm_id}-eval", command),
                                   check=False)
        result["arms"][arm_id]["eval"] = {
            "exit": completed.returncode,
            "seconds": int(time.time()) - eval_started,
            "deadline_seconds": eval_deadline}
        if completed.returncode != 0:
            result["arms"][arm_id]["status"] = "eval_failed"
            result["status"] = "failed"
            write(root / "orchestrator.json", result)
            raise SystemExit(1)
        result["arms"][arm_id]["status"] = "completed"
        write(root / "orchestrator.json", result)
        print("ARM COMPLETE", arm_id,
              result["arms"][arm_id], flush=True)
    result["status"] = "completed"
    result["completed_epoch"] = int(time.time())
    write(root / "orchestrator.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
