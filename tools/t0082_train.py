"""T0082 fresh matched A2 24M arm trainer (one owned worker)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0056_pretraining as t56
import t0066_mtp_common as mtp
import t0073_common as common
import t0082_common as c82
import corpus_bridge_v4 as bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=.5)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("arm output must be empty")
    config = common.strict_load(args.config)
    plan_doc = common.strict_load(args.plan)
    plan = plan_doc["plan"]
    summary = common.plan_summary(plan, plan_doc["summary"]["content_targets"])
    if summary["content_targets"] != plan_doc["summary"]["content_targets"]:
        raise RuntimeError("plan content summary mismatch")
    if summary["repeated_blocks"]:
        raise RuntimeError("plan repeats a block")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    if dataset.manifest_sha256 != c82.MANIFEST:
        raise RuntimeError("manifest pin mismatch")
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            args.allocator_fraction, torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(args.device)
    else:
        total = 0
    heartbeat = mtp.Heartbeat(args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()
    stop = threading.Event()

    def progress():
        while not stop.wait(2.0):
            step = 0
            history = out / "history.jsonl"
            if history.is_file():
                with history.open("rb") as handle:
                    step = sum(1 for _ in handle)
            if args.stage is not None:
                mtp.write_atomic(args.stage, {
                    "updated_monotonic": time.monotonic(),
                    "phase": "train" if step else "initial",
                    "step": step, "updates": len(plan)})

    thread = threading.Thread(target=progress, daemon=True)
    thread.start()
    try:
        report = t56.train_arm(config, dataset, plan, out=out,
                               device=args.device, milestones=(6_000_000,
                                                                12_000_000))
    finally:
        stop.set()
        thread.join(timeout=3.0)
        if heartbeat is not None:
            heartbeat.stop()
    if args.stage is not None:
        mtp.write_atomic(args.stage, {"updated_monotonic": time.monotonic(),
                                      "phase": "done", "step": len(plan),
                                      "updates": len(plan)})
    report["t0082"] = {
        "source_commit": None,
        "arm": "I1" if config["recurrence"]["injection"] == "convex" else "I0",
        "plan_summary": summary,
        "plan_sha256": hashlib.sha256(
            common.canonical(plan)).hexdigest(),
        "config_sha256": common.canonical_sha(config),
        "allocator_fraction": args.allocator_fraction,
        "allocator_cap_bytes": int(total * args.allocator_fraction),
        "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
        "process_peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        "full_wall_seconds": time.perf_counter() - started,
        "test_blocks_read": False,
    }
    common.write_json(out / "run.json", report)
    print(json.dumps({"arm": report["t0082"]["arm"], "steps": report["steps"],
                      "content_targets": report["unique_content_targets"],
                      "final_bpb": report["validation_final"]["total"]["content_bpb"],
                      "wall_seconds": report["wall_seconds"],
                      "full_wall_seconds": report["t0082"]["full_wall_seconds"],
                      "peak_allocated": report["t0082"]["process_peak_allocated_bytes"],
                      "peak_reserved": report["t0082"]["process_peak_reserved_bytes"]},
                     indent=2))


if __name__ == "__main__":
    main()
