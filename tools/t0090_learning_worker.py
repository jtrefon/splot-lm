"""T0090/009 actual-shape worker for resume/digest/cost qualification.

One fresh process owns one arm and one bounded update sequence.  The preflight
spawns direct and 2+2 split workers and compares strict checkpoint payloads
without trusting in-process memory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0090_learning_common as common


def _digest_payload(payload):
    return {
        "step": int(payload["step"]),
        "cursor": payload.get("data_cursor"),
        "model": common.state_tensor_digest(payload["model"]),
        "base_optimizer": common.state_tensor_digest(
            payload["base_optimizer"]),
        "sparse_optimizer": (common.state_tensor_digest(
            payload["sparse_optimizer"])
            if payload.get("sparse_optimizer") is not None else None),
        "torch_rng": common.state_tensor_digest(payload["torch_rng"]),
        "python_rng": common.state_tensor_digest(payload["python_rng"]),
        "device_rng": (common.state_tensor_digest(payload["device_rng"])
                       if payload.get("device_rng") is not None else None),
        "policy": payload.get("policy"),
        "optimizer_identity": payload.get("optimizer_identity"),
        "topology": payload.get("topology"),
        "config": payload.get("config"),
        "accumulation": payload.get("accumulation"),
        "memory_stats": payload.get("memory_stats"),
        "memory_transaction_stats": payload.get("memory_transaction_stats"),
        "sparse_identity": payload.get("sparse_identity"),
    }


def run(args):
    config = common.load_config(args.config)
    config["arm"] = args.arm
    if torch.device(args.device).type == "cuda":
        common.configure_cuda(args.device, args.allocator_fraction)
    stream = common.t92.schedule_lib.streamlib.IndependentStream.open(
        args.stream, common.MANIFEST)
    schedule = common.make_schedule(stream, args.plan)
    model = common.build_model(config, args.arm, args.device)
    trainer = common.build_trainer(model, config)
    cursor = schedule.cursor_state(0)
    base_step = 0
    history = []
    if args.resume is not None:
        payload = torch.load(args.resume, map_location="cpu",
                             weights_only=True)
        saved_step = int(payload["step"])
        saved_cursor = payload["data_cursor"]
        schedule.validate_cursor(saved_cursor)
        recovered = trainer.recover_from_checkpoint(
            args.resume, config=config, expected_step=saved_step,
            expected_cursor=saved_cursor,
            expected_schedule=schedule.identity)
        cursor = recovered["data_cursor"]
        base_step = saved_step
    start_cursor = dict(cursor)
    rows = []
    started = time.perf_counter()
    completed = 0
    for window in common.iter_updates(schedule, cursor["next_plan_index"]):
        if completed >= args.updates:
            break
        actual = tuple(window.actual_batches)
        if not actual:
            continue
        microbatches = [common.collate(batch.actual_blocks, args.device)
                        for batch in actual]
        timings = {}
        step_started = time.perf_counter()
        result = trainer.step(
            microbatches, final_window=len(actual) < common.ACCUM_STEPS,
            timings=timings)
        common.sync(args.device)
        step_seconds = time.perf_counter() - step_started
        completed += 1
        cursor = window.cursor
        rows.append({
            "update": completed,
            "batches": len(actual),
            "blocks": sum(len(batch.actual_blocks) for batch in actual),
            "content_tokens": sum(int(batch.content_tokens)
                                  for batch in actual),
            "ntp_labels": result.ntp_count,
            "a2_labels": result.offset2_count,
            "loss": result.loss,
            "grad_norm": result.base_grad_norm,
            "step_seconds": step_seconds,
            "phase_seconds": {key: timings[key] for key in sorted(timings)},
            "selected_rows": result.selected_rows,
            "zero_rows": result.zero_rows,
            "table_update_max_abs": result.table_update_max_abs,
            "peak_allocated_bytes": (
                torch.cuda.max_memory_allocated(args.device)
                if torch.device(args.device).type == "cuda" else None),
            "peak_reserved_bytes": (
                torch.cuda.max_memory_reserved(args.device)
                if torch.device(args.device).type == "cuda" else None),
        })
    elapsed = time.perf_counter() - started
    checkpoint = None
    if args.save_checkpoint is not None:
        trainer.save_checkpoint(
            args.save_checkpoint, step=base_step + completed,
            config=config, data_cursor=cursor,
            schedule_identity=schedule.identity,
            extra={"worker": True, "updates_in_process": completed,
                   "run_id": args.run_id})
        checkpoint = _digest_payload(torch.load(
            args.save_checkpoint, map_location="cpu", weights_only=True))
    summary = {
        "schema": "splot-t0090-learning-worker-v1",
        "arm": args.arm,
        "seed": int(config["training"]["seed"]),
        "run_id": args.run_id,
        "device": args.device,
        "updates": completed,
        "elapsed_seconds": elapsed,
        "start_cursor": start_cursor,
        "cursor": cursor,
        "rows": rows,
        "model_digest": common.t92.parameter_digest(model),
        "base_optimizer_digest": common.t90.optimizer_digest(
            trainer.base_optimizer),
        "sparse_optimizer_digest": (
            common.t90.optimizer_digest(trainer.sparse_optimizer)
            if trainer.sparse_optimizer is not None else None),
        "rng_digest": common.rng_digest(args.device),
        "memory_stats": (model.memory_stats()
                         if getattr(model, "memory", None) is not None
                         else None),
        "memory_counters": (model.memory_counters()
                            if getattr(model, "memory", None) is not None
                            else None),
        "memory_transaction_stats": (
            model.memory.transaction_stats()
            if getattr(model, "memory", None) is not None else None),
        "trainer_policy": trainer.policy(),
        "optimizer_identity": trainer.optimizer_identity(),
        "topology": trainer.topology_identity(),
        "checkpoint": checkpoint,
        "finite": all(bool(torch.isfinite(parameter).all())
                      for parameter in model.parameters()),
        "peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(args.device)
            if torch.device(args.device).type == "cuda" else None),
        "peak_reserved_bytes": (
            torch.cuda.max_memory_reserved(args.device)
            if torch.device(args.device).type == "cuda" else None),
    }
    common.write(args.out, summary)
    print(json.dumps({key: summary[key] for key in (
        "arm", "run_id", "updates", "elapsed_seconds", "model_digest",
        "rng_digest", "finite")}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=common.ARMS)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=0.5)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
