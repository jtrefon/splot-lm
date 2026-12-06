"""T0092 actual 100M matched arm trainer (S, D, R).

Fresh seed42 initialization, frozen ordered 100M PL40/EN60 schedule, FP32
Muon/AdamW, B8/T512/A4, per-microbatch mean and global gradient clip 1.0.
Checkpoints are atomic and include model, optimizer, RNG, cursor and history.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0092_capability as capability
import t0092_common as common
import t0092_eval as evaluation
import t0086_production_adapter as production
from experiment import parameter_digest, restore_rng, seed_all, snapshot_rng


def _status(path, **value):
    value.setdefault("updated_unix", time.time())
    common.write(path, value)


def _eval(model, dataset, config, tokenizer, cases, cases_sha, *,
          device, out, milestone, source_commit, checkpoint_path):
    model.eval()
    validation = evaluation.evaluate_validation(
        model, dataset, config, device=device, batch_size=4,
        oracle_samples=256, routing_blocks=8)
    validation["milestone"] = milestone
    validation["checkpoint_sha256"] = common.sha_file(checkpoint_path)
    common.write(out / f"validation-{milestone}.json", validation)
    cap = {}
    # The capability adapter is deliberately CPU-only.  Score a CPU copy so
    # the training model and optimizer state are not moved off the device.
    cpu_model, _, _ = common.build_model(config, "cpu")
    cpu_model.load_state_dict({key: value.detach().cpu()
                               for key, value in model.state_dict().items()})
    for split in ("dev", "held"):
        report = capability.score_checkpoint(
            cpu_model, config, tokenizer, cases, cases_sha, split=split,
            source_commit=source_commit,
            checkpoint_sha256=validation["checkpoint_sha256"],
            checkpoint_bytes=Path(checkpoint_path).stat().st_size,
            device="cpu")
        common.write(out / f"capability-{split}-{milestone}.json", report)
        cap[split] = {key: report[key] for key in (
            "case_count", "correct", "accuracy", "coverage")}
    del cpu_model
    model.train()
    return {"validation": {
        "content_bpb": validation["total"]["content_bpb"],
        "content_labels": validation["total"]["content_labels"],
        "content_bytes": validation["total"]["content_bytes"],
        "eos_mean_nll": validation["total"]["eos_mean_nll"],
        "oracle_passed": validation["oracle"].get("passed"),
        "seconds": validation["seconds"],
    }, "capability": cap}


def _checkpoint(model, optimizer, config, schedule, update_index, cursor,
                history, out, name):
    path = out / name
    state = common.checkpoint_payload(
        arm=config["arm"], config=config, schedule=schedule,
        update_index=update_index, cursor=cursor, history=history,
        model=model, optimizer=optimizer)
    info = common.atomic_save(path, state)
    return {"path": name, **info, "update_index": update_index,
            "content_tokens": cursor["consumed_content_tokens"],
            "ntp_labels": cursor["consumed_ntp_labels"],
            "a2_labels": cursor["consumed_a2_labels"]}


def run(args):
    run_started_unix = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preflight = common.load(args.preflight)
    if not preflight.get("passed"):
        raise common.T0092Error("preflight did not pass")
    if preflight.get("manifest_sha256") != common.MANIFEST:
        raise common.T0092Error("preflight manifest mismatch")
    if preflight.get("plan_sha256") != common.PLAN:
        raise common.T0092Error("preflight plan mismatch")
    config = common.load_config(args.config)
    config["arm"] = args.arm
    if common.config_sha(config) != preflight["arms"]["arms"][args.arm][
            "config_sha256"]:
        raise common.T0092Error("config mismatch against frozen preflight")
    if args.arm == "R" and config.get("pass_routers") != 2:
        raise common.T0092Error("R arm requires pass_routers=2")
    if args.arm in ("S", "R") and config.get("model_family") != "splot":
        raise common.T0092Error("S/R require SPLOT")
    if args.arm == "D" and config.get("model_family") != "dense-ntp":
        raise common.T0092Error("D requires dense-ntp")
    stream = common.schedule_lib.streamlib.IndependentStream.open(
        args.stream, common.MANIFEST)
    schedule = common.make_schedule(stream, args.plan)
    plan_doc = common.load(args.plan)
    summary = plan_doc.get("summary", {})
    if summary.get("content_tokens") != 100_000_000:
        raise common.T0092Error("schedule is not the frozen 100M plan")
    expected_updates = ((len(plan_doc["blocks"])
                         + common.BATCH_BLOCKS * common.ACCUM_STEPS - 1)
                        // (common.BATCH_BLOCKS * common.ACCUM_STEPS))
    if torch.device(args.device).type == "cuda":
        common.configure_cuda(args.device, args.allocator_fraction)
    seed_all(common.SEED)
    model, family, _ = common.build_model(config, args.device)
    optimizer, policy, objective = common.build_optimizer_and_objective(
        model, config)
    dataset = bridge.V4Dataset.open(args.stream, common.MANIFEST)
    tokenizer = production.ProductionTokenizer(args.tokenizer)
    cases, cases_sha = capability._patched_cases(tokenizer)
    source_commit = args.source_commit
    if len(source_commit) != 40:
        raise common.T0092Error("source commit must be a 40-character SHA")

    history = common.read_jsonl(out / "history.jsonl")
    update_index = 0
    cursor = schedule.cursor_state(0)
    checkpoints = {}
    if args.resume:
        latest = out / "checkpoint-latest.pt"
        if not latest.is_file():
            raise common.T0092Error("resume requested without latest checkpoint")
        state = common.restore_checkpoint(
            latest, model=model, optimizer=optimizer, config=config,
            schedule=schedule, arm=args.arm)
        update_index = int(state["update_index"])
        cursor = state["cursor"]
        history = list(state["history"])
        schedule.validate_cursor(cursor)
        if len(history) != update_index:
            raise common.T0092Error("checkpoint history/update mismatch")
        # Discard any uncommitted tail written after the last atomic
        # checkpoint so the append-only history matches the cursor.
        (out / "history.jsonl").write_text(
            "".join(common.canonical(row) + "\n" for row in history),
            encoding="utf-8")
        for target in common.MILESTONES:
            path = out / f"checkpoint-{target:09d}.pt"
            if path.is_file():
                checkpoints[target] = {"path": path.name,
                                       "sha256": common.sha_file(path),
                                       "bytes": path.stat().st_size}
    else:
        if any(out.iterdir()):
            raise FileExistsError("fresh arm output must be empty")
        common.write(out / "run-meta.json", {
            "schema": "splot-t0092-run-meta-v1",
            "arm": args.arm,
            "family": family,
            "config": config,
            "config_sha256": common.config_sha(config),
            "manifest_sha256": common.MANIFEST,
            "plan_sha256": common.PLAN,
            "ordered_block_sha256": common.ORDERED,
            "tokenizer_sha256": common.TOKENIZER,
            "seed": common.SEED,
            "batch_blocks": common.BATCH_BLOCKS,
            "accum_steps": common.ACCUM_STEPS,
            "sequence_length": common.SEQUENCE_LENGTH,
            "clip": common.CLIP,
            "precision": "fp32",
            "real_corpus_update": True,
            "test_blocks_read": False,
            "source_commit": source_commit,
            "started_unix": run_started_unix,
            "launch_deviation": preflight.get("launch_deviation"),
        })
        _status(out / "status.json", phase="initial_eval", update=0,
                content_tokens=0, total_updates=expected_updates)
        initial = _checkpoint(model, optimizer, config, schedule, 0, cursor,
                              history, out, "checkpoint-000000000.pt")
        checkpoints[0] = initial
        _status(out / "status.json", phase="initial_eval", update=0,
                content_tokens=0, total_updates=expected_updates)
        evaluation_initial = _eval(
            model, dataset, config, tokenizer, cases, cases_sha,
            device=args.device, out=out, milestone="000M",
            source_commit=source_commit, checkpoint_path=out /
            "checkpoint-000000000.pt")
        common.write(out / "evaluation-000M.json", evaluation_initial)
        model.train()

    total_updates = expected_updates
    if args.max_updates is not None:
        total_updates = min(total_updates, args.max_updates)
    started = time.perf_counter()
    last_loss = None
    last_ntp = None
    last_a2 = None
    last_grad = None
    completed = update_index
    saved_milestones = set(int(key) for key in checkpoints if key)
    next_latest = max(1, args.checkpoint_interval)
    model.train()
    _status(out / "status.json", phase="train", update=completed,
            content_tokens=cursor["consumed_content_tokens"],
            total_updates=total_updates, arm=args.arm,
            started_unix=time.time())

    for window in common.iter_updates(schedule, cursor["next_plan_index"]):
        if completed >= total_updates:
            break
        actual = tuple(window.actual_batches)
        if not actual:
            continue
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        microbatch_losses = []
        ntp_rows = []
        a2_rows = []
        ntp_counts = []
        a2_counts = []
        data_seconds = 0.0
        for batch in actual:
            data_started = time.perf_counter()
            batch_inputs, batch_labels = common.collate(
                batch.actual_blocks, args.device)
            data_seconds += time.perf_counter() - data_started
            output = objective(model, batch_inputs, batch_labels)
            if not bool(torch.isfinite(output.total)):
                raise FloatingPointError(
                    f"nonfinite objective at update {completed + 1}")
            (output.total / len(actual)).backward()
            microbatch_losses.append(float(output.total.detach()))
            ntp_rows.append(float(output.final_ntp.detach()))
            a2_rows.append(float(output.offset2.detach()))
            ntp_counts.append(int(batch.ntp_labels))
            a2_counts.append(int(batch.a2_labels))
        grads = [parameter.grad for parameter in model.parameters()
                 if parameter.grad is not None]
        if not all(bool(torch.isfinite(grad).all()) for grad in grads):
            raise FloatingPointError(
                f"nonfinite gradient at update {completed + 1}")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), common.CLIP)
        optimizer.step()
        common.finite_model_optimizer(
            model, optimizer, f"update {completed + 1}")
        common.sync(args.device)
        completed += 1
        cursor = window.cursor
        elapsed = time.perf_counter() - step_started
        total_ntp = sum(ntp_counts)
        total_a2 = sum(a2_counts)
        row = {
            "update": completed,
            "batches": len(actual),
            "padding_batches": window.padding_batches,
            "blocks": sum(len(batch.actual_blocks) for batch in actual),
            "content_tokens": sum(batch.content_tokens for batch in actual),
            "ntp_labels": total_ntp,
            "a2_labels": total_a2,
            "content_bytes": sum(batch.content_bytes for batch in actual),
            "objective_mean": sum(microbatch_losses) / len(microbatch_losses),
            "ntp_count_weighted": (
                sum(value * count for value, count in zip(ntp_rows, ntp_counts))
                / total_ntp if total_ntp else None),
            "a2_count_weighted": (
                sum(value * count for value, count in zip(a2_rows, a2_counts))
                / total_a2 if total_a2 else None),
            "grad_norm": float(grad_norm),
            "data_seconds": data_seconds,
            "step_seconds": elapsed,
            "tokens_per_second": (sum(batch.content_tokens for batch in actual)
                                  / elapsed if elapsed else None),
            "cursor_sha256": cursor["cursor_sha256"],
            "consumed_content_tokens": cursor["consumed_content_tokens"],
            "consumed_ntp_labels": cursor["consumed_ntp_labels"],
            "consumed_a2_labels": cursor["consumed_a2_labels"],
            "peak_allocated_bytes": (torch.cuda.max_memory_allocated(args.device)
                                     if torch.device(args.device).type == "cuda"
                                     else None),
            "peak_reserved_bytes": (torch.cuda.max_memory_reserved(args.device)
                                    if torch.device(args.device).type == "cuda"
                                    else None),
            "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        history.append(row)
        common.append_jsonl(out / "history.jsonl", row, sync_now=False)
        last_loss = row["objective_mean"]
        last_ntp = row["ntp_count_weighted"]
        last_a2 = row["a2_count_weighted"]
        last_grad = row["grad_norm"]
        if completed % 10 == 0 or completed == total_updates:
            _status(out / "status.json", phase="train", update=completed,
                    content_tokens=cursor["consumed_content_tokens"],
                    total_updates=total_updates, arm=args.arm,
                    last_loss=last_loss, last_ntp=last_ntp,
                    last_a2=last_a2, last_grad_norm=last_grad,
                    tokens_per_second=row["tokens_per_second"],
                    elapsed_seconds=time.perf_counter() - started)
        if completed % args.checkpoint_interval == 0:
            checkpoint = _checkpoint(
                model, optimizer, config, schedule, completed, cursor,
                history, out, "checkpoint-latest.pt")
            checkpoints["latest"] = checkpoint
        for target in common.MILESTONES:
            if target in saved_milestones:
                continue
            if cursor["consumed_content_tokens"] >= target:
                _status(out / "status.json", phase="eval", update=completed,
                        content_tokens=cursor["consumed_content_tokens"],
                        total_updates=total_updates, milestone=target)
                checkpoint = _checkpoint(
                    model, optimizer, config, schedule, completed, cursor,
                    history, out, f"checkpoint-{target:09d}.pt")
                checkpoints[target] = checkpoint
                evaluation_result = _eval(
                    model, dataset, config, tokenizer, cases, cases_sha,
                    device=args.device, out=out, milestone=f"{target // 1_000_000:03d}M",
                    source_commit=source_commit,
                    checkpoint_path=out / f"checkpoint-{target:09d}.pt")
                common.write(out / f"evaluation-{target // 1_000_000:03d}M.json",
                             evaluation_result)
                saved_milestones.add(target)
                model.train()
                _status(out / "status.json", phase="train", update=completed,
                        content_tokens=cursor["consumed_content_tokens"],
                        total_updates=total_updates, arm=args.arm)

    if completed != total_updates:
        raise common.T0092Error(
            f"stopped after {completed} updates, expected {total_updates}")
    # Final checkpoint and evaluation even if the 100M milestone was already
    # saved at a complete update.
    final_path = out / "checkpoint-final.pt"
    final_info = _checkpoint(model, optimizer, config, schedule, completed,
                            cursor, history, out, "checkpoint-final.pt")
    checkpoints["final"] = final_info
    if 100_000_000 not in saved_milestones:
        evaluation_result = _eval(
            model, dataset, config, tokenizer, cases, cases_sha,
            device=args.device, out=out, milestone="100M",
            source_commit=source_commit, checkpoint_path=final_path)
        common.write(out / "evaluation-100M.json", evaluation_result)
    elapsed = time.perf_counter() - started
    training_only = sum(row["step_seconds"] for row in history)
    result = {
        "schema": common.SCHEMA,
        "arm": args.arm,
        "family": family,
        "config_sha256": common.config_sha(config),
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "source_commit": source_commit,
        "seed": common.SEED,
        "batch_blocks": common.BATCH_BLOCKS,
        "accum_steps": common.ACCUM_STEPS,
        "sequence_length": common.SEQUENCE_LENGTH,
        "clip": common.CLIP,
        "precision": "fp32",
        "optimizer": policy,
        "parameters": common.count_parameters(model),
        "updates": completed,
        "unique_content_targets": cursor["consumed_content_tokens"],
        "ntp_labels": cursor["consumed_ntp_labels"],
        "a2_labels": cursor["consumed_a2_labels"],
        "content_bytes": cursor["consumed_content_bytes"],
        "final_cursor": cursor,
        "checkpoints": {str(key): value for key, value in checkpoints.items()},
        "history_sha256": hashlib.sha256(
            (out / "history.jsonl").read_bytes()).hexdigest(),
        "started_unix": run_started_unix,
        "ended_unix": time.time(),
        "wall_seconds": elapsed,
        "training_only_seconds": training_only,
        "tokens_per_second": (cursor["consumed_content_tokens"] / elapsed
                              if elapsed else None),
        "training_tokens_per_second": (
            cursor["consumed_content_tokens"] / training_only
            if training_only else None),
        "last_loss": last_loss,
        "last_ntp_count_weighted": last_ntp,
        "last_a2_count_weighted": last_a2,
        "last_grad_norm": last_grad,
        "peak_allocated_bytes": (torch.cuda.max_memory_allocated(args.device)
                                 if torch.device(args.device).type == "cuda" else None),
        "peak_reserved_bytes": (torch.cuda.max_memory_reserved(args.device)
                                if torch.device(args.device).type == "cuda" else None),
        "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "real_corpus_update": True,
        "training_data": "pinned_ordered_schedule",
        "smoke": args.max_updates is not None,
        "test_blocks_read": False,
        "test_evaluated": False,
        "launch_deviation": preflight.get("launch_deviation"),
    }
    common.write(out / "run.json", result)
    _status(out / "status.json", phase="done", update=completed,
            content_tokens=cursor["consumed_content_tokens"],
            total_updates=total_updates, elapsed_seconds=elapsed,
            peak_reserved_bytes=result["peak_reserved_bytes"])
    print(json.dumps({key: result[key] for key in (
        "arm", "updates", "unique_content_targets", "ntp_labels",
        "a2_labels", "wall_seconds", "tokens_per_second",
        "peak_reserved_bytes")}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=common.ARMS)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=0.5)
    parser.add_argument("--checkpoint-interval", type=int, default=128)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
