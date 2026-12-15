"""T0095 actual 2B content-token reference trainer.

Fresh seed42 Nano R2 I0 initialization, frozen multi-stream compact plan,
FP32 native Muon/AdamW, B8/T512/A4, warmup-cosine LR over the exact plan, and
atomic checkpoints with model, optimizer, RNG, cursor and history.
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
import t0086_production_adapter as production
import t0092_capability as capability
import t0095_common as common
import t0095_diagnostics as diagnostics
import t0095_schedule as schedule_lib


def _status(path, **value):
    value.setdefault("updated_unix", time.time())
    common.write(path, value)


def _checkpoint(model, optimizer, config, schedule, update_index, cursor,
                history, out, name):
    state = common.checkpoint_payload(
        config=config, schedule=schedule, update_index=update_index,
        cursor=cursor, history=history, model=model, optimizer=optimizer)
    info = common.atomic_save(out / name, state)
    return {"path": name, **info, "update_index": update_index,
            "content_tokens": cursor["consumed_content_tokens"],
            "ntp_labels": cursor["consumed_ntp_labels"],
            "a2_labels": cursor["consumed_a2_labels"]}


def _eval(model, config, plan, tokenizer, cases, cases_sha, *,
          device, out, milestone, source_commit, checkpoint_path,
          previous_checkpoint, oracle_samples):
    streams = [(stream["root"], stream["manifest_sha256"])
               for stream in plan.meta["streams"]]
    reports = []
    for index, (root, manifest_sha) in enumerate(streams):
        report = diagnostics.evaluate_stream(
            model, root, manifest_sha, config, device=device,
            oracle_samples=oracle_samples, routing_blocks=8)
        common.write(out / f"validation-stream{index}-{milestone}.json", report)
        reports.append(report)
    pooled = diagnostics.pool_reports(reports)
    pooled["milestone"] = milestone
    pooled["checkpoint_sha256"] = common.sha_file(checkpoint_path)
    common.write(out / f"validation-{milestone}.json", pooled)
    routing = diagnostics.routing_by_domain(
        model, streams, config, device=device, per_cell=16, block_limit=256)
    routing["milestone"] = milestone
    common.write(out / f"routing-{milestone}.json", routing)
    capability_result = diagnostics.capability_reports(
        model, config, tokenizer, cases, cases_sha, checkpoint_path,
        source_commit)
    for split, report in capability_result.items():
        common.write(out / f"capability-{split}-{milestone}.json", report)
    audit = diagnostics.expert_update_audit(
        model, previous_checkpoint,
        out / "checkpoint-000000000.pt")
    audit["milestone"] = milestone
    common.write(out / f"expert-updates-{milestone}.json", audit)
    summary = {
        "milestone": milestone,
        "content_tokens": pooled["total"].get("content_labels"),
        "validation": {
            "content_bpb": pooled["total"]["content_bpb"],
            "content_labels": pooled["total"]["content_labels"],
            "content_bytes": pooled["total"]["content_bytes"],
            "eos_mean_nll": pooled["total"]["eos_mean_nll"],
            "oracle_checked": pooled["oracle"]["checked"],
            "oracle_passed": pooled["oracle"]["passed"],
            "seconds": pooled["seconds"],
        },
        "capability": {split: {"case_count": value["case_count"],
                               "correct": value["correct"],
                               "accuracy": value["accuracy"]}
                       for split, value in capability_result.items()},
        "routing_totals": routing["totals"],
        "expert_update_audit": audit,
        "checkpoint_sha256": pooled["checkpoint_sha256"],
    }
    common.write(out / f"evaluation-{milestone}.json", summary)
    return summary


def run(args):
    run_started_unix = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preflight = common.load(args.preflight)
    if not preflight.get("passed"):
        raise common.T0095Error("preflight did not pass")
    plan = schedule_lib.T0095Schedule(args.plan_dir)
    summary = plan.summary()
    total_updates = summary["updates"]
    if preflight.get("plan_sha256") != plan.plan_sha256:
        raise common.T0095Error("preflight plan mismatch")
    config = common.load_config(args.config)
    if common.config_sha(config) != preflight["config_sha256"]:
        raise common.T0095Error("config mismatch against frozen preflight")
    expected_total = config["training"]["lr_schedule"].get("total_updates")
    if expected_total is not None and int(expected_total) != total_updates:
        raise common.T0095Error("config total_updates does not match plan")
    if preflight.get("config_sha256") != common.config_sha(config):
        raise common.T0095Error("preflight config mismatch")
    if (summary["content_tokens"] != common.TARGET_CONTENT_TOKENS
            and args.max_updates is None):
        raise common.T0095Error("plan is not the frozen 2B target")
    for index, stream in enumerate(plan.meta["streams"]):
        if stream["manifest_sha256"] != preflight["streams"][index][
                "manifest_sha256"]:
            raise common.T0095Error("stream manifest mismatch")
    if torch.device(args.device).type == "cuda":
        common.configure_cuda(args.device, args.allocator_fraction)
    common.seed_all(common.SEED)
    model, family, _ = common.build_model(config, args.device)
    optimizer, policy, objective = common.build_optimizer_and_objective(
        model, config)
    tokenizer = production.ProductionTokenizer(args.tokenizer)
    cases, cases_sha = capability._patched_cases(tokenizer)
    source_commit = args.source_commit
    if len(source_commit) != 40:
        raise common.T0095Error("source commit must be a 40-character SHA")
    base_lr = common.learning_rate(config)

    history = common.read_jsonl(out / "history.jsonl")
    update_index = 0
    cursor = plan.cursor_state(0)
    checkpoints = {}
    previous_milestone_checkpoint = None
    if args.resume:
        latest = out / "checkpoint-latest.pt"
        if not latest.is_file():
            raise common.T0095Error("resume requested without latest checkpoint")
        state = common.restore_checkpoint(
            latest, model=model, optimizer=optimizer, config=config,
            schedule=plan)
        update_index = int(state["update_index"])
        cursor = state["cursor"]
        history = list(state["history"])
        plan.validate_cursor(cursor)
        if len(history) != update_index:
            raise common.T0095Error("checkpoint history/update mismatch")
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
            "schema": common.RUN_SCHEMA,
            "family": family,
            "config": config,
            "config_sha256": common.config_sha(config),
            "plan_sha256": plan.plan_sha256,
            "streams": plan.meta["streams"],
            "seed": common.SEED,
            "batch_blocks": common.BATCH_BLOCKS,
            "accum_steps": common.ACCUM_STEPS,
            "sequence_length": common.SEQUENCE_LENGTH,
            "clip": common.CLIP,
            "precision": "fp32",
            "target_content_tokens": common.TARGET_CONTENT_TOKENS,
            "real_corpus_update": True,
            "test_blocks_read": False,
            "source_commit": source_commit,
            "started_unix": run_started_unix,
            "note": "trained research reference; no public weights",
        })
        _status(out / "status.json", phase="initial_eval", update=0,
                content_tokens=0, total_updates=total_updates)
        initial = _checkpoint(model, optimizer, config, plan, 0, cursor,
                              history, out, "checkpoint-000000000.pt")
        checkpoints[0] = initial
        evaluation_initial = _eval(
            model, config, plan, args.tokenizer, cases, cases_sha,
            device=args.device, out=out, milestone="000M",
            source_commit=source_commit, checkpoint_path=out /
            "checkpoint-000000000.pt", previous_checkpoint=None,
            oracle_samples=256)
        _status(out / "status.json", phase="train", update=0,
                content_tokens=0, total_updates=total_updates)
    model.train()

    total_limit = total_updates
    if args.max_updates is not None:
        total_limit = min(total_limit, args.max_updates)
    started = time.perf_counter()
    last_loss = last_ntp = last_a2 = last_grad = None
    completed = update_index
    saved_milestones = set(int(key) for key in checkpoints if key)
    next_latest = max(1, args.checkpoint_interval)
    _status(out / "status.json", phase="train", update=completed,
            content_tokens=cursor["consumed_content_tokens"],
            total_updates=total_limit, started_unix=time.time())

    for window in plan.iter_updates(cursor["next_plan_index"]):
        if completed >= total_limit:
            break
        actual = tuple(window.actual_batches)
        if not actual:
            continue
        step_started = time.perf_counter()
        factor = common.lr_factor(completed, total_updates, config)
        common.apply_learning_rate(optimizer, base_lr, factor)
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
        common.finite_model_optimizer(model, optimizer, f"update {completed + 1}")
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
            "lr_factor": factor,
            "lr": base_lr * factor,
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
        if completed % 10 == 0 or completed == total_limit:
            _status(out / "status.json", phase="train", update=completed,
                    content_tokens=cursor["consumed_content_tokens"],
                    total_updates=total_limit, last_loss=last_loss,
                    last_ntp=last_ntp, last_a2=last_a2,
                    last_grad_norm=last_grad,
                    tokens_per_second=row["tokens_per_second"],
                    lr=row["lr"],
                    elapsed_seconds=time.perf_counter() - started)
        if completed % args.checkpoint_interval == 0:
            checkpoints["latest"] = _checkpoint(
                model, optimizer, config, plan, completed, cursor,
                history, out, "checkpoint-latest.pt")
        for target in common.MILESTONES:
            if target in saved_milestones:
                continue
            if cursor["consumed_content_tokens"] >= target:
                _status(out / "status.json", phase="eval", update=completed,
                        content_tokens=cursor["consumed_content_tokens"],
                        total_updates=total_limit, milestone=target)
                checkpoint = _checkpoint(
                    model, optimizer, config, plan, completed, cursor,
                    history, out, f"checkpoint-{target:09d}.pt")
                checkpoints[target] = checkpoint
                evaluation_result = _eval(
                    model, config, plan, args.tokenizer, cases, cases_sha,
                    device=args.device, out=out,
                    milestone=f"{target // 1_000_000:04d}M",
                    source_commit=source_commit,
                    checkpoint_path=out / f"checkpoint-{target:09d}.pt",
                    previous_checkpoint=previous_milestone_checkpoint,
                    oracle_samples=(256 if target in (100_000_000,
                                                      common.TARGET_CONTENT_TOKENS)
                                    else 0))
                previous_milestone_checkpoint = out / f"checkpoint-{target:09d}.pt"
                saved_milestones.add(target)
                model.train()
                checkpoints["latest"] = _checkpoint(
                    model, optimizer, config, plan, completed, cursor,
                    history, out, "checkpoint-latest.pt")
                _status(out / "status.json", phase="train", update=completed,
                        content_tokens=cursor["consumed_content_tokens"],
                        total_updates=total_limit)

    if args.max_updates is None and completed != total_updates:
        raise common.T0095Error(
            f"stopped after {completed} updates, expected {total_updates}")
    final_path = out / "checkpoint-final.pt"
    checkpoints["final"] = _checkpoint(
        model, optimizer, config, plan, completed, cursor, history, out,
        "checkpoint-final.pt")
    if args.max_updates is None and common.TARGET_CONTENT_TOKENS not in saved_milestones:
        evaluation_result = _eval(
            model, config, plan, args.tokenizer, cases, cases_sha,
            device=args.device, out=out, milestone="2000M",
            source_commit=source_commit, checkpoint_path=final_path,
            previous_checkpoint=previous_milestone_checkpoint,
            oracle_samples=256)
    elapsed = time.perf_counter() - started
    training_only = sum(row["step_seconds"] for row in history)
    result = {
        "schema": common.RUN_SCHEMA,
        "family": family,
        "config_sha256": common.config_sha(config),
        "plan_sha256": plan.plan_sha256,
        "seed": common.SEED,
        "batch_blocks": common.BATCH_BLOCKS,
        "accum_steps": common.ACCUM_STEPS,
        "sequence_length": common.SEQUENCE_LENGTH,
        "clip": common.CLIP,
        "precision": "fp32",
        "optimizer": policy,
        "parameters": common.count_parameters(model),
        "updates": completed,
        "content_targets": cursor["consumed_content_tokens"],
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
        "training_data": "pinned_t0095_compact_schedule",
        "smoke": args.max_updates is not None,
        "test_blocks_read": False,
        "test_evaluated": False,
    }
    common.write(out / "run.json", result)
    _status(out / "status.json", phase="done", update=completed,
            content_tokens=cursor["consumed_content_tokens"],
            total_updates=total_limit, elapsed_seconds=elapsed,
            peak_reserved_bytes=result["peak_reserved_bytes"])
    print(json.dumps({key: result[key] for key in (
        "updates", "content_targets", "ntp_labels", "a2_labels",
        "wall_seconds", "tokens_per_second", "peak_reserved_bytes")},
        indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--plan-dir", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=0.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    args = parser.parse_args()
    try:
        return run(args)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    raise SystemExit(main())
