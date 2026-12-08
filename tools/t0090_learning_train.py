"""T0090/009 actual 100M I0/M0/C0 trajectories on the frozen T0092 schedule.

Fresh seed42 arms, B8/T512/A4 effective 32, FP32 native A2, Muon/AdamW 0.003,
global gradient clip 1.0 and the strict /006 M0Trainer commit boundary.
Checkpoints are atomic strict native-v2 (I0/C0) or M0-v5 (M0) payloads with
model, base optimizer, sparse moments, RNG, data cursor, policy, optimizer
identity and topology.  No early quality stop.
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
import t0090_learning_common as common
import t0090_learning_eval as evaluation


def _status(path, **value):
    value.setdefault("updated_unix", time.time())
    common.write(path, value)


def _load_checkpoint_payload(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _checkpoint(trainer, config, schedule, update_index, cursor, history, out,
                name, *, history_sha, run_meta):
    payload = trainer.save_checkpoint(
        out / name, step=update_index, config=config, data_cursor=cursor,
        schedule_identity=schedule.identity,
        extra={"history": history[-update_index:] if update_index else [],
               "history_sha256": history_sha,
               "run_meta": run_meta,
               "arm": config["arm"]})
    info = common.checkpoint_identity(out / name)
    info.update({
        "update_index": update_index,
        "content_tokens": cursor["consumed_content_tokens"],
        "ntp_labels": cursor["consumed_ntp_labels"],
        "a2_labels": cursor["consumed_a2_labels"],
        "history_sha256": history_sha,
    })
    return info


def _evaluate(model, dataset, config, tokenizer, cases, cases_sha, *,
              device, out, milestone, source_commit, checkpoint_path,
              arm, private_dir, eval_limit=None):
    model.eval()
    validation = evaluation.evaluate_validation(
        model, dataset, config, device=device, batch_size=4,
        oracle_samples=256, routing_blocks=8, return_groups=True,
        limit=eval_limit)
    validation["milestone"] = milestone
    validation["arm"] = arm
    validation["checkpoint_sha256"] = common.sha_file(checkpoint_path)
    validation["source_commit"] = source_commit
    common.write(out / f"validation-{milestone}.json", validation)
    capability = {}
    private_rows = {}
    cpu_model = common.build_model(config, arm, "cpu")
    cpu_model.load_state_dict({key: value.detach().cpu()
                               for key, value in model.state_dict().items()})
    cpu_model.eval()
    checkpoint_bytes = Path(checkpoint_path).stat().st_size
    checkpoint_sha = validation["checkpoint_sha256"]
    for split in common.CAPABILITY_SPLITS:
        report, rows = common.score_capability(
            cpu_model, arm, config, tokenizer, cases, cases_sha,
            split=split, source_commit=source_commit,
            checkpoint_sha256=checkpoint_sha,
            checkpoint_bytes=checkpoint_bytes, device="cpu")
        report["milestone"] = milestone
        report["probe_extra"] = common.capability_aggregate_extra(rows)
        common.write(out / f"capability-{arm}-{split}-{milestone}.json",
                     report)
        capability[split] = {
            "case_count": report["case_count"],
            "correct": report["correct"],
            "accuracy": report["accuracy"],
            "coverage": report["coverage"],
            "long_distance_probe": report["probe_extra"][
                "long_distance_probe"],
        }
        private_rows[split] = rows
    if private_dir is not None:
        private = Path(private_dir)
        private.mkdir(parents=True, exist_ok=True)
        (private / f"capability-{arm}-{milestone}.json").write_text(
            json.dumps(private_rows, indent=2, sort_keys=True,
                       allow_nan=False) + "\n", encoding="utf-8")
    del cpu_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    model.train()
    return {
        "validation": {
            "content_bpb": validation["total"]["content_bpb"],
            "content_labels": validation["total"]["content_labels"],
            "content_bytes": validation["total"]["content_bytes"],
            "eos_mean_nll": validation["total"]["eos_mean_nll"],
            "oracle_passed": validation["oracle"].get("passed"),
            "offset2_oracle_passed": validation["offset2_oracle"].get(
                "passed"),
            "routing_oracle_passed": (
                validation["routing"]["oracle_passed"]
                if validation["routing"] else None),
            "long_probe_bpb": (
                validation["long_document_probe"]["total"]["content_bpb"]
                if validation["long_document_probe"]["total"] else None),
            "seconds": validation["seconds"],
        },
        "capability": capability,
    }


def _ensure_eval(model, dataset, config, tokenizer, cases, cases_sha, *,
                 device, out, milestone, source_commit, checkpoint_path,
                 arm, private_dir, eval_limit=None, skip_eval=False):
    if skip_eval:
        return None
    validation_path = out / f"validation-{milestone}.json"
    capability_paths = [out / f"capability-{arm}-{split}-{milestone}.json"
                        for split in common.CAPABILITY_SPLITS]
    if validation_path.is_file() and all(path.is_file()
                                         for path in capability_paths):
        return None
    _status(out / "status.json", phase="eval", milestone=milestone)
    result = _evaluate(
        model, dataset, config, tokenizer, cases, cases_sha, device=device,
        out=out, milestone=milestone, source_commit=source_commit,
        checkpoint_path=checkpoint_path, arm=arm, private_dir=private_dir,
        eval_limit=eval_limit)
    common.write(out / f"evaluation-{milestone}.json", result)
    model.train()
    return result


def run(args):
    started_unix = time.time()
    out = Path(args.out)
    private_dir = Path(args.private_dir) if args.private_dir else None
    preflight = common.load(args.preflight)
    if not preflight.get("passed"):
        raise common.T0090LearningError("preflight did not pass")
    if preflight.get("manifest_sha256") != common.MANIFEST:
        raise common.T0090LearningError("manifest mismatch")
    if preflight.get("plan_sha256") != common.PLAN:
        raise common.T0090LearningError("plan mismatch")
    config = common.load_config(args.config)
    config["arm"] = args.arm
    study = common.load(args.study)
    if study.get("manifest_sha256") != common.MANIFEST:
        raise common.T0090LearningError("study manifest mismatch")
    task = str(study.get("task", common.TASK))
    attempt = str(study.get("attempt", common.ATTEMPT))
    seed = int(config["training"]["seed"])
    if preflight.get("study_sha256") != common.sha_file(args.study):
        raise common.T0090LearningError("preflight does not belong to study")
    if preflight.get("seed") is not None and int(preflight["seed"]) != seed:
        raise common.T0090LearningError("preflight seed mismatch")
    arm_spec = study["arms"][args.arm]
    if common.config_sha(config) != arm_spec["runtime_config_sha256"]:
        raise common.T0090LearningError("config mismatch against frozen study")
    if torch.device(args.device).type == "cuda":
        common.configure_cuda(args.device, args.allocator_fraction)
    stream = common.t92.schedule_lib.streamlib.IndependentStream.open(
        args.stream, common.MANIFEST)
    schedule = common.make_schedule(stream, args.plan)
    plan_doc = common.load(args.plan)
    if plan_doc.get("summary", {}).get("content_tokens") != 100_000_000:
        raise common.T0090LearningError("schedule is not the frozen 100M plan")
    expected_updates = ((len(plan_doc["blocks"])
                         + common.BATCH_BLOCKS * common.ACCUM_STEPS - 1)
                        // (common.BATCH_BLOCKS * common.ACCUM_STEPS))
    model = common.build_model(config, args.arm, args.device)
    trainer = common.build_trainer(model, config)
    dataset = bridge.V4Dataset.open(args.stream, common.MANIFEST)
    tokenizer = production.ProductionTokenizer(args.tokenizer)
    cases, cases_sha = common.capability_cases(tokenizer)
    source_commit = args.source_commit
    if len(source_commit) != 40:
        raise common.T0090LearningError("source commit must be a 40-char SHA")
    run_meta = {
        "schema": "splot-t0090-learning-run-meta-v1",
        "task": task,
        "attempt": attempt,
        "arm": args.arm,
        "model_class": type(model).__name__,
        "config": config,
        "config_sha256": common.config_sha(config),
        "study_sha256": common.sha_file(args.study),
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "mask_sha256": common.MASK,
        "seed": seed,
        "batch_blocks": common.BATCH_BLOCKS,
        "accum_steps": common.ACCUM_STEPS,
        "sequence_length": common.SEQUENCE_LENGTH,
        "clip": common.CLIP,
        "precision": "fp32",
        "real_corpus_update": True,
        "test_blocks_read": False,
        "source_commit": source_commit,
        "preflight_sha256": common.sha_file(args.preflight),
        "started_unix": started_unix,
        "inventory": common.arm_inventory(model, args.arm),
        "trainer_policy": trainer.policy(),
        "optimizer_identity": trainer.optimizer_identity(),
        "topology": trainer.topology_identity(),
    }
    history_path = out / "history.jsonl"
    cursor = schedule.cursor_state(0)
    history = []
    update_index = 0
    checkpoints = {}
    if args.resume:
        latest = out / "checkpoint-latest.pt"
        if not latest.is_file():
            raise common.T0090LearningError("resume without latest checkpoint")
        payload = _load_checkpoint_payload(latest)
        update_index = int(payload.get("step", -1))
        saved_cursor = payload.get("data_cursor")
        if update_index < 0 or not isinstance(saved_cursor, dict):
            raise common.T0090LearningError("checkpoint lacks step/cursor")
        schedule.validate_cursor(saved_cursor)
        extra = payload.get("extra") or {}
        saved_history = extra.get("history")
        if not isinstance(saved_history, list) \
                or len(saved_history) != update_index:
            raise common.T0090LearningError(
                "checkpoint history missing or inconsistent")
        recovered = trainer.recover_from_checkpoint(
            latest, config=config, expected_step=update_index,
            expected_cursor=saved_cursor,
            expected_schedule=schedule.identity)
        if recovered.get("step") != update_index:
            raise common.T0090LearningError("recovery step mismatch")
        cursor = recovered["data_cursor"]
        history = list(saved_history)
        history_path.write_text(
            "".join(common.canonical(row) + "\n" for row in history),
            encoding="utf-8")
        run_meta = extra.get("run_meta") or run_meta
        if run_meta.get("config_sha256") != common.config_sha(config):
            raise common.T0090LearningError("run meta config mismatch")
        for key, name in (
                ("0", "checkpoint-000000000.pt"),
                ("25000000", "checkpoint-025000000.pt"),
                ("50000000", "checkpoint-050000000.pt"),
                ("100000000", "checkpoint-100000000.pt"),
                ("final", "checkpoint-final.pt")):
            path = out / name
            if path.is_file():
                checkpoints[key] = common.checkpoint_identity(path)
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("fresh arm output must be empty")
        out.mkdir(parents=True, exist_ok=True)
        common.write(out / "run-meta.json", run_meta)
        _status(out / "status.json", phase="initial_checkpoint", update=0,
                content_tokens=0, total_updates=expected_updates,
                arm=args.arm)
        initial = _checkpoint(
            trainer, config, schedule, 0, cursor, [], out,
            "checkpoint-000000000.pt", history_sha=hashlib.sha256(
                b"").hexdigest(), run_meta=run_meta)
        checkpoints["0"] = initial
        _ensure_eval(
            model, dataset, config, tokenizer, cases, cases_sha,
            device=args.device, out=out, milestone="000M",
            source_commit=source_commit,
            checkpoint_path=out / "checkpoint-000000000.pt", arm=args.arm,
            private_dir=private_dir, eval_limit=args.eval_limit,
            skip_eval=args.skip_eval)
    if not args.resume:
        # Existing milestone checkpoint files from the fresh path are already
        # represented by the 0M checkpoint; training state is update zero.
        pass
    total_updates = expected_updates
    if args.max_updates is not None:
        total_updates = min(total_updates, args.max_updates)
    completed = update_index
    saved_milestones = set()
    for target in common.MILESTONES:
        if (out / f"checkpoint-{target:09d}.pt").is_file() and \
                (out / f"validation-{target // 1_000_000:03d}M.json").is_file():
            saved_milestones.add(target)
    started = time.perf_counter()
    last = None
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
        data_started = time.perf_counter()
        microbatches = [common.collate(batch.actual_blocks, args.device)
                        for batch in actual]
        data_seconds = time.perf_counter() - data_started
        timings = {}
        step_started = time.perf_counter()
        result = trainer.step(
            microbatches, final_window=len(actual) < common.ACCUM_STEPS,
            timings=timings)
        common.sync(args.device)
        step_seconds = time.perf_counter() - step_started
        expected_ntp = sum(int(batch.ntp_labels) for batch in actual)
        expected_a2 = sum(int(batch.a2_labels) for batch in actual)
        if result.ntp_count != expected_ntp:
            raise common.T0090LearningError(
                f"ntp count mismatch at update {completed + 1}: "
                f"{result.ntp_count} != {expected_ntp}")
        if result.offset2_count != expected_a2:
            raise common.T0090LearningError(
                f"a2 count mismatch at update {completed + 1}: "
                f"{result.offset2_count} != {expected_a2}")
        completed += 1
        cursor = window.cursor
        memory = getattr(model, "memory", None)
        memory_stats = model.memory_stats() if memory is not None else None
        row = {
            "update": completed,
            "batches": len(actual),
            "padding_batches": int(window.padding_batches),
            "blocks": sum(len(batch.actual_blocks) for batch in actual),
            "content_tokens": sum(int(batch.content_tokens)
                                  for batch in actual),
            "ntp_labels": result.ntp_count,
            "a2_labels": result.offset2_count,
            "content_bytes": sum(int(batch.content_bytes)
                                 for batch in actual),
            "loss": result.loss,
            "final_ntp": result.final_ntp,
            "offset2": result.offset2,
            "balance": result.balance,
            "count_weighted_final_ntp": result.count_weighted_final_ntp,
            "count_weighted_offset2": result.count_weighted_offset2,
            "grad_norm": result.base_grad_norm,
            "selected_rows": result.selected_rows,
            "zero_rows": result.zero_rows,
            "table_update_norm": result.table_update_norm,
            "table_update_max_abs": result.table_update_max_abs,
            "step_seconds": step_seconds,
            "data_seconds": data_seconds,
            "phase_seconds": {key: timings[key] for key in sorted(timings)},
            "tokens_per_second": (
                sum(int(batch.content_tokens) for batch in actual)
                / step_seconds if step_seconds else None),
            "cursor_sha256": cursor["cursor_sha256"],
            "consumed_content_tokens": cursor["consumed_content_tokens"],
            "consumed_ntp_labels": cursor["consumed_ntp_labels"],
            "consumed_a2_labels": cursor["consumed_a2_labels"],
            "peak_allocated_bytes": (torch.cuda.max_memory_allocated(
                args.device) if torch.device(args.device).type == "cuda"
                else None),
            "peak_reserved_bytes": (torch.cuda.max_memory_reserved(
                args.device) if torch.device(args.device).type == "cuda"
                else None),
            "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "memory_stats": memory_stats,
        }
        history.append(row)
        common.append_jsonl(history_path, row, sync_now=False)
        last = row
        if completed % args.checkpoint_interval == 0 \
                or completed == total_updates:
            history_sha = common.sha_file(history_path)
            checkpoint = _checkpoint(
                trainer, config, schedule, completed, cursor, history, out,
                "checkpoint-latest.pt", history_sha=history_sha,
                run_meta=run_meta)
            checkpoints["latest"] = checkpoint
        if completed % 10 == 0 or completed == total_updates:
            _status(
                out / "status.json", phase="train", update=completed,
                content_tokens=cursor["consumed_content_tokens"],
                total_updates=total_updates, arm=args.arm,
                last_loss=last["loss"], last_ntp=last["final_ntp"],
                last_offset2=last["offset2"],
                last_grad_norm=last["grad_norm"],
                tokens_per_second=last["tokens_per_second"],
                elapsed_seconds=time.perf_counter() - started,
                peak_reserved_bytes=last["peak_reserved_bytes"])
        for target in common.MILESTONES:
            if target in saved_milestones:
                continue
            if cursor["consumed_content_tokens"] >= target:
                milestone = f"{target // 1_000_000:03d}M"
                history_sha = common.sha_file(history_path)
                checkpoint = _checkpoint(
                    trainer, config, schedule, completed, cursor, history,
                    out, f"checkpoint-{target:09d}.pt",
                    history_sha=history_sha, run_meta=run_meta)
                checkpoints[f"{target}"] = checkpoint
                saved_milestones.add(target)
                _ensure_eval(
                    model, dataset, config, tokenizer, cases, cases_sha,
                    device=args.device, out=out, milestone=milestone,
                    source_commit=source_commit,
                    checkpoint_path=out / f"checkpoint-{target:09d}.pt",
                    arm=args.arm, private_dir=private_dir,
                    eval_limit=args.eval_limit, skip_eval=args.skip_eval)
                model.train()
                _status(out / "status.json", phase="train", update=completed,
                        content_tokens=cursor["consumed_content_tokens"],
                        total_updates=total_updates, arm=args.arm)
    if completed != total_updates:
        raise common.T0090LearningError(
            f"stopped after {completed} updates, expected {total_updates}")
    if args.max_updates is None:
        final_cursor = schedule.cursor_state(len(plan_doc["blocks"]))
        if cursor != final_cursor:
            raise common.T0090LearningError(
                "final cursor does not match plan end")
        if cursor["consumed_content_tokens"] != 100_000_000:
            raise common.T0090LearningError("final content target mismatch")
    history_sha = common.sha_file(history_path)
    final_info = _checkpoint(
        trainer, config, schedule, completed, cursor, history, out,
        "checkpoint-final.pt", history_sha=history_sha, run_meta=run_meta)
    checkpoints["final"] = final_info
    _ensure_eval(
        model, dataset, config, tokenizer, cases, cases_sha, device=args.device,
        out=out, milestone="100M", source_commit=source_commit,
        checkpoint_path=out / "checkpoint-final.pt", arm=args.arm,
        private_dir=private_dir, eval_limit=args.eval_limit,
        skip_eval=args.skip_eval)
    elapsed = time.perf_counter() - started
    training_only = sum(row["step_seconds"] for row in history)
    memory = getattr(model, "memory", None)
    sparse_inventory = None
    if memory is not None:
        sparse_inventory = trainer.sparse_optimizer.inventory()
    result = {
        "schema": common.SCHEMA,
        "task": task,
        "attempt": attempt,
        "arm": args.arm,
        "model_class": type(model).__name__,
        "config_sha256": common.config_sha(config),
        "study_sha256": common.sha_file(args.study),
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "mask_sha256": common.MASK,
        "source_commit": source_commit,
        "preflight_sha256": common.sha_file(args.preflight),
        "seed": seed,
        "batch_blocks": common.BATCH_BLOCKS,
        "accum_steps": common.ACCUM_STEPS,
        "sequence_length": common.SEQUENCE_LENGTH,
        "clip": common.CLIP,
        "precision": "fp32",
        "inventory": common.arm_inventory(model, args.arm),
        "trainer_policy": trainer.policy(),
        "optimizer_identity": trainer.optimizer_identity(),
        "topology": trainer.topology_identity(),
        "updates": completed,
        "unique_content_targets": cursor["consumed_content_tokens"],
        "ntp_labels": cursor["consumed_ntp_labels"],
        "a2_labels": cursor["consumed_a2_labels"],
        "content_bytes": cursor["consumed_content_bytes"],
        "final_cursor": cursor,
        "checkpoints": checkpoints,
        "history_sha256": history_sha,
        "started_unix": started_unix,
        "ended_unix": time.time(),
        "wall_seconds": elapsed,
        "training_only_seconds": training_only,
        "tokens_per_second": (cursor["consumed_content_tokens"] / elapsed
                              if elapsed else None),
        "training_tokens_per_second": (
            cursor["consumed_content_tokens"] / training_only
            if training_only else None),
        "last": last,
        "peak_allocated_bytes": (torch.cuda.max_memory_allocated(args.device)
                                 if torch.device(args.device).type == "cuda"
                                 else None),
        "peak_reserved_bytes": (torch.cuda.max_memory_reserved(args.device)
                                if torch.device(args.device).type == "cuda"
                                else None),
        "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "sparse_optimizer_inventory": sparse_inventory,
        "memory_stats": model.memory_stats() if memory is not None else None,
        "real_corpus_update": True,
        "training_data": "pinned_ordered_schedule",
        "smoke": args.max_updates is not None,
        "test_blocks_read": False,
        "test_evaluated": False,
    }
    common.write(out / "run.json", result)
    _status(out / "status.json", phase="done", update=completed,
            content_tokens=cursor["consumed_content_tokens"],
            total_updates=total_updates, elapsed_seconds=elapsed,
            peak_reserved_bytes=result["peak_reserved_bytes"])
    print(json.dumps({key: result[key] for key in (
        "arm", "updates", "unique_content_targets", "ntp_labels",
        "a2_labels", "wall_seconds", "training_only_seconds",
        "tokens_per_second", "peak_reserved_bytes")}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=common.ARMS)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--private-dir", type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=0.5)
    parser.add_argument("--checkpoint-interval", type=int, default=128)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
