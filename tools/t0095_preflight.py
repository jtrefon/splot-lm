"""T0095 actual-device preflight and strict resume/poison checks.

Runs before any frozen 2B update.  It verifies pinned data/config identity,
performs a real 2+2 versus 4 fresh-process-equivalent resume on actual stream
blocks, checks stale-cursor and non-finite rejection, exercises the validation
oracle path, and records throughput/cost headroom.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0086_production_adapter as production
import t0092_capability as capability
import t0092_eval as evaluation
import t0095_common as common
import t0095_diagnostics as diagnostics
import t0095_schedule as planlib


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(planlib.canonical(value).encode("utf-8")).hexdigest()


def _train_steps(model, optimizer, objective, plan, config, start, count,
                 total_updates, device):
    base_lr = common.learning_rate(config)
    start_plan = start * plan.batch_blocks * plan.accum_steps
    cursor = plan.cursor_state(start_plan)
    completed = start
    for window in plan.iter_updates(start_plan):
        if completed >= start + count:
            break
        actual = tuple(window.actual_batches)
        if not actual:
            continue
        factor = common.lr_factor(completed, total_updates, config)
        common.apply_learning_rate(optimizer, base_lr, factor)
        optimizer.zero_grad(set_to_none=True)
        for batch in actual:
            inputs, labels = common.collate(batch.actual_blocks, device)
            output = objective(model, inputs, labels)
            if not bool(torch.isfinite(output.total)):
                raise RuntimeError("nonfinite objective")
            (output.total / len(actual)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), common.CLIP)
        optimizer.step()
        common.finite_model_optimizer(model, optimizer, "preflight update")
        common.sync(device)
        completed += 1
        cursor = window.cursor
    if completed != start + count:
        raise RuntimeError("preflight did not complete requested updates")
    return completed, cursor


def _state(model, optimizer, plan, cursor):
    return {
        "model": common.parameter_digest(model),
        "optimizer": common.optimizer_digest(optimizer),
        "rng": common.rng_digest(common.snapshot_rng(next(model.parameters()).device)),
        "cursor": cursor["cursor_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=0.5)
    parser.add_argument("--expected-updates", type=int, default=None)
    parser.add_argument("--resume-updates", type=int, default=4)
    args = parser.parse_args()
    started = time.time()
    checks = {}
    metrics = {}
    plan = planlib.T0095Schedule(args.plan_dir)
    summary = plan.summary()
    config = common.load_config(args.config)
    total_updates = summary["updates"]
    if args.expected_updates is not None and total_updates != args.expected_updates:
        raise SystemExit("plan update count does not match expected")
    checks["plan_identity"] = {
        "passed": summary["content_tokens"] == common.TARGET_CONTENT_TOKENS,
        "plan_sha256": plan.plan_sha256,
        "content_tokens": summary["content_tokens"],
        "ntp_labels": summary["ntp_labels"],
        "a2_labels": summary["a2_labels"],
        "updates": total_updates,
    }
    checks["config_identity"] = {
        "passed": True,
        "config_sha256": common.config_sha(config),
        "config_file_sha256": sha_file(args.config),
        "tokenizer_sha256": sha_file(args.tokenizer),
        "target_content_tokens": common.TARGET_CONTENT_TOKENS,
    }
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.device == "cuda":
        common.configure_cuda(args.device, args.allocator_fraction)
    device = torch.device(args.device)
    checks["actual_device"] = {
        "passed": True,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "total_memory_bytes": (torch.cuda.get_device_properties(0).total_memory
                               if device.type == "cuda" else None),
        "python": sys.version.split()[0],
        "host": "<redacted-local>",
    }
    streams = []
    for index, stream in enumerate(plan.meta["streams"]):
        dataset = bridge.V4Dataset.open(stream["root"], stream["manifest_sha256"])
        counts = dataset.manifest["counts"]
        checks[f"data_identity_stream{index}"] = {
            "passed": (dataset.manifest["tokenizer_artifact_sha256"]
                       == sha_file(args.tokenizer)
                       and dataset.manifest["token_bytes_sha256"]
                       == sha_file(plan.meta["token_table"])),
            "manifest_sha256": stream["manifest_sha256"],
            "train_blocks": counts["by_split"]["train"]["blocks"],
            "train_content_tokens": counts["by_split"]["train"]["content_tokens"],
            "validation_blocks": counts["by_split"]["validation"]["blocks"],
            "validation_content_tokens":
                counts["by_split"]["validation"]["content_tokens"],
        }
        streams.append((stream["root"], stream["manifest_sha256"]))

    # Fresh initialization identity.
    common.seed_all(common.SEED)
    model, family, _ = common.build_model(config, device)
    optimizer, policy, objective = common.build_optimizer_and_objective(
        model, config)
    initial_digest = common.parameter_digest(model)
    parameters = common.count_parameters(model)
    checks["initialization"] = {
        "passed": parameters == 36_763_620,
        "family": family,
        "parameters": parameters,
        "initial_model_digest": initial_digest,
        "optimizer": policy,
    }
    metrics["parameters"] = parameters

    # Validation/oracle path on one block.
    val_root, val_manifest = streams[0]
    dataset = bridge.V4Dataset.open(val_root, val_manifest)
    eval_report = evaluation.evaluate_validation(
        model, dataset, config, device=args.device, batch_size=2, limit=1,
        oracle_samples=2, routing_blocks=1)
    checks["eval_path"] = {
        "passed": bool(eval_report["total"]["content_labels"] > 0
                       and eval_report["oracle"].get("passed", False)),
        "content_labels": eval_report["total"]["content_labels"],
        "content_bpb": eval_report["total"]["content_bpb"],
        "oracle": eval_report["oracle"],
    }

    # Actual 2+2 vs 4 strict resume.
    count = int(args.resume_updates)
    if count % 2:
        raise SystemExit("resume updates must be even")
    seed = common.SEED
    common.seed_all(seed)
    model_a, _, _ = common.build_model(config, device)
    opt_a, _, _ = common.build_optimizer_and_objective(model_a, config)
    _, cursor_a = _train_steps(model_a, opt_a, objective, plan, config, 0,
                               count // 2, total_updates, args.device)
    with tempfile.TemporaryDirectory(prefix="t0095-preflight-") as temp:
        checkpoint = Path(temp) / "checkpoint.pt"
        state = common.checkpoint_payload(
            config=config, schedule=plan, update_index=count // 2,
            cursor=cursor_a, history=[{"update": index + 1}
                                      for index in range(count // 2)],
            model=model_a, optimizer=opt_a)
        common.atomic_save(checkpoint, state)
        checkpoint_sha = sha_file(checkpoint)
        del model_a, opt_a
        if device.type == "cuda":
            torch.cuda.empty_cache()
        common.seed_all(seed)
        model_b, _, _ = common.build_model(config, device)
        opt_b, _, _ = common.build_optimizer_and_objective(model_b, config)
        _, cursor_b = _train_steps(model_b, opt_b, objective, plan, config, 0,
                                   count, total_updates, args.device)
        digest_b = _state(model_b, opt_b, plan, cursor_b)
        common.seed_all(9999)
        model_c, _, _ = common.build_model(config, device)
        opt_c, _, _ = common.build_optimizer_and_objective(model_c, config)
        restored = common.restore_checkpoint(
            checkpoint, model=model_c, optimizer=opt_c, config=config,
            schedule=plan)
        if restored["update_index"] != count // 2:
            raise RuntimeError("resume update index mismatch")
        _, cursor_c = _train_steps(model_c, opt_c, objective, plan, config,
                                   count // 2, count // 2, total_updates,
                                   args.device)
        digest_c = _state(model_c, opt_c, plan, cursor_c)
        checks["committed_resume"] = {
            "passed": digest_b == digest_c,
            "updates": count,
            "checkpoint_sha256": checkpoint_sha,
            "direct": digest_b,
            "resumed": digest_c,
        }
    del model_b, opt_b, model_c, opt_c
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stale cursor and poison rejection.
    valid_cursor = plan.cursor_state(0)
    stale = dict(valid_cursor)
    stale["next_plan_index"] += 1
    try:
        plan.validate_cursor(stale)
        stale_rejected = False
    except planlib.ScheduleError:
        stale_rejected = True
    poison_model, _, _ = common.build_model(config, "cpu")
    poison_opt, _, _ = common.build_optimizer_and_objective(poison_model, config)
    with torch.no_grad():
        next(poison_model.parameters()).view(-1)[0] = float("nan")
    try:
        common.finite_model_optimizer(poison_model, poison_opt, "poison-check")
        poison_rejected = False
    except FloatingPointError:
        poison_rejected = True
    checks["stale_poison"] = {
        "passed": stale_rejected and poison_rejected,
        "stale_cursor_rejected": stale_rejected,
        "nonfinite_rejected": poison_rejected,
    }

    # Throughput on a fresh model over 2 updates.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    common.seed_all(seed)
    bench_model, _, _ = common.build_model(config, device)
    bench_opt, _, _ = common.build_optimizer_and_objective(bench_model, config)
    t0 = time.perf_counter()
    _, bench_cursor = _train_steps(bench_model, bench_opt, objective, plan,
                                   config, 0, 2, total_updates, args.device)
    bench_seconds = time.perf_counter() - t0
    tokens = bench_cursor["consumed_content_tokens"]
    metrics["throughput"] = {
        "updates": 2,
        "content_tokens": tokens,
        "seconds": bench_seconds,
        "tokens_per_second": tokens / bench_seconds,
        "projected_2b_seconds": (common.TARGET_CONTENT_TOKENS
                                 / (tokens / bench_seconds)),
    }
    if device.type == "cuda":
        metrics["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    metrics["rss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metrics["disk_free_bytes"] = shutil.disk_usage(Path(args.out).parent).free
    checks["resource_safety"] = {
        "passed": (metrics.get("peak_reserved_bytes", 0) < 12 * 1024 ** 3
                   and metrics["disk_free_bytes"] > 20 * 1024 ** 3),
        "allocator_fraction": args.allocator_fraction,
        "peak_reserved_bytes": metrics.get("peak_reserved_bytes"),
        "disk_free_bytes": metrics["disk_free_bytes"],
        "rss_kb": metrics["rss_kb"],
    }
    rights = {}
    all_rights = True
    for index, stream in enumerate(plan.meta["streams"]):
        dataset = bridge.V4Dataset.open(stream["root"], stream["manifest_sha256"])
        def _source_ok(source):
            if source.get("license_id") and source.get(
                    "license_evidence_sha256"):
                return True
            pins = source.get("pins") or []
            return bool(pins) and all(
                pin.get("license_id") and pin.get("license_evidence_sha256")
                for pin in pins)
        ok = bool(dataset.registry) and all(
            _source_ok(source) for source in dataset.registry.values())
        rights[f"stream{index}"] = {"sources": len(dataset.registry),
                                    "terms_complete": ok}
        all_rights = all_rights and ok
    checks["source_rights"] = {
        "passed": all_rights,
        "streams": rights,
        "note": "only already-admitted immutable streams are consumed; "
                "the packer checked item provenance and licence evidence",
    }
    passed = all(value["passed"] for value in checks.values())
    report = {
        "schema": "splot-t0095-preflight-v1",
        "passed": passed,
        "plan_sha256": plan.plan_sha256,
        "config_sha256": common.config_sha(config),
        "config_file_sha256": sha_file(args.config),
        "tokenizer_sha256": sha_file(args.tokenizer),
        "streams": [{"manifest_sha256": stream["manifest_sha256"],
                     "blocks": stream["blocks"]} for stream in plan.meta["streams"]],
        "initial_model_digest": initial_digest,
        "parameters": parameters,
        "checks": checks,
        "metrics": metrics,
        "started_unix": started,
        "ended_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "host": "<redacted-local>",
        "device": str(device),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True,
                              allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "checks": checks,
                      "metrics": metrics}, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
