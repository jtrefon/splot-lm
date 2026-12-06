"""T0092 actual data, model, resume, evaluation and device preflight.

This is the narrow production preflight from the reviewed task.  It does not
substitute a small pilot for the 100M trajectories; it qualifies the frozen
pins and the actual training path before the named 100M arms start.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0092_common as common
import t0092_eval as evaluation
from experiment import parameter_digest, restore_rng, seed_all, snapshot_rng
from pretraining_stream import IGNORE
from splot.moe import SparseFFN


def _model_build(config, device):
    seed_all(common.SEED)
    model, family, dense = common.build_model(config, device)
    optimizer, policy, objective = common.build_optimizer_and_objective(
        model, config)
    return model, family, optimizer, policy, objective, dense


def _synthetic_blocks(count=97, short_last=True):
    blocks = []
    for index in range(count):
        length = 3 if short_last and index == count - 1 else 510
        values = [8 + ((index * 37 + position * 13) % 16000)
                  for position in range(length)]
        blocks.append(common.schedule_lib.synthetic_block(
            index, [(values, [True] * length, True)]))
    return blocks


def _train_synthetic(config, device, *, updates=4, checkpoint_at=2,
                     checkpoint_path=None, resume_path=None):
    model, family, optimizer, policy, objective, _ = _model_build(
        config, device)
    schedule = common.schedule_lib.SyntheticSchedule(
        _synthetic_blocks(), batch_blocks=common.BATCH_BLOCKS,
        accum_steps=common.ACCUM_STEPS)
    start_update = 0
    start_block = 0
    history = []
    cursor = schedule.cursor_state(0)
    if resume_path is not None:
        state = common.atomic_load(resume_path)
        if state.get("config_sha256") != common.config_sha(config):
            raise common.T0092Error("synthetic resume config mismatch")
        if state.get("schedule_identity") != schedule.identity:
            raise common.T0092Error("synthetic resume schedule mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        history = list(state["history"])
        start_update = int(state["update_index"])
        start_block = int(state["cursor"]["next_block"])
        cursor = state["cursor"]
    model.train()
    rows = []
    completed = start_update
    for window in schedule.iter_accumulation(start_block):
        if completed >= updates:
            break
        actual = tuple(window.actual_batches)
        if not actual:
            continue
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for batch in actual:
            inputs, labels = common.collate(batch.actual_blocks, device)
            output = objective(model, inputs, labels)
            if not bool(torch.isfinite(output.total)):
                raise FloatingPointError("nonfinite synthetic objective")
            (output.total / len(actual)).backward()
            losses.append(float(output.total.detach()))
        grads = [parameter.grad for parameter in model.parameters()
                 if parameter.grad is not None]
        if not all(bool(torch.isfinite(grad).all()) for grad in grads):
            raise FloatingPointError("nonfinite synthetic gradient")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), common.CLIP)
        optimizer.step()
        common.finite_model_optimizer(model, optimizer, "synthetic update")
        completed += 1
        cursor = window.cursor
        row = {
            "update": completed,
            "batches": len(actual),
            "padding_batches": window.padding_batches,
            "blocks": sum(len(batch.actual_blocks) for batch in actual),
            "content_tokens": sum(batch.content_tokens for batch in actual),
            "ntp_labels": sum(batch.ntp_labels for batch in actual),
            "a2_labels": sum(batch.a2_labels for batch in actual),
            "content_bytes": sum(batch.content_bytes for batch in actual),
            "objective_mean": sum(losses) / len(losses),
            "grad_norm": float(norm),
            "cursor_sha256": cursor["cursor_sha256"],
            "model_digest": parameter_digest(model),
        }
        history.append(row)
        rows.append(row)
        if checkpoint_path is not None and completed == checkpoint_at:
            state = common.checkpoint_payload(
                arm=config.get("arm", "synthetic"), config=config,
                schedule=schedule, update_index=completed, cursor=cursor,
                history=history, model=model, optimizer=optimizer)
            common.atomic_save(checkpoint_path, state)
    return {
        "family": family,
        "updates": completed,
        "new_updates": len(rows),
        "history": history,
        "final_cursor": cursor,
        "model_digest": parameter_digest(model),
        "optimizer_digest": common.optimizer_digest(optimizer),
        "rng_digest": common.rng_digest(snapshot_rng(device)),
        "parameter_count": common.count_parameters(model),
        "optimizer_policy": policy,
    }


def _resume_check(config, device, out):
    out.mkdir(parents=True, exist_ok=True)
    direct = _train_synthetic(config, device, updates=4)
    first = _train_synthetic(config, device, updates=2,
                             checkpoint_at=2,
                             checkpoint_path=out / "checkpoint.pt")
    resumed = _train_synthetic(config, device, updates=4,
                               resume_path=out / "checkpoint.pt")
    checks = {
        "model": direct["model_digest"] == resumed["model_digest"],
        "optimizer": direct["optimizer_digest"] == resumed["optimizer_digest"],
        "rng": direct["rng_digest"] == resumed["rng_digest"],
        "cursor": direct["final_cursor"] == resumed["final_cursor"],
        "history_tail": direct["history"][2:] == resumed["history"][2:],
        "updates": direct["updates"] == resumed["updates"] == 4,
        "short_last_window": direct["history"][-1]["blocks"] == 1,
        "parameter_count": direct["parameter_count"] == resumed["parameter_count"],
    }
    return {
        "schema": "splot-t0092-synthetic-resume-v1",
        "passed": all(checks.values()),
        "checks": checks,
        "direct": {key: direct[key] for key in (
            "updates", "model_digest", "optimizer_digest", "rng_digest",
            "parameter_count")},
        "resumed": {key: resumed[key] for key in (
            "updates", "model_digest", "optimizer_digest", "rng_digest",
            "parameter_count")},
        "last_window": direct["history"][-1],
    }


def _common_state(model):
    return {name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
            if not name.endswith(".moe.pass_router.weight")}


def _check_arms(configs, device):
    results = {}
    models = {}
    for arm in common.ARMS:
        config = configs[arm]
        seed_all(common.SEED)
        model, family, _ = common.build_model(config, device)
        count = common.count_parameters(model)
        results[arm] = {
            "family": family,
            "config_sha256": common.config_sha(config),
            "parameters": count,
            "model_digest": parameter_digest(model),
            "pass_routers": getattr(model, "pass_routers", 1),
        }
        models[arm] = (model, family)
    s_state = _common_state(models["S"][0])
    r_state = _common_state(models["R"][0])
    common_equal = (set(s_state) == set(r_state)
                    and all(torch.equal(s_state[key], r_state[key])
                            for key in s_state))
    routers = []
    for module in models["R"][0].modules():
        if isinstance(module, SparseFFN) and module.pass_router is not None:
            routers.append(module)
    router_count = len(routers)
    router_clone = (router_count == 4
                    and all(torch.equal(module.pass_router.weight,
                                        module.router.weight)
                            for module in routers))
    expected = {"S": 36_763_620, "D": None, "R": 36_775_908}
    return {
        "arms": results,
        "common_state_equal": common_equal,
        "pass_router_count": router_count,
        "pass_router_clones_equal": router_clone,
        "parameter_checks": {
            "S": results["S"]["parameters"] == expected["S"],
            "R": results["R"]["parameters"] == expected["R"],
            "D": results["D"]["parameters"] > 0,
        },
        "passed": (common_equal and router_clone
                   and results["S"]["parameters"] == expected["S"]
                   and results["R"]["parameters"] == expected["R"]),
    }


def _real_throughput(config, device, stream, plan, allocator_fraction):
    schedule = common.make_schedule(stream, plan, max_blocks=32)
    model, family, optimizer, policy, objective, _ = _model_build(
        config, device)
    common.configure_cuda(device, allocator_fraction)
    model.train()
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    update = next(schedule.iter_accumulation(0))
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for batch in update.actual_batches:
        inputs, labels = common.collate(batch.actual_blocks, device)
        output = objective(model, inputs, labels)
        (output.total / len(update.actual_batches)).backward()
        losses.append(float(output.total.detach()))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), common.CLIP)
    optimizer.step()
    common.sync(device)
    elapsed = time.perf_counter() - started
    tokens = sum(batch.content_tokens for batch in update.actual_batches)
    return {
        "family": family,
        "blocks": sum(len(batch.actual_blocks) for batch in update.actual_batches),
        "content_tokens": tokens,
        "ntp_labels": sum(batch.ntp_labels for batch in update.actual_batches),
        "a2_labels": sum(batch.a2_labels for batch in update.actual_batches),
        "seconds": elapsed,
        "tokens_per_second": tokens / elapsed if elapsed else None,
        "grad_norm": float(norm),
        "objective_mean": sum(losses) / len(losses),
        "peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                 if torch.device(device).type == "cuda" else None),
        "peak_reserved_bytes": (torch.cuda.max_memory_reserved(device)
                                if torch.device(device).type == "cuda" else None),
        "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "allocator_fraction": allocator_fraction,
        "optimizer": policy,
    }


def _data_checks(stream, plan, summary, schedule):
    manifest = stream.manifest
    checks = {
        "manifest_sha256": common.sha_file(stream.root / "manifest.json") == common.MANIFEST,
        "plan_sha256": plan.get("plan_sha256") == common.PLAN,
        "ordered_block_sha256": plan.get("ordered_block_sha256") == common.ORDERED,
        "tokenizer_sha256": manifest.get("tokenizer_artifact_sha256") == common.TOKENIZER,
        "test_seal_zero": (manifest["test_seal"]["blocks"] == 0
                           and manifest["test_seal"]["content_tokens"] == 0
                           and manifest["test_seal"]["ntp_labels"] == 0),
        "test_not_exposed": (manifest["test_blocks_exposed"] is False
                             and manifest["test_targets_exposed"] is False),
        "train_blocks": manifest["counts"]["by_split"]["train"]["blocks"] == 419_251,
        "validation_blocks": manifest["counts"]["by_split"]["validation"]["blocks"] == 12_991,
        "schedule_content": summary["content_tokens"] == 100_000_000,
        "schedule_blocks": summary["blocks"] == 200_043,
        "schedule_updates": summary["updates"] == 6_252,
        "schedule_ntp": summary["ntp_labels"] == 100_008_817,
        "schedule_a2": summary["a2_labels"] == 99_808_664,
        "cursor_0": summary["cursor_0"]["cursor_sha256"] ==
        "8d73d571c0d7d318a9eccac2dd8b16f95e28a1083dc3b2d74ea47384c16c2c03",
        "cursor_25m": summary["cursor_25m"]["cursor_sha256"] ==
        "1a99ef4c8c7d01be012b413eb57e1148db19851f6cdb77b9e050f2ad129eb4bc",
        "cursor_50m": summary["cursor_50m"]["cursor_sha256"] ==
        "1ff68d257dd0dbfdb0c06d744411de891e391c7338d519eaf33bd388cb957474",
        "cursor_100m": summary["cursor_100m"]["cursor_sha256"] ==
        "685fb97f43648fe67d705caadecc84b42ee4e5557645f98022e82270a4061560",
        "plan_no_test": plan.get("test_blocks_read") is False,
    }
    # Materialize a full, a partial and the final scheduled block.
    probes = {}
    for name, index in (("first", 0), ("last", len(plan["blocks"]) - 1)):
        block = schedule.materialize(index)
        probes[name] = {
            "plan_index": index,
            "block_id": block["block_id"],
            "content_tokens": block["content_tokens"],
            "ntp_labels": block["ntp_labels"],
            "a2_labels": block["a2_labels"],
            "content_bytes": block["content_bytes"],
            "has_partial": any(segment["truncated"]
                               for segment in block["segments"]),
            "has_eos": block["has_eos"],
            "padding": block["padding"],
            "valid_positions": sum(block["valid"]),
            "content_positions": sum(block["content_mask"]),
        }
    checks["probe_blocks"] = all(
        row["valid_positions"] <= common.SEQUENCE_LENGTH
        and row["content_positions"] == row["content_tokens"]
        for row in probes.values())
    return {"checks": checks, "passed": all(checks.values()),
            "probes": probes,
            "counts": manifest["counts"]["by_split"],
            "test_seal": manifest["test_seal"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--config-s", required=True, type=Path)
    parser.add_argument("--config-d", required=True, type=Path)
    parser.add_argument("--config-r", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=0.5)
    parser.add_argument("--skip-synthetic", action="store_true")
    args = parser.parse_args()
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("preflight output must be empty")
    configs = {
        "S": common.load_config(args.config_s),
        "D": common.load_config(args.config_d),
        "R": common.load_config(args.config_r),
    }
    for arm, config in configs.items():
        config["arm"] = arm
    stream = common.schedule_lib.streamlib.IndependentStream.open(
        args.stream, common.MANIFEST)
    schedule = common.make_schedule(stream, args.plan)
    summary = schedule.summary()
    data = _data_checks(stream, common.load(args.plan), summary, schedule)
    arms = _check_arms(configs, args.device)
    synthetic = {}
    if not args.skip_synthetic:
        for arm in common.ARMS:
            synthetic[arm] = _resume_check(
                configs[arm], args.device, out / f"synthetic-{arm}")
    throughput = {}
    for arm in common.ARMS:
        throughput[arm] = _real_throughput(
            configs[arm], args.device, stream, args.plan,
            args.allocator_fraction)
    # Qualification evaluation path on a tiny bounded slice.
    dataset = bridge.V4Dataset.open(args.stream, common.MANIFEST)
    seed_all(common.SEED)
    model, _, _ = common.build_model(configs["S"], args.device)
    eval_probe = evaluation.evaluate_validation(
        model, dataset, configs["S"], device=args.device, batch_size=2,
        limit=8, oracle_samples=32, routing_blocks=2)
    eval_ok = (eval_probe["blocks"] == 8
               and eval_probe["oracle"].get("passed") is True
               and eval_probe["total"]["content_labels"] > 0)
    checks = {
        "data_identity": data["passed"],
        "config_identity": arms["passed"],
        "synthetic_resume": all(row["passed"] for row in synthetic.values())
        if synthetic else None,
        "actual_device": all(row["tokens_per_second"] and
                             row["peak_reserved_bytes"] is not None
                             for row in throughput.values()),
        "eval_path": eval_ok,
        "device": torch.device(args.device).type,
        "cuda_available": torch.cuda.is_available(),
        "gpu": (torch.cuda.get_device_name(args.device)
                if torch.cuda.is_available() else None),
        "total_memory_bytes": (torch.cuda.get_device_properties(
            args.device).total_memory if torch.cuda.is_available() else None),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "disk_free_bytes": os.statvfs(args.stream).f_bavail
        * os.statvfs(args.stream).f_frsize,
        "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    passed = all(value is True for key, value in checks.items()
                 if key in ("data_identity", "config_identity",
                            "synthetic_resume", "actual_device", "eval_path"))
    result = {
        "schema": "splot-t0092-preflight-v1",
        "passed": passed,
        "checks": checks,
        "data": data,
        "arms": arms,
        "synthetic": synthetic,
        "throughput": throughput,
        "eval_probe": eval_probe,
        "schedule_summary_sha256": common.sha(summary),
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "test_blocks_read": False,
        "real_corpus_update": False,
        "launch_deviation": ("Owner explicitly directed launch despite open "
                             "PR #299 in the independent Mac lane; recorded "
                             "as a D0057 launch-gate deviation."),
    }
    common.write(out / "preflight.json", result)
    print(json.dumps({"passed": passed, "checks": checks,
                      "throughput": {arm: {
                          "tokens_per_second": row["tokens_per_second"],
                          "peak_reserved_bytes": row["peak_reserved_bytes"],
                          "seconds": row["seconds"]}
                          for arm, row in throughput.items()}},
                     indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
