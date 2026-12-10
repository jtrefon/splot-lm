"""T0090/009 actual CUDA/identity/resume/cost preflight.

Qualifies the frozen data and schedule, fresh I0/M0/C0 identities, actual
strict 2+2 vs 4 resume in fresh processes, finite actual updates, pad/EOS/
document reset and cache exactness, stale/fail-closed rejection and poison
recovery, and at least three paired I0/M0/C0 cost repeats before real learning.

No 100M trajectory is started here.  A failed gate is recorded and returned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0090_common as t90
import t0090_learning_common as common
import t0090_learning_eval as evaluation


def _write(path, value):
    common.write(path, value)


def _run(command, *, cwd, timeout=None):
    started = time.time()
    completed = subprocess.run(
        command, cwd=cwd, text=True, capture_output=True, timeout=timeout,
        env={**os.environ, "PYTHONPATH": "src:tools"})
    return {
        "command": command,
        "exit_code": completed.returncode,
        "seconds": time.time() - started,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
    }


def _payload(path):
    return torch.load(path, map_location="cpu", weights_only=True)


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


def _resume_check(arm, config, study, args, out):
    direct = out / f"{arm}-direct4.pt"
    first = out / f"{arm}-split2.pt"
    split = out / f"{arm}-split4.pt"
    worker = TOOLS / "t0090_learning_worker.py"
    base = [sys.executable, str(worker), "--arm", arm, "--config", str(config),
            "--stream", str(args.stream), "--plan", str(args.plan),
            "--device", args.device, "--allocator-fraction",
            str(args.allocator_fraction)]
    commands = [
        base + ["--out", str(out / f"{arm}-direct.json"),
                "--run-id", "direct4", "--updates", "4",
                "--save-checkpoint", str(direct)],
        base + ["--out", str(out / f"{arm}-first.json"),
                "--run-id", "split-first", "--updates", "2",
                "--save-checkpoint", str(first)],
        base + ["--out", str(out / f"{arm}-second.json"),
                "--run-id", "split-second", "--updates", "2",
                "--resume", str(first), "--save-checkpoint", str(split)],
    ]
    runs = [_run(command, cwd=Path.cwd()) for command in commands]
    if any(run["exit_code"] != 0 for run in runs):
        return {"passed": False, "runs": runs}
    direct_digest = _digest_payload(_payload(direct))
    split_digest = _digest_payload(_payload(split))
    equal = {key: direct_digest[key] == split_digest[key]
             for key in direct_digest}
    return {
        "passed": all(equal.values()),
        "equal": equal,
        "direct": direct_digest,
        "split": split_digest,
        "runs": runs,
    }


def _cache_check(model, arm, block, device):
    inputs, _ = common.collate([block], device)
    with torch.no_grad():
        full = model(*inputs, loops=2, readouts=(2,), offset2_depths=())
        split = inputs[0].shape[1] // 2
        prefix = tuple(tensor[:, :split] for tensor in inputs)
        suffix = tuple(tensor[:, split:] for tensor in inputs)
        cache = model(*prefix, loops=2, readouts=(2,),
                      use_cache=True).cache
        with torch.no_grad():
            out = model(*suffix, loops=2, readouts=(2,), cache=cache,
                        use_cache=True)
        final_full = full.logits[2][:, split:]
        final_cached = out.logits[2]
        diff = float((final_full - final_cached).abs().max())
    return {
        "arm": arm,
        "split": split,
        "max_abs_diff": diff,
        "passed": diff <= 1e-5,
        "cache_type": type(cache).__name__,
    }


def _document_reset_check(model, arm, device):
    inputs, labels = t90.make_packed_batch(64, 1, seed=901)
    inputs = tuple(tensor.to(device) for tensor in inputs)
    with torch.no_grad():
        packed = model(*inputs, loops=2, readouts=(2,), offset2_depths=())
        row = 0
        valid = inputs[3][row]
        document_ids = inputs[1][row]
        positions = inputs[2][row]
        token_ids = inputs[0][row]
        documents = sorted({int(value) for value, flag in
                            zip(document_ids.tolist(), valid.tolist()) if flag})
        diffs = []
        for document in documents:
            index = (document_ids == document) & valid
            length = int(index.sum())
            local_ids = token_ids[index].unsqueeze(0)
            local_valid = torch.ones((1, length), dtype=torch.bool,
                                     device=device)
            local_docs = torch.zeros((1, length), dtype=torch.long,
                                     device=device)
            local_pos = torch.arange(length, device=device).unsqueeze(0)
            out = model(local_ids, local_docs, local_pos, local_valid,
                        loops=2, readouts=(2,), offset2_depths=())
            diffs.append(float((out.logits[2][0] - packed.logits[2][row][
                index]).abs().max()))
        pad = ~valid
        if bool(pad.any()):
            changed = token_ids.clone()
            changed[pad] = 9000
            altered = (changed.unsqueeze(0), inputs[1].clone(),
                       inputs[2].clone(), inputs[3].clone())
            out = model(*altered, loops=2, readouts=(2,), offset2_depths=())
            pad_diff = float((out.logits[2][0][valid]
                              - packed.logits[2][row][valid]).abs().max())
        else:
            pad_diff = 0.0
    return {
        "arm": arm,
        "documents": len(documents),
        "document_max_abs_diff": max(diffs) if diffs else None,
        "padding_max_abs_diff": pad_diff,
        "passed": bool(diffs) and max(diffs) <= 1e-5 and pad_diff <= 1e-5,
        "finite": bool(torch.isfinite(packed.logits[2]).all()),
    }


def _stale_rejection(arm, config, checkpoint, schedule, device):
    model = common.build_model(config, arm, device)
    trainer = common.build_trainer(model, config)
    payload = _payload(checkpoint)
    step = int(payload["step"])
    cursor = payload["data_cursor"]
    before = common.state_tensor_digest(model.state_dict())
    results = {}
    for name, kwargs in (
            ("wrong_step", {"expected_step": step + 1}),
            ("wrong_cursor", {"expected_cursor": {
                **cursor, "next_plan_index": int(cursor["next_plan_index"]) + 8}}),
            ("wrong_schedule", {"expected_schedule": {
                **schedule.identity, "plan_sha256": "0" * 64}})):
        try:
            trainer.recover_from_checkpoint(
                checkpoint, config=config,
                expected_step=kwargs.get("expected_step", step),
                expected_cursor=kwargs.get("expected_cursor", cursor),
                expected_schedule=kwargs.get(
                    "expected_schedule", schedule.identity))
            results[name] = {"rejected": False}
        except Exception as exc:  # expected fail-closed path
            results[name] = {"rejected": True,
                             "error": f"{type(exc).__name__}: {exc}"}
        results[name]["model_unchanged"] = (
            common.state_tensor_digest(model.state_dict()) == before)
        results[name]["poisoned"] = trainer.poisoned
    return {
        "arm": arm,
        "checks": results,
        "passed": all(row["rejected"] and row["model_unchanged"]
                      and not row["poisoned"]
                      for row in results.values()),
    }


def _poison_recovery(arm, config, good_checkpoint, schedule, stream, plan,
                     device):
    model = common.build_model(config, arm, device)
    trainer = common.build_trainer(model, config)
    payload = _payload(good_checkpoint)
    schedule_obj = common.make_schedule(stream, plan)
    trainer.recover_from_checkpoint(
        good_checkpoint, config=config, expected_step=int(payload["step"]),
        expected_cursor=payload["data_cursor"],
        expected_schedule=schedule_obj.identity)
    window = next(common.iter_updates(schedule_obj,
                                      payload["data_cursor"][
                                          "next_plan_index"]))
    microbatches = [common.collate(batch.actual_blocks, device)
                    for batch in window.actual_batches]
    if trainer.sparse_optimizer is not None:
        original = trainer.sparse_optimizer.apply

        def boom(*args, **kwargs):
            raise RuntimeError("injected sparse apply failure")
        trainer.sparse_optimizer.apply = boom
    else:
        original = trainer.base_optimizer.step

        def boom(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("injected post-base failure")
        trainer.base_optimizer.step = boom
    try:
        try:
            trainer.step(microbatches, final_window=len(microbatches) < 4)
            failed = False
        except Exception as exc:
            failed = True
            error = f"{type(exc).__name__}: {exc}"
        poisoned = trainer.poisoned
    finally:
        if trainer.sparse_optimizer is not None:
            trainer.sparse_optimizer.apply = original
        else:
            trainer.base_optimizer.step = original
    recovered = trainer.recover_from_checkpoint(
        good_checkpoint, config=config, expected_step=int(payload["step"]),
        expected_cursor=payload["data_cursor"],
        expected_schedule=schedule_obj.identity)
    return {
        "arm": arm,
        "injected_failure": failed,
        "error": locals().get("error"),
        "poisoned_after_failure": poisoned,
        "unpoisoned_after_recovery": not trainer.poisoned,
        "recovered_step": recovered["step"],
        "passed": failed and poisoned and not trainer.poisoned,
    }


def _cost_arm(arm, config, args, out, dataset_blocks):
    model = common.build_model(config, arm, args.device)
    trainer = common.build_trainer(model, config)
    windows = []
    # Use distinct frozen windows for warmup/repeats; collate outside timing.
    iterator = common.iter_updates(common.make_schedule(
        common.t92.schedule_lib.streamlib.IndependentStream.open(
            args.stream, common.MANIFEST), args.plan), 0)
    for index, window in enumerate(iterator):
        if index >= 1 + args.cost_repeats:
            break
        windows.append([common.collate(batch.actual_blocks, args.device)
                        for batch in window.actual_batches])
    full = []
    partial = []
    common.sync(args.device)
    trainer.step(windows[0], final_window=False)
    common.sync(args.device)
    for index in range(args.cost_repeats):
        microbatches = windows[1 + index]
        started = time.perf_counter()
        timings = {}
        trainer.step(microbatches, final_window=False, timings=timings)
        common.sync(args.device)
        full.append({"seconds": time.perf_counter() - started,
                     "phase": timings})
        partial_micro = microbatches[:2]
        started = time.perf_counter()
        timings = {}
        trainer.step(partial_micro, final_window=True, timings=timings)
        common.sync(args.device)
        partial.append({"seconds": time.perf_counter() - started,
                        "phase": timings})
    result = {
        "arm": arm,
        "full": full,
        "partial": partial,
        "full_median": sorted(row["seconds"] for row in full)[
            len(full) // 2],
        "partial_median": sorted(row["seconds"] for row in partial)[
            len(partial) // 2],
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
    }
    del trainer, model
    torch.cuda.empty_cache()
    return result


def run(args):
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("preflight output must be empty")
    study = common.load(args.study)
    config_paths = {arm: Path(study["arms"][arm]["file"])
                    for arm in common.ARMS}
    configs = {arm: common.load_config(config_paths[arm])
               for arm in common.ARMS}
    seeds = set()
    for arm, config in configs.items():
        config["arm"] = arm
        if common.sha_file(config_paths[arm]) != study["arms"][arm][
                "file_sha256"]:
            raise common.T0090LearningError(
                f"{arm} config file hash does not match frozen study")
        if common.config_sha(config) != study["arms"][arm][
                "runtime_config_sha256"]:
            raise common.T0090LearningError(
                f"{arm} config does not match frozen study")
        seeds.add(int(config["training"]["seed"]))
    if len(seeds) != 1:
        raise common.T0090LearningError("preflight arms do not share one seed")
    seed = seeds.pop()
    task = str(study.get("task", common.TASK))
    attempt = str(study.get("attempt", common.ATTEMPT))
    if torch.device(args.device).type == "cuda":
        common.configure_cuda(args.device, args.allocator_fraction)
    stream = common.t92.schedule_lib.streamlib.IndependentStream.open(
        args.stream, common.MANIFEST)
    schedule = common.make_schedule(stream, args.plan)
    plan_doc = common.load(args.plan)
    dataset = bridge.V4Dataset.open(args.stream, common.MANIFEST)
    tokenizer_path = Path(args.tokenizer)
    tokenizer_sha = common.sha_file(tokenizer_path)
    if tokenizer_sha != common.TOKENIZER:
        raise common.T0090LearningError("tokenizer identity mismatch")

    identity = {}
    reference_keys = None
    for arm in common.ARMS:
        model = common.build_model(configs[arm], arm, "cpu")
        if reference_keys is None:
            reference_keys = [key for key in model.state_dict()
                              if not key.startswith("memory.")
                              and not key.startswith("control.")]
        state = common.common_state(model, arm,
                                    reference_keys=reference_keys)
        identity[arm] = {
            "inventory": common.arm_inventory(model, arm),
            "common_state_digest": state["digest"],
            "extra_state_keys": state["extras"],
            "seed": int(configs[arm]["training"]["seed"]),
        }
        del model
    identity_ok = (
        identity["M0"]["common_state_digest"]
        == identity["I0"]["common_state_digest"]
        == identity["C0"]["common_state_digest"]
        and identity["M0"]["inventory"]["parameters"] == 37_911_269
        and identity["C0"]["inventory"]["parameters"] == 37_911_269
        and identity["I0"]["inventory"]["parameters"] == 36_763_620
        and identity["M0"]["inventory"]["table_parameters"] == 1_048_576
        and identity["C0"]["inventory"]["control_parameters"] == 1_147_649)

    if args.oracle_report is not None:
        oracle = {"exit_code": 0, "reused": True,
                  "path": str(args.oracle_report)}
        oracle_report = common.load(args.oracle_report)
        common.write(out / "schedule-oracle.json", oracle_report)
    else:
        oracle = _run([
            sys.executable, str(TOOLS / "t0087_schedule_oracle.py"),
            "--stream", str(args.stream),
            "--manifest-sha256", common.MANIFEST,
            "--plan", str(args.plan),
            "--out", str(out / "schedule-oracle.json")],
            cwd=Path.cwd(), timeout=args.oracle_timeout)
        oracle_report = {}
        if oracle["exit_code"] == 0:
            oracle_report = common.load(out / "schedule-oracle.json")
    data_ok = (oracle["exit_code"] == 0
               and oracle_report.get("passed") is True
               and oracle_report.get("mask_sha256") == common.MASK
               and oracle_report.get("blocks") == 200_043
               and oracle_report.get("content_tokens") == 100_000_000)

    resume = {}
    for arm in common.ARMS:
        resume[arm] = _resume_check(
            arm, config_paths[arm], study, args, out / f"resume-{arm}")
        _write(out / f"resume-{arm}.json", resume[arm])

    # Actual cache and document/pad reset checks on one real validation block
    # and one authored packed fixture per arm.
    first_block = next(dataset.iter_blocks("validation"))
    cache = {}
    reset = {}
    for arm in common.ARMS:
        model = common.build_model(configs[arm], arm, args.device)
        model.eval()
        cache[arm] = _cache_check(model, arm, first_block, args.device)
        reset[arm] = _document_reset_check(model, arm, args.device)
        del model
        torch.cuda.empty_cache()

    eval_probe = {}
    for arm in common.ARMS:
        model = common.build_model(configs[arm], arm, args.device)
        report = evaluation.evaluate_validation(
            model, dataset, configs[arm], device=args.device, batch_size=2,
            limit=8, oracle_samples=64, routing_blocks=4,
            aux_blocks=8, return_groups=True)
        eval_probe[arm] = {
            "blocks": report["blocks"],
            "content_labels": report["total"]["content_labels"],
            "ntp_oracle": report["oracle"],
            "offset2_oracle": report["offset2_oracle"],
            "routing_oracle": (report["routing"]["oracle"]
                               if report["routing"] else None),
            "groups": len(report.get("groups", {})),
            "passed": (report["blocks"] == 8
                       and report["total"]["content_labels"] > 0
                       and report["oracle"].get("passed") is True
                       and report["offset2_oracle"].get("passed") is True
                       and (report["routing"] is None
                            or report["routing"]["oracle_passed"])),
        }
        del model
        torch.cuda.empty_cache()

    cost = {arm: _cost_arm(arm, configs[arm], args, out, None)
            for arm in common.ARMS}
    m0_ratio = cost["M0"]["full_median"] / cost["I0"]["full_median"]
    c0_ratio = cost["C0"]["full_median"] / cost["I0"]["full_median"]
    partial_m0 = (cost["M0"]["partial_median"]
                  / cost["I0"]["partial_median"])
    cost_ok = m0_ratio <= 1.5 and partial_m0 <= 1.5

    stale = {}
    poison = {}
    for arm in common.ARMS:
        checkpoint = out / f"resume-{arm}" / f"{arm}-split2.pt"
        stale[arm] = _stale_rejection(
            arm, configs[arm], checkpoint, schedule, args.device)
        poison[arm] = _poison_recovery(
            arm, configs[arm], checkpoint, schedule, stream, args.plan,
            args.device)

    meminfo = Path("/proc/meminfo").read_text()
    values = {}
    for line in meminfo.splitlines():
        key, _, rest = line.partition(":")
        values[key] = int(rest.split()[0]) if rest.split() else 0
    resource_report = {
        "mem_total_bytes": values.get("MemTotal", 0) * 1024,
        "mem_available_bytes": values.get("MemAvailable", 0) * 1024,
        "swap_total_bytes": values.get("SwapTotal", 0) * 1024,
        "swap_free_bytes": values.get("SwapFree", 0) * 1024,
        "disk_free_bytes": os.statvfs(args.stream).f_bavail
        * os.statvfs(args.stream).f_frsize,
        "gpu": torch.cuda.get_device_name(args.device)
        if torch.cuda.is_available() else None,
        "vram_bytes": torch.cuda.get_device_properties(
            args.device).total_memory if torch.cuda.is_available() else None,
        "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "allocator_fraction": args.allocator_fraction,
        "max_owned_rss_gb": args.max_rss_gb,
        "min_free_gb": args.min_free_gb,
    }
    resource_ok = (
        resource_report["mem_available_bytes"] >= args.min_free_gb * 1024**3
        and (resource_report["swap_total_bytes"] == 0
             or resource_report["swap_free_bytes"] > 0)
        and resource_report["disk_free_bytes"] >= 20 * 1024**3)

    checks = {
        "data_identity": data_ok,
        "allocation_identity": identity_ok,
        "actual_cuda_resume": all(row["passed"] for row in resume.values()),
        "cache_and_document_reset": all(
            row["passed"] for row in list(cache.values())
            + list(reset.values())),
        "evaluation_path": all(row["passed"] for row in eval_probe.values()),
        "actual_device_cost": cost_ok,
        "stale_rejection": all(row["passed"] for row in stale.values()),
        "poison_recovery": all(row["passed"] for row in poison.values()),
        "resource_safety": resource_ok,
    }
    result = {
        "schema": "splot-t0090-learning-preflight-v1",
        "task": task,
        "attempt": attempt,
        "seed": seed,
        "passed": all(checks.values()),
        "checks": checks,
        "identity": identity,
        "schedule": schedule.summary(),
        "schedule_oracle": {"run": oracle, "report": oracle_report},
        "resume": resume,
        "cache": cache,
        "document_reset": reset,
        "eval_probe": eval_probe,
        "cost": cost,
        "cost_ratios": {"full_m0_vs_i0": m0_ratio,
                        "full_c0_vs_i0": c0_ratio,
                        "partial_m0_vs_i0": partial_m0},
        "stale": stale,
        "poison": poison,
        "resource": resource_report,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(args.device)
            if torch.cuda.is_available() else None,
            "device": args.device,
            "precision": "fp32",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "source_commit": args.source_commit,
        "study_sha256": common.sha_file(args.study),
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "mask_sha256": common.MASK,
        "test_blocks_read": False,
        "real_corpus_update": True,
        "seconds": time.time() - started,
    }
    _write(out / "preflight.json", result)
    print(json.dumps({"passed": result["passed"], "checks": checks,
                      "cost_ratios": result["cost_ratios"]}, indent=2))
    return 0 if result["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allocator-fraction", type=float, default=0.5)
    parser.add_argument("--cost-repeats", type=int, default=3)
    parser.add_argument("--oracle-timeout", type=int, default=3600)
    parser.add_argument("--oracle-report", type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--max-rss-gb", type=float, default=12.0)
    parser.add_argument("--min-free-gb", type=float, default=4.0)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
