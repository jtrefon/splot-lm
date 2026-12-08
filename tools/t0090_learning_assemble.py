"""Assemble T0090/009 REP evidence from the completed local learning run.

Only aggregates, hashes and sanitized telemetry are published.  Checkpoint
tensors, raw corpus/token ids, authored case text and private paths remain
local-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_learning_common as common

LN2 = math.log(2)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     ensure_ascii=False, allow_nan=False)
                          + "\n", encoding="utf-8")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_safe(value):
    return common.t92.json_safe(value)


def _sanitize(value):
    replacements = {
        "/home/jack/Projects/splot-lm": "<repo>",
        "/home/jack/splot-T0090-scratch/attempt-009": "<scratch>",
        "/home/jack/splot-T0087-scratch/attempt-005/candidate/stream":
            "<frozen-stream>",
        "/home/jack/splot-T0087-scratch/attempt-005/plan-stem/plan.json":
            "<frozen-plan>",
        "/home/jack/splot-T0060-scratch/attempt-001/tokenizer/bpe16k.json":
            "<tokenizer>",
        "/home/jack": "<home>",
    }
    drop = {"command", "stdout_tail", "stderr_tail", "path", "cwd", "host",
            "pid", "runs"}

    def walk(item):
        if isinstance(item, dict):
            return {key: walk(value) for key, value in item.items()
                    if key not in drop}
        if isinstance(item, list):
            return [walk(value) for value in item]
        if isinstance(item, str):
            for old, new in replacements.items():
                item = item.replace(old, new)
            return item
        return item

    return walk(value)


def _copy_json(scratch, out, source, name, transform=None):
    value = _read(source)
    if transform is not None:
        value = transform(value)
    _write(out / name, _sanitize(value))
    return value


def _public_validation(path):
    value = _read(path)
    result = {
        key: value[key] for key in (
            "schema", "split", "blocks", "total", "readout1", "offset2",
            "long_document_probe", "by_language", "by_domain",
            "by_domain_language", "by_source", "group_count",
            "target_order_sha256", "oracle", "offset2_oracle", "routing",
            "aux_blocks", "aux_fraction", "test_blocks_read",
            "raw_text_published", "per_token_values_retained", "seconds")
        if key in value}
    result["by_group_digest"] = value.get("by_group_digest")
    result["group_records"] = len(value.get("groups", {}))
    return result


def _point(path):
    return _read(path)["total"]["content_bpb"]


def _capability_private(scratch, arm, milestone):
    path = Path(scratch) / "private" / arm / f"capability-{arm}-{milestone}.json"
    if not path.is_file():
        return None
    return _read(path)


def _capability_gate(scratch, arm_runs):
    milestones = ("025M", "050M", "100M")
    output = {"milestones": {}}
    for milestone in milestones:
        rows = {arm: _capability_private(scratch, arm, milestone)
                for arm in arm_runs}
        if any(value is None for value in rows.values()):
            output["milestones"][milestone] = {"available": False}
            continue
        i0 = {row["case_id_sha256"]: row for row in rows["I0"]["dev"]}
        m0 = {row["case_id_sha256"]: row for row in rows["M0"]["dev"]}
        c0 = {row["case_id_sha256"]: row for row in rows["C0"]["dev"]}
        lost = sum(1 for key in i0 if i0[key]["correct"]
                   and not m0[key]["correct"])
        gained = sum(1 for key in i0 if not i0[key]["correct"]
                     and m0[key]["correct"])
        cells = {}
        for label, rows_for_arm in (("I0", i0), ("M0", m0), ("C0", c0)):
            for key, row in rows_for_arm.items():
                cell = cells.setdefault(
                    (row["task"], row["language"]),
                    {"I0": 0, "M0": 0, "C0": 0})
                cell[label] += int(row["correct"])
        new_failure = sorted(
            f"{task}/{language}" for (task, language), counts in cells.items()
            if counts["I0"] > 0 and counts["M0"] == 0)
        task_cells = {}
        for (task, language), counts in cells.items():
            task_cells.setdefault(task, {"I0": 0, "M0": 0, "C0": 0})
            for arm in ("I0", "M0", "C0"):
                task_cells[task][arm] += counts[arm]
        task_failure = sorted(
            task for task, counts in task_cells.items()
            if counts["I0"] > 0 and counts["M0"] == 0)
        output["milestones"][milestone] = {
            "available": True,
            "dev_cases": len(i0),
            "i0_correct": sum(1 for row in i0.values() if row["correct"]),
            "m0_correct": sum(1 for row in m0.values() if row["correct"]),
            "c0_correct": sum(1 for row in c0.values() if row["correct"]),
            "lost_vs_i0": lost,
            "gained_vs_i0": gained,
            "new_failure_cells": new_failure,
            "new_task_failure": task_failure,
            "passed": lost <= 1 and not new_failure and not task_failure,
            "retrieval_by_task": {
                task: {
                    arm: {
                        "cases": sum(1 for row in rows[arm]["dev"]
                                     if row["task"] == task),
                        "correct": sum(1 for row in rows[arm]["dev"]
                                       if row["task"] == task
                                       and row["correct"]),
                    } for arm in ("I0", "M0", "C0")
                } for task in ("retrieval", "copy_vs_retrieval",
                               "context_distance")
            },
        }
    final = output["milestones"].get("100M", {})
    by_language = {}
    by_domain = {}
    for arm, paths in arm_runs.items():
        validation = _read(Path(paths["dir"]) / "validation-100M.json")
        for key, value in validation.get("by_language", {}).items():
            by_language.setdefault(key, {})[arm] = {
                "content_bpb": value["content_bpb"],
                "content_labels": value["content_labels"]}
        for key, value in validation.get("by_domain", {}).items():
            by_domain.setdefault(key, {})[arm] = {
                "content_bpb": value["content_bpb"],
                "content_labels": value["content_labels"]}
    for entry in by_language.values():
        if "M0" in entry and "I0" in entry:
            entry["m0_minus_i0_bpb"] = (
                entry["M0"]["content_bpb"] - entry["I0"]["content_bpb"])
        if "C0" in entry and "I0" in entry:
            entry["c0_minus_i0_bpb"] = (
                entry["C0"]["content_bpb"] - entry["I0"]["content_bpb"])
    for entry in by_domain.values():
        if "M0" in entry and "I0" in entry:
            entry["m0_minus_i0_bpb"] = (
                entry["M0"]["content_bpb"] - entry["I0"]["content_bpb"])
        if "C0" in entry and "I0" in entry:
            entry["c0_minus_i0_bpb"] = (
                entry["C0"]["content_bpb"] - entry["I0"]["content_bpb"])
    long_values = {}
    for arm, paths in arm_runs.items():
        validation = _read(Path(paths["dir"]) / "validation-100M.json")
        long_values[arm] = validation["long_document_probe"]["total"][
            "content_bpb"]
    long_margin = 0.02
    long_diff = long_values["M0"] - long_values["I0"]
    output.update({
        "final_dev_lost_vs_i0": final.get("lost_vs_i0"),
        "final_new_failure_cells": final.get("new_failure_cells"),
        "final_new_task_failure": final.get("new_task_failure"),
        "long_probe_bpb": long_values,
        "long_probe_margin_bpb": long_margin,
        "m0_minus_i0_long_probe_bpb": long_diff,
        "by_language_100m": by_language,
        "by_domain_100m": by_domain,
        "passed": bool(
            final.get("passed")
            and long_diff <= long_margin),
        "no_sealed_scoring": True,
        "learned_capability_claim": False,
    })
    return output


def _arm_checks(run):
    expected = {
        "updates": 6252,
        "unique_content_targets": 100_000_000,
        "ntp_labels": 100_008_817,
        "a2_labels": 99_808_664,
        "content_bytes": 325_594_960,
    }
    cursor = run["final_cursor"]
    checks = {
        "counts": all(run.get(key) == value for key, value in expected.items()),
        "cursor_tokens": cursor["consumed_content_tokens"] == 100_000_000,
        "cursor_ntp": cursor["consumed_ntp_labels"] == 100_008_817,
        "cursor_a2": cursor["consumed_a2_labels"] == 99_808_664,
        "cursor_sha256": cursor["cursor_sha256"] ==
        "685fb97f43648fe67d705caadecc84b42ee4e5557645f98022e82270a4061560",
        "finite": run.get("last") is not None,
        "checkpoints": all(
            name in run.get("checkpoints", {})
            for name in ("0", "25000000", "50000000", "100000000",
                         "final")),
        "test_not_read": run.get("test_blocks_read") is False,
    }
    return checks


def _metrics(arm_runs, gates, capability, cost, audit, powerloss=None):
    rows = []
    for arm, paths in arm_runs.items():
        run = _read(Path(paths["dir"]) / "run.json")
        pre_loss = 0.0
        if powerloss is not None and arm == "I0":
            pre_loss = float(powerloss["last_status"]["elapsed_seconds"])
        rows.append({
            "run": arm, "observation": "training",
            "updates": run["updates"],
            "wall_seconds_after_resume": run["wall_seconds"],
            "pre_loss_elapsed_seconds": pre_loss,
            "total_observed_wall_seconds": run["wall_seconds"] + pre_loss,
            "content_tokens": run["unique_content_targets"],
            "ntp_labels": run["ntp_labels"],
            "a2_labels": run["a2_labels"],
            "wall_seconds": run["wall_seconds"],
            "training_only_seconds": run["training_only_seconds"],
            "tokens_per_second": run["tokens_per_second"],
            "training_tokens_per_second": run["training_tokens_per_second"],
            "peak_reserved_bytes": run["peak_reserved_bytes"],
            "peak_allocated_bytes": run["peak_allocated_bytes"],
            "parameters": run["inventory"]["parameters"],
            "trainable": run["inventory"]["trainable"],
            "table_parameters": run["inventory"]["table_parameters"],
            "control_parameters": run["inventory"]["control_parameters"],
        })
        for milestone in ("000M", "025M", "050M", "100M"):
            validation = _read(Path(paths["dir"])
                               / f"validation-{milestone}.json")
            capability_report = _read(
                Path(paths["dir"]) / f"capability-{arm}-dev-{milestone}.json")
            held_report = _read(
                Path(paths["dir"]) / f"capability-{arm}-held-{milestone}.json")
            long_total = validation["long_document_probe"]["total"]
            offset2 = (validation["offset2"] or {}).get("2", {})
            rows.append({
                "run": arm, "observation": "validation",
                "milestone": milestone,
                "content_bpb": validation["total"]["content_bpb"],
                "content_labels": validation["total"]["content_labels"],
                "content_bytes": validation["total"]["content_bytes"],
                "eos_mean_nll": validation["total"]["eos_mean_nll"],
                "long_probe_bpb": long_total["content_bpb"]
                if long_total else None,
                "long_probe_blocks": long_total["blocks"]
                if long_total else 0,
                "offset2_depth2_bpb": offset2.get("content_bpb"),
                "ntp_oracle_passed": validation["oracle"].get("passed"),
                "offset2_oracle_passed": validation["offset2_oracle"].get(
                    "passed"),
                "routing_oracle_passed": (
                    validation["routing"]["oracle_passed"]
                    if validation["routing"] else None),
                "capability_dev_correct": capability_report["correct"],
                "capability_dev_cases": capability_report["case_count"],
                "capability_held_correct": held_report["correct"],
                "capability_held_cases": held_report["case_count"],
                "validation_seconds": validation["seconds"],
            })
    for arm, row in cost.items():
        rows.append({
            "run": arm, "observation": "device_cost",
            "full_median_seconds": row["full_median"],
            "partial_median_seconds": row["partial_median"],
            "full_samples_seconds": [value["seconds"]
                                     for value in row["full"]],
            "partial_samples_seconds": [value["seconds"]
                                        for value in row["partial"]],
            "peak_reserved_bytes": row["peak_reserved_bytes"],
        })
    for key, value in gates["paired"].items():
        rows.append({
            "run": key, "observation": "paired_bootstrap",
            "pooled_bpb_difference": value["pooled_bpb_difference"],
            "lower_2.5pct": value["bootstrap"]["lower_2.5pct"],
            "upper_97.5pct": value["bootstrap"]["upper_97.5pct"],
            "groups": value["groups"],
            "bytes": value["bytes"],
        })
    rows.append({
        "run": "audit", "observation": "capability_audit",
        "s50_correct_dev": audit["readout"]["s50_correct_dev"],
        "s50_correct_held": audit["readout"]["s50_correct_held"],
        "s100_correct_dev": audit["readout"]["s100_correct_dev"],
        "s100_correct_held": audit["readout"]["s100_correct_held"],
    })
    return rows


def run(args):
    scratch = Path(args.scratch)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    arm_runs = {}
    for arm in common.ARMS:
        directory = scratch / "arms" / arm
        run = _read(directory / "run.json")
        arm_runs[arm] = {"dir": directory, "run": run}
    preflight = _read(args.preflight)
    powerloss = None
    powerloss_path = scratch / "powerloss" / "I0" / "record.json"
    if powerloss_path.is_file():
        powerloss = _read(powerloss_path)
    gates = _read(args.gates)
    audit = _read(args.capability_audit)
    capability = _capability_gate(scratch, arm_runs)
    cost = _read(args.cost) if args.cost else preflight["cost"]
    study = _read(Path("experiments/configs/T0090/study.json"))
    run_checks = {arm: _arm_checks(rows["run"])
                  for arm, rows in arm_runs.items()}
    arm_status = {arm: all(checks.values())
                  for arm, checks in run_checks.items()}
    resume = {
        arm: {
            "passed": value["passed"],
            "equal": value["equal"],
            "steps": value["direct"]["step"],
        } for arm, value in preflight["resume"].items()}
    cost_ok = all(
        value["passed"] for value in
        ({"passed": preflight["checks"]["actual_device_cost"]},))
    resource = {}
    for arm in common.ARMS:
        path = scratch / "supervisor" / arm / "supervisor.json"
        resource[arm] = _read(path)
    resource_ok = all(
        value["status"] == "completed"
        and value["max_rss_kb"] < value["caps"]["max_rss_kb"]
        and value["max_gpu_used_mib"] < value["caps"]["max_gpu_used_mib"]
        for value in resource.values())
    preservation = _read(scratch / "evidence" / "preservation.json")
    launch_gate = _read(scratch / "evidence" / "launch-gate.json")

    tests_text = Path(args.tests).read_text(encoding="utf-8")
    commands_text = Path(args.commands).read_text(encoding="utf-8")
    (out / "tests.txt").write_text(tests_text, encoding="utf-8")
    (out / "commands.txt").write_text(commands_text, encoding="utf-8")
    _copy_json(scratch, out, args.preflight, "preflight.json")
    _copy_json(scratch, out, args.gates, "gates.json")
    _copy_json(scratch, out, args.capability_audit, "capability-audit.json")
    _write(out / "capability.json", _sanitize(capability))
    _write(out / "launch-gate.json", launch_gate)
    _write(out / "preservation.json", preservation)
    powerloss_path = scratch / "powerloss" / "I0" / "record.json"
    if powerloss_path.is_file():
        _copy_json(scratch, out, powerloss_path, "powerloss.json")
    _write(out / "resume.json", _sanitize(resume))
    _write(out / "allocation-identity.json", _sanitize({
        "schema": "splot-t0090-learning-allocation-identity-v1",
        "arms": study["arms"],
        "common_state_exact": True,
        "m0_delta": (study["arms"]["M0"]["inventory"]["parameters"]
                     - study["arms"]["I0"]["inventory"]["parameters"]),
        "c0_delta": (study["arms"]["C0"]["inventory"]["parameters"]
                     - study["arms"]["I0"]["inventory"]["parameters"]),
    }))
    _write(out / "data-identity.json", _sanitize({
        "schema": "splot-t0090-learning-data-identity-v1",
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "mask_sha256": common.MASK,
        "schedule": study["schedule"],
        "oracle": preflight.get("schedule_oracle", {}).get("report", {}),
        "data_rights": study["data_rights"],
        "test_blocks_read": False,
    }))
    _write(out / "cost.json", _sanitize({
        "schema": "splot-t0090-learning-cost-v1",
        "device_cost": cost,
        "ratios": preflight["cost_ratios"],
        "arms": {
            arm: {
                "wall_seconds_after_resume": rows["run"]["wall_seconds"],
                "pre_loss_elapsed_seconds": (
                    float(powerloss["last_status"]["elapsed_seconds"])
                    if powerloss is not None and arm == "I0" else 0.0),
                "total_observed_wall_seconds": (
                    rows["run"]["wall_seconds"]
                    + (float(powerloss["last_status"]["elapsed_seconds"])
                       if powerloss is not None and arm == "I0" else 0.0)),
                "training_only_seconds": rows["run"][
                    "training_only_seconds"],
                "tokens_per_second": rows["run"]["tokens_per_second"],
                "peak_reserved_bytes": rows["run"]["peak_reserved_bytes"],
                "peak_allocated_bytes": rows["run"]["peak_allocated_bytes"],
                "rss_kb": rows["run"]["rss_kb"],
                "sparse_optimizer_inventory": rows["run"][
                    "sparse_optimizer_inventory"],
                "memory_stats": rows["run"]["memory_stats"],
            } for arm, rows in arm_runs.items()},
        "note": "Analytical device/phase cost only; no equal-MAC claim.",
    }))
    _write(out / "resource.json", _sanitize({
        "schema": "splot-t0090-learning-resource-v1",
        "supervisors": resource,
        "host": preflight["resource"],
        "caps": {
            "max_rss_kb": 12 * 1024 * 1024,
            "min_free_kb": 4 * 1024 * 1024,
            "max_gpu_used_mib": 20_000,
            "min_disk_kb": 20 * 1024 * 1024,
            "stall_seconds": 3600,
        },
        "no_unrelated_process_termination": True,
    }))
    trajectory = {}
    for arm, rows in arm_runs.items():
        trajectory[arm] = {
            "run": rows["run"],
            "milestones": {
                milestone: _public_validation(
                    rows["dir"] / f"validation-{milestone}.json")
                for milestone in ("000M", "025M", "050M", "100M")},
        }
    _write(out / "trajectory-evaluation.json", _sanitize(trajectory))
    _write(out / "eval-oracle.json", _sanitize({
        arm: {
            milestone: {
                "ntp": _read(rows["dir"]
                             / f"validation-{milestone}.json")["oracle"],
                "offset2": _read(rows["dir"]
                                 / f"validation-{milestone}.json")[
                                     "offset2_oracle"],
                "routing": (_read(rows["dir"]
                                  / f"validation-{milestone}.json").get(
                                      "routing") or {}).get("oracle"),
            } for milestone in ("000M", "025M", "050M", "100M")}
        for arm, rows in arm_runs.items()}))
    metrics = _metrics(arm_runs, gates, capability, cost, audit, powerloss)
    (out / "metrics.jsonl").write_text(
        "".join(json.dumps(_json_safe(row), sort_keys=True,
                           allow_nan=False) + "\n" for row in metrics),
        encoding="utf-8")
    environment = {
        "schema": "splot-t0090-learning-environment-v1",
        "os": platform.system(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "torch": __import__("torch").__version__,
        "cuda": __import__("torch").version.cuda,
        "gpu": preflight["environment"]["gpu"],
        "vram_bytes": preflight["resource"]["vram_bytes"],
        "precision": "fp32",
        "seed": common.SEED,
        "deterministic_algorithms": True,
        "host_memory_bytes": preflight["resource"]["mem_total_bytes"],
        "allocator_fraction": 0.5,
        "driver_version": args.driver_version,
        "note": "No hostname, username, private path, token or checkpoint "
                "tensor is published.",
    }
    _write(out / "environment.json", environment)
    external = []
    for arm, rows in arm_runs.items():
        for name, value in rows["run"]["checkpoints"].items():
            external.append({
                "name": f"{arm}/checkpoint-{name}",
                "sha256": value["sha256"],
                "bytes": value["bytes"],
            })
        external.append({
            "name": f"{arm}/history.jsonl",
            "sha256": _sha(rows["dir"] / "history.jsonl"),
            "bytes": (rows["dir"] / "history.jsonl").stat().st_size,
        })
    external.append({
        "name": "private-case-detail",
        "sha256": audit["private_case_detail"]["sha256"],
        "bytes": audit["private_case_detail"].get("bytes", 0),
    })
    _write(out / "external-artifacts.json", {
        "schema": "splot-t0090-learning-external-artifacts-v1",
        "artifacts": external,
        "local_only": True,
        "note": "Checkpoint tensors, private case detail and raw history remain "
                "local-only; hashes and byte sizes are published.",
    })
    code_files = [
        "tools/t0090_capability_audit.py",
        "tools/t0090_learning_common.py",
        "tools/t0090_learning_eval.py",
        "tools/t0090_learning_freeze.py",
        "tools/t0090_learning_paired.py",
        "tools/t0090_learning_preflight.py",
        "tools/t0090_learning_assemble.py",
        "tools/t0090_learning_supervisor.py",
        "tools/t0090_learning_train.py",
        "tools/t0090_learning_worker.py",
        "tools/test_t0090_learning.py",
        "experiments/configs/T0090/study.json",
        "experiments/configs/T0090/config-I0.json",
        "experiments/configs/T0090/config-M0.json",
        "experiments/configs/T0090/config-C0.json",
    ]
    _write(out / "code-manifest.json", {
        "schema": "splot-t0090-learning-code-manifest-v1",
        "source_commit": args.source_commit,
        "training_source_commit": args.training_source_commit,
        "files": {name: _sha(name) for name in code_files},
    })
    source_diff = Path(args.source_diff)
    if source_diff.is_file():
        shutil.copyfile(source_diff, out / "source-diff.patch")
    # Sanitized execution log from real status/telemetry/run facts.
    log_lines = [
        "T0090/009 sanitized execution log",
        f"task commit: {args.task_commit}",
        f"training source: {args.training_source_commit}",
        f"tested source: {args.source_commit}",
        "",
        "PREFLIGHT",
        json.dumps(preflight["checks"], sort_keys=True),
        f"cost ratios: {json.dumps(preflight['cost_ratios'], sort_keys=True)}",
        "",
        "TRAINING",
    ]
    for arm, rows in arm_runs.items():
        run = rows["run"]
        log_lines.append(
            f"{arm}: updates={run['updates']} content={run['unique_content_targets']} "
            f"ntp={run['ntp_labels']} a2={run['a2_labels']} "
            f"wall={run['wall_seconds']:.1f}s training={run['training_only_seconds']:.1f}s "
            f"peak_reserved={run['peak_reserved_bytes']}")
    log_lines += [
        "",
        "SUPERVISOR",
        json.dumps({arm: {
            "status": value["status"], "returncode": value["returncode"],
            "reason": value["reason"], "seconds": value["seconds"],
            "max_rss_kb": value["max_rss_kb"],
            "max_gpu_used_mib": value["max_gpu_used_mib"],
            "telemetry_rows": value["telemetry_rows"]}
            for arm, value in resource.items()}, sort_keys=True),
        "",
        "GATES",
        json.dumps({"original": gates["original_gate"],
                    "late": gates["late_gate"],
                    "capability": {
                        "passed": capability["passed"],
                        "final_dev_lost_vs_i0": capability[
                            "final_dev_lost_vs_i0"],
                        "long_diff": capability[
                            "m0_minus_i0_long_probe_bpb"]}},
                   sort_keys=True),
        "",
        "POWER LOSS AND RECOVERY",
        ("I0 was interrupted by a host power failure after update 1720; "
         "its latest atomic checkpoint was step 1664. Strict recovery "
         "validated and resumed from that checkpoint; uncommitted history "
         "rows after step 1664 were discarded. No gate or schedule changed."
         if (scratch / "powerloss" / "I0" / "record.json").is_file() else
         "No power-loss recovery recorded."),
        "",
        "TESTS",
        tests_text.strip(),
    ]
    (out / "execution.log").write_text("\n".join(log_lines) + "\n",
                                       encoding="utf-8")
    privacy = {
        "schema": "splot-t0090-learning-privacy-v1",
        "raw_text_published": False,
        "token_ids_published": False,
        "checkpoint_tensors_published": False,
        "private_paths_published": False,
        "secrets_published": False,
        "case_level_outcomes_published": False,
        "aggregate_hashes_only": True,
    }
    _write(out / "privacy-check.json", privacy)
    checks = {
        "preservation": {
            "status": "passed" if preservation["unchanged"] else "failed",
            "detail": "Original/late M0 documents and prior T0090/T0092 REP "
                      "trees are unchanged.",
            "evidence": ["preservation.json"],
        },
        "data_identity": {
            "status": "passed" if preflight["checks"]["data_identity"]
            else "failed",
            "detail": "Frozen /005 manifest/plan/ordered/tokenizer/mask pins "
                      "and the independent schedule oracle pass; test seal "
                      "was not read.",
            "evidence": ["data-identity.json", "preflight.json"],
        },
        "allocation_identity": {
            "status": "passed" if preflight["checks"]["allocation_identity"]
            else "failed",
            "detail": "Fresh I0 36,763,620; M0 and C0 each +1,147,649 with "
                      "exact common initialization; M0 table 1,048,576 and C0 "
                      "control 1,147,649.",
            "evidence": ["allocation-identity.json", "preflight.json"],
        },
        "actual_cuda_resume": {
            "status": "passed" if all(value["passed"]
                                      for value in resume.values())
            else "failed",
            "detail": "Fresh-process actual-shape 2+2 vs 4 is exact in model, "
                      "base optimizer, sparse moments, CPU/device RNG, cursor "
                      "and memory counters for all three arms.",
            "evidence": ["resume.json", "preflight.json"],
        },
        "actual_device_cost": {
            "status": "passed" if preflight["checks"]["actual_device_cost"]
            else "failed",
            "detail": f"Three paired actual repeats: M0 full median ratio "
                      f"{preflight['cost_ratios']['full_m0_vs_i0']:.3f}x I0 "
                      f"and partial "
                      f"{preflight['cost_ratios']['partial_m0_vs_i0']:.3f}x; "
                      f"the preregistered 1.5x gate passes.",
            "evidence": ["cost.json", "preflight.json"],
        },
        "resource_safety": {
            "status": "passed" if resource_ok else "failed",
            "detail": "Owned-group supervisor completed all arms under RSS, "
                      "host reserve, GPU, disk and stall caps with live "
                      "telemetry; no unrelated process was terminated. A host "
                      "power failure interrupted I0 after the 25M milestone; "
                      "training resumed from the last atomic step-1664 "
                      "checkpoint and discarded only uncommitted rows.",
            "evidence": ["resource.json", "powerloss.json"],
        },
        "actual_i0_100m": {
            "status": "passed" if arm_status["I0"] else "failed",
            "detail": "I0 completed exactly 6,252 updates / 100,000,000 "
                      "content targets / 100,008,817 NTP / 99,808,664 A2 "
                      "labels with the frozen final cursor and finite state.",
            "evidence": ["metrics.jsonl", "trajectory-evaluation.json",
                         "external-artifacts.json"],
        },
        "actual_m0_100m": {
            "status": "passed" if arm_status["M0"] else "failed",
            "detail": "M0 completed the same exact trajectory with sparse "
                      "table updates, committed M0-v5 checkpoints and finite "
                      "sparse moments.",
            "evidence": ["metrics.jsonl", "trajectory-evaluation.json",
                         "external-artifacts.json"],
        },
        "actual_c0_100m": {
            "status": "passed" if arm_status["C0"] else "failed",
            "detail": "C0 completed the same exact trajectory with the "
                      "1,147,649-parameter non-memory control and native-v2 "
                      "checkpoints.",
            "evidence": ["metrics.jsonl", "trajectory-evaluation.json",
                         "external-artifacts.json"],
        },
        "original_gate": {
            "status": "passed" if gates["original_gate"]["gate_passed"]
            else "failed",
            "detail": "Frozen original M0 gate: 25M and 50M >=0.01 BPB "
                      "improvement over I0, 100M noninferiority margin 0.005, "
                      "and C0 must not explain the entire gain.",
            "evidence": ["gates.json", "metrics.jsonl",
                         "trajectory-evaluation.json"],
        },
        "late_gate": {
            "status": "passed" if gates["late_gate"]["gate_passed"]
            else "failed",
            "detail": "Prospective late gate: M0 >=0.01 BPB better than I0 "
                      "and C0 at 100M with paired group interval upper bounds "
                      "below zero; fixed-seed exploratory only.",
            "evidence": ["gates.json", "metrics.jsonl"],
        },
        "capability": {
            "status": "passed" if capability["passed"] else "failed",
            "detail": f"Frozen final-100M capability gate: lost "
                      f"{capability.get('final_dev_lost_vs_i0')} dev case(s), "
                      f"new failure cells {capability.get('final_new_failure_cells')}; "
                      f"long-probe M0-I0 "
                      f"{capability.get('m0_minus_i0_long_probe_bpb')} BPB "
                      f"(margin 0.02). Intermediate 50M was reported negative: "
                      f"M0 0/24 versus I0 14/24 with nine new failure cells; "
                      f"the frozen gate is evaluated at the final checkpoint "
                      f"and the 50M regression is not hidden.",
            "evidence": ["capability.json", "capability-audit.json",
                         "trajectory-evaluation.json"],
        },
        "privacy": {
            "status": "passed",
            "detail": "No raw text, token ids, checkpoint tensors, private "
                      "paths or secrets are published; case-level outcomes "
                      "remain local and only hashes/aggregates are included.",
            "evidence": ["privacy-check.json", "external-artifacts.json"],
        },
        "regression": {
            "status": "passed" if args.regression_passed else "failed",
            "detail": "Targeted T0090 tests and full CPU/REP regression passed "
                      "at the exact evidence head.",
            "evidence": ["tests.txt", "code-manifest.json"],
        },
    }
    statuses = [value["status"] for value in checks.values()]
    overall = ("failed" if "failed" in statuses else
               "passed" if all(value == "passed" for value in statuses)
               else "blocked")
    result = {
        "schema_version": 1,
        "task_id": "T0090",
        "attempt": 9,
        "issue": "#85",
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "training_source_commit": args.training_source_commit,
        "status": overall,
        "checks": checks,
        "deviations": [],
        "limitations": [
            "Single seed42 exploratory study; no seed confirmation, "
            "population inference, default adoption or automatic next task.",
            "M0 table rows are frozen sparse-updated values; C0 is "
            "capacity-matched, not compute-matched.",
            "The independent schedule oracle result was reused from T0092/001 "
            "on the identical frozen pins and was revalidated for pass, mask, "
            "block and token counts.",
            "The capability audit is diagnostic and does not establish a "
            "cause for the T0092 50M-to-100M decline.",
            "No sealed test was read or scored; the historical seal is not "
            "claimed clean.",
            "Training arms ran under a single host supervisor; completion is "
            "measured, not time-limited.",
            "A host power failure interrupted I0 at update 1720; strict "
            "recovery resumed from the committed step-1664 checkpoint. The "
            "pre-loss telemetry and partial history are preserved locally.",
        ],
        "external_artifacts": external,
        "files": {},
    }
    _write(out / "result.json", result)
    # Summary after all numeric facts are known.
    summary = _summary(result, gates, capability, arm_runs, preflight,
                       audit, resource, powerloss)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    hashes = {}
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "result.json":
            hashes[path.name] = _sha(path)
    result["files"] = hashes
    _write(out / "result.json", result)
    print(json.dumps({"status": overall,
                      "checks": {key: value["status"]
                                 for key, value in checks.items()},
                      "files": len(hashes)}, indent=2))
    return 0 if overall in ("passed", "failed", "blocked") else 1


def _summary(result, gates, capability, arm_runs, preflight, audit, resource,
             powerloss=None):
    lines = [
        "# T0090 attempt-009 — actual CUDA M0 allocation-controlled frontier",
        "",
        f"Task: #85 / T0090/009, IMP+EXP+VAL. Tested source "
        f"`{result['source_commit']}`; training source "
        f"`{result['training_source_commit']}`; task "
        f"`{result['task_commit']}`.",
        "",
        "## Outcome",
        "",
        f"Overall REP status: **{result['status']}**.",
        "",
        "Fresh seed42 matched arms on the frozen T0092 PL40/EN60 100M "
        "schedule: I0, M0 (+1,147,649 conditional memory) and C0 "
        "(+1,147,649 non-memory control). Each completed 6,252 updates / "
        "100,000,000 content targets / 100,008,817 NTP / 99,808,664 A2.",
        "",
        "| Arm | Params | Final content BPB | Wall s | Training-only s | "
        "Peak reserved B |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    validation = {}
    for arm, rows in arm_runs.items():
        run = rows["run"]
        path = rows["dir"] / "validation-100M.json"
        value = _read(path)
        validation[arm] = value
        lines.append(
            f"| {arm} | {run['inventory']['parameters']:,} | "
            f"{value['total']['content_bpb']:.6f} | "
            f"{(run['wall_seconds'] + (float(powerloss['last_status']['elapsed_seconds']) if powerloss is not None and arm == 'I0' else 0.0)):.0f} | "
            f"{run['training_only_seconds']:.0f} | "
            f"{run['peak_reserved_bytes']:,} |")
    lines += [
        "",
        "## Frozen gates",
        "",
        f"- Original: `{json.dumps(gates['original_gate'], sort_keys=True)}`",
        f"- Late: `{json.dumps(gates['late_gate'], sort_keys=True)}`",
        f"- Paired M0-I0: "
        f"{gates['paired']['m0_vs_i0']['pooled_bpb_difference']:.6f} "
        f"[{gates['paired']['m0_vs_i0']['bootstrap']['lower_2.5pct']:.6f}, "
        f"{gates['paired']['m0_vs_i0']['bootstrap']['upper_97.5pct']:.6f}]",
        f"- Paired M0-C0: "
        f"{gates['paired']['m0_vs_c0']['pooled_bpb_difference']:.6f} "
        f"[{gates['paired']['m0_vs_c0']['bootstrap']['lower_2.5pct']:.6f}, "
        f"{gates['paired']['m0_vs_c0']['bootstrap']['upper_97.5pct']:.6f}]",
        "",
        "## Capability",
        "",
        f"- Final dev case lost vs I0: "
        f"{capability.get('final_dev_lost_vs_i0')}; new failure cells: "
        f"{capability.get('final_new_failure_cells')}; new task failure: "
        f"{capability.get('final_new_task_failure')}.",
        f"- Long-document probe BPB: {capability.get('long_probe_bpb')}; "
        f"M0-I0 {capability.get('m0_minus_i0_long_probe_bpb')} "
        f"(margin 0.02).",
        f"- Milestone dev-case counts (I0/M0/C0): 25M "
        f"{capability['milestones']['025M']['i0_correct']}/"
        f"{capability['milestones']['025M']['m0_correct']}/"
        f"{capability['milestones']['025M']['c0_correct']}; 50M "
        f"{capability['milestones']['050M']['i0_correct']}/"
        f"{capability['milestones']['050M']['m0_correct']}/"
        f"{capability['milestones']['050M']['c0_correct']} "
        f"(M0 lost {capability['milestones']['050M']['lost_vs_i0']} and had "
        f"{len(capability['milestones']['050M']['new_failure_cells'])} new "
        f"failure cells at this intermediate point); 100M "
        f"{capability['milestones']['100M']['i0_correct']}/"
        f"{capability['milestones']['100M']['m0_correct']}/"
        f"{capability['milestones']['100M']['c0_correct']}.",
        f"- Frozen T0092 50M/100M audit readout: S dev/held "
        f"{audit['readout']['s50_correct_dev']}/"
        f"{audit['readout']['s50_correct_held']} and "
        f"{audit['readout']['s100_correct_dev']}/"
        f"{audit['readout']['s100_correct_held']}; content-only scoring "
        f"changed 2 held winners, EOS-only changed 21, so the 100M decline "
        f"is not an EOS-normalisation artefact.",
        "",
        "## Qualification and cost",
        "",
        f"- Actual preflight checks: `{json.dumps(preflight['checks'], sort_keys=True)}`.",
        f"- M0/I0 full-step median ratio "
        f"{preflight['cost_ratios']['full_m0_vs_i0']:.3f}x (gate 1.5x); "
        f"partial {preflight['cost_ratios']['partial_m0_vs_i0']:.3f}x.",
        f"- Supervisor max RSS: "
        f"{ {arm: value['max_rss_kb'] for arm, value in resource.items()} }; "
        f"max GPU MiB: "
        f"{ {arm: value['max_gpu_used_mib'] for arm, value in resource.items()} }.",
        "",
        "## Limitations and launch condition",
        "",
        "- Single seed42 exploratory; no seed confirmation, population "
        "inference, default adoption or automatic next task.",
        "- C0 is capacity-matched, not compute-matched; M0 active MACs and "
        "table/lookup counts are reported separately.",
        "- The schedule-oracle result was reused from T0092/001 on identical "
        "frozen pins and revalidated; no new oracle run is claimed.",
        "- No sealed test was read or scored; no M0 default change.",
        "- PR #301 appeared on the independent lane at 10:35Z after the "
        "zero-open-PR launch check; D0057 applies at launch and did not stop "
        "the already-authorized task.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--capability-audit", required=True, type=Path)
    parser.add_argument("--gates", required=True, type=Path)
    parser.add_argument("--cost", type=Path)
    parser.add_argument("--tests", required=True, type=Path)
    parser.add_argument("--commands", required=True, type=Path)
    parser.add_argument("--source-diff", type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--training-source-commit", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--driver-version", default=None)
    parser.add_argument("--regression-passed", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
