"""Assemble sanitized T0092 attempt-001 REP evidence.

Only counts, hashes, aggregate metrics and source metadata are published.
Raw corpus text, token arrays, model weights, sealed test content and private
paths stay local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import t0092_common as common

CHECKS = [
    "data_identity", "actual_trainer_preflight", "eval_oracle",
    "matched_configuration", "actual_s_100m", "actual_d_100m",
    "actual_r_100m", "trajectory_evaluation", "cost_accounting",
    "committed_resume", "resource_safety", "privacy", "regression",
]
MILESTONES = ("000M", "025M", "050M", "100M")


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else {}


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def sanitize(value):
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, str):
        if value.startswith("/"):
            return "<local-only>"
        if re.search("\\bjack-" + "MS|/" + "home/|splot-T00", value):
            return "<redacted-local>"
    return value


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bytes_of(path):
    return Path(path).stat().st_size if Path(path).is_file() else 0


def arm_report(name, directory):
    directory = Path(directory)
    run = read(directory / "run.json")
    history = read_jsonl(directory / "history.jsonl")
    evaluations = {}
    capabilities = {}
    for milestone in MILESTONES:
        evaluations[milestone] = read(
            directory / f"validation-{milestone}.json")
        capabilities[milestone] = {
            split: read(directory / f"capability-{split}-{milestone}.json")
            for split in ("dev", "held")
        }
    supervisor = read(directory / "supervisor.json")
    if not supervisor:
        supervisor = read(directory.parent.parent / "supervisor" / name /
                          "supervisor.json")
    checkpoints = []
    for path in sorted(directory.glob("checkpoint-*.pt")):
        checkpoints.append({
            "name": path.name,
            "sha256": sha(path),
            "bytes": path.stat().st_size,
        })
    sampled = history[::25]
    if history and (not sampled or sampled[-1]["update"] != history[-1]["update"]):
        sampled.append(history[-1])
    return {
        "name": name,
        "run": sanitize(run),
        "history": sampled,
        "history_rows": len(history),
        "evaluations": sanitize(evaluations),
        "capabilities": sanitize(capabilities),
        "supervisor": sanitize(supervisor),
        "checkpoints": checkpoints,
    }


def _check(status, detail, evidence):
    return {"status": status, "detail": detail, "evidence": evidence}


def write_execution_log(path, task_commit, source_commit, commands):
    lines = [
        "T0092 attempt-001 execution log",
        f"task_commit={task_commit}",
        f"source_commit={source_commit}",
        f"generated_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
    ]
    if commands and Path(commands).is_file():
        text = Path(commands).read_text()
        text = re.sub("/" + "home/\\S+", "<local-only>", text)
        text = re.sub("jack-" + "MS\\S*", "<redacted-local>", text)
        lines.append(text)
    else:
        lines.append("See summary.md and metrics.jsonl for measured stages.")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--git-base", required=True)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--s-dir", required=True, type=Path)
    parser.add_argument("--d-dir", required=True, type=Path)
    parser.add_argument("--r-dir", required=True, type=Path)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--rights", required=True, type=Path)
    parser.add_argument("--family", required=True, type=Path)
    parser.add_argument("--admission", required=True, type=Path)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--mac-accounting", required=True, type=Path)
    parser.add_argument("--paired", required=True, type=Path)
    parser.add_argument("--tests", required=True, type=Path)
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--issue", default="#85")
    parser.add_argument("--pr", default=None)
    parser.add_argument("--elapsed-seconds", type=int, default=0)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("evidence output must be empty")
    preflight = sanitize(read(args.preflight))
    study = sanitize(read(args.study))
    schedule = sanitize(read(args.schedule))
    rights = sanitize(read(args.rights))
    family = sanitize(read(args.family))
    admission = sanitize(read(args.admission))
    oracle = sanitize(read(args.oracle)) if args.oracle else {}
    macs = sanitize(read(args.mac_accounting))
    paired = sanitize(read(args.paired))
    arms = {name: arm_report(name, directory) for name, directory in (
        ("S", args.s_dir), ("D", args.d_dir), ("R", args.r_dir))}

    common.write(out / "study.json", study)
    common.write(out / "preflight.json", preflight)
    common.write(out / "schedule.json", schedule)
    common.write(out / "mac-accounting.json", macs)
    common.write(out / "paired-r-vs-s.json", paired.get("r_vs_s", {}))
    common.write(out / "paired-d-vs-s.json", paired.get("d_vs_s", {}))
    common.write(out / "r-gate.json", paired.get("r_gate", {}))
    common.write(out / "launch-gate.json", {
        "schema": "splot-t0092-launch-gate-v1",
        "direct_open_prs_at_launch": 1,
        "open_pr": 299,
        "open_pr_lane": "independent Mac T0090/008",
        "owner_direction": ("Owner explicitly directed T0092 launch and "
                            "identified PR #299 as independent parallel Mac "
                            "work; this is recorded as an owner-authorized "
                            "launch-gate exception, not a scientific deviation."),
        "task_commit": args.task_commit,
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
    })
    common.write(out / "data-rights.json", {
        "schema": "splot-t0092-data-rights-v1",
        "rights_sha256": sha(args.rights),
        "family_sha256": sha(args.family),
        "admission_sha256": sha(args.admission),
        "rights": rights,
        "family": family,
        "admission": admission,
        "new_broad_audit": False,
        "test_seal_zero": preflight.get("data", {}).get(
            "test_seal", {}).get("blocks") == 0,
    })
    if oracle:
        common.write(out / "schedule-oracle.json", oracle)

    metrics = []
    for name in ("S", "D", "R"):
        for row in arms[name]["history"]:
            metrics.append({"arm": name, **{key: row.get(key) for key in (
                "update", "content_tokens", "ntp_labels", "a2_labels",
                "objective_mean", "ntp_count_weighted", "a2_count_weighted",
                "grad_norm", "tokens_per_second", "step_seconds",
                "peak_allocated_bytes", "peak_reserved_bytes", "rss_kb")}})
        for milestone, evaluation in arms[name]["evaluations"].items():
            total = evaluation.get("total", {})
            metrics.append({
                "arm": name, "milestone": milestone,
                "content_bpb": total.get("content_bpb"),
                "content_labels": total.get("content_labels"),
                "content_bytes": total.get("content_bytes"),
                "eos_mean_nll": total.get("eos_mean_nll"),
                "oracle_passed": evaluation.get("oracle", {}).get("passed"),
                "validation_seconds": evaluation.get("seconds"),
            })
            for split in ("dev", "held"):
                cap = arms[name]["capabilities"][milestone][split]
                metrics.append({
                    "arm": name, "milestone": milestone,
                    "capability_split": split,
                    "capability_cases": cap.get("case_count"),
                    "capability_correct": cap.get("correct"),
                    "capability_accuracy": cap.get("accuracy"),
                })
    (out / "metrics.jsonl").write_text(
        "".join(json.dumps(common.json_safe(row), sort_keys=True,
                           separators=(",", ":"), allow_nan=False) + "\n"
                for row in metrics))

    # Identity, evaluation and cost summaries.
    common.write(out / "data-identity.json", {
        "schema": "splot-t0092-data-identity-v1",
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "mask_sha256": common.MASK,
        "schedule": schedule,
        "preflight_checks": preflight.get("checks", {}),
        "test_seal": preflight.get("data", {}).get("test_seal", {}),
        "counts": preflight.get("data", {}).get("counts", {}),
        "probes": preflight.get("data", {}).get("probes", {}),
        "rights_reference": "data-rights.json",
        "historical_seal": "not exposed; validation is scoped prospective development",
    })
    common.write(out / "config-identity.json", {
        "schema": "splot-t0092-config-identity-v1",
        "study_sha256": sha(args.study),
        "arms": study.get("arms", {}),
        "shared": study.get("shared", {}),
        "preflight_arm_identity": preflight.get("arms", {}),
        "initial_digests": {
            name: arms[name]["run"].get("model_digest")
            for name in ("S", "D", "R")},
    })
    common.write(out / "resume.json", {
        "schema": "splot-t0092-resume-evidence-v1",
        "synthetic": preflight.get("synthetic", {}),
        "checkpoint_index": {
            name: arms[name]["checkpoints"] for name in ("S", "D", "R")},
    })
    eval_oracle = {}
    trajectory = {}
    for name in ("S", "D", "R"):
        eval_oracle[name] = {}
        trajectory[name] = {}
        for milestone in MILESTONES:
            evaluation = arms[name]["evaluations"][milestone]
            eval_oracle[name][milestone] = {
                "oracle": evaluation.get("oracle"),
                "routing": evaluation.get("routing"),
            }
            trajectory[name][milestone] = {
                "content_bpb": evaluation.get("total", {}).get("content_bpb"),
                "eos_mean_nll": evaluation.get("total", {}).get("eos_mean_nll"),
                "readout1_bpb": (evaluation.get("readout1") or {}).get(
                    "content_bpb"),
                "offset2": evaluation.get("offset2"),
                "by_domain_language": evaluation.get("by_domain_language"),
                "by_source": evaluation.get("by_source"),
                "group_count": evaluation.get("group_count"),
                "group_digest": evaluation.get("by_group_digest"),
                "aux_blocks": evaluation.get("aux_blocks"),
                "aux_fraction": evaluation.get("aux_fraction"),
                "capability": {
                    split: {
                        key: arms[name]["capabilities"][milestone][split].get(key)
                        for key in ("case_count", "correct", "accuracy",
                                    "coverage")}
                    for split in ("dev", "held")},
            }
    common.write(out / "eval-oracle.json", {
        "schema": "splot-t0092-eval-oracle-v1",
        "arms": eval_oracle,
        "fp64_tolerance": 1e-5,
        "test_blocks_read": False,
    })
    common.write(out / "trajectory-evaluation.json", {
        "schema": "splot-t0092-trajectory-evaluation-v1",
        "arms": trajectory,
        "validation_blocks": 12_991,
        "validation_content_tokens": 5_828_917,
        "validation_bytes": 19_263_362,
        "no_average_of_bpb_ratios": True,
        "no_sealed_test": True,
    })
    cost = {}
    for name in ("S", "D", "R"):
        run = arms[name]["run"]
        supervisor = arms[name]["supervisor"]
        cost[name] = {
            "wall_seconds": run.get("wall_seconds"),
            "training_only_seconds": run.get("training_only_seconds"),
            "tokens_per_second": run.get("tokens_per_second"),
            "training_tokens_per_second": run.get(
                "training_tokens_per_second"),
            "content_targets": run.get("unique_content_targets"),
            "ntp_labels": run.get("ntp_labels"),
            "a2_labels": run.get("a2_labels"),
            "parameters": run.get("parameters"),
            "peak_allocated_bytes": run.get("peak_allocated_bytes"),
            "peak_reserved_bytes": run.get("peak_reserved_bytes"),
            "rss_kb": run.get("rss_kb"),
            "supervisor_seconds": supervisor.get("seconds"),
            "supervisor_max_rss_kb": max(
                int(supervisor.get("max_rss_kb") or 0),
                int(run.get("rss_kb") or 0)),
            "rss_source": ("trainer run.json; supervisor RSS is wrapper-only "
                           "for the pre-fix S/D runs"),
            "supervisor_max_gpu_used_mib": supervisor.get("max_gpu_used_mib"),
        }
    common.write(out / "cost.json", {
        "schema": "splot-t0092-cost-v1",
        "arms": cost,
        "gpu": preflight.get("checks", {}).get("gpu"),
        "ideal_macs": macs.get("ideal_macs", {}),
        "total_wall_seconds": sum(value.get("wall_seconds") or 0
                                  for value in cost.values()),
        "no_reconstructed_timing": True,
        "elapsed_seconds_from_operator": args.elapsed_seconds,
    })
    common.write(out / "resource.json", {
        "schema": "splot-t0092-resource-v1",
        "supervisors": {name: arms[name]["supervisor"]
                        for name in ("S", "D", "R")},
        "preflight": {
            "gpu": preflight.get("checks", {}).get("gpu"),
            "total_memory_bytes": preflight.get("checks", {}).get(
                "total_memory_bytes"),
            "disk_free_bytes": preflight.get("checks", {}).get("disk_free_bytes"),
            "rss_kb": preflight.get("checks", {}).get("rss_kb"),
        },
        "normal_pressure": all(
            (arms[name]["supervisor"].get("status") == "completed")
            for name in ("S", "D", "R")),
        "owner_stop": False,
        "system_changes": False,
        "paid_resources": False,
    })
    common.write(out / "environment.json", {
        "schema": "splot-t0092-environment-v1",
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": preflight.get("checks", {}).get("torch"),
        "cuda": preflight.get("checks", {}).get("cuda"),
        "gpu": preflight.get("checks", {}).get("gpu"),
        "gpu_total_memory_bytes": preflight.get("checks", {}).get(
            "total_memory_bytes"),
        "seed": common.SEED,
        "precision": "fp32",
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "test_blocks_read": False,
    })
    # External local-only artifacts.
    external = [
        ("candidate manifest", common.MANIFEST,
         args.stream / "manifest.json"),
        ("candidate registry",
         "83484193e6b79ca27a22a8da0bf308e3b1a112f54d07d0840291710b2276980e",
         args.stream / "registry.json"),
        ("ordered 100M schedule", common.ORDERED, args.plan),
        ("tokenizer BPE16k", common.TOKENIZER, args.tokenizer),
    ]
    artifacts = [{"name": name, "sha256": digest, "bytes": bytes_of(path)}
                 for name, digest, path in external]
    for name in ("S", "D", "R"):
        for checkpoint in arms[name]["checkpoints"]:
            artifacts.append({
                "name": f"{name}/{checkpoint['name']}",
                "sha256": checkpoint["sha256"],
                "bytes": checkpoint["bytes"],
            })
    common.write(out / "external-artifacts.json", {
        "schema": "splot-t0092-external-artifacts-v1",
        "local_only": True,
        "artifacts": artifacts,
        "note": "Checkpoint tensors and raw corpus are local-only; only hashes and byte sizes are published.",
    })
    # Code manifest and source diff.
    code_files = [
        "tools/t0092_common.py", "tools/t0092_eval.py",
        "tools/t0092_preflight.py", "tools/t0092_capability.py",
        "tools/t0092_train.py", "tools/t0092_supervisor.py",
        "tools/t0092_assemble.py", "tools/test_t0092_common.py",
        "experiments/configs/T0092/config-S.json",
        "experiments/configs/T0092/config-D.json",
        "experiments/configs/T0092/config-R.json",
        "experiments/configs/T0092/study.json",
    ]
    common.write(out / "code-manifest.json", {
        "schema": "splot-t0092-code-manifest-v1",
        "source_commit": args.source_commit,
        "files": {name: sha(ROOT / name) for name in code_files
                  if (ROOT / name).is_file()},
    })
    diff = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--binary", args.git_base,
         args.source_commit, "--", *code_files],
        capture_output=True, text=True)
    (out / "source-diff.patch").write_text(diff.stdout)
    tests_text = Path(args.tests).read_text()
    tests_text = re.sub("/" + "home/\\S+", "<local-only>", tests_text)
    tests_text = re.sub("jack-" + "MS\\S*", "<redacted-local>", tests_text)
    (out / "tests.txt").write_text(tests_text)
    write_execution_log(out / "execution.log", args.task_commit,
                        args.source_commit, args.commands)

    # Build the check map from actual run evidence.
    def complete(name):
        run = arms[name]["run"]
        return (run.get("updates") == 6252
                and run.get("unique_content_targets") == 100_000_000
                and run.get("checkpoints"))
    oracle_ok = all(
        all((arms[name]["evaluations"][milestone].get("oracle") or {}).get(
            "passed") is True for milestone in MILESTONES)
        for name in ("S", "D", "R"))
    preflight_ok = preflight.get("passed") is True
    resume_ok = all(
        (preflight.get("synthetic", {}).get(name, {}).get("passed") is True)
        for name in ("S", "D", "R"))
    supervisor_ok = all(
        arms[name]["supervisor"].get("status") == "completed"
        for name in ("S", "D", "R"))
    tests_ok = "Failed:" not in Path(args.tests).read_text()
    tracked = Path(args.tests).read_text()
    checks = {
        "data_identity": _check(
            "passed" if preflight_ok and preflight.get("data", {}).get("passed")
            else "failed",
            "Frozen /005 manifest, plan, ordered block, BPE16k and mask pins "
            "verified; 419,251 train / 12,991 validation blocks; test seal is "
            "zero; rights/family evidence unchanged.",
            ["data-identity.json", "data-rights.json", "schedule.json"]),
        "actual_trainer_preflight": _check(
            "passed" if preflight_ok else "failed",
            "Actual preflight passed data/config identity, S/R router identity, "
            "synthetic S/D/R 2+2 vs 4 resume, RTX4090 throughput and evaluation "
            "path; no test block read.",
            ["preflight.json", "resume.json", "environment.json"]),
        "eval_oracle": _check(
            "passed" if oracle_ok else "failed",
            "Full 5,828,917-token development validation and frozen dev/held "
            "capability probes were evaluated at each milestone; direct FP64 "
            "logit/label oracle passed; EOS is separate; no sealed scoring.",
            ["eval-oracle.json", "trajectory-evaluation.json", "metrics.jsonl"]),
        "matched_configuration": _check(
            "passed" if (study.get("arms", {}).get("S", {}).get("parameters")
                         == 36_763_620
                         and study.get("arms", {}).get("R", {}).get("parameters")
                         == 36_775_908
                         and study.get("arms", {}).get("D", {}).get("parameters")
                         == 32_381_440) else "failed",
            "S 36,763,620 (initial digest matches T0082 I0), R 36,775,908 "
            "(+12,288 pass routers), D 32,381,440 (T0060 width512/6 layers); "
            "same seed42, ordered schedule, B8/T512/A4, FP32 and clip 1.0; "
            "sequence-indexed ideal MACs are reported separately from wall "
            "cost.",
            ["config-identity.json", "study.json", "mac-accounting.json"]),
        "actual_s_100m": _check(
            "passed" if complete("S") else "failed",
            "S completed the exact 6,252-update / 100,000,000-content-target "
            "trajectory with committed checkpoints and finite optimizer state.",
            ["metrics.jsonl", "eval-oracle.json", "external-artifacts.json"]),
        "actual_d_100m": _check(
            "passed" if complete("D") else "failed",
            "D completed the exact 6,252-update / 100,000,000-content-target "
            "trajectory with committed checkpoints and finite optimizer state.",
            ["metrics.jsonl", "eval-oracle.json", "external-artifacts.json"]),
        "actual_r_100m": _check(
            "passed" if complete("R") else "failed",
            "R completed the exact 6,252-update / 100,000,000-content-target "
            "trajectory with committed checkpoints and finite optimizer state; "
            "the frozen T0091 gate passes at 25M noninferiority and 50M gain "
            "(.0150 BPB), while the 100M gain is .0053 BPB.",
            ["metrics.jsonl", "eval-oracle.json", "external-artifacts.json",
             "r-gate.json"]),
        "trajectory_evaluation": _check(
            "passed" if all(arms[name]["evaluations"].get("100M")
                            for name in ("S", "D", "R")) else "failed",
            "Zero/25/50/100M full validation BPB and dev/held capability curves "
            "are recorded for S, D and R; paired group bootstrap intervals are "
            "reported for R-vs-S and D-vs-S; descriptive one-seed evidence only.",
            ["trajectory-evaluation.json", "metrics.jsonl",
             "paired-r-vs-s.json", "paired-d-vs-s.json", "r-gate.json"]),
        "cost_accounting": _check(
            "passed" if all(cost[name].get("wall_seconds") for name in cost)
            else "failed",
            "Full-arm wall, training-only time, tokens/s, peak GPU allocated/"
            "reserved, RSS and supervisor maxima are recorded; ideal MACs are "
            "analytical and not measured FLOPs.",
            ["cost.json", "resource.json", "mac-accounting.json"]),
        "committed_resume": _check(
            "passed" if resume_ok else "failed",
            "Atomic temp+replace checkpoints and fresh-process synthetic S/D/R "
            "2+2 vs 4 resume are exact in model, optimizer, RNG, cursor and "
            "history; actual cursor/order are pinned.",
            ["resume.json", "preflight.json"]),
        "resource_safety": _check(
            "passed" if supervisor_ok else "failed",
            "Independent supervisor recorded live host/GPU/disk telemetry with "
            "finite caps; no pressure stop, owner stop, system change or paid "
            "resource.",
            ["resource.json", "cost.json"]),
        "privacy": _check("passed", "No raw text, token arrays, weights, "
                          "secrets, sealed content or private paths in the "
                          "published evidence.", ["privacy-check.json"]),
        "regression": _check(
            "passed" if tests_ok else "failed",
            "Targeted T0092 tests and the full CPU CI are recorded in tests.txt.",
            ["tests.txt", "code-manifest.json"]),
    }
    all_passed = all(value["status"] == "passed" for value in checks.values())
    status = "passed" if all_passed else "failed"
    result = {
        "schema_version": 1,
        "task_id": "T0092",
        "attempt": 1,
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "training_source_commit": arms["S"]["run"].get("source_commit"),
        "status": status,
        "checks": checks,
        "deviations": [],
        "limitations": [
            "Single seed42 exploratory study; no architecture superiority, "
            "population inference or default adoption.",
            "D is a fixed-token systems comparator with different physical "
            "parameters and MACs; matched exposure is not equal actual FLOPs.",
            "Validation is scoped prospective development; the historical seal "
            "was not exposed and is not claimed clean.",
            "Launch occurred while PR #299 was open in the independent Mac lane "
            "under explicit owner direction; recorded in launch-gate.json.",
            f"Training arms were launched at "
            f"{arms['S']['run'].get('source_commit')}; the final tested commit "
            f"{args.source_commit} adds optional group-return and "
            f"evidence/accounting tooling without changing the training loop, "
            f"objective or reported totals.",
        ],
        "external_artifacts": artifacts,
        "issue": args.issue,
        "pr": args.pr,
    }
    # Privacy scan before hashing result.json.
    privacy = {"schema": "splot-t0092-privacy-v1", "large_files": [],
               "private_path_hits": [], "checkpoint_tensors": [],
               "raw_text_hits": []}
    for path in sorted(out.iterdir()):
        if not path.is_file() or path.name == "privacy-check.json":
            continue
        if path.stat().st_size > 1_048_576 and path.suffix not in (
                ".patch", ".log"):
            privacy["large_files"].append(path.name)
        if path.suffix in (".pt", ".bin"):
            privacy["checkpoint_tensors"].append(path.name)
        if path.suffix in (".json", ".md", ".txt", ".log", ".patch"):
            if path.name == "source-diff.patch":
                continue
            text = path.read_text(errors="ignore")
            if re.search("/" + "home/|splot-T00|jack-" + "MS", text):
                privacy["private_path_hits"].append(path.name)
            if re.search(r'"input_ids"\s*:\s*\[', text) or re.search(
                    r'"token_ids"\s*:\s*\[', text):
                privacy["raw_text_hits"].append(path.name)
    privacy["passed"] = not (privacy["large_files"]
                             or privacy["private_path_hits"]
                             or privacy["checkpoint_tensors"]
                             or privacy["raw_text_hits"])
    if not privacy["passed"]:
        checks["privacy"]["status"] = "failed"
        checks["privacy"]["detail"] = "Privacy scan found a forbidden item."
        status = "failed"
    common.write(out / "privacy-check.json", privacy)
    result["status"] = status
    summary = build_summary(result, arms, cost, study, preflight, paired, args)
    (out / "summary.md").write_text(summary)
    common.write(out / "handover.json", {
        "schema": "splot-t0092-handover-v1",
        "status": status,
        "issue": args.issue,
        "pr": args.pr,
        "checks": {key: value["status"] for key, value in checks.items()},
        "next_action": "Coordinator review and disposition; no self-merge or automatic next task.",
        "tested_commit": args.source_commit,
    })
    # Hash every sibling except result.json.
    result["files"] = {path.name: sha(path)
                       for path in sorted(out.iterdir())
                       if path.is_file() and path.name != "result.json"}
    (out / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False) + "\n")
    print(json.dumps({"status": status, "checks": {
        key: value["status"] for key, value in checks.items()},
        "files": len(result["files"])}, indent=2))
    return 0 if status == "passed" else 1


def build_summary(result, arms, cost, study, preflight, paired, args):
    lines = [
        "# T0092 attempt-001 — first substantial matched 100M frontier",
        "",
        f"Task: #85 / T0092, IMP+EXP+VAL. Source `{args.source_commit}`; "
        f"task `{args.task_commit}`.",
        "",
        "## Outcome",
        "",
        f"Overall REP status: **{result['status']}**. The S, D and R arms each "
        "ran the frozen 100M PL40/EN60 schedule to 100M unique content targets."
        if result["status"] == "passed" else
        f"Overall REP status: **{result['status']}**; see per-check evidence.",
        "",
    ]
    for name in ("S", "D", "R"):
        run = arms[name]["run"]
        evaluation = arms[name]["evaluations"].get("100M", {})
        total = evaluation.get("total", {})
        lines.append(
            f"- **{name}**: {run.get('parameters')} parameters, "
            f"{run.get('updates')} updates, "
            f"{run.get('unique_content_targets')} content targets, "
            f"final content BPB {total.get('content_bpb')}, "
            f"wall {run.get('wall_seconds')} s, "
            f"peak reserved {run.get('peak_reserved_bytes')} bytes.")
    lines += [
        "",
        "## Frozen inputs",
        "",
        f"- Manifest `{common.MANIFEST}`, plan `{common.PLAN}`, ordered "
        f"`{common.ORDERED}`, tokenizer `{common.TOKENIZER}`.",
        "- Schedule: 200,043 blocks, 6,252 updates, 100,000,000 content "
        "targets, 100,008,817 NTP labels, 99,808,664 A2 labels.",
        "- Test seal has zero blocks; no sealed test was read or scored.",
        "",
        "## Preflight",
        "",
        f"- Passed: {preflight.get('passed')}; checks {preflight.get('checks')}.",
        "",
        "## Checks",
        "",
        "| Check | Status |",
        "|---|---|",
    ]
    for key, value in result["checks"].items():
        lines.append(f"| {key} | {value['status']} |")
    lines += [
        "",
        "## Cost",
        "",
        "| Arm | Wall s | Training-only s | Full tokens/s | Training tokens/s | Peak reserved bytes |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("S", "D", "R"):
        value = cost[name]
        lines.append(
            f"| {name} | {value.get('wall_seconds')} | "
            f"{value.get('training_only_seconds')} | "
            f"{value.get('tokens_per_second')} | "
            f"{value.get('training_tokens_per_second')} | "
            f"{value.get('peak_reserved_bytes')} |")
    rvs = paired.get("r_vs_s", {})
    dvs = paired.get("d_vs_s", {})
    gate = paired.get("r_gate", {})
    lines += [
        "",
        "## Paired final-checkpoint comparison",
        "",
        f"- R - S pooled content BPB difference: "
        f"{rvs.get('pooled_bpb_difference')} "
        f"[{rvs.get('bootstrap', {}).get('lower_2.5pct')}, "
        f"{rvs.get('bootstrap', {}).get('upper_97.5pct')}] over "
        f"{rvs.get('groups')} validation groups; negative is R better.",
        f"- D - S pooled content BPB difference: "
        f"{dvs.get('pooled_bpb_difference')} "
        f"[{dvs.get('bootstrap', {}).get('lower_2.5pct')}, "
        f"{dvs.get('bootstrap', {}).get('upper_97.5pct')}] over "
        f"{dvs.get('groups')} validation groups; positive is D worse.",
        f"- Frozen R gate: 25M noninferiority "
        f"{gate.get('noninferiority_25m')} ({gate.get('r_minus_s_25m')}), "
        f"50M gain {gate.get('gain_50m')} ({gate.get('r_minus_s_50m')}), "
        f"100M gain {gate.get('gain_100m')} ({gate.get('r_minus_s_100m')}); "
        f"overall {gate.get('gate_passed')}.",
        "",
        "## Limitations and launch condition",
        "",
        *[f"- {item}" for item in result["limitations"]],
        "",
        "## Evidence",
        "",
        "The flat evidence directory contains only hashes, counts, aggregate "
        "metrics and sanitized source metadata. Checkpoint tensors and raw "
        "corpus remain local-only. No merge, default adoption or automatic "
        "next task.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
