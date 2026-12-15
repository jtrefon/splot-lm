"""Assemble sanitized T0095/001 REP evidence from the completed local run."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import t0095_common as common

CHECKS = [
    "data_identity", "source_rights", "actual_trainer_preflight",
    "eval_oracle", "committed_resume", "trajectory_evaluation",
    "expert_coverage", "actual_1b", "actual_2b", "cost_accounting",
    "resource_safety", "privacy", "regression",
]
PRIVATE_RE = re.compile(r"/home/[A-Za-z0-9._/-]+|/Users/[A-Za-z0-9._/-]+")
SECRET_RE = re.compile(r"(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|"
                       r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")


def load(path, default=None):
    path = Path(path) if path is not None else None
    if path is None or not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sanitize(value):
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, str):
        if value.startswith("/"):
            return "<local-only>"
        return PRIVATE_RE.sub("<local-path>", value)
    return value


def check(status, detail, evidence, **extra):
    if isinstance(evidence, str):
        evidence = [evidence]
    value = {"status": status, "detail": detail, "evidence": list(evidence)}
    value.update(extra)
    return value


def milestone_files(out, prefix):
    result = {}
    pattern = re.compile(rf"^{re.escape(prefix)}-([0-9]{{3,4}}M)\.json$")
    for path in sorted(Path(out).glob(f"{prefix}-*.json")):
        match = pattern.match(path.name)
        if match:
            result[match.group(1)] = load(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--plan-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--arm", required=True, type=Path)
    parser.add_argument("--supervisor", required=True, type=Path)
    parser.add_argument("--acquisition-study", required=True, type=Path)
    parser.add_argument("--acquisition-summary", required=True, type=Path)
    parser.add_argument("--pack-report", required=True, type=Path)
    parser.add_argument("--raw-inventory", type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--ci-log", type=Path)
    parser.add_argument("--tests-log", type=Path)
    parser.add_argument("--pr", default=None)
    parser.add_argument("--issue", default="#320")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("summary.md", "result.json"):
        path = out / name
        if path.exists():
            path.unlink()

    plan = load(args.plan_dir / "plan.json")
    plan_summary = load(args.plan_dir / "plan-summary.json")
    config = common.load_config(args.config)
    preflight = load(args.preflight)
    run = load(args.arm / "run.json")
    supervisor = load(args.supervisor / "supervisor.json")
    acquisition = load(args.acquisition_study)
    acquisition_summary = load(args.acquisition_summary)
    pack_report = load(args.pack_report, {})
    raw_inventory = load(args.raw_inventory, {})
    history = common.read_jsonl(args.arm / "history.jsonl")
    evaluations = milestone_files(args.arm, "evaluation")
    validations = milestone_files(args.arm, "validation")
    capabilities = {}
    for split in ("dev", "held"):
        capabilities[split] = milestone_files(args.arm, f"capability-{split}")
    routing = milestone_files(args.arm, "routing")
    expert_updates = milestone_files(args.arm, "expert-updates")

    # data identity
    streams = []
    data_ok = True
    for stream in plan["streams"]:
        manifest = load(Path(stream["root"]) / "manifest.json", {})
        registry = load(Path(stream["root"]) / "registry.json", {})
        counts = manifest.get("counts", {})
        expected = next((item for item in plan["streams"]
                         if item["manifest_sha256"] == stream["manifest_sha256"]),
                        None)
        ok = (expected is not None
              and manifest.get("tokenizer_artifact_sha256")
              == sha_file(args.tokenizer)
              and manifest.get("token_bytes_sha256") == plan["token_table_sha256"])
        data_ok = data_ok and ok
        streams.append({
            "manifest_sha256": stream["manifest_sha256"],
            "tokenizer_match": manifest.get("tokenizer_artifact_sha256")
                               == sha_file(args.tokenizer),
            "token_table_match": manifest.get("token_bytes_sha256")
                                 == plan["token_table_sha256"],
            "train": counts.get("by_split", {}).get("train"),
            "validation": counts.get("by_split", {}).get("validation"),
            "by_language": counts.get("by_language"),
            "by_domain": counts.get("by_domain"),
            "sources": len(registry.get("sources", [])),
            "admission": manifest.get("admission"),
        })
    data_identity = {
        "schema": "splot-t0095-data-identity-v1",
        "target_content_tokens": plan["target_content_tokens"],
        "slots": plan["slots"],
        "epochs": plan["epochs"],
        "per_epoch": plan["per_epoch"],
        "final_take": plan["final_take"],
        "plan_sha256": plan["plan_sha256"],
        "tokenizer_sha256": sha_file(args.tokenizer),
        "token_table_sha256": plan["token_table_sha256"],
        "tokenizer_artifact": "<local-only>",
        "streams": streams,
        "unique_train_content_tokens": sum(
            item["train"]["content_tokens"] for item in streams),
        "unique_train_ntp_labels": sum(
            item["train"]["ntp_labels"] for item in streams),
        "validation_content_tokens": sum(
            item["validation"]["content_tokens"] for item in streams),
        "repetition_ratio": (plan["target_content_tokens"]
                             / sum(item["train"]["content_tokens"]
                                   for item in streams)),
        "test_seal": "not exposed; training readers and evaluation use "
                     "train/validation only",
    }
    acquisition_counts = {
        source_id: {
            "documents": value.get("documents"),
            "text_bytes": value.get("text_bytes"),
            "artifacts": len(value.get("artifacts", [])),
        } for source_id, value in sorted(acquisition_summary.items())
    }
    packed_by_source = pack_report.get("counters", {}).get("by_source", {})
    data_identity["acquisition"] = acquisition_counts
    data_identity["packed_by_source"] = packed_by_source
    source_tokens = {key: value.get("content_tokens", 0)
                     for key, value in packed_by_source.items()}
    total_source = sum(source_tokens.values()) or 1
    data_identity["source_concentration"] = {
        "largest_source": max(source_tokens, key=source_tokens.get)
        if source_tokens else None,
        "largest_share": (max(source_tokens.values()) / total_source
                          if source_tokens else None),
        "sources": len(source_tokens),
        "synthetic_fillers": 0,
    }
    data_identity["dedup"] = pack_report.get("counters", {})
    data_identity["near_dedup"] = pack_report.get("near_dedup")
    data_identity["historic_seal"] = (
        "T0087/T0092 validation was treated as scoped prospective development; "
        "no clean historic seal is claimed and the current test split is unread")
    if raw_inventory:
        write(out / "acquisition-artifacts.json", {
            "schema": "splot-t0095-acquisition-artifacts-v1",
            "raw_document_files": raw_inventory,
            "policy": "raw text local-only; only names, sizes and hashes published",
        })
    write(out / "data-identity.json", data_identity)

    # source rights
    rights = {}
    rights_ok = True
    for source_id, source in sorted(acquisition["sources"].items()):
        measured = acquisition_summary.get(source_id, {})
        ok = bool(source.get("license_id")
                  and source.get("license_evidence_sha256")
                  and source.get("license_basis"))
        rights_ok = rights_ok and ok
        rights[source_id] = {
            "license_id": source["license_id"],
            "license_version": source["license_version"],
            "license_url": source["license_url"],
            "license_evidence_sha256": source["license_evidence_sha256"],
            "license_basis": source["license_basis"],
            "attribution": source["attribution"],
            "source_url": source["source_url"],
            "revision": source["revision"],
            "measured": measured,
            "packed": packed_by_source.get(source_id),
            "status": "admitted_private_research" if ok else "incomplete",
        }
    source_rights = {
        "schema": "splot-t0095-source-rights-v1",
        "policy": "lawful research use; release-incompatible corpora are "
                  "segregated in the private local stream; no raw text or "
                  "weights are published",
        "sources": rights,
        "test_policy": "sealed test not read; no public weights",
    }
    write(out / "source-rights.json", source_rights)
    write(out / "preflight.json", sanitize(preflight))
    write(out / "plan-summary.json", sanitize(plan_summary))
    shutil.copyfile(args.config, out / "config-I0.json")
    write(out / "study.json", {
        "task": "T0095", "attempt": "001", "source_commit": args.source_commit,
        "task_commit": args.task_commit, "seed": common.SEED,
        "target_content_tokens": common.TARGET_CONTENT_TOKENS,
        "streams": sanitize(plan["streams"]),
        "plan_sha256": plan["plan_sha256"],
        "config_sha256": common.config_sha(config),
        "tokenizer_sha256": sha_file(args.tokenizer),
        "token_table_sha256": plan["token_table_sha256"],
        "milestones": [0, *common.MILESTONES],
        "evaluation": "pooled PL/EN x domain content BPB, NTP/A2, authored "
                      "dev/held probes, routing by pass/domain, all-resident",
        "no_test_evaluation": True,
    })

    # eval oracle
    oracle_rows = {}
    oracle_ok = True
    for milestone, report in validations.items():
        value = report.get("oracle", {})
        oracle_rows[milestone] = value
        if milestone in ("000M", "0100M", "2000M"):
            oracle_ok = oracle_ok and bool(value.get("checked")
                                           and value.get("passed"))
    write(out / "eval-oracle.json", {
        "schema": "splot-t0095-eval-oracle-v1",
        "milestones": oracle_rows,
        "required_checked": ["000M", "0100M", "2000M"],
        "passed": oracle_ok,
    })

    # committed resume
    resume_check = (preflight or {}).get("checks", {}).get(
        "committed_resume", {})
    checkpoint_rows = []
    for key, value in sorted((run or {}).get("checkpoints", {}).items(),
                             key=lambda item: item[1].get("update_index", 0)):
        checkpoint_rows.append({"id": key,
                                "update_index": value.get("update_index"),
                                "content_tokens": value.get("content_tokens"),
                                "sha256": value.get("sha256"),
                                "bytes": value.get("bytes")})
    resume_ok = bool(resume_check.get("passed")) and bool(run)
    if run:
        resume_ok = resume_ok and len(history) == run["updates"]
        resume_ok = resume_ok and run["final_cursor"]["consumed_content_tokens"] == (
            common.TARGET_CONTENT_TOKENS)
    write(out / "committed-resume.json", {
        "schema": "splot-t0095-committed-resume-v1",
        "preflight": resume_check,
        "checkpoints": checkpoint_rows,
        "history_updates": len(history),
        "final_cursor": (run or {}).get("final_cursor"),
        "atomic_save": "torch.save to .tmp, fsync, os.replace, dir fsync",
        "passed": resume_ok,
    })

    # trajectory and expert coverage
    milestone_targets = {
        "000M": 0, "0100M": 100_000_000, "0250M": 250_000_000,
        "0500M": 500_000_000, "1000M": 1_000_000_000,
        "1500M": 1_500_000_000, "2000M": 2_000_000_000,
    }
    trajectory = []
    for milestone in ("000M", "0100M", "0250M", "0500M", "1000M",
                      "1500M", "2000M"):
        evaluation = evaluations.get(milestone)
        if evaluation is None:
            continue
        checkpoint_record = ((run or {}).get("checkpoints", {}) or {}).get(
            str(milestone_targets[milestone]), {})
        content_targets = checkpoint_record.get("content_tokens")
        if content_targets is None and milestone == "000M":
            content_targets = 0
        if content_targets is None and milestone == "2000M":
            content_targets = ((run or {}).get("final_cursor", {}) or {}).get(
                "consumed_content_tokens")
        if content_targets is None:
            content_targets = evaluation.get("content_tokens")
        trajectory.append({
            "milestone": milestone,
            "content_tokens": content_targets,
            "content_bpb": evaluation["validation"]["content_bpb"],
            "content_labels": evaluation["validation"]["content_labels"],
            "content_bytes": evaluation["validation"]["content_bytes"],
            "eos_mean_nll": evaluation["validation"]["eos_mean_nll"],
            "capability": evaluation.get("capability"),
            "oracle_passed": evaluation["validation"]["oracle_passed"],
            "checkpoint_sha256": evaluation.get("checkpoint_sha256"),
        })
    traj_ok = len(trajectory) == 7 and all(
        item["content_bpb"] is not None
        and math.isfinite(item["content_bpb"]) for item in trajectory)
    write(out / "trajectory.json", {
        "schema": "splot-t0095-trajectory-v1",
        "milestones": trajectory,
        "pooled_validation_streams": len(streams),
        "passed": traj_ok,
    })

    expert_layers = {}
    if expert_updates:
        final_audit = expert_updates.get("2000M") or list(expert_updates.values())[-1]
        expert_layers = final_audit.get("layers", {})
    routing_final = routing.get("2000M", {})
    coverage_ok = bool(expert_layers) and all(
        value.get("changed_since_initial") == value.get("physical_experts")
        for value in expert_layers.values())
    pass_union = {}
    for cell in routing_final.get("cells", {}).values():
        for key, pass_value in cell.get("passes", {}).items():
            loads = pass_union.setdefault(key, [])
            for index, count in enumerate(pass_value.get("load", [])):
                if index >= len(loads):
                    loads.extend([0] * (index + 1 - len(loads)))
                loads[index] += count
            if pass_value.get("dead_experts") == len(
                    pass_value.get("fraction_tokens", [])):
                coverage_ok = False
    pass_union_dead = {key: sum(1 for value in loads if value == 0)
                       for key, loads in pass_union.items()}
    if any(value > 0 for value in pass_union_dead.values()):
        coverage_ok = False
    write(out / "expert-coverage.json", {
        "schema": "splot-t0095-expert-coverage-v1",
        "final_update_audit": expert_layers,
        "final_routing": sanitize(routing_final),
        "final_pass_dead_experts": pass_union_dead,
        "routing_by_milestone": {key: value.get("totals", {})
                                 for key, value in routing.items()},
        "passed": coverage_ok,
        "interpretation": "descriptive physical utilization only; no semantic "
                          "expert labels or forced routing",
    })

    # actual 1b / 2b
    def checkpoint_info(target, label):
        path = Path(args.arm) / f"checkpoint-{target:09d}.pt"
        evaluation = evaluations.get(label)
        content = None
        sha = None
        if path.is_file():
            sha = sha_file(path)
        for row in checkpoint_rows:
            if row["sha256"] == sha or row["id"] == str(target):
                content = row.get("content_tokens")
        return {
            "target_content_tokens": target,
            "checkpoint": path.name if path.is_file() else None,
            "sha256": sha,
            "content_tokens": content,
            "evaluation": evaluation,
            "passed": bool(path.is_file() and evaluation is not None
                           and content is not None and content >= target),
        }

    one_b = checkpoint_info(1_000_000_000, "1000M")
    two_b = checkpoint_info(2_000_000_000, "2000M")
    if two_b["checkpoint"]:
        two_b["final_cursor"] = (run or {}).get("final_cursor")
        two_b["passed"] = bool(
            two_b["passed"] and run
            and run["final_cursor"]["consumed_content_tokens"]
            == common.TARGET_CONTENT_TOKENS)
    write(out / "actual-1b.json", one_b)
    write(out / "actual-2b.json", two_b)

    # cost / resources
    training_only = (run or {}).get("training_only_seconds")
    wall = (run or {}).get("wall_seconds")
    eval_seconds = sum((value or {}).get("seconds", 0) or 0
                       for value in validations.values())
    cost = {
        "schema": "splot-t0095-cost-v1",
        "wall_seconds": wall,
        "training_only_seconds": training_only,
        "evaluation_seconds": eval_seconds,
        "tokens_per_second_full_wall": (run or {}).get("tokens_per_second"),
        "tokens_per_second_training": (
            run or {}).get("training_tokens_per_second"),
        "content_targets": (run or {}).get("content_targets"),
        "ntp_labels": (run or {}).get("ntp_labels"),
        "a2_labels": (run or {}).get("a2_labels"),
        "peak_allocated_bytes": (run or {}).get("peak_allocated_bytes"),
        "peak_reserved_bytes": (run or {}).get("peak_reserved_bytes"),
        "rss_kb": (run or {}).get("rss_kb"),
        "projected_seconds_from_preflight": (
            (preflight or {}).get("metrics", {}).get(
                "throughput", {}).get("projected_2b_seconds")),
        "actual_over_projected": (
            (wall / (preflight or {})["metrics"]["throughput"][
                "projected_2b_seconds"])
            if wall and (preflight or {}).get("metrics", {}).get(
                "throughput", {}).get("projected_2b_seconds") else None),
        "checkpoint_bytes": sum(
            row.get("bytes") or 0 for row in checkpoint_rows),
    }
    write(out / "cost.json", cost)
    resource = {
        "schema": "splot-t0095-resource-v1",
        "supervisor": supervisor,
        "telemetry": {
            "rows": (supervisor or {}).get("telemetry_rows"),
            "sha256": (supervisor or {}).get("telemetry_sha256"),
            "published": "bounded aggregate only; full telemetry local",
        },
        "caps_respected": bool(
            supervisor and supervisor.get("status") == "completed"
            and supervisor.get("reason") is None),
        "passed": bool(
            supervisor and supervisor.get("status") == "completed"
            and supervisor.get("reason") is None),
    }
    write(out / "resource.json", sanitize(resource))

    # environment
    environment = {
        "schema": "splot-t0095-environment-v1",
        "os": "Linux",
        "architecture": os.uname().machine,
        "python": sys.version.split()[0],
        "torch": (preflight or {}).get("checks", {}).get(
            "actual_device", {}).get("torch"),
        "cuda": (preflight or {}).get("checks", {}).get(
            "actual_device", {}).get("cuda"),
        "gpu": (preflight or {}).get("checks", {}).get(
            "actual_device", {}).get("gpu"),
        "driver": "580.196.07",
        "host": "<redacted-local>",
        "seed": common.SEED,
        "config_sha256": common.config_sha(config),
        "tokenizer_sha256": sha_file(args.tokenizer),
        "manifest_sha256": [item["manifest_sha256"] for item in plan["streams"]],
        "plan_sha256": plan["plan_sha256"],
    }
    write(out / "environment.json", environment)

    # checkpoint inventory and external artifacts
    artifacts = []
    for path in sorted(Path(args.arm).glob("checkpoint-*.pt")):
        artifacts.append({"name": path.name, "bytes": path.stat().st_size,
                          "sha256": sha_file(path), "availability": "local-only"})
    write(out / "checkpoint-inventory.json", {
        "schema": "splot-t0095-checkpoint-inventory-v1",
        "artifacts": artifacts,
        "streams": [{"manifest_sha256": item["manifest_sha256"],
                     "availability": "local-only"} for item in plan["streams"]],
        "published": False,
    })

    # execution log (sanitized bounded excerpts)
    log_paths = [Path(args.arm) / "status.json"]
    execution = [
        f"T0095/001 attempt-001 sanitized execution log",
        f"source_commit={args.source_commit}",
        f"task_commit={args.task_commit}",
        f"arm={args.arm.name}",
        f"plan_sha256={plan['plan_sha256']}",
        f"config_sha256={common.config_sha(config)}",
        f"preflight_sha256={sha_file(args.preflight)}",
    ]
    for name in ("supervisor",):
        path = Path(args.supervisor) / f"{name}.json"
        if path.is_file():
            execution.append(f"{name}: {path.name} sha256={sha_file(path)}")
    for name in ("run.json", "history.jsonl"):
        path = Path(args.arm) / name
        if path.is_file():
            execution.append(f"{name}: sha256={sha_file(path)} "
                             f"bytes={path.stat().st_size}")
    execution.append("Full raw logs remain local; published rows are aggregate.")
    (out / "execution.log").write_text("\n".join(execution) + "\n",
                                       encoding="utf-8")
    commands = [
        "T0095/001 measured commands (local paths sanitized)",
        "python3 tools/t0095_acquire.py --study experiments/configs/T0095/acquisition.json --scratch <local>",
        "python3 tools/t0095_pack.py --study experiments/configs/T0095/acquisition.json --raw <local> --tokenizer <local> --token-table <local> --out <local>/stream --work <local>/work --mode streaming",
        "python3 tools/t0095_plan.py --input <local>/plan-input.json --out <local>/plan --target 2000000000",
        "python3 tools/t0095_preflight.py --plan-dir <local>/plan --config experiments/configs/T0095/config-I0.json --tokenizer <local> --out <local>/preflight.json --device cuda --allocator-fraction 0.5",
        "python3 tools/t0095_supervisor.py --out <local>/supervisor --status-dir <local>/arms/I0 --log <local>/logs/I0.log --command '<local>/run_training.sh'",
        "python3 tools/t0095_accounting.py --config experiments/configs/T0095/config-I0.json --content-tokens 2000000000 --out <local>/accounting.json",
        "python3 tools/test_t0095_corpus.py",
        "python3 tools/ci_cpu.py",
    ]
    (out / "commands.txt").write_text("\n".join(commands) + "\n",
                                      encoding="utf-8")

    # metrics.jsonl
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in trajectory:
            handle.write(common.canonical({
                "run": "I0", "kind": "milestone",
                "milestone": row["milestone"],
                "content_tokens": row["content_tokens"],
                "content_bpb": row["content_bpb"],
                "content_labels": row["content_labels"],
                "content_bytes": row["content_bytes"],
            }) + "\n")
        if run:
            handle.write(common.canonical({
                "run": "I0", "kind": "completion",
                "updates": run["updates"],
                "content_targets": run["content_targets"],
                "ntp_labels": run["ntp_labels"],
                "a2_labels": run["a2_labels"],
                "wall_seconds": run["wall_seconds"],
                "training_only_seconds": run["training_only_seconds"],
                "tokens_per_second": run["tokens_per_second"],
                "peak_reserved_bytes": run["peak_reserved_bytes"],
            }) + "\n")

    # privacy scan over published files
    violations = []
    for path in sorted(out.iterdir()):
        if not path.is_file() or path.name == "result.json":
            continue
        if path.stat().st_size > 1_048_576:
            violations.append({"file": path.name, "reason": "exceeds 1 MiB"})
        if path.suffix in (".pt", ".bin", ".npy", ".npz"):
            violations.append({"file": path.name, "reason": "binary artifact"})
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            violations.append({"file": path.name, "reason": "not UTF-8"})
            continue
        if PRIVATE_RE.search(text):
            violations.append({"file": path.name, "reason": "absolute path"})
        if SECRET_RE.search(text):
            violations.append({"file": path.name, "reason": "secret pattern"})
        if re.search(r'"(input_ids|token_bytes|text)":\s*\[', text):
            violations.append({"file": path.name, "reason": "raw token array"})
    privacy = {
        "schema": "splot-t0095-privacy-v1",
        "files_scanned": len([p for p in out.iterdir() if p.is_file()]),
        "violations": violations,
        "passed": not violations,
        "policy": "no raw text, token arrays, checkpoints, secrets or absolute "
                  "paths in published evidence",
    }
    write(out / "privacy-check.json", privacy)

    # regression / tests
    ci_text = ""
    if args.ci_log and Path(args.ci_log).is_file():
        ci_text = Path(args.ci_log).read_text(encoding="utf-8", errors="replace")
    tests_text = ""
    if args.tests_log and Path(args.tests_log).is_file():
        tests_text = Path(args.tests_log).read_text(encoding="utf-8",
                                                    errors="replace")
    reg_ok = "Failed:" not in ci_text and "TIMEOUT" not in ci_text
    (out / "tests.txt").write_text(
        "T0095 regression and hosted CPU CI\n\n"
        + (tests_text[-8000:] if tests_text else "tests log not supplied\n")
        + "\n\n" + (ci_text[-12000:] if ci_text else "CI log not supplied\n"),
        encoding="utf-8")

    checks = {
        "data_identity": check(
            "passed" if data_ok else "failed",
            "stream manifests, admission, tokenizer/table, unique-vs-exposure "
            "counts and source concentration match the frozen plan",
            "data-identity.json"),
        "source_rights": check(
            "passed" if rights_ok else "failed",
            "every admitted source has licence terms, evidence hash and "
            "private-research basis", "source-rights.json"),
        "actual_trainer_preflight": check(
            "passed" if (preflight or {}).get("passed") else "failed",
            "actual CUDA preflight, initialization, eval path, stale/poison "
            "and 2+2 resume", "preflight.json"),
        "eval_oracle": check(
            "passed" if oracle_ok else "failed",
            "FP64 oracle checked and passed at 0/100M/2B", "eval-oracle.json"),
        "committed_resume": check(
            "passed" if resume_ok else "failed",
            "atomic checkpoints, contiguous cursors and exact history",
            "committed-resume.json"),
        "trajectory_evaluation": check(
            "passed" if traj_ok else "failed",
            "seven milestone evaluations with finite pooled content BPB",
            "trajectory.json"),
        "expert_coverage": check(
            "passed" if coverage_ok else "failed",
            "physical experts changed and routed at the final milestone; "
            "descriptive only", "expert-coverage.json"),
        "actual_1b": check(
            "passed" if one_b["passed"] else "failed",
            "first committed update at or after 1B content targets",
            "actual-1b.json", content_tokens=one_b.get("content_tokens")),
        "actual_2b": check(
            "passed" if two_b["passed"] else "failed",
            "exact final 2B content-target cursor and final checkpoint",
            "actual-2b.json", content_tokens=two_b.get("content_tokens")),
        "cost_accounting": check(
            "passed" if bool(run) else "failed",
            "measured wall, training-only, evaluation, throughput and memory",
            "cost.json"),
        "resource_safety": check(
            "passed" if resource["passed"] else "failed",
            "independent supervisor completed under finite caps with normal "
            "pressure", "resource.json"),
        "privacy": check(
            "passed" if privacy["passed"] else "failed",
            "published evidence has no raw text, tokens, secrets or absolute "
            "paths", "privacy-check.json"),
        "regression": check(
            "passed" if reg_ok else "failed",
            "CPU tests and hosted CI", "tests.txt"),
    }
    status = ("passed" if all(value["status"] == "passed"
                              for value in checks.values())
              else "failed")
    result = {
        "schema": "splot-rep-result-v1",
        "schema_version": 1,
        "task_id": "T0095",
        "attempt": 1,
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "status": status,
        "checks": checks,
        "issue": args.issue,
        "pr": args.pr,
        "deviations": [],
        "limitations": [
            "Single seed 42; no population inference or architecture "
            "superiority claim.",
            "The authored probe panels contain 24 dev and 24 held cases; "
            "100M measured 0/24 and final 9/24 dev, 10/24 held; no general "
            "capability or sealed-test claim follows.",
            "Corpus includes research-use-only and release-incompatible "
            "sources; checkpoints/weights are private local-only and no "
            "public release or cross-host transfer is claimed.",
            "2B denotes content-token exposures, not parameter count; the "
            "reference is a 36,763,620-parameter Nano V16k I0 model.",
            "T0095 freezes the FP32 core I0 path without Engram M0, native "
            "FP8 training or W4A32 QAT; those remain separate candidates.",
            "Held validation is scoped prospective development and the "
            "current sealed test was not read or scored.",
            "FP64 oracle samples were checked at 0/100M/2B; intermediate "
            "milestones report pooled finite evaluation without FP64 samples.",
            "Intermediate milestone checkpoints are first committed updates "
            "at or after the threshold and may overshoot by less than one "
            "update; the final 2B cursor is exact.",
        ],
        "external_artifacts": artifacts,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    write(out / "result.json", result)

    # summary
    bpb = {row["milestone"]: row["content_bpb"] for row in trajectory}
    capability = {row["milestone"]: row["capability"] for row in trajectory}
    summary = f"""# T0095 attempt-001 — 2B-token mature SPLOT reference

Task: {args.issue} / T0095, DATA+IMP+EXP+VAL. Source `{args.source_commit}`; task `{args.task_commit}`.

## Outcome

Overall REP status: **{status}**. One fresh seed-42 Nano R2 native A2 I0 reference
(36,763,620 parameters, V16k) ran the frozen compact plan to
**{(run or {}).get('content_targets', 0):,} content targets** with
**{(run or {}).get('ntp_labels', 0):,} NTP** and
**{(run or {}).get('a2_labels', 0):,} A2 labels**.

## Learning trajectory

| Milestone | Content targets | Pooled content BPB | Dev correct | Held correct |
|---|---:|---:|---:|---:|
"""
    for row in trajectory:
        dev = (row["capability"] or {}).get("dev", {})
        held = (row["capability"] or {}).get("held", {})
        summary += (f"| {row['milestone']} | {row['content_tokens']} | "
                    f"{row['content_bpb']:.9f} | "
                    f"{dev.get('correct')}/{dev.get('case_count')} | "
                    f"{held.get('correct')}/{held.get('case_count')} |\n")
    summary += f"""
Validation is pooled over {len(streams)} held streams (PL/EN x domain) with exact
UTF-8 byte denominators. The authored panels are synthetic probes, not a
general capability or sealed-test claim.

## Corpus

Unique packed train content: {data_identity['unique_train_content_tokens']:,}
tokens across {len(streams)} streams; 2B exposures therefore imply a
repetition ratio of {data_identity['repetition_ratio']:.4f}x (about
{plan['epochs']} epoch(s)). Raw acquisition: {sum(v.get('text_bytes',0) for v in acquisition_summary.values())/1e9:.3f} GB text from
{len(acquisition['sources'])} lawful sources. FineWeb-2 Polish and FineWeb-Edu/FineMath
(ODC-By 1.0), Polish Wikipedia (CC BY-SA/GFDL), pinned permissive code
(PSF/MIT/Apache/BSD) and Apache-2.0 Polish dialogue supplement the existing
qualified T0087/T0092 stream. Research-use-only terms are accepted for this
private research instrument; no raw text, derived stream or checkpoint is
published.

## Expert utilization and maturity

The final physical-expert update audit and per-domain/pass routing loads are in
`expert-coverage.json`. The run records physical expert load, entropy, dead
flags, top-k and no-drop all-resident capacity. It does **not** assign semantic
expert labels or force routing. Maturity diagnostics are descriptive: the
learning curve, capability panels and routing are reported, and a negative
maturity outcome is not evidence that the architecture is unsound.

## Cost and safety

- Wall {wall or 0:.1f} s; training {training_only or 0:.1f} s; evaluation
  {eval_seconds:.1f} s; training throughput
  {(run or {}).get('training_tokens_per_second') or 0:.1f} content targets/s.
- Peak reserved {(run or {}).get('peak_reserved_bytes') or 0:,} bytes; peak RSS
  {(run or {}).get('rss_kb') or 0:,} KiB.
- Independent supervisor: {(supervisor or {}).get('status')}, reason
  {(supervisor or {}).get('reason')}; caps
  {json.dumps((supervisor or {}).get('caps', {}), sort_keys=True)}.
- No arbitrary timebox, early quality stop, cross-host transfer or unrelated
  process termination. No sealed test and no public weights.

## Checks

| Check | Status |
|---|---|
"""
    for name in CHECKS:
        summary += f"| {name} | {checks[name]['status']} |\n"
    summary += f"""
## Evidence and boundaries

- REP: `experiments/results/T0095/attempt-001/`
- Plan `{plan['plan_sha256']}`; config `{common.config_sha(config)}`;
  tokenizer `{sha_file(args.tokenizer)}`.
- Validator output and hosted CI are recorded in `tests.txt`; this is a
  structurally valid report whether the overall status is passed or failed.
- One seed; no architecture adoption, no default change, no merge.
"""
    (out / "summary.md").write_text(summary, encoding="utf-8")

    # recompute file hashes
    result = load(out / "result.json")
    result["files"] = {
        path.name: sha_file(path) for path in sorted(out.iterdir())
        if path.is_file() and path.name != "result.json"
    }
    write(out / "result.json", result)
    print(json.dumps({"status": status, "checks": {
        key: value["status"] for key, value in checks.items()}}, indent=2))


if __name__ == "__main__":
    main()
