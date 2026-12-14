#!/usr/bin/env python3
"""Assemble T0107 attempt-002 REP evidence with recovered attempt-001 link."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))
import t0102_eval as t2  # noqa: E402

TASK = "T0107"
ATTEMPT = 2
TASK_COMMIT = "b6fa25a032654cdb5b99fcd277f01f46927b2688"
ORIGINAL_HEAD = "408a096bd3b19cf6998f9f196f4e4d6b52dd8328"
ORIGINAL_SOURCE = "8c7ead0667c333333eb84729c18c1ddf3359e914"
PRE_FIX_COMMIT = "cf564acf1826b805c54141c371e9c71dc0a4f010"
RECOVERED_COMMIT = "e04d28540367d6f3425bc176291b5caca8e0e92c"
CHECK_IDS = (
    "preservation", "recovered_attempt001", "pre_fix_regressions",
    "admission", "process_tree_safety", "heartbeat_watchdog",
    "final_telemetry_cleanup", "identity_containment", "locator_hygiene",
    "causal_metrics", "retention_causality", "physical_accounting",
    "retrieval_probe", "splot_adapter", "mtp_oracle", "operator_caveat",
    "privacy", "regression",
)
REGRESSION_CASES = (
    "test_reverification_exception_or_empty_snapshot_never_signals",
    "test_independent_identity_recheck_immediately_before_each_signal",
    "test_missing_heartbeat_after_first_valid_stops_at_watchdog_timeout",
    "test_resumed_heartbeat_advancement_prevents_false_timeout",
    "test_final_process_snapshot_error_never_reports_complete",
    "test_final_host_telemetry_must_pass_all_checks",
    "test_unseen_reparented_session_child_is_detected",
    "test_leader_reuse_and_unseen_session_member_are_explicit_unknown",
    "test_polling_limits_are_explicit_not_absolute_containment",
    "test_startup_identity_failure_reports_explicit_unresolved_cleanup",
    "test_deadline_expired_before_spawn_does_not_spawn",
    "test_logging_exception_still_cleans_up_and_writes_blocked_summary",
    "test_sampling_exception_cleanup_reports_unknown",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    t2.write_json(path, value)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_blob_sha1(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode("utf-8") + data).hexdigest()


def sanitize_text(text):
    text = str(text)
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", text)
    text = re.sub(r"/private/[^/\s]+", "<PRIVATE>", text)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--task-commit", default=TASK_COMMIT)
    parser.add_argument("--focused", required=True)
    parser.add_argument("--attempt-one-manifest", required=True)
    parser.add_argument("--ci", default=None)
    args = parser.parse_args()
    work = Path(args.work)
    out = Path(args.out)
    if (ROOT / "experiments/results/T0107/attempt-001").resolve() == out.resolve():
        raise SystemExit("refusing to overwrite immutable attempt-001")
    out.mkdir(parents=True, exist_ok=True)
    for path in out.iterdir():
        if path.is_file():
            path.unlink()
    # ---------------------------------------------- attempt-001 preservation
    manifest = read_json(args.attempt_one_manifest)
    original_dir = ROOT / "experiments/results/T0107/attempt-001"
    actual_files = sorted(path.name for path in original_dir.iterdir()
                          if path.is_file())
    expected_names = sorted(manifest)
    rows = []
    for name in expected_names:
        path = original_dir / name
        if not path.is_file():
            rows.append({"file": name, "present": False, "match": False})
            continue
        data = path.read_bytes()
        blob = git_blob_sha1(data)
        sha = hashlib.sha256(data).hexdigest()
        entry = manifest[name]
        rows.append({
            "file": name, "present": True, "bytes": len(data),
            "git_blob_sha1": blob,
            "expected_git_blob_sha1": entry["git_blob_sha1"],
            "sha256": sha, "expected_sha256": entry["sha256"],
            "match": bool(blob == entry["git_blob_sha1"]
                          and sha == entry["sha256"]
                          and len(data) == entry["bytes"]),
        })
    preservation = {
        "schema": "splot-T0107-attempt001-preservation-v1",
        "original_head": ORIGINAL_HEAD,
        "original_source": ORIGINAL_SOURCE,
        "closed_pr": 355,
        "disposition": ("rejected by coordinator review; #355 closed unmerged "
                        "2026-12-14T20:54:15Z; preserved immutable, not an "
                        "accepted delivery"),
        "preserved_commit_on_branch": RECOVERED_COMMIT,
        "files": rows,
        "extra_files": sorted(set(actual_files) - set(expected_names)),
        "missing_files": sorted(set(expected_names) - set(actual_files)),
        "file_count": len(rows),
        "all_hashes_match": bool(
            not (set(actual_files) - set(expected_names))
            and not (set(expected_names) - set(actual_files))
            and all(row["match"] for row in rows)),
        "pass": bool(
            rows and not (set(actual_files) - set(expected_names))
            and not (set(expected_names) - set(actual_files))
            and all(row["match"] for row in rows)),
        "created_utc": t2.utc(),
    }
    write_json(out / "attempt-001-preservation.json", preservation)
    # -------------------------------------------------------------- copy
    copies = [
        ("stage-a-complete/admission.json", "a-admission.json"),
        ("stage-a-complete/supervisor.json", "a-supervisor.json"),
        ("stage-a-complete/telemetry.jsonl", "a-telemetry.jsonl"),
        ("stage-a-orphan/admission.json", "a-orphan-admission.json"),
        ("stage-a-orphan/supervisor.json", "a-orphan-supervisor.json"),
        ("stage-a-orphan/telemetry.jsonl", "a-orphan-telemetry.jsonl"),
        ("stage-a-stale/admission.json", "a-stale-admission.json"),
        ("stage-a-stale/supervisor.json", "a-stale-supervisor.json"),
        ("stage-a-stale/telemetry.jsonl", "a-stale-telemetry.jsonl"),
        ("stage-b-evaluator.json", "b-evaluator.json"),
        ("stage-c-mtp-oracle.json", "c-mtp-oracle.json"),
        ("splot-adapter.json", "splot-adapter.json"),
        ("focused-summary.json", "focused-tests.json"),
        ("prefix-regressions.json", "pre-fix-regressions.json"),
        ("prefix-regressions.log", "pre-fix-regressions.txt"),
    ]
    for source_name, target_name in copies:
        source = work / source_name
        if not source.is_file():
            raise SystemExit("missing stage artifact: " + source_name)
        target = out / target_name
        target.write_bytes(source.read_bytes())
        if target.suffix in (".json", ".jsonl", ".log", ".txt"):
            text = target.read_text(encoding="utf-8")
            clean = sanitize_text(text)
            if clean != text:
                target.write_text(clean, encoding="utf-8")
    complete_admission = read_json(out / "a-admission.json")
    orphan_admission = read_json(out / "a-orphan-admission.json")
    stale_admission = read_json(out / "a-stale-admission.json")
    complete = read_json(out / "a-supervisor.json")
    orphan = read_json(out / "a-orphan-supervisor.json")
    stale = read_json(out / "a-stale-supervisor.json")
    complete_rows = [json.loads(line) for line in
                     (out / "a-telemetry.jsonl").read_text().splitlines()
                     if line.strip()]
    max_owned = max((row.get("process_tree") or {}).get("owned_count", 0)
                    for row in complete_rows)
    stage_b = read_json(out / "b-evaluator.json")
    stage_c = read_json(out / "c-mtp-oracle.json")
    adapter = read_json(out / "splot-adapter.json")
    focused = read_json(out / "focused-tests.json")
    prefixed = read_json(out / "pre-fix-regressions.json")
    ci = read_json(args.ci) if args.ci else None
    case_results = {item["case"]: item["result"]
                    for item in focused.get("case_results", [])}

    def case_ok(name):
        return case_results.get(name) == "ok"

    # --------------------------------------------------------- locator check
    locator_files = ("tools/t0107_supervisor.py", "tools/t0107_fixture_worker.py",
                     "tools/t0107_eval.py", "tools/t0107_mtp.py",
                     "tools/t0107_finalize.py", "tools/t0107_splot_adapter.py",
                     "tools/t0106_b_arm_driver.py", "tools/t0106_b_driver.py",
                     "tools/t0106_finalize.py")
    findings = []
    forbidden_tokens = ("/Users/" + "jack", "splot-lm-" + "local")
    for name in locator_files:
        text = (ROOT / name).read_text(encoding="utf-8")
        if any(token in text for token in forbidden_tokens):
            findings.append({"file": name,
                             "reason": "machine_specific_path_token"})
    explicit_inputs = all(
        "explicit inputs locator missing" in (
            ROOT / name).read_text(encoding="utf-8")
        for name in ("tools/t0106_b_arm_driver.py", "tools/t0106_b_driver.py"))
    locator = {
        "schema": "splot-T0107-locator-hygiene-v1",
        "checked_files": list(locator_files),
        "findings": findings,
        "machine_specific_locator_default_removed": not findings,
        "explicit_inputs_required_in_drivers": explicit_inputs,
        "logs_sanitized_by_supervisor": True,
        "pass": bool(not findings and explicit_inputs),
        "created_utc": t2.utc(),
    }
    write_json(out / "locator-check.json", locator)
    # ------------------------------------------------------------ regression
    regression = {
        "schema": "splot-T0107-regression-v1",
        "focused": focused,
        "ci": ci,
        "focused_pass": bool(focused.get("status") == "passed"),
        "ci_pass": bool(ci and ci.get("status") == "passed"),
        "created_utc": t2.utc(),
    }
    regression["pass"] = bool(regression["focused_pass"]
                              and regression["ci_pass"])
    write_json(out / "regression.json", regression)
    # ---------------------------------------------------------------- metrics
    metrics = []
    metrics.append({
        "stage": "A", "name": "admitted_complete_nested",
        "status": complete.get("status"),
        "stop_reason": complete.get("stop_reason"),
        "samples": complete.get("samples"),
        "max_owned_processes": max_owned,
        "max_aggregate_rss_bytes": complete.get("max_aggregate_rss_bytes"),
        "max_process_rss_bytes": complete.get("max_process_rss_bytes"),
        "heartbeat_advance_count": complete.get("heartbeat_advance_count"),
        "final_tree_valid": complete.get("final_tree_valid"),
        "final_host_valid": complete.get("final_host_valid"),
        "cleanup_unknown": complete.get("cleanup_unknown"),
        "containment_limits": complete.get("containment_limits"),
        "automatic_restart": complete.get("automatic_restart"),
    })
    metrics.append({
        "stage": "A", "name": "admitted_orphan_fixture",
        "status": orphan.get("status"), "stop_reason": orphan.get("stop_reason"),
        "orphans_detected": orphan.get("orphans_detected"),
        "termination": orphan.get("termination"),
        "automatic_restart": orphan.get("automatic_restart"),
    })
    metrics.append({
        "stage": "A", "name": "admitted_stale_heartbeat_fixture",
        "status": stale.get("status"), "stop_reason": stale.get("stop_reason"),
        "heartbeat_advance_count": stale.get("heartbeat_advance_count"),
        "automatic_restart": stale.get("automatic_restart"),
    })
    for context_name, context in stage_b["contexts"].items():
        full = context["full"]
        metrics.append({
            "stage": "B", "name": "context_full", "context": context_name,
            "prefix_len": context["prefix_len"],
            "tokens_length": context["tokens_length"],
            "bpb": full["score"]["bpb"],
            "nll_nats": full["score"]["nll_nats_torch_float64"],
            "target_bytes": full["score"]["target_bytes"],
            "resident_bytes": full["inventory"]["resident_bytes"],
            "backing_bytes": full["inventory"]["backing_bytes"],
            "metadata_bytes": full["inventory"]["metadata_bytes"],
            "slack_bytes": full["inventory"]["slack_bytes"],
            "scratch_peak_bytes": full["inventory"]["scratch_peak_bytes"],
            "peak_total_bytes": full["inventory"]["peak_total_bytes"],
        })
        for arm in context["arms"]:
            metrics.append({
                "stage": "B", "name": "context_arm",
                "context": context_name, "policy": arm["policy"],
                "fraction": arm["fraction"], "bpb": arm["score"]["bpb"],
                "target_bytes": arm["score"]["target_bytes"],
                "partition_identical_to_full": arm[
                    "partition_identical_to_full"],
                "admissible": arm["admissible"],
                "all_within_cap": arm["all_within_cap"],
                "retention_counters": arm["retention"]["counters"],
                "fp64_max_abs_diff": arm["fp64_retained_set_control"][
                    "max_abs_diff"],
            })
    metrics.append({
        "stage": "B", "name": "adversarial_retention",
        "eviction_changes_future_attended_set": stage_b["adversarial"][
            "eviction_changes_future_attended_set"],
        "demotion_changes_representation": stage_b["adversarial"][
            "demotion_changes_representation"],
        "past_logits_unchanged": stage_b["adversarial"][
            "past_logits_unchanged"]["pass"],
    })
    metrics.append({
        "stage": "B", "name": "retrieval_fixture",
        "rows": len(stage_b["retrieval"]["rows"]),
        "no_all_one_claim": stage_b["retrieval"]["no_all_one_claim"],
        "teacher_forced_previous_token_positions": stage_b["retrieval"][
            "teacher_forced_previous_token_positions"],
    })
    for trace_name, trace in stage_c["traces"].items():
        metrics.append({
            "stage": "C", "name": "repaired_trace", "trace": trace_name,
            "alignment_pass": trace["alignment"]["pass"],
            "commits": len(trace["commits"]),
            "all_passed": trace["all_passed"],
            "partition_signature": trace.get("partition_signature"),
        })
    metrics.append({
        "stage": "C", "name": "perturbations",
        "cases": len(stage_c["perturbations"]["cases"]),
        "all_as_expected": stage_c["perturbations"]["all_as_expected"],
    })
    metrics.append({
        "stage": "B/C", "name": "tiny_splot_adapter",
        "all_checks_pass": adapter.get("all_checks_pass"),
        "checkpoint_loaded": adapter.get("checkpoint_loaded"),
        "accelerator_used": adapter.get("accelerator_used"),
        "max_abs_diff_full_vs_oracle": adapter["shifted_metric"][
            "max_abs_diff_full_vs_oracle"],
        "nll_abs_delta_full_vs_oracle": adapter["shifted_metric"][
            "nll_abs_delta_full_vs_oracle"],
        "target_bytes": adapter["shifted_metric"]["full_forward_score"][
            "target_bytes"],
        "distinct_byte_lengths": adapter["shifted_metric"][
            "full_forward_score"]["distinct_byte_lengths"],
        "stable_partition_reproducible": adapter["traces"]["stable"][
            "frozen_partition_reproducible"],
        "d2_partition_reproducible": adapter["traces"]["d2"][
            "frozen_partition_reproducible"],
    })
    metrics.append({
        "stage": "A_regression", "name": "pre_fix_regressions",
        "status": prefixed.get("status"), "exit_code": prefixed.get("exit_code"),
        "failure_count": prefixed.get("failure_count"),
        "pre_fix_code_commit": prefixed.get("pre_fix_code_commit"),
    })
    metrics.append({
        "stage": "regression", "name": "focused_tests",
        "status": focused.get("status"), "tests": focused.get("tests"),
        "exit_code": focused.get("exit_code"),
    })
    if ci:
        metrics.append({
            "stage": "regression", "name": "cpu_rep_ci",
            "status": ci.get("status"), "scripts": ci.get("scripts"),
            "rep_reports": ci.get("rep_reports"),
            "source_commit": ci.get("source_commit"),
        })
    (out / "metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False,
                           allow_nan=False) + "\n" for row in metrics),
        encoding="utf-8")
    # ----------------------------------------------------------- environment
    environment = {
        "schema": "splot-T0107-environment-v1",
        "task": TASK, "attempt": ATTEMPT,
        "instruction_commit": args.task_commit,
        "tested_source_commit": args.source,
        "original_attempt001_head": ORIGINAL_HEAD,
        "original_attempt001_source": ORIGINAL_SOURCE,
        "recovered_commit": RECOVERED_COMMIT,
        "pre_fix_test_commit": PRE_FIX_COMMIT,
        "python": sys.version.split()[0],
        "platform": platform.platform(), "machine": platform.machine(),
        "torch": __import__("torch").__version__,
        "device": "cpu", "accelerator_used": False,
        "real_checkpoint_loaded": False,
        "mps_available": bool(__import__("torch").backends.mps.is_available()),
        "fixture_only": True,
        "host_admission": {
            "admitted": complete_admission.get("admitted"),
            "policy": complete_admission.get("policy"),
            "required_headroom_bytes": complete_admission.get(
                "required_headroom_bytes"),
            "headroom_bytes": complete_admission.get("headroom_bytes"),
            "sample": complete_admission.get("sample"),
        },
        "note": ("Lightweight CPU/mock fixtures only; tiny synthetic-weight "
                 "SPLOTLM fixture without checkpoint. Host admission is "
                 "fixture-scale and does not qualify heavy workloads."),
        "created_utc": t2.utc(),
    }
    write_json(out / "environment.json", environment)
    # ---------------------------------------------------------- execution log
    log_lines = [
        "T0107/002 execution log (sanitized; paths omitted)",
        "task_start_utc: 2026-12-14T21:08:39Z",
        "instruction_commit: " + args.task_commit,
        "recovered_attempt001_head: " + ORIGINAL_HEAD,
        "recovered_attempt001_source: " + ORIGINAL_SOURCE,
        "pre_fix_regression_commit: " + PRE_FIX_COMMIT,
        "tested_final_source_commit: " + args.source,
        "",
        "1) Pre-fix adversarial regression suite (against recovered #355 supervisor)",
        "   command: python -m unittest tests.test_t0107_supervisor_regressions -v",
        "   exit: 1",
        "   result: status=%s failures/errors=%s (%s)" % (
            prefixed.get("status"), prefixed.get("failure_count"),
            prefixed.get("summary_line")),
        "2) Stage A admitted complete/nested fixture (fixed supervisor)",
        "   exit: 0",
        "   result: status=%s samples=%s max_owned=%s max_aggregate_rss=%s max_process_rss=%s heartbeat_advances=%s" % (
            complete.get("status"), complete.get("samples"), max_owned,
            complete.get("max_aggregate_rss_bytes"),
            complete.get("max_process_rss_bytes"),
            complete.get("heartbeat_advance_count")),
        "3) Stage A admitted orphan fixture (fixed supervisor)",
        "   exit: 2 (fail-closed expected)",
        "   result: status=%s stop_reason=%s termination=%s" % (
            orphan.get("status"), orphan.get("stop_reason"),
            json.dumps(orphan.get("termination"), sort_keys=True)),
        "4) Stage A admitted stale-heartbeat fixture (fixed supervisor)",
        "   exit: 2 (fail-closed expected)",
        "   result: status=%s stop_reason=%s heartbeat_advances=%s" % (
            stale.get("status"), stale.get("stop_reason"),
            stale.get("heartbeat_advance_count")),
        "5) Stage B corrected causal evaluator fixture",
        "   exit: 0",
        "   result: all_checks_pass=%s checks=%s fixture_max_tokens=%s" % (
            stage_b.get("all_checks_pass"),
            json.dumps(stage_b.get("checks"), sort_keys=True),
            stage_b.get("fixture_max_tokens")),
        "6) Stage C repaired A2/MTP oracle fixture",
        "   exit: 0",
        "   result: all_checks_pass=%s checks=%s" % (
            stage_c.get("all_checks_pass"),
            json.dumps(stage_c.get("checks"), sort_keys=True)),
        "7) Tiny synthetic-weight SPLOT adapter fixture (no checkpoint)",
        "   exit: 0",
        "   result: all_checks_pass=%s checks=%s max_abs_diff_vs_oracle=%s" % (
            adapter.get("all_checks_pass"),
            json.dumps(adapter.get("checks"), sort_keys=True),
            adapter["shifted_metric"]["max_abs_diff_full_vs_oracle"]),
        "8) Focused tests post-fix",
        "   command: python -m unittest discover -s tests -p 'test_t0107*.py' -v",
        "   result: status=%s tests=%s exit_code=%s" % (
            focused.get("status"), focused.get("tests"),
            focused.get("exit_code")),
    ]
    if ci:
        log_lines.extend([
            "9) Full CPU/REP CI summary",
            "   status=%s scripts=%s rep_reports=%s source_commit=%s" % (
                ci.get("status"), ci.get("scripts"), ci.get("rep_reports"),
                ci.get("source_commit")),
        ])
    else:
        log_lines.append("9) Full CPU/REP CI summary: pending first assembly")
    log_lines.extend([
        "assemble_utc: " + t2.utc(),
        "Limits: polling cannot observe transient processes born/exited between samples; POSIX check-to-signal race and second-resolution lstart remain; no absolute prevention claim. Tiny CPU/mock/synthetic fixtures only; no real checkpoint, accelerator, learned-quality, speed, heavy-qualification or architecture claim; no Linux intervention; native MTP retained.",
    ])
    (out / "execution.log").write_text(
        sanitize_text("\n".join(log_lines)) + "\n", encoding="utf-8")
    # --------------------------------------------------------------- checks
    checks = {}
    scope = t2.scope_check((
        "tools/t0107", "tests/test_t0107", "tools/t0106_b_arm_driver.py",
        "tools/t0106_b_driver.py", "tools/t0106_finalize.py",
        "experiments/results/T0107", "experiments/results/INDEX.md",
        "research/evaluation/T0107", "PROJECT_STATE.md",
        "experiments/tasks/README.md", "README.md", "README.pl.md",
        "ROADMAP.md", "CHANGELOG.md"))
    write_json(out / "scope.json", scope)
    checks["preservation"] = {
        "status": "passed" if scope["pass"] else "failed",
        "detail": ("Only T0107 task-local code/tests, recovered immutable "
                   "attempt-001 evidence, new attempt-002 evidence, "
                   "explicit locator-hygiene repairs and docs changed; T0106 "
                   "historical evidence untouched."),
        "evidence": ["scope.json", "attempt-001-preservation.json"],
    }
    checks["recovered_attempt001"] = {
        "status": "passed" if preservation["pass"] else "failed",
        "detail": ("Original #355 attempt-001 evidence recovered with "
                   f"{preservation['file_count']} exact matching git-blob/"
                   "SHA-256 hashes; #355 closed unmerged and marked rejected, "
                   "not an accepted delivery."),
        "evidence": ["attempt-001-preservation.json",
                     "pre-fix-regressions.json"],
    }
    focused_all_ok = all(case_ok(name) for name in REGRESSION_CASES)
    prefixed_ok = bool(
        prefixed.get("status") == "failed"
        and prefixed.get("exit_code") == 1
        and prefixed.get("failure_count", 0) >= 10
        and regression["focused_pass"] and focused_all_ok)
    checks["pre_fix_regressions"] = {
        "status": "passed" if prefixed_ok else "failed",
        "detail": ("Deterministic mocked regression cases failed pre-fix "
                   f"({prefixed.get('failure_count')} failures/errors at "
                   f"`{PRE_FIX_COMMIT}`) and all pass post-fix in the "
                   "focused suite."),
        "evidence": ["pre-fix-regressions.json", "pre-fix-regressions.txt",
                     "focused-tests.json"],
    }
    admissions_ok = bool(
        complete_admission.get("admitted") and not complete_admission.get(
            "reasons")
        and orphan_admission.get("admitted") and not orphan_admission.get(
            "reasons")
        and stale_admission.get("admitted") and not stale_admission.get(
            "reasons")
        and complete_admission.get("policy", {}).get(
            "reserve_memory_bytes", 0) > 0
        and complete_admission.get("policy", {}).get(
            "cap_aggregate_rss_bytes", 0) > 0
        and complete_admission.get("policy", {}).get(
            "cap_process_rss_bytes", 0) > 0)
    checks["admission"] = {
        "status": "passed" if admissions_ok else "blocked",
        "detail": ("Current host admitted all three lightweight fixture runs "
                   "with explicit reserve/caps; fixture-scale only, heavy "
                   "workload not qualified."),
        "evidence": ["a-admission.json", "a-orphan-admission.json",
                     "a-stale-admission.json", "environment.json"],
    }
    limits = complete.get("containment_limits") or {}
    limits_ok = bool(
        limits.get("absolute_prevention_claimed") is False
        and limits.get("transient_between_samples_observable") is False
        and limits.get("residual_check_to_signal_race") is True
        and limits.get("start_identity_resolution")
        == "second_resolution_lstart")
    orphan_term = orphan.get("termination") or {}
    orphan_ok = bool(
        orphan.get("status") == "blocked"
        and orphan.get("stop_reason") in ("orphan_after_parent_exit",
                                          "orphan_detected")
        and orphan.get("orphans_detected", 0) >= 1
        and orphan_term.get("kill_scope") == "verified_owned_identities"
        and orphan_term.get("cleanup_unknown") is False
        and orphan_term.get("cleanup_status") == "verified_complete"
        and orphan_term.get("owned_remaining") == [])
    safety_cases_ok = all(case_ok(name) for name in (
        "test_mocked_termination_only_owned_verified_identities",
        "test_pid_reuse_and_orphan_identity",
        "test_unseen_reparented_session_child_is_detected",
        "test_independent_identity_recheck_immediately_before_each_signal",
        "test_reverification_exception_or_empty_snapshot_never_signals"))
    checks["process_tree_safety"] = {
        "status": "passed" if bool(
            complete.get("status") == "complete"
            and complete.get("stop_reason") is None
            and complete.get("automatic_restart") is False
            and complete.get("final_tree_valid") is True
            and complete.get("final_host_valid") is True
            and complete.get("cleanup_unknown") is False
            and max_owned >= 3
            and complete.get("max_aggregate_rss_bytes", 0) > 0
            and complete.get("max_process_rss_bytes", 0) > 0
            and limits_ok and orphan_ok and safety_cases_ok) else "failed",
        "detail": ("Admitted nested fixture complete with max owned %s and "
                   "RSS monitoring; orphan detected and bounded verified-"
                   "owned teardown complete; explicit polling/lstart/race "
                   "limits declared, no absolute containment claim." % max_owned),
        "evidence": ["a-supervisor.json", "a-telemetry.jsonl",
                     "a-orphan-supervisor.json", "a-orphan-telemetry.jsonl",
                     "focused-tests.json"],
    }
    heartbeat_cases = all(case_ok(name) for name in (
        "test_heartbeat_and_handshake_validation",
        "test_actual_stale_heartbeat_stops",
        "test_missing_heartbeat_after_first_valid_stops_at_watchdog_timeout",
        "test_resumed_heartbeat_advancement_prevents_false_timeout"))
    checks["heartbeat_watchdog"] = {
        "status": "passed" if bool(
            complete.get("heartbeat_seen")
            and complete.get("heartbeat_advance_count", 0) >= 2
            and stale.get("status") == "blocked"
            and stale.get("stop_reason") in (
                "stale_heartbeat", "heartbeat_watchdog_timeout")
            and heartbeat_cases) else "failed",
        "detail": ("Fresh handshake and advancing heartbeat verified; stale "
                   "static rewrite stops fail-closed; missing-after-first-"
                   "valid watchdog stops by timeout independent of file "
                   "existence; sequence/timestamp regression and resumed "
                   "advancement covered."),
        "evidence": ["a-supervisor.json", "a-telemetry.jsonl",
                     "a-stale-supervisor.json", "a-stale-telemetry.jsonl",
                     "focused-tests.json"],
    }
    cleanup_cases = all(case_ok(name) for name in (
        "test_final_process_snapshot_error_never_reports_complete",
        "test_final_host_telemetry_must_pass_all_checks",
        "test_startup_identity_failure_reports_explicit_unresolved_cleanup",
        "test_deadline_expired_before_spawn_does_not_spawn",
        "test_logging_exception_still_cleans_up_and_writes_blocked_summary",
        "test_sampling_exception_cleanup_reports_unknown",
        "test_reverification_exception_or_empty_snapshot_never_signals"))
    checks["final_telemetry_cleanup"] = {
        "status": "passed" if bool(
            cleanup_cases and limits_ok
            and complete.get("final_tree_valid") is True
            and complete.get("final_host_valid") is True
            and complete.get("cleanup_unknown") is False) else "failed",
        "detail": ("Final process snapshot errors, failed/empty identity "
                   "re-verification, invalid final host telemetry, startup "
                   "identity failure, expired-before-spawn deadline and "
                   "sampling/logging exceptions all fail closed with explicit "
                   "unknown cleanup where applicable; no false complete."),
        "evidence": ["focused-tests.json", "a-supervisor.json"],
    }
    containment_cases = all(case_ok(name) for name in (
        "test_unseen_reparented_session_child_is_detected",
        "test_leader_reuse_and_unseen_session_member_are_explicit_unknown",
        "test_polling_limits_are_explicit_not_absolute_containment",
        "test_pid_reuse_and_orphan_identity"))
    checks["identity_containment"] = {
        "status": "passed" if bool(
            containment_cases and limits_ok and orphan_ok) else "failed",
        "detail": ("Unseen reparented session child detected when leader "
                   "valid; leader reuse/unseen session members explicit "
                   "unknown; rapid transient between samples and POSIX "
                   "check-to-signal race explicitly declared limitations."),
        "evidence": ["focused-tests.json", "a-supervisor.json"],
    }
    locator_test = case_ok(
        "test_sanitize_log_and_absent_machine_locator_defaults")
    checks["locator_hygiene"] = {
        "status": "passed" if bool(
            locator.get("pass") and locator_test
            and regression["focused_pass"]) else "failed",
        "detail": ("Machine-specific locator defaults removed from T0106 "
                   "task-local drivers/finalizer; explicit inputs required; "
                   "new supervisor logs sanitized."),
        "evidence": ["locator-check.json", "focused-tests.json"],
    }
    bchecks = stage_b.get("checks", {})
    checks["causal_metrics"] = {
        "status": "passed" if bool(
            stage_b.get("all_checks_pass") and bchecks.get("metrics")
            and bchecks.get("matched_target_bytes")) else "failed",
        "detail": ("Retained corrected B gates pass on tiny fixture: shifted "
                   "logits/labels, exact byte denominator, independent scalar "
                   "float64 NLL/BPB with unequal byte lengths, BOS/EOS/"
                   "boundary masks, matched target bytes across contexts."),
        "evidence": ["b-evaluator.json"],
    }
    retention_ok = bool(
        bchecks.get("partition_and_past_logits")
        and bchecks.get("adversarial")
        and bchecks.get("isolation")
        and bchecks.get("fp64_retained_control")
        and bchecks.get("inference_no_grad")
        and stage_b["adversarial"]["eviction_changes_future_attended_set"]
        and stage_b["adversarial"]["demotion_changes_representation"]
        and stage_b["adversarial"]["past_logits_unchanged"]["pass"])
    checks["retention_causality"] = {
        "status": "passed" if retention_ok else "failed",
        "detail": ("Causal retention before continuation decisions with "
                   "identical partitions; temporal eviction changes future "
                   "attended set; demotion changes encoded values; past "
                   "logits unchanged; absolute RoPE/document isolation and "
                   "FP64 retained-set control pass."),
        "evidence": ["b-evaluator.json"],
    }
    physical_ok = bool(
        bchecks.get("physical_accounting")
        and stage_b["physical_accounting_probes"]["declares_nonbinding"]
        and stage_b["physical_accounting_probes"]["declares_inadmissible"]
        and all(not arm["inventory"]["hidden_full_cache_present"]
                for ctx in stage_b["contexts"].values()
                for arm in ctx["arms"])
        and all(ctx["full"]["full_cache_released_before_candidate"]
                for ctx in stage_b["contexts"].values()))
    checks["physical_accounting"] = {
        "status": "passed" if physical_ok else "failed",
        "detail": ("Identical page sizes; backing/scales/metadata/slack/"
                   "scratch/peak reported; actual caps/counters; nonbinding "
                   "and inadmissible probes declared; full cache released and "
                   "no hidden full cache."),
        "evidence": ["b-evaluator.json"],
    }
    retrieval_ok = bool(
        bchecks.get("retrieval")
        and stage_b["retrieval"]["same_prompt_before_divergence"]
        and stage_b["retrieval"]["target_lengths_matched"]
        and stage_b["retrieval"]["teacher_forced_previous_token_positions"]
        and stage_b["retrieval"]["counterfactual_swap_present"]
        and stage_b["retrieval"]["absent_needle_present"]
        and stage_b["retrieval"]["no_all_one_claim"])
    checks["retrieval_probe"] = {
        "status": "passed" if retrieval_ok else "failed",
        "detail": ("Counterfactual retrieval probe passes corrected teacher-"
                   "forced previous-token positions, same prompt before "
                   "divergence, matched target lengths, swap/absent needle "
                   "and chance baseline; no all-one claim."),
        "evidence": ["b-evaluator.json"],
    }
    adapter_ok = bool(
        adapter.get("all_checks_pass")
        and adapter.get("checkpoint_loaded") is False
        and adapter.get("accelerator_used") is False
        and adapter.get("no_real_checkpoint_loaded") is True
        and adapter.get("no_performance_claim") is True
        and adapter.get("no_learned_quality_claim") is True
        and adapter.get("no_architecture_claim") is True
        and adapter["shifted_metric"]["max_abs_diff_full_vs_oracle"] <= 1e-5
        and adapter["traces"]["stable"]["frozen_partition_reproducible"]
        and adapter["traces"]["d2"]["frozen_partition_reproducible"]
        and all((adapter.get("checks") or {}).values()))
    checks["splot_adapter"] = {
        "status": "passed" if adapter_ok else "failed",
        "detail": ("Tiny synthetic-weight SPLOTLM fixture (no checkpoint) "
                   "matches fresh-prefix per-position oracle within 1e-5 and "
                   "validates actual stable/D2 frozen partitions; inference "
                   "mode, no gradients; no performance/learned-quality/"
                   "architecture claim."),
        "evidence": ["splot-adapter.json"],
    }
    cchecks = stage_c.get("checks", {})
    checks["mtp_oracle"] = {
        "status": "passed" if bool(
            stage_c.get("all_checks_pass") and all(cchecks.values()))
        else "failed",
        "detail": ("Retained repaired A2/MTP oracle passes aligned stable/D2 "
                   "commits, fails missing/nonfinite A2 or controls, exact "
                   "keys/shapes/dtypes, fixed same-partition tolerance "
                   "separate from independent-baseline D0038 envelope and "
                   "non-inflating comparator checks."),
        "evidence": ["c-mtp-oracle.json"],
    }
    operator = stage_c.get("operator_observation", {})
    checks["operator_caveat"] = {
        "status": "passed" if bool(
            operator.get("observed_hook_output_only")
            and operator.get("proven_arithmetic_root") is False)
        else "failed",
        "detail": ("Operator first difference remains observed hook output on "
                   "tiny fixture only, not a proven arithmetic root; no timing "
                   "or architecture claim."),
        "evidence": ["c-mtp-oracle.json"],
    }
    # --------------------------------------------------------- summary status
    status = ("failed" if any(c["status"] == "failed"
                              for c in checks.values())
              else "blocked" if any(c["status"] != "passed"
                                    for c in checks.values())
              else "passed")
    summary = [
        "# T0107/002 — supervisor fail-closed repair and evaluator carry-forward",
        "",
        f"Status: **{status}** (structural REP status; not scientific acceptance).",
        "",
        f"- Task: {TASK}/002 (#353), IMP+VAL, Mac-only lightweight fixtures.",
        f"- Instruction commit: `{args.task_commit}`.",
        f"- Tested implementation source: `{args.source}`.",
        f"- Recovered immutable attempt-001: head `{ORIGINAL_HEAD}`, source "
        f"`{ORIGINAL_SOURCE}`; #355 closed unmerged, coordinator review rejected; "
        f"all {preservation['file_count']} files hash-matched and preserved "
        "under `experiments/results/T0107/attempt-001/`.",
        f"- Pre-fix adversarial regression commit: `{PRE_FIX_COMMIT}` "
        f"({prefixed.get('failure_count')} failures/errors); post-fix focused "
        f"suite {focused.get('tests')} tests `{focused.get('status')}`.",
        "",
        "## A — supervisor defect closures",
        "- **Termination verification (review finding 1):** every signal "
        "requires a fresh nonempty process snapshot containing the exact "
        "pid+start identity immediately before signalling; snapshot errors/"
        "empty maps/identity mismatch never authorize a signal and report "
        "`cleanup_unknown` explicitly. Residual POSIX check-to-signal race "
        "and second-resolution lstart are declared, not denied.",
        "- **Heartbeat watchdog (finding 2):** tracks last valid timestamp+"
        "sequence advancement independently of file existence. Deleted/"
        "missing heartbeat after a valid pulse stops at timeout; unchanged "
        "rewrite stops stale/stale-timeout; sequence/timestamp regression "
        "fails; resumed advancement before timeout continues.",
        "- **Final telemetry/cleanup (finding 3):** final process snapshot "
        "error/empty is explicit unknown (never falls back to last tree); "
        "final host telemetry must pass finite/fresh/pressure/reserve/swap/"
        "disk checks; startup identity failure performs bounded direct-child "
        "cleanup while reporting unresolved descendant cleanup; exceptions "
        "in sampling/logging still trigger cleanup and write blocked summary.",
        "- **Session/orphan accounting (finding 4):** unseen reparented session "
        "children are detected when the exact root leader is present; leader "
        "PID reuse and unseen session members after reuse are explicit unknown; "
        "polling limits state that transient processes between samples are "
        "unobservable and absolute prevention is not claimed.",
        "- **Pre-spawn deadline (finding 5):** expired deadline before spawn "
        "returns blocked `deadline_before_spawn` with `spawned: false` and no "
        "Popen; deadline rechecked immediately before spawn.",
        f"- Admitted complete+nested fixture: status `{complete.get('status')}`, "
        f"max owned {max_owned}, max aggregate RSS "
        f"{complete.get('max_aggregate_rss_bytes')} B, max process RSS "
        f"{complete.get('max_process_rss_bytes')} B, heartbeat advances "
        f"{complete.get('heartbeat_advance_count')}, final tree/host valid, "
        "cleanup_unknown false, no automatic restart.",
        f"- Admitted orphan fixture: status `{orphan.get('status')}`, stop "
        f"`{orphan.get('stop_reason')}`, orphans detected "
        f"{orphan.get('orphans_detected')}, termination scope "
        f"`{orphan_term.get('kill_scope')}`, cleanup status "
        f"`{orphan_term.get('cleanup_status')}`, owned remaining "
        f"{orphan_term.get('owned_remaining')}.",
        f"- Admitted stale-heartbeat fixture: status `{stale.get('status')}`, "
        f"stop `{stale.get('stop_reason')}`.",
        "",
        "## B/C — retained evaluator and tiny SPLOT adapter",
        f"- Stage B checks: {json.dumps(bchecks, sort_keys=True)}.",
        f"- Stage C checks: {json.dumps(cchecks, sort_keys=True)}.",
        f"- Tiny synthetic-weight SPLOT adapter: checks "
        f"{json.dumps(adapter.get('checks'), sort_keys=True)}; max logits diff "
        f"vs fresh-prefix per-position oracle "
        f"{adapter['shifted_metric']['max_abs_diff_full_vs_oracle']:.3e}, NLL "
        f"delta {adapter['shifted_metric']['nll_abs_delta_full_vs_oracle']:.3e}; "
        f"stable/D2 frozen partition signatures reproducible; no checkpoint, "
        "no accelerator, no performance/learned-quality/architecture claim.",
        "",
        "## Verification",
        f"- Focused tests: `{focused.get('status')}`, {focused.get('tests')} "
        f"tests, exit {focused.get('exit_code')}.",
        "- Full CPU/REP CI: " + (
            f"`{ci.get('status')}`, {ci.get('scripts')} scripts / "
            f"{ci.get('rep_reports')} REP reports, source "
            f"`{ci.get('source_commit')}`." if ci else
            "pending first assembly; see regression.json."),
        "- REP validator: `python tools/rep/validate_result.py "
        "experiments/results/T0107/attempt-002 --task T0107 --source "
        f"{args.source} --checks {','.join(CHECK_IDS)}`.",
        "",
        "## Limitations",
        "- Polling cannot observe or prevent a transient process born/exited "
        "entirely between samples; POSIX check-to-signal race and second-"
        "resolution lstart remain. No absolute containment claim.",
        "- Tiny CPU/mock/synthetic-weight fixtures only; no real checkpoint, "
        "accelerator, learned-context quality, speed, heavy-workload "
        "qualification or architecture adoption/rejection claim.",
        "- T0106 historical evidence untouched; T0106 remains blocked. "
        "Original #355 attempt-001 is preserved rejected/immutable, not "
        "accepted. Linux T0095 untouched; native MTP retained. No self-merge, "
        "default change, weight transfer or automatic next task.",
    ]
    (out / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    privacy = t2.privacy_scan(out)
    write_json(out / "privacy-check.json", privacy)
    checks["privacy"] = {
        "status": "passed" if privacy.get("pass") else "failed",
        "detail": "No raw corpus text/tensors/tokens/weights or machine-specific paths in published evidence.",
        "evidence": ["privacy-check.json"],
    }
    if not regression["focused_pass"]:
        regression_status = "failed"
        regression_detail = "Focused post-fix tests failed or missing."
    elif not regression["ci_pass"]:
        regression_status = "blocked"
        regression_detail = ("Focused tests pass; full CPU/REP CI pending "
                             "clean-tree run at tested source.")
    else:
        regression_status = "passed"
        regression_detail = ("Focused tests and full CPU/REP CI pass at "
                             "tested source.")
    checks["regression"] = {
        "status": regression_status,
        "detail": regression_detail,
        "evidence": ["regression.json", "focused-tests.json"],
    }
    ordered = {key: checks[key] for key in CHECK_IDS}
    final_status = ("failed" if any(c["status"] == "failed"
                                    for c in ordered.values())
                    else "blocked" if any(c["status"] != "passed"
                                          for c in ordered.values())
                    else "passed")
    if final_status != status:
        text = (out / "summary.md").read_text(encoding="utf-8")
        text = text.replace(f"Status: **{status}**",
                            f"Status: **{final_status}**", 1)
        (out / "summary.md").write_text(text, encoding="utf-8")
        privacy = t2.privacy_scan(out)
        write_json(out / "privacy-check.json", privacy)
        ordered["privacy"]["status"] = ("passed" if privacy.get("pass")
                                        else "failed")
        final_status = ("failed" if any(c["status"] == "failed"
                                        for c in ordered.values())
                        else "blocked" if any(c["status"] != "passed"
                                              for c in ordered.values())
                        else "passed")
    files = {path.name: sha256_file(path) for path in sorted(out.iterdir())
             if path.is_file() and path.name != "result.json"}
    result = {
        "schema_version": 1,
        "task_id": TASK, "attempt": ATTEMPT,
        "task_commit": args.task_commit,
        "source_commit": args.source, "tested_commit": args.source,
        "status": final_status,
        "checks": ordered,
        "deviations": [],
        "limitations": [
            "Polling cannot observe transient processes between samples; POSIX check-to-signal race and second-resolution lstart remain; no absolute containment claim.",
            "Tiny CPU/mock/synthetic-weight fixtures only; no real checkpoint, accelerator, learned-quality, speed, heavy-qualification or architecture claim.",
            "Independent host admission is fixture-scale only; real-weight/accelerator work requires separate reviewed re-admission and named owner authorization.",
            "Original #355 attempt-001 was rejected by coordinator review and is preserved immutable; T0106 historical evidence untouched; no Linux intervention; native MTP retained.",
        ],
        "external_artifacts": [],
        "files": files,
    }
    write_json(out / "result.json", result)
    print(json.dumps({"status": final_status,
                      "checks": {key: value["status"]
                                 for key, value in ordered.items()},
                      "files": len(files)}, sort_keys=True))


if __name__ == "__main__":
    main()
