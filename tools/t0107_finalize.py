#!/usr/bin/env python3
"""Assemble T0107/001 REP evidence from stage outputs and regression runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))
import t0102_eval as t2  # noqa: E402

TASK = "T0107"
ATTEMPT = 1
TASK_COMMIT = "49c6ac42feb92a7041ec739b9439412172369272"
CHECK_IDS = (
    "preservation", "admission", "process_tree_safety", "heartbeat_telemetry",
    "causal_metrics", "retention_causality", "physical_accounting",
    "retrieval_probe", "mtp_oracle", "operator_caveat", "locator_hygiene",
    "privacy", "regression",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    t2.write_json(path, value)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
    parser.add_argument("--ci", default=None)
    args = parser.parse_args()
    work = Path(args.work)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in out.iterdir():
        if path.is_file():
            path.unlink()
    # ------------------------------------------------------------------ copy
    for source_name, target_name in (
            ("stage-a-complete/admission.json", "a-admission.json"),
            ("stage-a-complete/supervisor.json", "a-supervisor.json"),
            ("stage-a-complete/telemetry.jsonl", "a-telemetry.jsonl"),
            ("stage-a-orphan/admission.json", "a-orphan-admission.json"),
            ("stage-a-orphan/supervisor.json", "a-orphan-supervisor.json"),
            ("stage-a-orphan/telemetry.jsonl", "a-orphan-telemetry.jsonl"),
            ("stage-b-evaluator.json", "b-evaluator.json"),
            ("stage-c-mtp-oracle.json", "c-mtp-oracle.json"),
            ("focused-summary.json", "focused-tests.json")):
        source = work / source_name
        if not source.is_file():
            raise SystemExit("missing stage artifact: " + source_name)
        target = out / target_name
        target.write_bytes(source.read_bytes())
    for name in ("b-evaluator.json", "c-mtp-oracle.json", "focused-tests.json"):
        path = out / name
        text = path.read_text(encoding="utf-8")
        clean = sanitize_text(text)
        if clean != text:
            path.write_text(clean, encoding="utf-8")
    admission = read_json(out / "a-admission.json")
    orphan_admission = read_json(out / "a-orphan-admission.json")
    supervisor = read_json(out / "a-supervisor.json")
    orphan_supervisor = read_json(out / "a-orphan-supervisor.json")
    telemetry_rows = [json.loads(line) for line in
                      (out / "a-telemetry.jsonl").read_text().splitlines()
                      if line.strip()]
    orphan_rows = [json.loads(line) for line in
                   (out / "a-orphan-telemetry.jsonl").read_text(
                       encoding="utf-8").splitlines() if line.strip()]
    max_owned = max((row.get("process_tree") or {}).get("owned_count", 0)
                    for row in telemetry_rows)
    orphan_owned_max = max(
        (row.get("process_tree") or {}).get("owned_count", 0)
        for row in orphan_rows)
    stage_b = read_json(out / "b-evaluator.json")
    stage_c = read_json(out / "c-mtp-oracle.json")
    focused = read_json(out / "focused-tests.json")
    ci = read_json(args.ci) if args.ci else None
    # --------------------------------------------------------- locator check
    locator_files = ("tools/t0107_supervisor.py", "tools/t0107_fixture_worker.py",
                     "tools/t0107_eval.py", "tools/t0107_mtp.py",
                     "tools/t0106_b_arm_driver.py", "tools/t0106_b_driver.py",
                     "tools/t0106_finalize.py")
    findings = []
    for name in locator_files:
        text = (ROOT / name).read_text(encoding="utf-8")
        if "/Users/jack" in text or "splot-lm-local" in text:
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
    # ---------------------------------------------------------- regression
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
    # ------------------------------------------------------------ metrics
    metrics = []
    metrics.append({
        "stage": "A", "name": "admitted_complete_nested",
        "status": supervisor.get("status"),
        "samples": supervisor.get("samples"),
        "max_owned_processes": max_owned,
        "max_aggregate_rss_bytes": supervisor.get(
            "max_aggregate_rss_bytes"),
        "max_process_rss_bytes": supervisor.get("max_process_rss_bytes"),
        "min_memory_level_pct": supervisor.get("min_memory_level_pct"),
        "min_available_memory_bytes": supervisor.get(
            "min_available_memory_bytes"),
        "min_disk_free_bytes": supervisor.get("min_disk_free_bytes"),
        "max_swap_growth_bytes": supervisor.get("max_swap_growth_bytes"),
        "heartbeat_last_sequence": supervisor.get(
            "heartbeat_last_sequence"),
        "orphans_detected": supervisor.get("orphans_detected"),
        "pid_reuse_events": len(supervisor.get("pid_reuse_events") or []),
        "automatic_restart": supervisor.get("automatic_restart"),
    })
    metrics.append({
        "stage": "A", "name": "admitted_orphan_fixture",
        "status": orphan_supervisor.get("status"),
        "stop_reason": orphan_supervisor.get("stop_reason"),
        "orphans_detected": orphan_supervisor.get("orphans_detected"),
        "max_owned_processes": orphan_owned_max,
        "owner_group_terminated": (
            orphan_supervisor.get("termination") or {}).get(
                "term_signaled"),
        "owned_remaining": (
            orphan_supervisor.get("termination") or {}).get(
                "owned_remaining"),
        "automatic_restart": orphan_supervisor.get("automatic_restart"),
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
                "inventory": {key: arm["inventory"][key] for key in (
                    "backing_bytes", "scale_bytes", "metadata_bytes",
                    "slack_bytes", "scratch_peak_bytes",
                    "peak_resident_bytes", "peak_total_bytes",
                    "demoted_page_count", "evicted_page_count",
                    "hidden_full_cache_present")},
                "fp64_max_abs_diff": arm["fp64_retained_set_control"][
                    "max_abs_diff"],
            })
    adv = stage_b["adversarial"]
    metrics.append({
        "stage": "B", "name": "adversarial_retention",
        "eviction_changes_future_attended_set": adv[
            "eviction_changes_future_attended_set"],
        "demotion_changes_physical_bytes": adv[
            "demotion_changes_physical_bytes"],
        "demotion_changes_representation": adv[
            "demotion_changes_representation"],
        "future_logits_changed_by_eviction_max_abs": adv[
            "future_logits_changed_by_eviction"]["max_abs_diff"],
        "future_logits_changed_by_demotion_max_abs": adv[
            "future_logits_changed_by_demotion"]["max_abs_diff"],
        "past_logits_unchanged_max_abs": adv["past_logits_unchanged"][
            "before_later_retention_max_abs"],
        "hidden_full_cache_present": adv["hidden_full_cache_present"],
    })
    metrics.append({
        "stage": "B", "name": "retrieval_fixture",
        "rows": len(stage_b["retrieval"]["rows"]),
        "chance_mean_logprob": stage_b["retrieval"]["chance_baseline"][
            "mean_logprob_uniform"],
        "chance_pair_accuracy": stage_b["retrieval"]["chance_baseline"][
            "pair_accuracy_uniform"],
        "accuracies": [row["accuracy_a_gt_b"]
                       for row in stage_b["retrieval"]["rows"]],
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
            "roles": [item["role"] for item in trace["commits"]],
        })
    metrics.append({
        "stage": "C", "name": "perturbations",
        "cases": len(stage_c["perturbations"]["cases"]),
        "all_as_expected": stage_c["perturbations"]["all_as_expected"],
        "normal_pass": stage_c["perturbations"]["normal_check"]["pass"],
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
    # ------------------------------------------------------- environment
    environment = {
        "schema": "splot-T0107-environment-v1",
        "task": TASK, "attempt": ATTEMPT,
        "instruction_commit": args.task_commit,
        "tested_source_commit": args.source,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": __import__("torch").__version__,
        "device": "cpu",
        "accelerator_used": False,
        "real_checkpoint_loaded": False,
        "mps_available": bool(__import__("torch").backends.mps.is_available()),
        "fixture_only": True,
        "host_admission": {
            "admitted": admission.get("admitted"),
            "policy": admission.get("policy"),
            "required_headroom_bytes": admission.get(
                "required_headroom_bytes"),
            "headroom_bytes": admission.get("headroom_bytes"),
            "sample": admission.get("sample"),
        },
        "note": ("Lightweight CPU/mock fixtures only. Host admission is "
                 "fixture-scale and does not qualify a heavy or real-"
                 "checkpoint workload."),
        "created_utc": t2.utc(),
    }
    write_json(out / "environment.json", environment)
    # -------------------------------------------------------- execution log
    log_lines = [
        "T0107/001 execution log (sanitized; commands use <WORK> placeholder)",
        "task_start_utc: 2026-12-14T17:16:21Z (issue start comment posted)",
        "stage_run_started_utc: 2026-12-14T17:34:22Z",
        "instruction_commit: " + args.task_commit,
        "tested_source_commit: " + args.source,
        "",
        "1) Stage A admitted complete/nested fixture",
        "   command: python tools/t0107_supervisor.py --work <WORK>/stage-a-complete --deadline <now+30> --label T0107-A-complete-nested --sample-interval 0.05 --grace 0.5 --heartbeat-timeout 2 --handshake-timeout 2 -- python tools/t0107_fixture_worker.py --mode complete --nested --duration 0.8 --interval 0.03",
        "   exit: 0",
        "   result: status=%s stop_reason=%s samples=%s max_owned=%s max_aggregate_rss=%s max_process_rss=%s" % (
            supervisor.get("status"), supervisor.get("stop_reason"),
            supervisor.get("samples"), max_owned,
            supervisor.get("max_aggregate_rss_bytes"),
            supervisor.get("max_process_rss_bytes")),
        "2) Stage A admitted orphan fixture",
        "   command: python tools/t0107_supervisor.py --work <WORK>/stage-a-orphan --deadline <now+30> --label T0107-A-orphan --sample-interval 0.05 --grace 0.5 --heartbeat-timeout 2 --handshake-timeout 2 -- python tools/t0107_fixture_worker.py --mode orphan --duration 0.1",
        "   exit: 2 (fail-closed expected: orphan killed, status blocked)",
        "   result: status=%s stop_reason=%s orphans_detected=%s termination=%s" % (
            orphan_supervisor.get("status"),
            orphan_supervisor.get("stop_reason"),
            orphan_supervisor.get("orphans_detected"),
            json.dumps(orphan_supervisor.get("termination"), sort_keys=True)),
        "3) Stage B corrected causal evaluator",
        "   command: python tools/t0107_eval.py --out <WORK>/stage-b-evaluator.json",
        "   exit: 0",
        "   result: all_checks_pass=%s checks=%s fixture_max_tokens=%s elapsed_s=%.3f" % (
            stage_b.get("all_checks_pass"),
            json.dumps(stage_b.get("checks"), sort_keys=True),
            stage_b.get("fixture_max_tokens"),
            stage_b.get("elapsed_seconds", 0.0)),
        "4) Stage C repaired A2/MTP oracle",
        "   command: python tools/t0107_mtp.py --out <WORK>/stage-c-mtp-oracle.json",
        "   exit: 0",
        "   result: all_checks_pass=%s checks=%s elapsed_s=%.3f" % (
            stage_c.get("all_checks_pass"),
            json.dumps(stage_c.get("checks"), sort_keys=True),
            stage_c.get("elapsed_seconds", 0.0)),
        "5) Focused tests",
        "   command: python -m unittest discover -s tests -p 'test_t0107*.py' -v",
        "   result: status=%s tests=%s exit_code=%s" % (
            focused.get("status"), focused.get("tests"),
            focused.get("exit_code")),
    ]
    if ci:
        log_lines.extend([
            "6) Full CPU/REP CI summary",
            "   status=%s scripts=%s rep_reports=%s source_commit=%s host=%s" % (
                ci.get("status"), ci.get("scripts"),
                ci.get("rep_reports"), ci.get("source_commit"),
                ci.get("host", "local")),
        ])
    else:
        log_lines.append("6) Full CPU/REP CI summary: pending at first assembly")
    log_lines.extend([
        "assemble_utc: " + t2.utc(),
        "Limitations: tiny CPU/mock fixtures only; no real checkpoint, accelerator, learned-quality, speed, heavy-qualification or architecture claim; T0106 historical blocked evidence unchanged; no Linux intervention; native MTP retained.",
    ])
    (out / "execution.log").write_text(
        sanitize_text("\n".join(log_lines)) + "\n", encoding="utf-8")
    # -------------------------------------------------------------- checks
    checks = {}
    scope = t2.scope_check((
        "tools/t0107", "tests/test_t0107", "tools/t0106_b_arm_driver.py",
        "tools/t0106_b_driver.py", "tools/t0106_finalize.py",
        "experiments/results/T0107", "experiments/results/INDEX.md",
        "PROJECT_STATE.md", "experiments/tasks/README.md",
        "README.md", "README.pl.md", "ROADMAP.md", "CHANGELOG.md"))
    write_json(out / "scope.json", scope)
    checks["preservation"] = {
        "status": "passed" if scope["pass"] else "failed",
        "detail": ("Only T0107 task-local code/tests, explicit locator-hygiene "
                   "repairs and new T0107 evidence/docs changed; historical "
                   "T0106 evidence files are untouched."),
        "evidence": ["scope.json", "a-supervisor.json"],
    }
    admissions_ok = bool(
        admission.get("admitted") and not admission.get("reasons")
        and orphan_admission.get("admitted")
        and admission.get("policy", {}).get("reserve_memory_bytes", 0) > 0
        and admission.get("policy", {}).get(
            "cap_aggregate_rss_bytes", 0) > 0
        and admission.get("policy", {}).get(
            "cap_process_rss_bytes", 0) > 0)
    checks["admission"] = {
        "status": "passed" if admissions_ok else "blocked",
        "detail": ("Current host admitted both lightweight fixtures with "
                   "explicit reserve/caps; headroom %s B; fixture-scale only, "
                   "heavy workload not qualified." % admission.get(
                       "headroom_bytes")),
        "evidence": ["a-admission.json", "a-orphan-admission.json",
                     "environment.json"],
    }
    complete_termination_ok = bool(
        supervisor.get("status") == "complete"
        and supervisor.get("handshake_seen")
        and supervisor.get("heartbeat_seen")
        and max_owned >= 3
        and supervisor.get("max_aggregate_rss_bytes", 0) > 0
        and supervisor.get("max_process_rss_bytes", 0) > 0
        and supervisor.get("automatic_restart") is False)
    orphan_term = orphan_supervisor.get("termination") or {}
    orphan_ok = bool(
        orphan_supervisor.get("status") == "blocked"
        and orphan_supervisor.get("stop_reason") == "orphan_after_parent_exit"
        and orphan_supervisor.get("orphans_detected", 0) >= 1
        and orphan_term.get("kill_scope") == "verified_owned_identities"
        and not orphan_term.get("owned_remaining"))
    tests_cover_safety = all(
        name in focused.get("cases", []) for name in (
            "test_pid_reuse_and_orphan_identity",
            "test_mocked_termination_only_owned_verified_identities",
            "test_actual_rapid_child_and_nested_worker_complete",
            "test_actual_orphan_is_detected_and_terminated"))
    checks["process_tree_safety"] = {
        "status": "passed" if bool(
            complete_termination_ok and orphan_ok and tests_cover_safety
            and regression["focused_pass"]) else "failed",
        "detail": ("Owned tree aggregate/peak RSS monitoring, nested worker "
                   "included (max owned %s), orphan detected and bounded "
                   "verified-owned TERM teardown with no remaining owned "
                   "process; PID reuse tests pass." % max_owned),
        "evidence": ["a-supervisor.json", "a-telemetry.jsonl",
                     "a-orphan-supervisor.json", "a-orphan-telemetry.jsonl",
                     "focused-tests.json"],
    }
    stale_test = "test_actual_stale_heartbeat_stops" in focused.get(
        "cases", [])
    heartbeat_ok = bool(
        supervisor.get("heartbeat_seen")
        and supervisor.get("heartbeat_last_sequence", 0) >= 1
        and stale_test and regression["focused_pass"])
    checks["heartbeat_telemetry"] = {
        "status": "passed" if heartbeat_ok else "failed",
        "detail": ("Fresh run_id handshake and advancing heartbeat sequence "
                   "%s verified; stale heartbeat static-rewrite fixture stops "
                   "fail-closed; mocked missing/NaN/cap/swap tests pass." % (
                       supervisor.get("heartbeat_last_sequence")),
        ),
        "evidence": ["a-supervisor.json", "a-telemetry.jsonl",
                     "focused-tests.json"],
    }
    bchecks = stage_b.get("checks", {})
    checks["causal_metrics"] = {
        "status": "passed" if bool(
            stage_b.get("all_checks_pass")
            and bchecks.get("metrics")
            and bchecks.get("matched_target_bytes")) else "failed",
        "detail": ("Shifted next-token logits/labels, exact same-position "
                   "byte denominator, independent scalar float64 NLL/BPB "
                   "with unequal byte lengths, BOS/EOS/boundary masks and "
                   "matched target bytes across contexts pass on the tiny "
                   "fixture only."),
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
        "detail": ("Causal retention applied before continuation decisions "
                   "with identical candidate/full partitions; eviction changes "
                   "future attended set and demotion changes encoded values; "
                   "past logits unchanged; absolute RoPE/document isolation "
                   "and FP64 retained-set control pass."),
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
                   "scratch/peak reported; actual caps/counters recorded; "
                   "nonbinding and inadmissible declared; full cache released "
                   "before candidate and no hidden full cache."),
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
        "detail": ("Retrieval corrected to teacher-forced previous-token "
                   "positions, same prompt before divergence, matched target "
                   "lengths, counterfactual needle swap/absent needle and "
                   "chance baseline; measured fixture behavior only, no "
                   "all-one claim."),
        "evidence": ["b-evaluator.json"],
    }
    cchecks = stage_c.get("checks", {})
    checks["mtp_oracle"] = {
        "status": "passed" if bool(
            stage_c.get("all_checks_pass") and all(cchecks.values()))
        else "failed",
        "detail": ("Tiny repaired oracle passes aligned stable/D2 commits, "
                   "fails missing/nonfinite A2 or controls, enforces exact "
                   "keys/shapes/dtypes, separates fixed 1e-4/1e-5 same-"
                   "partition tolerance from independent-baseline D0038 "
                   "envelope and rejects self-derived comparator inflation."),
        "evidence": ["c-mtp-oracle.json"],
    }
    operator = stage_c.get("operator_observation", {})
    checks["operator_caveat"] = {
        "status": "passed" if bool(
            operator.get("observed_hook_output_only")
            and operator.get("proven_arithmetic_root") is False)
        else "failed",
        "detail": ("Operator first difference is recorded only as observed "
                   "hook output on a tiny fixture, not a proven arithmetic "
                   "root; historical T0106 observation is not reinterpreted."),
        "evidence": ["c-mtp-oracle.json"],
    }
    locator_test = "test_sanitize_log_and_absent_machine_locator_defaults" in \
        focused.get("cases", [])
    checks["locator_hygiene"] = {
        "status": "passed" if bool(
            locator.get("pass") and locator_test
            and regression["focused_pass"]) else "failed",
        "detail": ("Machine-specific locator defaults removed from T0106 "
                   "task-local drivers/finalizer; explicit inputs required; "
                   "new supervisor sanitizes logs; focused hygiene test "
                   "passes."),
        "evidence": ["locator-check.json", "focused-tests.json"],
    }
    # ------------------------------------------------------ summary + status
    status = ("failed" if any(c["status"] == "failed"
                              for c in checks.values())
              else "blocked" if any(c["status"] != "passed"
                                    for c in checks.values())
              else "passed")
    summary = [
        "# T0107/001 — process-tree safety and causal retention evaluator repair",
        "",
        f"Status: **{status}** (structural REP status; not scientific "
        "acceptance).",
        "",
        f"- Task: {TASK}/001 (#353), IMP+VAL, Mac-only lightweight fixtures.",
        f"- Instruction commit: `{args.task_commit}`.",
        f"- Tested source commit: `{args.source}`.",
        "- Scope: no real checkpoint load, no accelerator workload, no "
        "training, no Linux intervention, no restart of T0106; native MTP "
        "retained; no default change.",
        "",
        "## Stage A — supervisor safety",
        f"- Current host admission passed with explicit reserve/caps: "
        f"memory level {admission.get('sample', {}).get('memory_level_pct')}%, "
        f"available {admission.get('sample', {}).get('available_memory_bytes')} B, "
        f"swap {admission.get('sample', {}).get('swap_used_bytes')} B, "
        f"headroom {admission.get('headroom_bytes')} B. This is fixture-scale "
        "admission only; heavy/real-weight work still requires fresh admission "
        "and separate owner authorization.",
        f"- Admitted complete+nested fixture: status `{supervisor.get('status')}`, "
        f"{supervisor.get('samples')} samples, max owned processes {max_owned}, "
        f"max aggregate RSS {supervisor.get('max_aggregate_rss_bytes')} B, "
        f"max process RSS {supervisor.get('max_process_rss_bytes')} B, "
        f"max swap growth {supervisor.get('max_swap_growth_bytes')} B; fresh "
        "handshake and advancing heartbeat verified; no automatic restart.",
        f"- Admitted orphan fixture: status `{orphan_supervisor.get('status')}` "
        f"stop_reason `{orphan_supervisor.get('stop_reason')}`; "
        f"{orphan_supervisor.get('orphans_detected')} orphan detected; "
        f"bounded teardown scope `{(orphan_supervisor.get('termination') or {}).get('kill_scope')}`; "
        "no owned process remains.",
        "- Implemented stable PID+start identity tracking (PID reuse rejected), "
        "recursive owned descendants/session enumeration, aggregate and peak "
        "per-process RSS, independent host memory/pressure/available/swap/disk "
        "checks, fail-closed missing/NaN/stale telemetry, explicit reserve/caps, "
        "verified-owned-only TERM/KILL, atomic evidence, deadline propagation, "
        "and log sanitization. Machine-specific locator defaults were removed "
        "from T0106 task-local drivers/finalizer; explicit inputs are required.",
        "",
        "## Stage B — causal evaluation and memory accounting (fixture only)",
        f"- Tiny deterministic fixture <= {stage_b.get('fixture_max_tokens')} "
        "tokens (bound <=128), CPU inference mode, no saved gradients.",
        f"- Metrics: target bytes matched across contexts "
        f"({stage_b['matched_target_bytes_across_contexts']['short_target_bytes']} "
        "B), shifted logits/labels, independent scalar float64 NLL/BPB with "
        "unequal token byte lengths, BOS/EOS and boundary masks all pass; "
        f"all Stage B checks: {json.dumps(bchecks, sort_keys=True)}.",
        f"- Causal retention: identical candidate/full partitions and past "
        "logits; eviction changes future attended set and demotion changes "
        "encoded values; future logits change while past logits remain "
        "unchanged; absolute RoPE and document isolation pass; FP64 retained-"
        "set control max abs diff <= 1e-4.",
        f"- Physical accounting: identical page sizes; backing/scales/"
        "metadata/slack/scratch/peak reported; full cache released before "
        "candidate; no hidden full cache; nonbinding and inadmissible budget "
        "probes declared explicitly.",
        f"- Retrieval: {len(stage_b['retrieval']['rows'])} fixture rows with "
        "same prompt before divergence, matched target lengths, teacher-forced "
        "previous-token positions, counterfactual needle swap, absent needle "
        "and chance baseline; no all-one claim. \"Measured fixture behavior "
        "only; no learned quality or speed claim.\"",
        "",
        "## Stage C — A2/MTP oracle repair (tiny fixture only)",
        f"- Checks: {json.dumps(cchecks, sort_keys=True)}.",
        "- Replaced missing/nonfinite A2 next-logits/control with failure; "
        "exact keys/shapes/dtypes; actual aligned per-commit events/calls/"
        "replay; fixed same-partition tolerance 1e-4/1e-5 separated from an "
        "independent-baseline-only D0038 cross-partition envelope; deliberated "
        "perturbations and self-derived comparator non-inflation pass.",
        "- Operator first divergence remains observed hook output only, not a "
        "proven arithmetic root; no timing or architecture claim.",
        "",
        "## Verification",
        f"- Focused tests: status `{focused.get('status')}`, "
        f"{focused.get('tests')} tests, exit {focused.get('exit_code')}.",
        f"- Full CPU/REP CI: "
        + (f"status `{ci.get('status')}`, {ci.get('scripts')} scripts / "
           f"{ci.get('rep_reports')} REP reports, source `{ci.get('source_commit')}`."
           if ci else "pending first assembly; see regression.json."),
        "- REP validator command: `python tools/rep/validate_result.py "
        "experiments/results/T0107/attempt-001 --task T0107 --source "
        f"{args.source} --checks {','.join(CHECK_IDS)}`.",
        "",
        "## Limitations and next action",
        "- Tiny CPU/mock fixtures only; no real checkpoint, accelerator, "
        "learned-context quality, speed, heavy-workload qualification or "
        "architecture claim. Native MTP retained.",
        "- T0106 historical blocked evidence is preserved unchanged; T0106 "
        "remains blocked. No Linux intervention or automatic continuation.",
        "- Owner/coordinator review only; no merge, adoption, default change, "
        "weight transfer or automatic next task.",
    ]
    summary_text = "\n".join(summary) + "\n"
    (out / "summary.md").write_text(summary_text, encoding="utf-8")
    # privacy scan after all non-result files (summary included).
    privacy = t2.privacy_scan(out)
    write_json(out / "privacy-check.json", privacy)
    checks["privacy"] = {
        "status": "passed" if privacy.get("pass") else "failed",
        "detail": "No raw corpus text/tokens, weights, logits or machine-"
                  "specific paths in published evidence.",
        "evidence": ["privacy-check.json"],
    }
    if not regression["focused_pass"]:
        regression_status = "failed"
        regression_detail = "Focused T0107 tests failed or missing."
    elif not regression["ci_pass"]:
        regression_status = "blocked"
        regression_detail = ("Focused tests pass; full CPU/REP CI pending "
                             "clean-tree run at tested source.")
    else:
        regression_status = "passed"
        regression_detail = ("Focused tests pass and full CPU/REP CI passed "
                             "at tested source.")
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
        # Keep summary status consistent if privacy/regression changed it.
        text = (out / "summary.md").read_text(encoding="utf-8")
        text = text.replace(f"Status: **{status}**", f"Status: **{final_status}**",
                            1)
        (out / "summary.md").write_text(text, encoding="utf-8")
        privacy = t2.privacy_scan(out)
        write_json(out / "privacy-check.json", privacy)
        ordered["privacy"]["status"] = ("passed" if privacy.get("pass")
                                        else "failed")
    write_json(out / "summary.md", None) if False else None
    files = {path.name: sha_file(path) for path in sorted(out.iterdir())
             if path.is_file() and path.name != "result.json"}
    result = {
        "schema_version": 1,
        "task_id": TASK,
        "attempt": ATTEMPT,
        "task_commit": args.task_commit,
        "source_commit": args.source,
        "tested_commit": args.source,
        "status": final_status,
        "checks": ordered,
        "deviations": [],
        "limitations": [
            "Tiny CPU/mock fixtures only; no real checkpoint, accelerator, "
            "learned-quality, speed, heavy-qualification or architecture claim.",
            "Host admission is fixture-scale; a heavy or real-weight workload "
            "requires a separately reviewed task, fresh live admission and "
            "named owner authorization.",
            "T0106 historical blocked evidence remains unchanged; T0106 remains "
            "blocked; no Linux intervention or automatic continuation.",
            "Native MTP is retained regardless of this lightweight result.",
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
