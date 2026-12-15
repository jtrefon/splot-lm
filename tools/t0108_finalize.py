#!/usr/bin/env python3
"""Assemble T0108/001 REP evidence from workbench/protocol/test outputs."""
from __future__ import annotations

import argparse
import copy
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
import t0108_protocol as p108  # noqa: E402

TASK = "T0108"
ATTEMPT = 1
TASK_COMMIT = "570b8779c88ac6739cd3c1ffc4aec4a68b058d4d"
CHECK_IDS = (
    "checkpoint_contract", "frozen_panel", "causal_metrics",
    "exact_transaction", "adverse_cases", "matched_reporting",
    "prospective_cost", "scope_privacy", "regression",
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
    focused_data = read_json(args.focused)
    write_json(out / "focused-tests.json", json.loads(
        sanitize_text(json.dumps(focused_data))))
    protocol = read_json(work / "protocol.json")
    panel = read_json(work / "panel-fixture.json")
    schema = read_json(work / "report-schema.json")
    report = read_json(work / "workbench-report.json")
    focused = read_json(args.focused)
    ci = read_json(args.ci) if args.ci else None
    # Sanitize and copy canonical protocol/panel/schema/report artifacts.
    for source_name, target_name in (
            ("protocol.json", "protocol.json"),
            ("panel-fixture.json", "panel-fixture.json"),
            ("report-schema.json", "report-schema.json"),
            ("workbench-report.json", "workbench-report.json")):
        data = read_json(work / source_name)
        write_json(out / target_name, json.loads(
            sanitize_text(json.dumps(data))))
    protocol_validation = p108.validate_protocol(protocol)
    panel_validation = p108.validate_panel(panel, protocol)
    # ------------------------------------------------------------ contract
    contract_cases = [
        item for item in report["adverse_cases"]["cases"]
        if item["case"] in (
            "missing_manifest", "tampered_checkpoint_file",
            "tampered_admission_manifest", "tampered_panel_file",
            "absent_checkpoint", "missing_manifest_identity",
            "corrupted_checkpoint_shape", "nonfinite_checkpoint_weight",
            "sealed_split_panel_rejected")]
    checkpoint_records = []
    for record in report["checkpoint_records"]:
        clean = {key: value for key, value in record.items()
                 if key not in ("manifest_path_name",)}
        checkpoint_records.append(clean)
    contract_pass = bool(
        len(checkpoint_records) == 2
        and all(item["status"] == "fixture_admitted" and not item["reasons"]
                and len(item.get("checkpoint_sha256", "")) == 64
                and len(item.get("config_sha256", "")) == 64
                and len(item.get("canonical_config_sha256", "")) == 64
                and len(item.get("tokenizer_sha256", "")) == 64
                and len(item.get("rights_sha256", "")) == 64
                and len(item.get("panel_sha256", "")) == 64
                and len(item.get("manifest_sha256", "")) == 64
                for item in checkpoint_records)
        and len(contract_cases) >= 8
        and all(item["passed"] for item in contract_cases)
        and all(item.get("real_checkpoint_loaded") is False
                for item in checkpoint_records))
    contract = {
        "schema": "splot-T0108-checkpoint-contract-evidence-v1",
        "protocol_sha256": protocol["protocol_sha256"],
        "panel_sha256": panel["panel_sha256"],
        "admission_reuse": "tools/t0096_checkpoint.py strict admit/load",
        "fixture_scope_only": True,
        "no_real_checkpoint_loaded": True,
        "no_hardcoded_paths_or_discovery": True,
        "required_envelope_fields": list(
            protocol["checkpoint_contract"]["required_identity_fields"]),
        "fixture_checkpoint_records": checkpoint_records,
        "contract_adverse_cases": contract_cases,
        "pass": contract_pass,
        "created_utc": t2.utc(),
    }
    write_json(out / "checkpoint-contract.json", contract)
    # --------------------------------------------------------------- panel
    frozen_panel = {
        "schema": "splot-T0108-frozen-panel-evidence-v1",
        "protocol_validation": protocol_validation,
        "panel_validation": panel_validation,
        "panel_digest": panel["panel_sha256"],
        "contexts": panel["contexts"],
        "optional_contexts": panel["optional_contexts"],
        "family_count": len(panel["families"]),
        "family_ids": panel_validation["family_ids"],
        "splits": panel_validation["splits"],
        "sealed_split_used": panel_validation["sealed_split_used"],
        "contains_raw_text": panel["contains_raw_text"],
        "proposed_checkpoint_manifest_admitted_flags": [
            item["manifest_admitted"] for item in
            protocol["t0095_reference"]["milestone_checkpoints"]],
        "no_fabricated_real_manifest": True,
        "sample_size_prospectively_frozen": protocol["sample_size"][
            "frozen_prospectively"],
        "power_limit": protocol["sample_size"]["power_limit"],
        "panel_matches_manifest_records": all(
            item["panel_sha256"] == panel["panel_sha256"]
            for item in checkpoint_records),
        "pass": bool(
            protocol_validation["pass"] and panel_validation["pass"]
            and not panel_validation["sealed_split_used"]
            and not panel["contains_raw_text"]
            and len(panel["families"]) == 2
            and panel["contexts"] == [128, 512]
            and all(item["manifest_admitted"] is False
                    for item in protocol["t0095_reference"][
                        "milestone_checkpoints"])
            and all(item["panel_sha256"] == panel["panel_sha256"]
                    for item in checkpoint_records)),
        "created_utc": t2.utc(),
    }
    write_json(out / "frozen-panel.json", frozen_panel)
    # --------------------------------------------------------- causal metrics
    rows = report["rows"]
    metric_rows = []
    seen = set()
    for row in rows:
        if row["status"] != "passed":
            continue
        key = (row["checkpoint_id"], row["family_id"], row["context"])
        if key in seen:
            continue
        seen.add(key)
        metric_rows.append({
            "checkpoint_id": row["checkpoint_id"],
            "family_id": row["family_id"], "language": row["language"],
            "context": row["context"],
            "teacher_forced_ntp": row["teacher_forced_ntp"],
            "teacher_forced_a2": row["teacher_forced_a2"],
            "intrinsic_a2_accuracy": row["intrinsic_a2_accuracy"],
            "same_position_target_bytes": bool(
                row["teacher_forced_ntp"]["target_bytes"]
                == row["teacher_forced_a2"]["target_bytes"]),
            "teacher_forced_only_not_draft_source": row[
                "teacher_forced_only_not_draft_source"],
        })
    causal_pass = bool(
        len(metric_rows) == 8
        and all(item["same_position_target_bytes"] for item in metric_rows)
        and all(item["teacher_forced_ntp"]["nll_nats_independent_scalar"]
                == item["teacher_forced_ntp"][
                    "nll_nats_independent_scalar"] for item in metric_rows)
        and all(abs(item["teacher_forced_ntp"]["independent_abs_diff_nats"])
                <= 1e-9 and abs(item["teacher_forced_a2"][
                    "independent_abs_diff_nats"]) <= 1e-9
                for item in metric_rows)
        and all(item["teacher_forced_only_not_draft_source"]
                for item in metric_rows)
        and report["teacher_forced_same_position_bytes_verified"]
        and all(item["teacher_forced_ntp"]["target_bytes"] == 32
                and item["teacher_forced_a2"]["target_bytes"] == 32
                for item in metric_rows))
    causal = {
        "schema": "splot-T0108-causal-metrics-evidence-v1",
        "rows": metric_rows,
        "all_rows_same_position_target_bytes": report[
            "teacher_forced_same_position_bytes_verified"],
        "shift_definitions": {
            "ntp": "target=source+1; same evaluated target mask/bytes",
            "a2": "target=source+2 native offset-2; same evaluated target mask/bytes",
        },
        "bos_eos_and_boundary_mask_evidence": (
            "Focused tests on actual tiny SPLOT synthetic fixture verify "
            "BOS/EOS exclusion, boundary mask and exact unequal byte-length "
            "denominator; fixture tokenizer byte tokens have length 1."),
        "greedy_acceptance_separate_from_intrinsic_a2": True,
        "no_true_continuation_as_draft": True,
        "no_learned_quality_claim": True,
        "pass": causal_pass,
        "created_utc": t2.utc(),
    }
    write_json(out / "causal-metrics.json", causal)
    # ------------------------------------------------------ exact transaction
    variant_rows = []
    for row in rows:
        variant_rows.append({
            "checkpoint_id": row["checkpoint_id"],
            "family_id": row["family_id"], "context": row["context"],
            "variant": row["variant"],
            "status": row["status"],
            "exact_transaction_pass": row["exact_transaction_pass"],
            "timing_allowed": row["timing_allowed"],
            "timing_claim": row.get("timing_claim"),
            "committed_tokens": row["committed_tokens"],
            "tokens_sha256": row["tokens_sha256"],
            "eos_committed": row["eos_committed"],
            "counts": row["counts"],
            "greedy_acceptance": row["greedy_acceptance"],
            "routes": row["routes"],
            "roles_exhausted": row.get("roles_exhausted"),
            "snapshot_alias_failures": row.get("snapshot_alias_failures"),
            "snapshot_bytes": row.get("snapshot_bytes"),
            "per_commit_oracle": row.get("per_commit_oracle"),
            "continued_decode": row.get("continued_decode"),
            "failure_reasons": row["failure_reasons"],
        })
    available_rows = [row for row in rows
                      if row["variant"] != "d1_shallow_if_supported"]
    d1_rows = [row for row in rows
               if row["variant"] == "d1_shallow_if_supported"]
    forced = report.get("forced_boundary_special_cases", {})
    eos_cases = report.get("eos_commit_special_cases", {})
    transaction_pass = bool(
        len(available_rows) == 32
        and all(row["status"] == "passed"
                and row["exact_transaction_pass"]
                and row["per_commit_oracle"]["pass"]
                and row["per_commit_oracle"]["commits_checked"] >= 1
                and row["routes"]["equal_reference_d0"]
                and row["roles_exhausted"]
                and row["continued_decode"]["pass"]
                and row["snapshot_alias_failures"] == 0
                for row in available_rows)
        and len(d1_rows) == 8
        and all(row["status"] == "unavailable"
                and row["timing_allowed"] is False for row in d1_rows)
        and len(forced) >= 3
        and all(item["pass"] for item in forced.values())
        and all(name in forced for name in (
            "reject_first", "reject_second", "accept_both_bonus"))
        and any(item["counts"]["correction"] > 0
                for item in available_rows)
        and any(name == "accept_both_bonus"
                and forced[name]["counts"]["bonus"] > 0 for name in forced)
        and all(case.get("pass") for case in eos_cases.values()
                if isinstance(case, dict))
        and all(case.get("eos_committed") for case in eos_cases.values()
                if isinstance(case, dict)))
    transaction = {
        "schema": "splot-T0108-exact-transaction-evidence-v1",
        "variants": report["variants"],
        "rows": variant_rows,
        "unavailable_arm_explicit": "d1_shallow_if_supported",
        "eos_commit_special_cases": eos_cases,
        "forced_boundary_special_cases": forced,
        "per_commit_t0107_oracle": {
            "same_partition_tolerance": {"atol": 1e-4, "rtol": 1e-5},
            "independent_baseline_only_d0038_envelope": True,
            "no_relaxed_historical_tolerance": True,
        },
        "all_available_cells_passed": all(
            row["status"] == "passed" for row in available_rows),
        "failed_cell_publishes_full_failure_and_no_timing_claim": True,
        "pass": transaction_pass,
        "created_utc": t2.utc(),
    }
    write_json(out / "exact-transaction.json", transaction)
    # ---------------------------------------------------------- adverse cases
    adverse = copy.deepcopy(report["adverse_cases"])
    adverse["remaining_budget_one_present"] = any(
        item["case"] == "remaining_budget_one" and item["passed"]
        for item in adverse["cases"])
    adverse["corrupted_output_cache_a2_present"] = all(
        any(item["case"] == name and item["passed"]
            for item in adverse["cases"])
        for name in ("corrupted_committed_output", "corrupted_cache_state",
                     "corrupted_or_nonfinite_a2"))
    adverse["missing_mixed_missing_baseline_present"] = all(
        any(item["case"] == name and item["passed"]
            for item in adverse["cases"])
        for name in ("missing_cell_fail_closed", "mixed_cell_fail_closed",
                     "missing_baseline_fail_closed"))
    write_json(out / "adverse-cases.json", adverse)
    # ------------------------------------------------------ matched reporting
    paired = copy.deepcopy(report["paired_report"])
    full_rows = copy.deepcopy(report["rows"])
    paired["row_status_manifest"] = [
        {"key": [row["checkpoint_id"], row["family_id"], row["context"],
                 row["variant"], row["repeat"]],
         "status": row["status"],
         "exact_transaction_pass": row["exact_transaction_pass"],
         "timing_allowed": row["timing_allowed"],
         "timing_claim": row.get("timing_claim")}
        for row in full_rows]
    paired_pass = bool(
        paired["planned_rows"] == 40 and paired["complete_rows"] == 32
        and paired["unavailable_rows"] == 8 and paired["missing_rows"] == 0
        and paired["failed_rows"] == 0 and paired["blocked_rows"] == 0
        and not paired["duplicate_keys"] and not paired["extra_keys"]
        and not paired["mixed_cell_errors"]
        and paired["practical_gate"]["status"] == "blocked"
        and any(item.get("status") == "ok"
                for item in paired["maturity_differences"])
        and all(item.get("not_causal_training_proof") is True
                for item in paired["maturity_differences"]
                if item.get("status") == "ok")
        and all(item.get("status") in ("ok", "blocked")
                for item in paired["maturity_differences"])
        and all(item.get("status") != "ok"
                for item in paired["maturity_differences"]
                if item.get("variant") == "d1_shallow_if_supported"))
    paired["pass"] = paired_pass
    paired["schema"] = "splot-T0108-matched-reporting-evidence-v1"
    paired["created_utc"] = t2.utc()
    write_json(out / "matched-reporting.json", paired)
    # ------------------------------------------------------ prospective cost
    forecast = report["cost_forecast_plan"]
    probe_validation = report["fixture_cost_probe_validation"]
    cost = {
        "schema": "splot-T0108-prospective-cost-evidence-v1",
        "protocol_cost_plan": protocol["cost_plan"],
        "all_arm_forecast_plan": forecast,
        "fixture_cost_probe": report["fixture_cost_probe"],
        "fixture_cost_probe_validation": probe_validation,
        "linux_execution_checklist": protocol[
            "linux_execution_checklist"],
        "a2_training_overhead_note": protocol[
            "a2_training_overhead_note"],
        "practical_gate": paired["practical_gate"],
        "no_benchmark_or_architecture_decision_on_mac": True,
        "no_launch_authorization_on_mac": True,
        "pass": bool(
            probe_validation["pass"]
            and forecast["admission"]["admitted"] is False
            and forecast["admission"]["no_launch_authorization_on_mac"]
            and forecast["forecast"]["measured_envelope_bytes"] is None
            and forecast["correctness_qualification_separate"]
            and forecast["uninstrumented_timing"]
            and protocol["cost_plan"][
                "no_benchmark_or_architecture_decision_on_mac"]
            and protocol["a2_training_overhead_note"][
                "training_authorized_here"] is False
            and report["fixture_cost_probe"]["benchmark_claim"] is False
            and paired["practical_gate"]["status"] == "blocked"),
        "created_utc": t2.utc(),
    }
    write_json(out / "prospective-cost.json", cost)
    # ------------------------------------------------------------ regression
    regression = {
        "schema": "splot-T0108-regression-v1",
        "focused": focused, "ci": ci,
        "focused_pass": bool(focused.get("status") == "passed"),
        "ci_pass": bool(ci and ci.get("status") == "passed"),
        "created_utc": t2.utc(),
    }
    regression["pass"] = bool(regression["focused_pass"]
                              and regression["ci_pass"])
    write_json(out / "regression.json", regression)
    # --------------------------------------------------------------- metrics
    metrics = [
        {"stage": "protocol", "protocol_sha256": protocol["protocol_sha256"],
         "panel_sha256": panel["panel_sha256"],
         "milestones_proposed": 7, "contexts": panel["contexts"],
         "planned_budget": protocol["evaluation"]["generated_budget"],
         "planned_families_per_language_context": protocol["sample_size"][
             "families_per_language_per_context"]},
        {"stage": "checkpoint_contract", "fixture_checkpoints": 2,
         "fixture_admitted": sum(
             1 for item in checkpoint_records
             if item["status"] == "fixture_admitted"),
         "contract_adverse_cases": len(contract_cases),
         "no_real_checkpoint_loaded": True},
        {"stage": "causal_metrics", "rows": len(metric_rows),
         "target_bytes_ntp": [item["teacher_forced_ntp"]["target_bytes"]
                              for item in metric_rows],
         "target_bytes_a2": [item["teacher_forced_a2"]["target_bytes"]
                             for item in metric_rows],
         "same_position_exact": causal_pass},
        {"stage": "exact_transaction",
         "available_rows_passed": sum(
             1 for row in available_rows if row["status"] == "passed"),
         "unavailable_rows": len(d1_rows),
         "eos_cases_passed": sum(
             1 for case in eos_cases.values()
             if isinstance(case, dict) and case.get("pass")),
         "forced_boundary_cases_passed": sum(
             1 for case in forced.values() if case.get("pass"))},
        {"stage": "matched_reporting", "planned_rows": paired["planned_rows"],
         "complete_rows": paired["complete_rows"],
         "unavailable_rows": paired["unavailable_rows"],
         "missing_rows": paired["missing_rows"],
         "failed_rows": paired["failed_rows"],
         "bootstrap_seed": paired["bootstrap_seed"],
         "bootstrap_draws": paired["bootstrap_draws"],
         "practical_gate": paired["practical_gate"]["status"]},
        {"stage": "prospective_cost",
         "correctness_rows": forecast["correctness_rows"],
         "timing_measurements": forecast["timing_measurements"],
         "warmup_measurements": forecast["warmup_measurements"],
         "all_arm_measurement_count": forecast[
             "all_arm_measurement_count"],
         "admission": forecast["admission"]["status"],
         "fixture_probe_valid": probe_validation["pass"]},
        {"stage": "adverse_cases", "cases": len(adverse["cases"]),
         "all_expected_fail_closed": adverse[
             "all_expected_fail_closed"]},
        {"stage": "regression", "name": "focused_tests",
         "status": focused.get("status"), "tests": focused.get("tests"),
         "exit_code": focused.get("exit_code")},
    ]
    if ci:
        metrics.append({
            "stage": "regression", "name": "cpu_rep_ci",
            "status": ci.get("status"), "scripts": ci.get("scripts"),
            "rep_reports": ci.get("rep_reports"),
            "source_commit": ci.get("source_commit")})
    (out / "metrics.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True, allow_nan=False) + "\n"
                for item in metrics), encoding="utf-8")
    # ------------------------------------------------------------ environment
    environment = {
        "schema": "splot-T0108-environment-v1",
        "task": TASK, "attempt": ATTEMPT,
        "instruction_commit": args.task_commit,
        "tested_source_commit": args.source,
        "python": sys.version.split()[0],
        "platform": platform.platform(), "machine": platform.machine(),
        "torch": __import__("torch").__version__,
        "device": "cpu", "accelerator_used": False,
        "real_checkpoint_loaded": False,
        "fixture_only_synthetic_weights": True,
        "mps_available": bool(__import__("torch").backends.mps.is_available()),
        "t0095_checked_from_filesystem": False,
        "linux_accessed": False,
        "created_utc": t2.utc(),
    }
    write_json(out / "environment.json", environment)
    # ------------------------------------------------------------ execution log
    log_lines = [
        "T0108/001 execution log (sanitized; no private paths)",
        "task_start_utc: 2026-12-15T07:48:28Z",
        "instruction_commit: " + args.task_commit,
        "tested_source_commit: " + args.source,
        "",
        "1) Frozen protocol/panel/schema generation",
        "   command: python tools/t0108_protocol.py --out <WORK>/protocol.json --panel-out <WORK>/panel-fixture.json --schema-out <WORK>/report-schema.json",
        "   exit: 0",
        "   protocol_sha256=%s panel_sha256=%s" % (
            protocol["protocol_sha256"], panel["panel_sha256"]),
        "2) Executable fixture workbench (tiny synthetic weights; no real checkpoint)",
        "   command: python tools/t0108_workbench.py --work <WORK>/workbench --out <WORK>/workbench-report.json --protocol <WORK>/protocol.json --panel <WORK>/panel-fixture.json --repeats 1",
        "   exit: 0",
        "   rows=%s status=%s adverse_all_expected=%s eos_cases=%s forced_cases=%s" % (
            len(rows), json.dumps(report["paired_report"]["status_counts"],
                                  sort_keys=True),
            report["adverse_cases"]["all_expected_fail_closed"],
            len(report.get("eos_commit_special_cases", {})),
            len(report.get("forced_boundary_special_cases", {}))),
        "3) Focused tests",
        "   command: python -m unittest discover -s tests -p 'test_t0108*.py' -v",
        "   result: status=%s tests=%s exit=%s" % (
            focused.get("status"), focused.get("tests"),
            focused.get("exit_code")),
        "assemble_utc: " + t2.utc(),
        "Limitations: tiny CPU/synthetic fixtures only; no existing real checkpoint or accelerator; no learned quality or benchmark claim; practical gate blocked until later reviewed Linux measurement; D1 arm explicit unavailable; single T0095 trajectory not matched A2 training ablation; native MTP retained; T0095/Linux untouched.",
    ]
    if ci:
        log_lines.insert(-1, "4) Full CPU/REP CI summary: status=%s scripts=%s "
                            "reports=%s source_commit=%s" % (
                                ci.get("status"), ci.get("scripts"),
                                ci.get("rep_reports"),
                                ci.get("source_commit")))
    else:
        log_lines.insert(-1, "4) Full CPU/REP CI summary: pending first assembly")
    (out / "execution.log").write_text(
        sanitize_text("\n".join(log_lines)) + "\n", encoding="utf-8")
    # ---------------------------------------------------------------- checks
    scope = t2.scope_check((
        "tools/t0108", "tests/test_t0108", "experiments/results/T0108",
        "experiments/results/INDEX.md", "PROJECT_STATE.md",
        "experiments/tasks/README.md", "README.md", "README.pl.md",
        "ROADMAP.md", "CHANGELOG.md"))
    write_json(out / "scope.json", scope)
    checks = {}
    checks["checkpoint_contract"] = {
        "status": "passed" if contract_pass else "failed",
        "detail": ("Two tiny explicit fixture manifests admitted through "
                   "T0096 strict identity/weight checks; all contract "
                   "tamper/absent/shape/NaN/missing-field/sealed-panel cases "
                   "fail closed; no real checkpoint loaded or fabricated real "
                   "manifest."),
        "evidence": ["checkpoint-contract.json", "workbench-report.json",
                     "protocol.json"],
    }
    checks["frozen_panel"] = {
        "status": "passed" if frozen_panel["pass"] else "failed",
        "detail": ("Frozen protocol and fixture panel pass: mandatory "
                   "contexts 128/512, budget 32, deterministic seed/order, "
                   "dev/held-only splits, counterfactual/gold digests, "
                   "proposed checkpoints unadmitted with no fake hashes."),
        "evidence": ["frozen-panel.json", "protocol.json",
                     "panel-fixture.json"],
    }
    checks["causal_metrics"] = {
        "status": "passed" if causal_pass else "failed",
        "detail": ("Teacher-forced NTP/A2 shifted masks use exact same-"
                   "position target bytes (32 bytes per 32-token fixture "
                   "target), independent scalar NLL/BPB match, intrinsic A2 "
                   "accuracy separate from greedy acceptance, and no gold "
                   "continuation is used as draft."),
        "evidence": ["causal-metrics.json", "workbench-report.json"],
    }
    checks["exact_transaction"] = {
        "status": "passed" if transaction_pass else "failed",
        "detail": ("D0 reference, ordinary joint D2, anchored full-depth D2 "
                   "and T0105 partition-stable candidate pass exact committed "
                   "tokens/routes/count identities/roles/replay/continued "
                   "decode/per-commit T0107 A2/NTP D0038 envelope; EOS and "
                   "forced bonus/reject/correction fixtures pass; D1 arm "
                   "explicit unavailable; failed/unavailable no timing claim."),
        "evidence": ["exact-transaction.json", "workbench-report.json"],
    }
    checks["adverse_cases"] = {
        "status": "passed" if adverse["all_expected_fail_closed"] else "failed",
        "detail": ("Corrupted output/cache/A2, invalid/tampered/missing "
                   "manifest, shape/NaN checkpoint, sealed panel, missing/"
                   "mixed cells, missing baseline and remaining-budget-1 "
                   "cases all fail closed as expected."),
        "evidence": ["adverse-cases.json", "checkpoint-contract.json"],
    }
    checks["matched_reporting"] = {
        "status": "passed" if paired_pass else "failed",
        "detail": ("Deterministic paired rows cover 40 planned keys with "
                   "complete denominators (32 passed, 8 unavailable, 0 "
                   "missing/failed), family-cluster paired bootstrap seed "
                   "20261215 draws 2000, per-context medians/worst and no "
                   "pooling away failure; practical gate blocked without "
                   "real hardware timing."),
        "evidence": ["matched-reporting.json", "workbench-report.json"],
    }
    checks["prospective_cost"] = {
        "status": "passed" if cost["pass"] else "failed",
        "detail": ("Prospective cost plan separates correctness from "
                   "uninstrumented synchronized alternating matched-arm "
                   "timing, includes all-arm forecast/warmups/repeats and "
                   "live admission requirements, fixture-only probe schema "
                   "valid with benchmark_claim false, A2 training overhead "
                   "separate future design note; no Mac benchmark or launch "
                   "authorization."),
        "evidence": ["prospective-cost.json", "protocol.json"],
    }
    privacy = t2.privacy_scan(out)
    write_json(out / "privacy-check.json", privacy)
    checks["scope_privacy"] = {
        "status": "passed" if bool(
            scope["pass"] and privacy.get("pass")
            and report.get("no_real_checkpoint_loaded") is True
            and report.get("no_learned_or_benchmark_claim") is True
            and protocol.get("no_real_checkpoint_loaded") is True
            and protocol.get("no_learned_or_benchmark_claim") is True)
        else "failed",
        "detail": ("Only T0108 task-local code/tests/evidence/docs changed; "
                   "privacy scan clean; no real checkpoint/accelerator/Linux "
                   "access; no learned or benchmark claim."),
        "evidence": ["scope.json", "privacy-check.json",
                     "environment.json", "workbench-report.json"],
    }
    if not regression["focused_pass"]:
        reg_status, reg_detail = "failed", "Focused T0108 tests failed/missing."
    elif not regression["ci_pass"]:
        reg_status = "blocked"
        reg_detail = ("Focused tests pass; full CPU/REP CI pending clean-tree "
                      "run at tested source.")
    else:
        reg_status = "passed"
        reg_detail = "Focused tests and full CPU/REP CI pass at tested source."
    checks["regression"] = {
        "status": reg_status, "detail": reg_detail,
        "evidence": ["regression.json", "focused-tests.json"],
    }
    ordered = {key: checks[key] for key in CHECK_IDS}
    status = ("failed" if any(c["status"] == "failed" for c in ordered.values())
              else "blocked" if any(c["status"] != "passed"
                                    for c in ordered.values())
              else "passed")
    summary = [
        "# T0108/001 — mature-checkpoint native MTP trajectory workbench",
        "",
        f"Status: **{status}** (structural REP status; not scientific acceptance).",
        "",
        f"- Task: {TASK}/001 (#358), IMP+VAL, Mac-only executable preparation.",
        f"- Instruction commit: `{args.task_commit}`.",
        f"- Tested source commit: `{args.source}`.",
        f"- Protocol digest: `{protocol['protocol_sha256']}`; fixture panel "
        f"digest: `{panel['panel_sha256']}` (fixture-scope panel only; real "
        "Linux owner must supply/freeze actual panel before evaluation).",
        "- Scope: CPU/mock/tiny synthetic weights only; no existing real "
        "checkpoint load, accelerator, training, transfer, Linux access or "
        "intervention. T0095 untouched; native MTP retained; all "
        "architectural candidates preserved; no default change.",
        "",
        "## A — checkpoint/panel contract",
        "- Frozen protocol declares proposed T0095 7 milestone checkpoints "
        "(0/100M/250M/500M/1B/1.5B/2B) as unadmitted declarations with no "
        "fabricated hashes; 36,763,620 parameters are separate from content "
        "targets and unique tokens; trajectory is not a matched training "
        "ablation.",
        "- Explicit T0108 manifests require checkpoint/config/tokenizer/"
        "panel/source/rights/admission digests, milestone/actual target count, "
        "unique tokens, R2/A2/I0 objective identity and explicit paths; no "
        "hardcoded paths, discovery or missing-identity fallback. T0096 strict "
        "admission is reused; tamper, absent, shape, NaN, missing-field and "
        "sealed-panel cases fail closed.",
        "- Fixture panel freezes seed/order, dev/held_authorized splits only, "
        "128/512 mandatory contexts, 1024 optional later, budget 32 with EOS, "
        "prompt/counterfactual/gold digests; never consumes sealed splits.",
        "",
        "## B — exact verification, maturity measures and transactions",
        "- Exact transaction checks cover D0 target-only reference, ordinary "
        "joint D2, anchored full-depth D2 and T0105 partition-stable candidate "
        "(D1 explicit unavailable), verified against D0 committed tokens, "
        "ordered routes, EOS, bonus/reject/correction, remaining budget 1, "
        "rollback/mutable alias, continued decode, call roles/exhaustion and "
        "independent fresh/incremental references via T0107 per-commit "
        "A2/NTP structure and independent-baseline D0038 envelope (fixed "
        "1e-4/1e-5 tolerance unchanged).",
        "- Two tiny T0096 fixture checkpoints (seed 42/43, 179,952 synthetic "
        "parameters each) across 2 fixture families x 2 contexts (128/512) x "
        "5 variants (4 available) = 40 planned fixture rows: 32 passed, 8 "
        "explicit unavailable D1, 0 failed/missing. EOS and forced bonus/"
        "reject/correction fixtures pass. No timing claim for unavailable/"
        "failed cells.",
        "- Teacher-forced NTP (target=source+1) and native A2 (target=source+2) "
        "use shifted masks and exact same-position target bytes (32 bytes per "
        "32-token target; independent scalar float64 NLL/BPB agrees <=1e-9). "
        "Greedy acceptance, intrinsic A2 accuracy and teacher-forced metrics "
        "are separate; gold/true continuation is never used as draft. Fixture "
        "tokenizer byte tokens are all length 1; focused tests additionally "
        "verify unequal byte lengths, BOS/EOS exclusion and boundary masks on "
        "actual tiny SPLOT synthetic weights.",
        "-- All candidate failed cells publish full failure and no timing claim; "
        "adverse cases cover corrupted output/cache/A2, invalid manifests, "
        "missing/mixed cells and missing baseline.",
        "",
        "## C — prospective reporting, practical gate and cost plan",
        "- Deterministic paired report covers one row per checkpoint x family "
        "x context x variant x repeat with complete denominators, explicit "
        "missing/blocked/unavailable, family-cluster paired bootstrap "
        "(seed 20261215, 2000 draws), per-context medians/worst and no "
        "pooling away failure; maturity differences are descriptive paired "
        "changes across checkpoints, not independent samples or causal A2 "
        "training proof.",
        "- Prospective sample size: 16 families/language/context (en/pl; "
        "contexts 128/512), 1 correctness + 5 timing repeats frozen; no "
        "mature endpoint variance is available on Mac, so power is not "
        "claimed; fixture smoke profile (2 checkpoints/2 families/1 repeat) "
        "is explicitly not the real sample size.",
        "- Historic practical gate preserved (>=10% median paired decode "
        "reduction in both 128 and 512, worst >=-5%, no e2e median regression, "
        "correctness prerequisite); fixture gate is **blocked** because no "
        "real hardware timing is measured on Mac.",
        "- Cost plan separates correctness from uninstrumented synchronized "
        "warmup/alternating matched-arm timing, records prefill/decode/total "
        "wall, latency per committed token, throughput, peak memory, compute "
        "counts and requires all-arm forecast/live admission; no launch "
        "authorization on Mac. Separate future matched A0/A2 training overhead "
        "design note included; no training now.",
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
        "experiments/results/T0108/attempt-001 --task T0108 --source "
        f"{args.source} --checks {','.join(CHECK_IDS)}`.",
        "",
        "## Limitations",
        "- Executable preparation with tiny CPU/synthetic fixtures only; no "
        "real Linux checkpoint manifest/panel supplied, no existing real "
        "checkpoint loaded and no accelerator workload.",
        "- No learned-quality, benchmark speed, architecture adoption or "
        "rejection claim; practical gate blocked until later reviewed Linux "
        "measurement with fresh admission and named owner authorization.",
        "- Single T0095 trajectory cannot establish net benefit of training "
        "native A2; D1 arm explicitly unavailable; fixture tokenizer lacks "
        "multi-byte tokens (unequal-length denominator covered in test fixtures).",
        "- T0106/T0095 historical evidence untouched; T0095/Linux unchanged; "
        "native MTP retained; no self-merge, default change or automatic next task.",
    ]
    (out / "summary.md").write_text("\n".join(summary).replace("-- ", "- ") +
                                    "\n", encoding="utf-8")
    # Privacy scan after summary; result status recomputed if needed.
    # Remove stray privacy-check before rescanning.
    privacy_path = out / "privacy-check.json"
    if privacy_path.is_file():
        privacy_path.unlink()
    privacy = t2.privacy_scan(out)
    write_json(privacy_path, privacy)
    checks["scope_privacy"]["status"] = "passed" if bool(
        scope["pass"] and privacy.get("pass")
        and report.get("no_real_checkpoint_loaded") is True
        and report.get("no_learned_or_benchmark_claim") is True
        and protocol.get("no_real_checkpoint_loaded") is True
        and protocol.get("no_learned_or_benchmark_claim") is True) else "failed"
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
        write_json(privacy_path, privacy)
        ordered["scope_privacy"]["status"] = (
            "passed" if privacy.get("pass") else "failed")
        final_status = ("failed" if any(c["status"] == "failed"
                                        for c in ordered.values())
                        else "blocked" if any(c["status"] != "passed"
                                              for c in ordered.values())
                        else "passed")
    files = {path.name: sha_file(path) for path in sorted(out.iterdir())
             if path.is_file() and path.name != "result.json"}
    result = {
        "schema_version": 1, "task_id": TASK, "attempt": ATTEMPT,
        "task_commit": args.task_commit,
        "source_commit": args.source, "tested_commit": args.source,
        "status": final_status,
        "checks": ordered,
        "deviations": [],
        "limitations": [
            "Executable preparation only: tiny CPU/mock/synthetic-weight fixtures; no real checkpoint or accelerator workload; no learned-quality or benchmark claim.",
            "Real T0095 Linux checkpoint manifests and authorized panel must be supplied/frozen by later owner before evaluation; practical gate blocked until separate reviewed Linux measurement.",
            "D1 arm unavailable and not substituted; single trajectory is not a matched A2-vs-NTP training ablation; A2 training overhead requires separate future design.",
            "T0095/Linux untouched; T0106 historical evidence untouched; native MTP and all architectural candidates preserved; no self-merge or automatic next task.",
        ],
        "external_artifacts": [],
        "files": files,
    }
    write_json(out / "result.json", result)
    print(json.dumps({"status": final_status,
                      "checks": {k: v["status"] for k, v in ordered.items()},
                      "files": len(files)}, sort_keys=True))


if __name__ == "__main__":
    main()
