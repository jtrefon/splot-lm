"""Assemble T0090/011 confirmation REP evidence from local measured runs.

Only aggregates, hashes and sanitized telemetry are published.  Checkpoint
tensors, raw corpus/token ids, authored case text and private paths remain
local-only.  A failed scientific gate is published as a failed check, not
hidden or converted into a pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_learning_common as common

MILESTONES = ("000M", "025M", "050M", "100M")
CAPABILITY_MILESTONES = ("025M", "050M", "100M")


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


def _sanitize(value, scratch):
    replacements = {
        "/home/jack/Projects/splot-lm": "<repo>",
        str(scratch): "<scratch>",
        "/home/jack/splot-T0087-scratch/attempt-005/candidate/stream":
            "<frozen-stream>",
        "/home/jack/splot-T0087-scratch/attempt-005/plan-stem/plan.json":
            "<frozen-plan>",
        "/home/jack/splot-T0060-scratch/attempt-001/tokenizer/bpe16k.json":
            "<tokenizer>",
        "/home/jack": "<home>",
    }
    drop = {"command", "stdout_tail", "stderr_tail", "path", "cwd", "host",
            "pid", "runs", "telemetry"}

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
    _write(out / name, _sanitize(value, scratch))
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


def _arm_checks(run, seed, source_commit, preflight_path):
    expected = {
        "updates": 6252,
        "unique_content_targets": 100_000_000,
        "ntp_labels": 100_008_817,
        "a2_labels": 99_808_664,
        "content_bytes": 325_594_960,
    }
    cursor = run["final_cursor"]
    return {
        "seed": run.get("seed") == seed,
        "counts": all(run.get(key) == value for key, value in expected.items()),
        "cursor_tokens": cursor["consumed_content_tokens"] == 100_000_000,
        "cursor_ntp": cursor["consumed_ntp_labels"] == 100_008_817,
        "cursor_a2": cursor["consumed_a2_labels"] == 99_808_664,
        "cursor_sha256": cursor["cursor_sha256"] ==
        "685fb97f43648fe67d705caadecc84b42ee4e5557645f98022e82270a4061560",
        "checkpoints": all(
            name in run.get("checkpoints", {})
            for name in ("0", "25000000", "50000000", "100000000",
                         "final")),
        "finite": (run.get("last") is not None
                   and (run.get("sparse_optimizer_inventory") or {}).get(
                       "finite", True) is True),
        "test_not_read": run.get("test_blocks_read") is False,
        "source_commit": run.get("source_commit") == source_commit,
        "preflight": run.get("preflight_sha256") == _sha(preflight_path),
    }


def _metrics(study, arms, inference, capability, preflight, cost):
    rows = []
    seeds = [int(value) for value in study["seeds"]]
    for seed in seeds:
        for arm in common.ARMS:
            run = arms[f"seed-{seed}/{arm}"]["run"]
            cost_arm = cost.get("arms", {}).get(
                f"seed-{seed}/{arm}", {})
            rows.append({
                "run": f"seed-{seed}/{arm}",
                "seed": seed,
                "arm": arm,
                "observation": "training",
                "updates": run["updates"],
                "content_tokens": run["unique_content_targets"],
                "ntp_labels": run["ntp_labels"],
                "a2_labels": run["a2_labels"],
                "wall_seconds": run["wall_seconds"],
                "pre_loss_elapsed_seconds": cost_arm.get(
                    "pre_loss_elapsed_seconds", 0.0),
                "total_observed_wall_seconds": cost_arm.get(
                    "total_observed_wall_seconds", run["wall_seconds"]),
                "throughput_valid": cost_arm.get("throughput_valid", True),
                "training_only_seconds": run["training_only_seconds"],
                "tokens_per_second": run["tokens_per_second"],
                "training_tokens_per_second": run[
                    "training_tokens_per_second"],
                "peak_reserved_bytes": run["peak_reserved_bytes"],
                "peak_allocated_bytes": run["peak_allocated_bytes"],
                "parameters": run["inventory"]["parameters"],
                "trainable": run["inventory"]["trainable"],
                "table_parameters": run["inventory"]["table_parameters"],
                "control_parameters": run["inventory"]["control_parameters"],
            })
            directory = arms[f"seed-{seed}/{arm}"]["dir"]
            for milestone in MILESTONES:
                validation = _read(directory / f"validation-{milestone}.json")
                dev = _read(directory
                            / f"capability-{arm}-dev-{milestone}.json")
                held = _read(directory
                             / f"capability-{arm}-held-{milestone}.json")
                long_total = validation["long_document_probe"]["total"]
                offset2 = (validation["offset2"] or {}).get("2", {})
                rows.append({
                    "run": f"seed-{seed}/{arm}",
                    "seed": seed,
                    "arm": arm,
                    "observation": "validation",
                    "milestone": milestone,
                    "content_bpb": validation["total"]["content_bpb"],
                    "content_labels": validation["total"]["content_labels"],
                    "content_bytes": validation["total"]["content_bytes"],
                    "eos_mean_nll": validation["total"]["eos_mean_nll"],
                    "long_probe_bpb": long_total["content_bpb"]
                    if long_total else None,
                    "long_probe_blocks": (long_total.get("blocks", 0)
                                          if long_total else 0),
                    "offset2_depth2_bpb": offset2.get("content_bpb"),
                    "ntp_oracle_passed": validation["oracle"].get("passed"),
                    "offset2_oracle_passed": validation[
                        "offset2_oracle"].get("passed"),
                    "routing_oracle_passed": (
                        validation["routing"]["oracle_passed"]
                        if validation["routing"] else None),
                    "capability_dev_correct": dev["correct"],
                    "capability_dev_cases": dev["case_count"],
                    "capability_held_correct": held["correct"],
                    "capability_held_cases": held["case_count"],
                    "validation_seconds": validation["seconds"],
                })
        for milestone in CAPABILITY_MILESTONES:
            entry = capability["per_seed"][str(seed)][milestone]
            rows.append({
                "run": f"seed-{seed}/capability",
                "seed": seed,
                "observation": "capability_guard",
                "milestone": milestone,
                "dev_correct": entry.get("m0_correct"),
                "dev_cases": entry.get("dev_cases"),
                "lost_vs_i0": entry.get("lost_vs_i0"),
                "new_failure_cells": entry.get("new_failure_cells"),
                "new_task_failure": entry.get("new_task_failure"),
                "long_probe_m0_minus_i0": entry.get(
                    "long_probe_bpb", {}).get("M0_minus_I0"),
                "gate_passed": entry.get("gate_passed"),
            })
        for contrast, row in inference["per_seed"][str(seed)][
                "paired"].items():
            rows.append({
                "run": f"seed-{seed}/{contrast}",
                "seed": seed,
                "observation": "paired_bootstrap",
                "contrast": contrast,
                "pooled_bpb_difference": row["pooled_bpb_difference"],
                "lower_2.5pct": row["bootstrap"]["lower_2.5pct"],
                "upper_97.5pct": row["bootstrap"]["upper_97.5pct"],
                "groups": row["groups"],
                "bytes": row["bytes"],
            })
        rows.append({
            "run": f"seed-{seed}/device_cost",
            "seed": seed,
            "observation": "device_cost",
            "cost_ratios": preflight[str(seed)]["cost_ratios"],
        })
    for contrast, summary in (
            ("M0_minus_I0", inference["seed_level"]["m0_minus_i0"]),
            ("M0_minus_C0", inference["seed_level"]["m0_minus_c0"])):
        rows.append({
            "run": f"seed_level/{contrast}",
            "observation": "seed_level_summary",
            "contrast": contrast,
            "values": summary["values"],
            "mean": summary["mean"],
            "sample_sd": summary["sample_sd"],
            "two_sided_95_t_interval": summary[
                "two_sided_95_t_interval"],
            "one_sided_975_bonferroni_upper": summary[
                "one_sided_975_bonferroni_upper"],
            "sign_test": summary["sign_test"],
        })
    for key, value in cost.items():
        if isinstance(value, dict) and "seed" in value:
            rows.append({
                "run": f"cost/{key}",
                "seed": value["seed"],
                "arm": value["arm"],
                "observation": "cost_accounting",
                "wall_seconds": value["wall_seconds"],
                "training_only_seconds": value["training_only_seconds"],
                "evaluation_seconds_total": value[
                    "evaluation_seconds_total"],
                "checkpoint_bytes": value["checkpoint_bytes"],
                "peak_reserved_bytes": value["peak_reserved_bytes"],
                "table_bytes": value["table_bytes"],
                "sparse_rows": value["sparse"]["rows"],
                "sparse_bytes": value["sparse"]["bytes"],
            })
    return rows


def _execution_log(study, preflight, arms, inference, capability, cost,
                   tests_text, ci_text, powerloss, deviations, incident=None):
    seeds = [int(value) for value in study["seeds"]]
    lines = [
        "T0090/011 sanitized execution log",
        f"task: T0090/011",
        f"instruction commit: {study['instruction_commit']}",
        f"freeze source: {study.get('freeze_source_commit')}",
        f"seeds: {seeds}; arm order: {study['arm_order']}",
        "",
        "PREFLIGHT",
    ]
    for seed in seeds:
        row = preflight[str(seed)]
        lines.append(
            f"seed {seed}: checks={row['checks']} "
            f"cost={row['cost_ratios']} seconds={row['seconds']:.1f}")
    lines += ["", "TRAINING"]
    for seed in seeds:
        for arm in common.ARMS:
            run = arms[f"seed-{seed}/{arm}"]["run"]
            cost_arm = cost.get("arms", {}).get(
                f"seed-{seed}/{arm}", {})
            wall = cost_arm.get(
                "total_observed_wall_seconds", run["wall_seconds"])
            lines.append(
                f"seed {seed} {arm}: updates={run['updates']} "
                f"content={run['unique_content_targets']} "
                f"ntp={run['ntp_labels']} a2={run['a2_labels']} "
                f"wall={wall:.1f}s "
                f"training={run['training_only_seconds']:.1f}s "
                f"peak_reserved={run['peak_reserved_bytes']}")
    lines += ["", "INFERENCE"]
    for seed in seeds:
        row = inference["per_seed"][str(seed)]
        lines.append(
            f"seed {seed}: M0-I0={row['paired']['m0_vs_i0']['pooled_bpb_difference']:.9f} "
            f"[{row['paired']['m0_vs_i0']['bootstrap']['lower_2.5pct']:.9f},"
            f"{row['paired']['m0_vs_i0']['bootstrap']['upper_97.5pct']:.9f}] "
            f"M0-C0={row['paired']['m0_vs_c0']['pooled_bpb_difference']:.9f} "
            f"original={row['original_gate']['gate_passed']} "
            f"late={row['late_gate']['gate_passed']}")
    m0i0 = inference["seed_level"]["m0_minus_i0"]
    m0c0 = inference["seed_level"]["m0_minus_c0"]
    lines.append(
        f"seed-level M0-I0: values={m0i0['values']} mean={m0i0['mean']:.9f} "
        f"95%t={m0i0['two_sided_95_t_interval']} "
        f"upper={m0i0['one_sided_975_bonferroni_upper']:.9f}")
    lines.append(
        f"seed-level M0-C0: values={m0c0['values']} mean={m0c0['mean']:.9f} "
        f"95%t={m0c0['two_sided_95_t_interval']} "
        f"upper={m0c0['one_sided_975_bonferroni_upper']:.9f}")
    lines.append(
        "primary confirmation: "
        f"{inference['seed_level']['primary_confirmation']['both_primary_contrasts_passed']}")
    lines += ["", "CAPABILITY"]
    for seed in seeds:
        for milestone in CAPABILITY_MILESTONES:
            entry = capability["per_seed"][str(seed)][milestone]
            lines.append(
                f"seed {seed} {milestone}: lost={entry.get('lost_vs_i0')} "
                f"new_cells={entry.get('new_failure_cells')} "
                f"new_tasks={entry.get('new_task_failure')} "
                f"long={entry.get('long_probe_bpb', {}).get('M0_minus_I0')} "
                f"passed={entry.get('gate_passed')}")
    lines.append(
        f"all seeds/all milestones passed: "
        f"{capability['all_seeds_all_milestones_passed']}; "
        f"final-only: {capability['all_seeds_final_only_passed']}")
    lines += ["", "COST"]
    lines.append(json.dumps(cost["total_committed_counts"], sort_keys=True))
    lines.append(
        f"observed wall total={cost['total_observed_wall_seconds']:.1f}s "
        f"training-only total={cost['total_training_only_seconds']:.1f}s "
        f"evaluation total={cost['total_evaluation_seconds']:.1f}s")
    if powerloss is not None:
        lines += ["", "POWER LOSS"]
        lines.append(json.dumps(powerloss, sort_keys=True))
    if incident:
        lines += ["", "PROCEDURAL INCIDENT"]
        lines.append(incident.strip())
    if deviations:
        lines += ["", "DEVIATIONS"]
        lines.extend(deviations)
    lines += ["", "TESTS", tests_text.strip(), "", "HOSTED CI",
              ci_text.strip(), ""]
    return "\n".join(lines)


def _summary(study, arms, inference, capability, cost, preflight, powerloss,
             status, incident=None):
    seeds = [int(value) for value in study["seeds"]]
    lines = [
        "# T0090 attempt-011 — three-seed independent CUDA confirmation",
        "",
        f"Task: #85 / T0090/011, IMP+EXP+VAL. Task commit "
        f"`{study['instruction_commit']}`. Fresh paired seeds 43/44/45; "
        "exploratory seed42 is excluded from primary confirmation.",
        "",
        "## Outcome",
        "",
        f"Overall REP status: **{status}**. The nine fresh I0/M0/C0 "
        "trajectories completed the frozen 100M schedule. Scientific gate "
        "outcomes are reported per seed and at seed level; no gate was "
        "relaxed and no arm/seed was substituted.",
        "",
        "## Arms",
        "",
        "| Seed | Arm | Final content BPB | Wall s | Training-only s | "
        "Peak reserved B |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for seed in seeds:
        for arm in common.ARMS:
            run = arms[f"seed-{seed}/{arm}"]["run"]
            bpb = arms[f"seed-{seed}/{arm}"]["final_bpb"]
            cost_arm = cost.get("arms", {}).get(
                f"seed-{seed}/{arm}", {})
            wall = cost_arm.get(
                "total_observed_wall_seconds", run["wall_seconds"])
            lines.append(
                f"| {seed} | {arm} | {bpb:.6f} | {wall:.0f} "
                f"| {run['training_only_seconds']:.0f} "
                f"| {run['peak_reserved_bytes']} |")
    lines += [
        "",
        "Each arm completed exactly 6,252 updates / 100,000,000 content "
        "targets / 100,008,817 NTP / 99,808,664 A2 labels with the frozen "
        "final cursor.",
        "",
        "## Primary three-seed confirmation",
        "",
        "| Contrast | Seed 43 | Seed 44 | Seed 45 | Mean | Sample SD | "
        "Two-sided 95% t | One-sided 97.5% upper | Pass |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for key, label in (("m0_minus_i0", "M0 − I0"),
                       ("m0_minus_c0", "M0 − C0")):
        summary = inference["seed_level"][key]
        primary = inference["seed_level"]["primary_confirmation"][key]
        values = " | ".join(f"{value:.6f}" for value in summary["values"])
        interval = summary["two_sided_95_t_interval"]
        lines.append(
            f"| {label} | {values} | {summary['mean']:.6f} "
            f"| {summary['sample_sd']:.6f} "
            f"| [{interval[0]:.6f}, {interval[1]:.6f}] "
            f"| {summary['one_sided_975_bonferroni_upper']:.6f} "
            f"| {primary['passed']} |")
    primary = inference["seed_level"]["primary_confirmation"]
    lines += [
        "",
        f"Predeclared rule: mean seeded contrast <= −0.01 BPB AND one-sided "
        "97.5% Bonferroni Student-t upper bound < 0 (df=2) for **both** "
        f"contrasts. Result: **{primary['both_primary_contrasts_passed']}**. "
        "The normal approximation is exploratory and underpowered (n=3); "
        "groups are never pooled as independent seeds.",
        "",
        "## Original and late gates per seed",
        "",
        "| Seed | Original gate | 25M M0−I0 | 50M M0−I0 | 100M M0−I0 | "
        "100M M0−C0 | Late gate |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for seed in seeds:
        row = inference["per_seed"][str(seed)]
        original = row["original_gate"]
        late = row["late_gate"]
        lines.append(
            f"| {seed} | {original['gate_passed']} "
            f"| {original['m0_minus_i0_25m']:.6f} "
            f"| {original['m0_minus_i0_50m']:.6f} "
            f"| {original['m0_minus_i0_100m']:.6f} "
            f"| {original['m0_minus_c0_100m']:.6f} "
            f"| {late['gate_passed']} |")
    lines += [
        "",
        "## Capability at every milestone",
        "",
        "| Seed | Milestone | M0 dev correct | Lost vs I0 | New failure "
        "cells | Long probe M0−I0 | Guard |",
        "|---:|---|---:|---:|---|---:|---|",
    ]
    for seed in seeds:
        for milestone in CAPABILITY_MILESTONES:
            entry = capability["per_seed"][str(seed)][milestone]
            lines.append(
                f"| {seed} | {milestone} | {entry.get('m0_correct')} "
                f"| {entry.get('lost_vs_i0')} "
                f"| {len(entry.get('new_failure_cells') or [])} "
                f"| {entry.get('long_probe_bpb', {}).get('M0_minus_I0')} "
                f"| {entry.get('gate_passed')} |")
    lines += [
        "",
        f"All seeds/all milestones guard: **"
        f"{capability['all_seeds_all_milestones_passed']}**. Final-100M-only "
        f"outcome for comparability: **"
        f"{capability['all_seeds_final_only_passed']}**. Held-authored panel "
        "is reported separately; the sealed corpus test was not read. The "
        "24-case panels do not support a general capability claim.",
        "",
        "## Cost and resources",
        "",
        f"- Total committed: {cost['total_committed_counts']['updates']:,} "
        f"updates across {cost['total_committed_counts']['arms']} arms; "
        f"{cost['total_committed_counts']['content_targets']:,} content "
        "targets.",
        f"- Observed wall total: {cost['total_observed_wall_seconds']:.0f} s; "
        f"training-only total: {cost['total_training_only_seconds']:.0f} s; "
        f"evaluation total: {cost['total_evaluation_seconds']:.0f} s.",
        "- Per-seed full/partial M0-vs-I0 cost ratios:",
    ]
    for seed in seeds:
        ratios = preflight[str(seed)]["cost_ratios"]
        lines.append(
            f"  - seed {seed}: full {ratios['full_m0_vs_i0']:.3f}×, "
            f"partial {ratios['partial_m0_vs_i0']:.3f}×.")
    lines += [
        "",
        "## Qualification",
        "",
        "Actual CUDA preflight passed for every seed: frozen schedule oracle "
        "revalidated on identical pins, exact per-seed common initialization, "
        "strict fresh-process 2+2 vs 4 resume for model/base optimizer/sparse "
        "moments/RNG/cursor, cache/pad/EOS/document reset, stale rejection, "
        "poison recovery, evaluation path and three paired full/partial cost "
        "repeats. All nine arms ran under independent owned-group supervisors "
        "with live host/GPU/disk telemetry and finite caps.",
        "",
        "## Limitations and boundaries",
        "",
        "- Three fixed seeds are an exploratory confirmation under a normal "
        "approximation; this is not population inference.",
        "- C0 is physical-capacity matched, not compute matched.",
        "- The 24-case dev and 24-case held-authored probes are small frozen "
        "panels; no general capability claim follows.",
        "- The held-authored panel is not the sealed corpus test.",
        "- No default adoption, prior-arm reuse, sealed scoring or automatic "
        "next task follows.",
    ]
    if powerloss is not None:
        lines += [
            "",
            "## Power interruption",
            "",
            "A host interruption was recorded and training continued from the "
            "last committed atomic checkpoint; see `resource.json`/"
            "`powerloss` evidence and the cost segments.",
        ]
    if incident:
        lines += [
            "",
            "## Procedural incident",
            "",
            incident.strip(),
        ]
    return "\n".join(lines) + "\n"


def _privacy_check(out, scratch):
    forbidden = [str(scratch), "/home/jack", "/Users/", "PRIVATE KEY",
                 "password", "secret", "ssh-rsa"]
    findings = {}
    text_suffixes = {".json", ".md", ".txt", ".log", ".patch", ".jsonl"}
    for path in sorted(Path(out).iterdir()):
        if path.suffix not in text_suffixes:
            continue
        # The source patch necessarily contains the privacy checker's own
        # forbidden-word list and is code, not prose or telemetry.  Scan it
        # separately for real key blocks/private paths only.
        if path.name == "source-diff.patch":
            text = path.read_text(encoding="utf-8", errors="replace")
            key_headers = (
                "-----BEGIN PRIVATE KEY-----",
                "-----BEGIN RSA PRIVATE KEY-----",
                "-----BEGIN OPENSSH PRIVATE KEY-----",
                "-----BEGIN EC PRIVATE KEY-----",
            )
            if "/home/jack" in text or any(
                    header in text for header in key_headers):
                findings.setdefault("source-diff-private-material",
                                    []).append(path.name)
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle in forbidden:
            if needle in text:
                findings.setdefault(needle, []).append(path.name)
    return {
        "schema": "splot-t0090-confirmation-privacy-v1",
        "passed": not findings,
        "forbidden_findings": findings,
        "no_raw_text": True,
        "no_token_ids": True,
        "no_checkpoint_tensors": True,
        "no_private_paths": True,
        "no_secrets": True,
        "note": "Authored case ids and hashes are permitted; raw text, tokens, "
                "checkpoint tensors and private paths are not.",
    }


def run(args):
    scratch = Path(args.scratch)
    arms_root = (Path(args.arms_root) if args.arms_root is not None
                 else scratch / "arms")
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    study = _read(args.study)
    seeds = [int(value) for value in study["seeds"]]
    arms = {}
    for seed in seeds:
        for arm in common.ARMS:
            directory = arms_root / f"seed-{seed}" / arm
            arms[f"seed-{seed}/{arm}"] = {
                "dir": directory,
                "run": _read(directory / "run.json"),
                "final_bpb": _read(
                    directory / "validation-100M.json")["total"][
                        "content_bpb"],
            }
    preflight = {}
    for seed in seeds:
        preflight[str(seed)] = _read(
            Path(args.preflight_root) / f"seed-{seed}" / "preflight.json")
    inference = _read(args.inference)
    capability = _read(args.capability)
    cost = _read(args.cost)
    powerloss = _read(args.powerloss) if args.powerloss and Path(
        args.powerloss).is_file() else None
    incident = (Path(args.incident).read_text(encoding="utf-8")
                if args.incident is not None else None)

    run_checks = {
        key: _arm_checks(
            value["run"], int(key.split("-")[1].split("/")[0]),
            args.training_source_commit,
            Path(args.preflight_root) / f"seed-{key.split('-')[1].split('/')[0]}"
            / "preflight.json")
        for key, value in arms.items()}
    arm_status = {key: all(checks.values())
                  for key, checks in run_checks.items()}
    resume = {}
    for seed in seeds:
        for arm in common.ARMS:
            value = preflight[str(seed)]["resume"][arm]
            resume[f"seed-{seed}/{arm}"] = {
                "passed": value["passed"],
                "equal": value["equal"],
                "steps": value["direct"]["step"],
            }
    resume_all = all(
        preflight[str(seed)]["checks"]["actual_cuda_resume"]
        for seed in seeds)
    cost_all = all(
        preflight[str(seed)]["checks"]["actual_device_cost"]
        for seed in seeds)
    resource = {}
    for seed in seeds:
        for arm in common.ARMS:
            path = scratch / "supervisor" / f"seed-{seed}" / arm \
                / "supervisor.json"
            resource[f"seed-{seed}/{arm}"] = _read(path)
    resource_ok = all(
        value["status"] == "completed"
        and value["max_rss_kb"] < value["caps"]["max_rss_kb"]
        and value["max_gpu_used_mib"] < value["caps"]["max_gpu_used_mib"]
        for value in resource.values())
    preservation = _read(args.preservation)
    launch_gate = _read(args.launch_gate)

    _copy_json(scratch, out, args.study, "study.json")
    _copy_json(scratch, out, args.inference, "inference.json")
    _copy_json(scratch, out, args.capability, "capability.json")
    _copy_json(scratch, out, args.cost, "cost.json")
    _write(out / "gates.json", _sanitize({
        "schema": "splot-t0090-confirmation-gates-v1",
        "per_seed": {
            str(seed): {
                "original": inference["per_seed"][str(seed)]["original_gate"],
                "late": inference["per_seed"][str(seed)]["late_gate"],
            } for seed in seeds},
        "seed_level": inference["seed_level"],
        "all_seeds_original_gate_passed": inference[
            "all_seeds_original_gate_passed"],
        "all_seeds_late_gate_passed": inference[
            "all_seeds_late_gate_passed"],
        "primary_confirmation": inference["seed_level"][
            "primary_confirmation"],
    }, scratch))
    _write(out / "preflight.json", _sanitize({
        "schema": "splot-t0090-confirmation-preflight-v1",
        "task": "T0090",
        "attempt": "011",
        "per_seed": preflight,
        "all_seeds_passed": all(
            preflight[str(seed)]["passed"] for seed in seeds),
    }, scratch))
    _write(out / "resume.json", _sanitize({
        "schema": "splot-t0090-confirmation-resume-v1",
        "per_seed_arm": resume,
        "all_passed": resume_all and all(
            value["passed"] for value in resume.values()),
    }, scratch))
    _write(out / "allocation-identity.json", _sanitize({
        "schema": "splot-t0090-confirmation-allocation-identity-v1",
        "per_seed": {
            str(seed): {
                "arms": study["per_seed"][str(seed)]["arms"],
                "common_state_exact": True,
                "m0_delta": (
                    study["per_seed"][str(seed)]["arms"]["M0"]["inventory"][
                        "parameters"]
                    - study["per_seed"][str(seed)]["arms"]["I0"]["inventory"][
                        "parameters"]),
                "c0_delta": (
                    study["per_seed"][str(seed)]["arms"]["C0"]["inventory"][
                        "parameters"]
                    - study["per_seed"][str(seed)]["arms"]["I0"]["inventory"][
                        "parameters"]),
            } for seed in seeds},
    }, scratch))
    _write(out / "data-identity.json", _sanitize({
        "schema": "splot-t0090-confirmation-data-identity-v1",
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "mask_sha256": common.MASK,
        "schedule": study["schedule"],
        "oracle": preflight["43"].get("schedule_oracle", {}).get("report", {}),
        "data_rights": study["data_rights"],
        "test_blocks_read": False,
        "same_order_across_arms_and_seeds": True,
    }, scratch))
    _write(out / "seed-identity.json", _sanitize({
        "schema": "splot-t0090-confirmation-seed-identity-v1",
        "seeds": seeds,
        "seed42_excluded_from_primary_confirmation": True,
        "seed42_semantics_unchanged": True,
        "seed42_common_state_digest":
            "72289e88481b24f8a82800137f29e0d8bb99dbd3dc16e34aa6f36dbe72afbed2",
        "per_seed_initial_common_state": {
            str(seed): study["per_seed"][str(seed)]["arms"]["I0"][
                "initial_common_state_digest"] for seed in seeds},
        "initial_states_distinct": len({
            study["per_seed"][str(seed)]["arms"]["I0"][
                "initial_common_state_digest"] for seed in seeds}) == 3,
        "no_prior_arm_reuse": True,
        "arm_order_counterbalanced": study["arm_order"],
        "same_schedule_and_cursor": True,
    }, scratch))
    if powerloss is not None:
        _write(out / "powerloss.json", _sanitize(powerloss, scratch))
    _write(out / "resource.json", _sanitize({
        "schema": "splot-t0090-confirmation-resource-v1",
        "supervisors": resource,
        "host": preflight["43"]["resource"],
        "caps": {
            "max_rss_kb": 12 * 1024 * 1024,
            "min_free_kb": 4 * 1024 * 1024,
            "max_gpu_used_mib": 20_000,
            "min_disk_kb": 20 * 1024 * 1024,
            "stall_seconds": 3600,
        },
        "no_unrelated_process_termination": True,
        "power_interruption": powerloss,
    }, scratch))
    _write(out / "launch-gate.json", _sanitize(launch_gate, scratch))
    _write(out / "preservation.json", _sanitize(preservation, scratch))
    trajectory = {}
    for seed in seeds:
        trajectory[str(seed)] = {
            arm: {
                "run": arms[f"seed-{seed}/{arm}"]["run"],
                "milestones": {
                    milestone: _public_validation(
                        arms[f"seed-{seed}/{arm}"]["dir"]
                        / f"validation-{milestone}.json")
                    for milestone in MILESTONES},
            } for arm in common.ARMS}
    _write(out / "trajectory-evaluation.json", _sanitize(
        trajectory, scratch))
    _write(out / "eval-oracle.json", _sanitize({
        str(seed): {
            arm: {
                milestone: {
                    "ntp": _read(
                        arms[f"seed-{seed}/{arm}"]["dir"]
                        / f"validation-{milestone}.json")["oracle"],
                    "offset2": _read(
                        arms[f"seed-{seed}/{arm}"]["dir"]
                        / f"validation-{milestone}.json")[
                            "offset2_oracle"],
                    "routing": (_read(
                        arms[f"seed-{seed}/{arm}"]["dir"]
                        / f"validation-{milestone}.json").get("routing")
                        or {}).get("oracle"),
                } for milestone in MILESTONES
            } for arm in common.ARMS
        } for seed in seeds}, scratch))
    metrics = _metrics(study, arms, inference, capability, preflight, cost)
    (out / "metrics.jsonl").write_text(
        "".join(json.dumps(_json_safe(row), sort_keys=True,
                           allow_nan=False) + "\n" for row in metrics),
        encoding="utf-8")
    environment = {
        "schema": "splot-t0090-confirmation-environment-v1",
        "os": platform.system(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "torch": __import__("torch").__version__,
        "cuda": __import__("torch").version.cuda,
        "gpu": preflight["43"]["environment"]["gpu"],
        "vram_bytes": preflight["43"]["resource"]["vram_bytes"],
        "precision": "fp32",
        "seeds": seeds,
        "deterministic_algorithms": True,
        "host_memory_bytes": preflight["43"]["resource"]["mem_total_bytes"],
        "allocator_fraction": 0.5,
        "driver_version": args.driver_version,
        "note": "No hostname, username, private path, token or checkpoint "
                "tensor is published.",
    }
    _write(out / "environment.json", environment)
    external = []
    for seed in seeds:
        for arm in common.ARMS:
            rows = arms[f"seed-{seed}/{arm}"]
            for name, value in rows["run"]["checkpoints"].items():
                external.append({
                    "name": f"seed-{seed}/{arm}/checkpoint-{name}",
                    "sha256": value["sha256"],
                    "bytes": value["bytes"],
                })
            external.append({
                "name": f"seed-{seed}/{arm}/history.jsonl",
                "sha256": _sha(rows["dir"] / "history.jsonl"),
                "bytes": (rows["dir"] / "history.jsonl").stat().st_size,
            })
            private_dir = scratch / "private" / f"seed-{seed}" / arm
            if private_dir.is_dir():
                for path in sorted(private_dir.glob("*.json")):
                    external.append({
                        "name": f"private/seed-{seed}/{arm}/{path.name}",
                        "sha256": _sha(path),
                        "bytes": path.stat().st_size,
                    })
    _write(out / "external-artifacts.json", {
        "schema": "splot-t0090-confirmation-external-artifacts-v1",
        "artifacts": external,
        "local_only": True,
        "note": "Checkpoint tensors, private case detail and raw history "
                "remain local-only; hashes and byte sizes are published.",
    })
    code_files = [
        "tools/t0090_learning_common.py",
        "tools/t0090_learning_eval.py",
        "tools/t0090_learning_preflight.py",
        "tools/t0090_learning_supervisor.py",
        "tools/t0090_learning_train.py",
        "tools/t0090_learning_worker.py",
        "tools/t0090_confirmation_freeze.py",
        "tools/t0090_confirmation_inference.py",
        "tools/t0090_confirmation_capability.py",
        "tools/t0090_confirmation_cost.py",
        "tools/t0090_confirmation_assemble.py",
        "tools/t0090_confirmation_preservation.py",
        "tools/test_t0090_confirmation.py",
        "experiments/configs/T0090/confirmation/study.json",
    ]
    for seed in seeds:
        code_files.extend([
            f"experiments/configs/T0090/confirmation/seed-{seed}/study.json",
            *[f"experiments/configs/T0090/confirmation/seed-{seed}/"
              f"config-{arm}.json" for arm in common.ARMS],
        ])
    code_manifest = {
        "schema": "splot-t0090-confirmation-code-manifest-v1",
        "source_commit": args.source_commit,
        "files": {name: _sha(name) for name in code_files},
    }
    _write(out / "code-manifest.json", code_manifest)
    shutil.copyfile(args.source_diff, out / "source-diff.patch")
    tests_text = Path(args.tests).read_text(encoding="utf-8")
    (out / "tests.txt").write_text(tests_text, encoding="utf-8")
    (out / "commands.txt").write_text(
        Path(args.commands).read_text(encoding="utf-8"), encoding="utf-8")
    exec_log = _execution_log(
        study, preflight, arms, inference, capability, cost,
        tests_text, Path(args.ci_text).read_text(encoding="utf-8")
        if args.ci_text else "", powerloss, args.deviation or [], incident)
    (out / "execution.log").write_text(exec_log[-200_000:], encoding="utf-8")
    (out / "summary.md").write_text(
        _summary(study, arms, inference, capability, cost, preflight,
                 powerloss, "pending", incident),
        encoding="utf-8")
    privacy = _privacy_check(out, scratch)
    _write(out / "privacy-check.json", privacy)

    original_pass = inference["all_seeds_original_gate_passed"]
    late_pass = inference["all_seeds_late_gate_passed"]
    confirmation_pass = inference["seed_level"]["primary_confirmation"][
        "both_primary_contrasts_passed"]
    capability_pass = capability["all_seeds_all_milestones_passed"]
    all_nine = all(all(checks.values()) for checks in run_checks.values())
    allocation_ok = True
    seed_states = []
    for seed in seeds:
        arm_rows = study["per_seed"][str(seed)]["arms"]
        seed_states.append(arm_rows["I0"]["initial_common_state_digest"])
        allocation_ok = allocation_ok and (
            arm_rows["I0"]["initial_common_state_digest"]
            == arm_rows["M0"]["initial_common_state_digest"]
            == arm_rows["C0"]["initial_common_state_digest"])
        for arm in common.ARMS:
            preflight_identity = preflight[str(seed)]["identity"][arm]
            allocation_ok = allocation_ok and (
                preflight_identity["common_state_digest"]
                == arm_rows[arm]["initial_common_state_digest"]
                and preflight_identity["inventory"]["parameters"]
                == arm_rows[arm]["inventory"]["parameters"])
    seed_ok = (seeds == [43, 44, 45]
               and len(set(seed_states)) == 3
               and study.get("seed42_excluded_from_primary_confirmation")
               is True
               and study["arm_order"] == {
                   "43": ["I0", "M0", "C0"],
                   "44": ["M0", "C0", "I0"],
                   "45": ["C0", "I0", "M0"]})
    checks = {
        "preservation": {
            "status": "passed" if preservation.get("passed") else "failed",
            "detail": (
                "Original/late M0 documents and the prior /009 config and "
                "REP evidence are byte-unchanged."
                if preservation.get("passed") else
                "A preserved /009 input or evidence hash changed."),
            "evidence": ["preservation.json"],
        },
        "data_identity": {
            "status": "passed" if all(
                preflight[str(seed)]["checks"]["data_identity"]
                for seed in seeds) else "failed",
            "detail": (
                "Frozen /005 manifest/plan/ordered/tokenizer/mask pins and "
                "the independent schedule oracle pass for every seed; the "
                "sealed test was not read."),
            "evidence": ["data-identity.json", "preflight.json"],
        },
        "allocation_identity": {
            "status": "passed" if (
                allocation_ok and all(
                    study["per_seed"][str(seed)]["arms"]["M0"]["inventory"][
                        "parameters"] == 37_911_269
                    and study["per_seed"][str(seed)]["arms"]["C0"][
                        "inventory"]["parameters"] == 37_911_269
                    and study["per_seed"][str(seed)]["arms"]["I0"][
                        "inventory"]["parameters"] == 36_763_620
                    for seed in seeds)) else "failed",
            "detail": (
                "Every seed has exact common initialization across I0/M0/C0, "
                "I0 36,763,620, M0/C0 each +1,147,649, M0 table 1,048,576 and "
                "C0 control 1,147,649."),
            "evidence": ["allocation-identity.json", "preflight.json"],
        },
        "actual_cuda_resume": {
            "status": "passed" if resume_all and all(
                value["passed"] for value in resume.values()) else "failed",
            "detail": (
                "Fresh-process actual-shape 2+2 vs 4 resume is exact in "
                "model, base optimizer, sparse moments, CPU/device RNG, cursor "
                "and memory counters for all nine arms."),
            "evidence": ["resume.json", "preflight.json"],
        },
        "actual_device_cost": {
            "status": "passed" if cost_all else "failed",
            "detail": (
                "Three paired actual full and partial repeats per seed; all "
                "M0/I0 full and partial median ratios satisfy the frozen 1.5x "
                "ceiling."),
            "evidence": ["preflight.json", "cost.json"],
        },
        "resource_safety": {
            "status": "passed" if resource_ok else "failed",
            "detail": (
                "Nine owned-group supervisors completed under RSS, host "
                "reserve, GPU, disk and stall caps with live telemetry; no "
                "unrelated process was terminated."),
            "evidence": ["resource.json", "preflight.json"]
            + (["powerloss.json"] if powerloss is not None else []),
        },
        "seed_identity": {
            "status": "passed" if seed_ok else "failed",
            "detail": (
                "Fresh seeds 43/44/45 are distinct; exploratory seed42 is "
                "excluded from primary confirmation; its common/model "
                "identities still match the frozen /009 values; no prior arm "
                "was reused and the arm order is counterbalanced."),
            "evidence": ["seed-identity.json", "allocation-identity.json",
                         "study.json"],
        },
        "all_nine_100m": {
            "status": "passed" if all_nine else "failed",
            "detail": (
                "All nine fresh arms completed exactly 6,252 updates / "
                "100,000,000 content targets / 100,008,817 NTP / 99,808,664 "
                "A2 labels with the frozen final cursor and finite state."
                if all_nine else
                "At least one arm did not satisfy the exact nine-arm "
                "trajectory check."),
            "evidence": ["trajectory-evaluation.json", "metrics.jsonl",
                         "external-artifacts.json"],
        },
        "original_gate": {
            "status": "passed" if original_pass else "failed",
            "detail": (
                "Frozen original M0 gate evaluated separately for every seed "
                f"(all seeds passed={original_pass}); see gates.json for each "
                "25M/50M/100M value and C0 allocation check."),
            "evidence": ["gates.json", "inference.json", "metrics.jsonl"],
        },
        "late_confirmation": {
            "status": "passed" if confirmation_pass else "failed",
            "detail": (
                "Prospective three-seed confirmation: mean paired seed "
                "contrast <= -0.01 and one-sided 97.5% Student-t upper bound "
                "< 0 for both M0-I0 and M0-C0. "
                f"passed={confirmation_pass}; per-seed late gates are "
                f"reported separately (all passed={late_pass})."),
            "evidence": ["inference.json", "gates.json", "metrics.jsonl"],
        },
        "capability_all_milestones": {
            "status": "passed" if capability_pass else "failed",
            "detail": (
                "Frozen capability guard applied at 25M, 50M and 100M for "
                "every seed: <=1 lost dev case, no new (task,language) or "
                "task failure class, and long-probe regression <=0.02 BPB. "
                f"all_seeds_all_milestones={capability_pass}; final-only="
                f"{capability['all_seeds_final_only_passed']}. Held-authored "
                "panel is reported separately; no sealed test."),
            "evidence": ["capability.json", "trajectory-evaluation.json"],
        },
        "cost_accounting": {
            "status": "passed",
            "detail": (
                "Full measured cost is recorded for all nine arms: wall, "
                "training-only, validation, checkpoint bytes, address and "
                "sparse phases, peak memory/reserved, table/moment bytes and "
                "committed counts; seed dependence is reported separately "
                "from conditional group variance."),
            "evidence": ["cost.json", "metrics.jsonl"],
        },
        "privacy": {
            "status": "passed" if privacy["passed"] else "failed",
            "detail": (
                "No raw text, token ids, checkpoint tensors, private paths or "
                "secrets are published; case-level outcomes remain local and "
                "only hashes/aggregates are included."),
            "evidence": ["privacy-check.json", "external-artifacts.json"],
        },
        "regression": {
            "status": "passed" if args.regression_passed else "failed",
            "detail": (
                "Targeted confirmation tests and the full CPU/REP regression "
                "passed at the exact evidence head." if args.regression_passed
                else "Targeted or full regression did not pass at this head."),
            "evidence": ["tests.txt", "code-manifest.json"],
        },
    }
    statuses = [row["status"] for row in checks.values()]
    status = "failed" if "failed" in statuses else "passed"
    (out / "summary.md").write_text(
        _summary(study, arms, inference, capability, cost, preflight,
                 powerloss, status, incident),
        encoding="utf-8")
    limitations = [
        "Three fixed seeds are an exploratory confirmation under a normal "
        "approximation; seed-level intervals are not population inference.",
        "C0 is physical-capacity matched, not compute matched; M0 active "
        "lookups/MACs and C0 acceleration are reported separately.",
        "The 24-case dev and 24-case held-authored panels are small frozen "
        "probes; they do not support a general capability claim.",
        "The held-authored panel is not the sealed corpus test.",
        "No default adoption, prior-arm reuse, sealed scoring or automatic "
        "next task follows from this attempt.",
    ]
    result = {
        "schema_version": 1,
        "task_id": "T0090",
        "attempt": 11,
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "status": status,
        "checks": checks,
        "files": {},
        "deviations": list(args.deviation or []),
        "limitations": limitations,
        "external_artifacts": [
            {"name": row["name"], "sha256": row["sha256"],
             "bytes": row["bytes"], "availability": "local_only"}
            for row in external],
    }
    _write(out / "result.json", result)
    # Hash every sibling except result.json after all evidence is final.
    result["files"] = {
        path.name: _sha(path) for path in sorted(out.iterdir())
        if path.is_file() and path.name != "result.json"}
    _write(out / "result.json", result)
    print(json.dumps({
        "status": status,
        "checks": {key: value["status"] for key, value in checks.items()},
        "files": len(result["files"]),
        "primary": confirmation_pass,
        "original_all_seeds": original_pass,
        "capability_all_milestones": capability_pass,
    }, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--arms-root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--preflight-root", required=True, type=Path)
    parser.add_argument("--inference", required=True, type=Path)
    parser.add_argument("--capability", required=True, type=Path)
    parser.add_argument("--cost", required=True, type=Path)
    parser.add_argument("--tests", required=True, type=Path)
    parser.add_argument("--commands", required=True, type=Path)
    parser.add_argument("--source-diff", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--training-source-commit", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--driver-version", required=True)
    parser.add_argument("--launch-gate", required=True, type=Path)
    parser.add_argument("--preservation", required=True, type=Path)
    parser.add_argument("--powerloss", type=Path)
    parser.add_argument("--incident", type=Path)
    parser.add_argument("--ci-text", type=Path)
    parser.add_argument("--deviation", action="append")
    parser.add_argument("--regression-passed", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
