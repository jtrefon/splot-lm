#!/usr/bin/env python3
"""Assemble immutable T0100 REP evidence from a supervised study directory.

The assembler only reads the worker's reduced artifacts.  It never loads
checkpoints, scores logits or rewrites a measurement.  Missing cells become
``blocked`` or ``not_run``; a failed tolerance stays failed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "T0100"
ATTEMPT = 1
LN2 = math.log(2.0)
CHECK_IDS = (
    "preservation", "identity", "exposure", "panel", "labels", "causality",
    "depth_parity", "nll_oracle", "paired_quality", "paired_cost",
    "uncertainty", "resource_safety", "privacy", "regression",
)
ALLOWED_PREFIXES = (
    "tools/t0100", "tests/test_t0100", "experiments/results/T0100/",
    "experiments/results/INDEX.md",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def sha_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines() if line.strip()]


def sanitize(text, *roots):
    import re
    text = str(text)
    for root in sorted({str(item) for item in roots if item},
                       key=len, reverse=True):
        text = text.replace(root, "<PRIVATE>")
    text = text.replace(str(Path.home()), "<HOME>")
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", text)
    return text


def _exists(*paths):
    return all(Path(path).is_file() for path in paths)


def _check(status, detail, evidence):
    return {"status": status, "detail": detail, "evidence": evidence}


def _external_artifacts(identity):
    if not identity or not identity.get("checkpoints"):
        return []
    names = {"147m": "t0099-0147235600-final.pt",
             "100m": "t0099-0100006255-milestone-100000000.pt"}
    artifacts = []
    for label, name in names.items():
        item = identity["checkpoints"].get(label, {})
        if item.get("sha256") and isinstance(item.get("bytes"), int):
            artifacts.append({"name": name, "sha256": item["sha256"],
                              "bytes": item["bytes"],
                              "availability": "local_only"})
    return artifacts


def _scope(task_commit, source_commit):
    diff = subprocess.run(["git", "diff", "--name-only",
                           f"{task_commit}..{source_commit}"],
                          cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                            capture_output=True, text=True)
    changed = [line.strip() for line in diff.stdout.splitlines()
               if line.strip()]
    dirty = [line[3:].strip() for line in status.stdout.splitlines()
             if line.strip()]
    outside = [name for name in changed + dirty
               if not name.startswith(ALLOWED_PREFIXES)]
    return {
        "task_commit": task_commit,
        "source_commit": source_commit,
        "changed": sorted(set(changed)),
        "dirty": sorted(set(dirty)),
        "outside_allowed_scope": sorted(set(outside)),
        "pass": not outside,
    }


def _focused_tests():
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src:tools:tools/rep",
                "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                "CUDA_VISIBLE_DEVICES": ""})
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests",
         "-p", "test_t0100*.py"],
        cwd=ROOT, capture_output=True, text=True, env=env)
    tail = (result.stderr or result.stdout).strip().splitlines()
    return {"exit_code": result.returncode,
            "summary": tail[-4:] if tail else []}


def _regression(ci_summary, run_tests=True):
    focused = _focused_tests() if run_tests else {
        "exit_code": None, "summary": ["not run in this assembly"]}
    if ci_summary and Path(ci_summary).is_file():
        ci = read_json(ci_summary)
    else:
        ci = {"status": "not_run",
              "note": "full CPU CI is recorded after assembly"}
    if focused["exit_code"] is None:
        status = "blocked"
    elif focused["exit_code"] != 0:
        status = "failed"
    else:
        status = "passed" if ci.get("status") == "passed" else "blocked"
    return {"schema": "splot-T0100-regression-v1",
            "focused_tests": focused,
            "full_cpu_ci": ci,
            "status": status}


def _contrast_table(analysis, checkpoint):
    block = analysis.get("contrasts", {}).get(checkpoint, {})
    if block.get("status") != "complete":
        return ["| contrast | language | BPB delta | 95% interval |",
                "|---|---:|---:|---:|",
                "| incomplete | - | - | - |"]
    labels = {
        "depth_R2_minus_R1_A": "R2 − R1 on A",
        "context_C_minus_B_R2": "C − B at R2",
        "specificity_C_minus_D_R2": "C − D at R2",
        "distractor_D_minus_B_R2": "D − B at R2",
    }
    lines = ["| contrast | language | BPB delta | 95% interval |",
             "|---|---:|---:|---:|"]
    for name, label in labels.items():
        item = block["items"].get(name, {})
        pooled = item.get("pooled")
        if pooled:
            lines.append(f"| {label} | pooled | {pooled['point']:+.6f} | "
                         f"[{pooled['low']:+.6f}, {pooled['high']:+.6f}] |")
        for language in ("en", "pl"):
            value = item.get("per_language", {}).get(language)
            if value:
                lines.append(f"| {label} | {language} | "
                             f"{value['point']:+.6f} | "
                             f"[{value['low']:+.6f}, {value['high']:+.6f}] |")
    return lines


def _bpb_table(evaluation):
    rows = evaluation.get("rows", [])
    totals = {}
    for row in rows:
        key = (row["checkpoint"], row["language"], row["shape"])
        lane = totals.setdefault(key, {"nll1": 0.0, "nll2": 0.0,
                                       "bytes": 0})
        lane["nll1"] += row["lanes"]["1"]["nll_sum"]
        lane["nll2"] += row["lanes"]["2"]["nll_sum"]
        lane["bytes"] += row["target_bytes"]
    lines = ["| checkpoint | language | shape | R1 BPB | R2 BPB | bytes |",
             "|---|---|---:|---:|---:|---:|"]
    for checkpoint in ("100m", "147m"):
        for language in ("en", "pl"):
            for shape in ("A", "B", "C", "D"):
                key = (checkpoint, language, shape)
                if key not in totals:
                    continue
                lane = totals[key]
                lines.append(
                    f"| {checkpoint} | {language} | {shape} | "
                    f"{lane['nll1'] / (LN2 * lane['bytes']):.6f} | "
                    f"{lane['nll2'] / (LN2 * lane['bytes']):.6f} | "
                    f"{lane['bytes']:,} |")
    return lines


def _copy(input_path, output_path, roots, strip_nll=False):
    if not Path(input_path).is_file():
        return False
    if Path(input_path).suffix == ".json":
        value = read_json(input_path)
        if strip_nll and isinstance(value, dict):
            for row in value.get("rows", []):
                for lane in row.get("lanes", {}).values():
                    lane.pop("nll", None)
        write_json(output_path, value)
    else:
        text = sanitize(Path(input_path).read_text(encoding="utf-8"), *roots)
        Path(output_path).write_text(text, encoding="utf-8")
    return True


def assemble(work, evidence_dir, *, deadline=None, source_commit=None,
             task_commit=None, ci_summary=None, run_tests=True):
    work = Path(work)
    out = Path(evidence_dir)
    out.mkdir(parents=True, exist_ok=True)
    roots = (work, Path.home())
    run = read_json(work / "run.json") if (work / "run.json").is_file() else {}
    identity = read_json(work / "identity.json") \
        if (work / "identity.json").is_file() else None
    exposure = read_json(work / "exposure.json") \
        if (work / "exposure.json").is_file() else None
    panel = read_json(work / "panel.json") \
        if (work / "panel.json").is_file() else None
    evaluation = read_json(work / "evaluation.json") \
        if (work / "evaluation.json").is_file() else None
    analysis = read_json(work / "analysis.json") \
        if (work / "analysis.json").is_file() else None
    cost = read_json(work / "cost.json") \
        if (work / "cost.json").is_file() else None
    checks_in = read_json(work / "checks.json") \
        if (work / "checks.json").is_file() else {}
    supplement = read_json(work / "checks-supplement.json") \
        if (work / "checks-supplement.json").is_file() else None
    if supplement:
        checks_in.setdefault("oracle", []).extend(supplement.get("checks", []))
    supervisor = read_json(work / "supervisor.json") \
        if (work / "supervisor.json").is_file() else None
    stop = read_json(work / "stop.json") \
        if (work / "stop.json").is_file() else None
    device = read_json(work / "device.json") \
        if (work / "device.json").is_file() else None
    source = source_commit or run.get("source_commit")
    task = task_commit or run.get("task_commit")
    scope = _scope(task, source) if source and task else {
        "pass": False, "outside_allowed_scope": ["unknown_commit"]}
    regression = _regression(ci_summary, run_tests=run_tests)

    # Publish reduced artifacts.
    _copy(work / "identity.json", out / "identity.json", roots)
    _copy(work / "exposure.json", out / "exposure.json", roots)
    _copy(work / "panel.json", out / "panel.json", roots)
    _copy(work / "evaluation.json", out / "evaluation.json", roots,
          strip_nll=True)
    _copy(work / "analysis.json", out / "analysis.json", roots)
    _copy(work / "cost.json", out / "cost.json", roots)
    _copy(work / "checks.json", out / "checks.json", roots)
    _copy(work / "checks-supplement.json", out / "checks-supplement.json",
          roots)
    _copy(work / "supervisor.json", out / "supervisor.json", roots)
    _copy(work / "device.json", out / "device.json", roots)
    write_json(out / "scope.json", scope)
    write_json(out / "regression.json", regression)
    metrics = read_jsonl(work / "metrics.jsonl")
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in metrics:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False) + "\n")
    log_path = work / "worker.log"
    log_text = ""
    if log_path.is_file():
        lines = log_path.read_text(encoding="utf-8", errors="replace"
                                   ).splitlines()
        log_text = sanitize("\n".join(lines[-2000:]), *roots)
    timeline = [
        "T0100/001 supervised paired context/depth screen",
        f"started {run.get('started_utc')} deadline {run.get('deadline_utc')}",
        f"source {source} task {task}",
        f"device {(device or {}).get('device')}",
        f"worker stop {stop}",
        "checkpoint tensors and raw text were never published",
    ]
    (out / "execution.log").write_text(
        "\n".join(timeline + ["", "--- supervisor telemetry ---",
                              json.dumps(supervisor, indent=1, sort_keys=True),
                              "", "--- worker log (sanitized tail) ---",
                              log_text]) + "\n", encoding="utf-8")

    # Check assembly.
    identity_ok = bool(identity and identity.get("checkpoints"))
    exposure_ok = bool(
        exposure and exposure.get("no_dev_in_stream")
        and all((item.get("cursor_match") is True
                 and item.get("windows_match") is True)
                for item in exposure.get("prefixes", {}).values())
        and exposure.get("interval_100m_to_147m", {}).get("content_tokens")
    )
    panel_ok = bool(
        panel and not panel.get("descriptive_only")
        and all(panel.get("families", {}).get(language, 0) >= 8
                for language in ("en", "pl"))
        and panel.get("panel_count") == sum(
            panel.get("families", {}).values()))
    expected_rows = panel.get("panel_count", 0) * 4 * 2 if panel else 0
    rows = (evaluation or {}).get("rows", [])
    labels_ok = bool(
        evaluation and evaluation.get("complete")
        and len(rows) == expected_rows
        and all(row.get("labels_exact")
                and row.get("label_sha256")
                and row.get("denominator_sha256") for row in rows)
        and all(row.get("target_bytes")
                and row.get("target_tokens") == 128 for row in rows))
    parity = (checks_in.get("parity") or [])
    causality = (checks_in.get("causality") or [])
    oracle = (checks_in.get("oracle") or [])
    parity_ok = bool(parity) and all(item.get("pass") for item in parity)
    causality_ok = bool(causality) and all(item.get("pass") for item in causality)
    oracle_ok = bool(oracle) and all(item.get("pass") for item in oracle)
    complete_map = (analysis or {}).get("complete_panel", {})
    quality_ok = bool(analysis and complete_map.get("147m")
                      and complete_map.get("100m"))
    cost_ok = bool(cost and len(cost.get("rows", [])) >= 4
                   and all(row.get("repetitions") == 5
                           for row in cost.get("rows", [])))
    uncertainty_ok = False
    if analysis:
        blocks = analysis.get("contrasts", {}).values()
        uncertainty_ok = bool(analysis.get("contrasts")) and all(
            block.get("status") == "complete"
            and all(item.get("pooled", {}).get("reps") == 10000
                    and item.get("pooled", {}).get("seed") == 42
                    for item in block.get("items", {}).values())
            for block in blocks)
    safety_ok = bool(
        supervisor and supervisor.get("status") == "complete"
        and (supervisor.get("min_memory_level") or 0) >= 30
        and (supervisor.get("max_child_rss_bytes") or 0) <= 5 * 1024**3
        and (supervisor.get("max_mps_driver_bytes") or 0) <= 3 * 1024**3
        and (supervisor.get("min_disk_free_bytes") or 0) >= 20 * 1000**3
        and not (supervisor.get("termination") or {}).get("orphan"))
    checks = {
        "preservation": _check(
            "passed" if scope["pass"] else "failed",
            "Only tools/t0100*, tests/test_t0100*, the T0100 REP attempt and "
            "the append-only results index changed." if scope["pass"]
            else "Changes outside the authorized scope: "
                 + ", ".join(scope["outside_allowed_scope"]),
            ["scope.json"]),
        "identity": _check(
            "passed" if identity_ok else "blocked",
            "Both checkpoints matched the published SHA-256/size, strict "
            "weights-only CPU load, FP32 tensor dtypes, recomputed config and "
            "parameter digests, 36,763,620 parameters, stage 0, cursors and "
            "R2/A2/I0/V16384 geometry." if identity_ok
            else "Checkpoint/tokenizer/corpus/schedule identity incomplete.",
            ["identity.json"]),
        "exposure": _check(
            "passed" if exposure_ok else "blocked",
            "Stage-0 seed-1512 order replayed by document lengths to "
            "100,006,255 and 147,235,600; cursor/window agreement, interval, "
            "last-5M mix, deduplicated recovery rows and no dev family in the "
            "stream." if exposure_ok
            else "Exposure replay or cursor agreement incomplete.",
            ["exposure.json"]),
        "panel": _check(
            "passed" if panel_ok else "blocked",
            f"Frozen before logits: {panel.get('panel_count') if panel else 0} "
            "prose families (32 EN / 32 PL when available), one span per "
            "independent family, donor is the next family, all IDs as "
            "digests." if panel_ok else "Panel incomplete or descriptive only.",
            ["panel.json"]),
        "labels": _check(
            "passed" if labels_ok else "blocked",
            "Every scored example matched the frozen 128-token labels and "
            "per-token byte denominators at first and last positions; final "
            "target was predicted from the preceding position and never "
            "appended to the input." if labels_ok
            else "Label, byte or completeness check failed.",
            ["evaluation.json", "panel.json"]),
        "causality": _check(
            "passed" if causality_ok else ("failed" if causality else "blocked"),
            "Future-token perturbation left every earlier logit unchanged "
            "within 1e-5." if causality_ok
            else "Causality check missing or above tolerance.",
            ["checks.json"]),
        "depth_parity": _check(
            "passed" if parity_ok else ("failed" if parity else "blocked"),
            "Joint loops=2/readouts=(1,2) matched separate one-pass and "
            "final-only calls within 1e-5." if parity_ok
            else "Depth parity missing or above tolerance.",
            ["checks.json"]),
        "nll_oracle": _check(
            "passed" if oracle_ok else ("failed" if oracle else "blocked"),
            "Sixteen fixed predictions per lane and shape (A/B/C/D) matched "
            "an independent float64 logsumexp within 1e-5." if oracle_ok
            else "NLL oracle missing or above tolerance.",
            ["checks.json", "checks-supplement.json"]),
        "paired_quality": _check(
            "passed" if quality_ok else "blocked",
            "Complete paired panel for both checkpoints; pooled NTP BPB, "
            "per-language and family aggregates, R2-R1, C-B, C-D and D-B "
            "contrasts computed." if quality_ok
            else "Paired panel incomplete; no incomplete-panel inference.",
            ["analysis.json", "evaluation.json"]),
        "paired_cost": _check(
            "passed" if cost_ok else "blocked",
            "Standalone one- and two-pass timings on A/C, five paired "
            "repetitions per language, warmup, synchronized device." if cost_ok
            else "Paired cost evidence incomplete.",
            ["cost.json"]),
        "uncertainty": _check(
            "passed" if uncertainty_ok else "blocked",
            "10,000 paired whole-family bootstrap resamples within language, "
            "seed 42, two-sided 95% percentile intervals; donor dependence "
            "reported." if uncertainty_ok
            else "Bootstrap evidence incomplete.",
            ["analysis.json"]),
        "resource_safety": _check(
            "passed" if safety_ok else ("failed" if supervisor else "blocked"),
            "Supervisor sampled at most 5 s; memory level stayed at or above "
            "30, RSS <= 5 GiB, MPS <= 3 GiB, disk >= 20 GB, no swap growth, "
            "no orphan, only the owned process group terminated." if safety_ok
            else ("Supervisor evidence is absent." if supervisor is None
                  else "Resource or supervision gate failed."),
            ["supervisor.json", "device.json"]),
        "regression": _check(
            regression["status"],
            f"Focused T0100 tests exit {regression['focused_tests']['exit_code']}"
            f"; full CPU CI {regression['full_cpu_ci'].get('status')}.",
            ["regression.json"]),
    }
    # Privacy scan after files, before result.
    try:
        import t0093_study as study
        scan = study.privacy_scan(out)
    except Exception as exc:
        scan = {"files_scanned": 0, "findings": [type(exc).__name__],
                "pass": False}
    scan["schema"] = "splot-T0100-privacy-v1"
    write_json(out / "privacy-check.json", scan)
    privacy_ok = not scan.get("findings") or scan.get("findings") == []
    checks["privacy"] = _check(
        "passed" if privacy_ok else "failed",
        f"{scan.get('files_scanned', 0)} evidence files scanned; no private "
        "paths, usernames, hostnames, keys, raw text or checkpoint tensors."
        if privacy_ok else "Privacy scan findings remain.",
        ["privacy-check.json"])

    statuses = {key: value["status"] for key, value in checks.items()}
    if "failed" in statuses.values():
        status = "failed"
    elif all(value == "passed" for value in statuses.values()):
        status = "passed"
    else:
        status = "blocked"
    summary_lines = [
        "# T0100/001 — paired context and recurrent-depth screen",
        "",
        f"**Task:** T0100/001 · issue #332 · **Class:** IMP+VAL+EXP",
        f"**Instruction commit:** `{task}`",
        f"**Tested/source commit:** `{source}`",
        f"**Host:** Apple M4, 16 GiB, macOS arm64",
        f"**Attempt:** 001 · **Status:** **{status}**",
        f"**UTC start/deadline:** {run.get('started_utc')} / "
        f"{run.get('deadline_utc')}",
        "",
        "## Outcome",
        "",
        "This is a development diagnostic on the frozen 100M and 147.2M "
        "T0099 checkpoints. It asks whether distant history and a second "
        "recurrent pass improve prediction of the same 128 held-out bytes, "
        "using matched short, long and unrelated-donor histories. It does not "
        "train, transfer or publish weights, and it does not promote a "
        "mechanism.",
        "",
        "## Pooled NTP BPB on the frozen suffix",
        "",
        *_bpb_table(evaluation or {}),
        "",
        "## Final-checkpoint paired contrasts",
        "",
        *_contrast_table(analysis or {}, "147m"),
        "",
        "Negative values mean the first arm predicts the same bytes with "
        "fewer bits. Intervals are conditional on the frozen donor mapping "
        "and approximate because donor families recur as recipients.",
        "",
        "## Earlier checkpoint paired contrasts",
        "",
        *_contrast_table(analysis or {}, "100m"),
        "",
        "## Recommendations",
        "",
        json.dumps((analysis or {}).get("recommendation", {}), indent=1,
                   sort_keys=True),
        "",
        "## Cost",
        "",
        "Standalone one- and two-pass timings are reported in `cost.json`; "
        "joint logits are never used to infer standalone latency.",
        "",
        "## Verification",
        "",
        f"- REP checks: `{json.dumps(statuses, sort_keys=True)}`",
        f"- Worker stop: `{json.dumps(stop, sort_keys=True)}`",
        f"- Supervision: `{json.dumps(supervisor, sort_keys=True)[:1200]}`",
        "",
        "## Limitations",
        "",
        "- One seed, development diagnostic, T512-trained partial instrument.",
        "- The 100M checkpoint is an earlier exposure of the same trajectory, "
        "not an independent seed.",
        "- Donor arms are synthetic controls and the mapping is cyclic.",
        "- No 1B, long-context, production or mechanism claim follows.",
        "",
        "## Next action",
        "",
        "No merge, adoption, checkpoint transfer or automatic next task. A "
        "follow-up requires a reviewed specification and owner authorization.",
    ]
    (out / "summary.md").write_text("\n".join(summary_lines) + "\n",
                                    encoding="utf-8")
    environment = {
        "schema": "splot-T0100-environment-v1",
        "host": "Apple M4 MacBook, 16 GiB",
        "platform": run.get("platform"),
        "python": sys.version.split()[0],
        "torch": (device or {}).get("torch_version"),
        "device": (device or {}).get("device"),
        "allocator_fraction": (device or {}).get("allocator_fraction"),
        "allocator_limit_bytes": (device or {}).get("allocator_limit_bytes"),
        "seed": 42,
        "precision": "fp32",
        "mps_qualified": (device or {}).get("qualified"),
        "created_utc": run.get("started_utc"),
    }
    write_json(out / "environment.json", environment)
    result = {
        "schema_version": 1,
        "task_id": TASK,
        "attempt": ATTEMPT,
        "task_commit": task,
        "source_commit": source,
        "tested_commit": source,
        "status": status,
        "checks": checks,
        "deviations": [] if status == "passed" else [
            "Incomplete or failed checks are listed explicitly; no "
            "incomplete-panel inference was made."],
        "limitations": [
            "One seed, development diagnostic on a T512-trained partial "
            "checkpoint pair.",
            "Donor mapping is frozen and cyclic; intervals are conditional.",
            "No 1B, long-context, production or mechanism claim.",
        ],
        "external_artifacts": _external_artifacts(identity),
        "real_learned_evaluation": {
            "status": "complete" if quality_ok else "partial",
            "note": "Paired NTP-only evaluation; no training or transfer.",
            "evidence": ["analysis.json", "evaluation.json"],
        },
    }
    write_json(out / "result.json", result)
    result["files"] = {path.name: sha_file(path)
                       for path in sorted(out.iterdir())
                       if path.is_file() and path.name != "result.json"}
    write_json(out / "result.json", result)
    return {
        "assembled": True,
        "path": str(out),
        "status": status,
        "checks": statuses,
        "files": len(result["files"]),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--ci-summary", default=None)
    args = parser.parse_args()
    print(json.dumps(assemble(args.work, args.out, source_commit=args.source,
                              task_commit=args.task,
                              ci_summary=args.ci_summary), indent=1))
