#!/usr/bin/env python3
"""Assemble immutable T0101 REP evidence from a supervised study directory.

Only reduced worker artifacts are read. Missing or failed checks stay blocked
or failed; a negative selective-depth gate is a completed measurement.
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
TASK = "T0101"
ATTEMPT = 4
LN2 = math.log(2.0)
CHECK_IDS = (
    "preservation", "identity", "panel", "parity", "routing_oracle",
    "diversity", "split_integrity", "selective_quality", "cost_model",
    "uncertainty", "resource_safety", "privacy", "regression",
)
ALLOWED = ("tools/t0101", "tests/test_t0101", "experiments/results/T0101/",
           "experiments/results/INDEX.md")


def utc(epoch=None):
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() if epoch is None else epoch))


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


def _check(status, detail, evidence):
    return {"status": status, "detail": detail, "evidence": evidence}


def _scope(task, source):
    diff = subprocess.run(["git", "diff", "--name-only", f"{task}..{source}"],
                          cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                            capture_output=True, text=True)
    changed = [line.strip() for line in diff.stdout.splitlines() if line.strip()]
    dirty = [line[3:].strip() for line in status.stdout.splitlines()
             if line.strip()]
    outside = [name for name in changed + dirty
               if not name.startswith(ALLOWED)]
    return {"task_commit": task, "source_commit": source,
            "changed": sorted(set(changed)), "dirty": sorted(set(dirty)),
            "outside_allowed_scope": sorted(set(outside)),
            "pass": not outside}


def _focused():
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src:tools:tools/rep",
                "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                "CUDA_VISIBLE_DEVICES": ""})
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests",
         "-p", "test_t0101*.py"],
        cwd=ROOT, capture_output=True, text=True, env=env)
    tail = (result.stderr or result.stdout).strip().splitlines()
    return {"exit_code": result.returncode,
            "summary": tail[-4:] if tail else []}


def _regression(ci_summary, run_tests=True):
    focused = _focused() if run_tests else {
        "exit_code": None, "summary": ["not run"]}
    ci = read_json(ci_summary) if ci_summary and Path(ci_summary).is_file() \
        else {"status": "not_run"}
    if focused["exit_code"] is None:
        status = "blocked"
    elif focused["exit_code"] != 0:
        status = "failed"
    else:
        status = "passed" if ci.get("status") == "passed" else "blocked"
    return {"schema": "splot-T0101-regression-v1",
            "focused_tests": focused, "full_cpu_ci": ci, "status": status}


def _copy(work, name, out, roots):
    source = Path(work) / name
    if not source.is_file():
        return False
    value = read_json(source)
    write_json(Path(out) / name, value)
    return True


def _external(identity):
    names = {"147m": "t0099-0147235600-final.pt",
             "100m": "t0099-0100006255-milestone-100000000.pt"}
    result = []
    for label, name in names.items():
        item = (identity or {}).get("checkpoints", {}).get(label, {})
        if item.get("sha256") and isinstance(item.get("bytes"), int):
            result.append({"name": name, "sha256": item["sha256"],
                           "bytes": item["bytes"],
                           "availability": "local_only"})
    return result


def _selective_rows(selective):
    rows = []
    for candidate in selective.get("candidates", []):
        pooled = candidate["pooled"]
        gate = candidate["gate"]
        rows.append(
            f"| {candidate['checkpoint']} | {candidate['name']} | "
            f"{candidate['per_language']['en']['exit_fraction']:.3f} | "
            f"{candidate['per_language']['pl']['exit_fraction']:.3f} | "
            f"{pooled['point']:+.6f} | "
            f"{pooled['upper_95']:+.6f} | {'yes' if gate['pass'] else 'no'} |")
    if not rows:
        rows = ["| - | - | - | - | - | - | - |"]
    return ["| checkpoint | candidate | EN exit | PL exit | pooled Δ BPB | "
            "upper 95% | gate |", "|---|---|---:|---:|---:|---:|---:|", *rows]


def assemble(work, evidence_dir, *, source_commit=None, task_commit=None,
             ci_summary=None, run_tests=True):
    work = Path(work)
    out = Path(evidence_dir)
    out.mkdir(parents=True, exist_ok=True)
    roots = (work, Path.home())
    run = read_json(work / "run.json") if (work / "run.json").is_file() else {}
    source = source_commit or run.get("source_commit")
    task = task_commit or run.get("task_commit")
    scope = _scope(task, source) if source and task else {
        "pass": False, "outside_allowed_scope": ["unknown_commit"]}
    identity = read_json(work / "identity.json") \
        if (work / "identity.json").is_file() else None
    panel = read_json(work / "panel.json") \
        if (work / "panel.json").is_file() else None
    panel_check = read_json(work / "panel-check.json") \
        if (work / "panel-check.json").is_file() else None
    split = read_json(work / "split.json") \
        if (work / "split.json").is_file() else None
    parity = read_json(work / "parity.json") \
        if (work / "parity.json").is_file() else None
    oracle = read_json(work / "routing-oracle.json") \
        if (work / "routing-oracle.json").is_file() else None
    routing = read_json(work / "routing.json") \
        if (work / "routing.json").is_file() else None
    shuffled = read_json(work / "shuffled.json") \
        if (work / "shuffled.json").is_file() else None
    thresholds = read_json(work / "thresholds.json") \
        if (work / "thresholds.json").is_file() else None
    selective = read_json(work / "selective.json") \
        if (work / "selective.json").is_file() else None
    supervisor = read_json(work / "supervisor.json") \
        if (work / "supervisor.json").is_file() else None
    device = read_json(work / "device.json") \
        if (work / "device.json").is_file() else None
    stop = read_json(work / "stop.json") \
        if (work / "stop.json").is_file() else None
    regression = _regression(ci_summary, run_tests)

    for name in ("identity.json", "panel.json", "panel-check.json",
                 "split.json", "parity.json", "routing-oracle.json",
                 "routing.json", "shuffled.json", "thresholds.json",
                 "selective.json", "supervisor.json", "device.json"):
        _copy(work, name, out, roots)
    _copy(work, "cost.json", out, roots)
    raw = read_jsonl(work / "raw.jsonl")
    family_rows = []
    for row in raw:
        routing_row = row.get("routing") or {}
        family_rows.append({
            "checkpoint": row.get("checkpoint"),
            "language": row.get("language"),
            "panel_id": row.get("panel_id"),
            "r1_nll_sum": row.get("r1_nll_sum"),
            "r2_nll_sum": row.get("r2_nll_sum"),
            "target_bytes": row.get("bytes"),
            "argmax_disagreement": row.get("argmax_disagree"),
            "overlap_counts": routing_row.get("overlap_counts"),
            "overlap_mean": routing_row.get("overlap_mean"),
            "jaccard_mean": routing_row.get("jaccard_mean"),
            "layers": routing_row.get("layer_metrics"),
        })
    write_json(out / "routing-families.json", {
        "schema": "splot-T0101-routing-families-v1",
        "families": family_rows,
        "created_utc": utc(),
    })
    write_json(out / "scope.json", scope)
    write_json(out / "regression.json", regression)
    metrics = read_jsonl(work / "metrics.jsonl")
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in metrics:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False) + "\n")
    log_text = ""
    if (work / "worker.log").is_file():
        lines = (work / "worker.log").read_text(
            encoding="utf-8", errors="replace").splitlines()
        log_text = sanitize("\n".join(lines[-2000:]), *roots)
    (out / "execution.log").write_text("\n".join([
        "T0101/001 recurrent expert diversity and offline selective depth",
        f"started {run.get('started_utc')} deadline {run.get('deadline_utc')}",
        f"source {source} task {task}",
        f"worker stop {stop}",
        "no raw token IDs, text, routes or logits published",
        "", "--- worker log (sanitized tail) ---", log_text]) + "\n",
        encoding="utf-8")

    identity_ok = bool(identity and identity.get("checkpoints")
                       and panel_check and panel_check.get("all_match"))
    panel_ok = bool(panel and panel.get("panel_count") == 64
                    and panel.get("families") == {"en": 32, "pl": 32}
                    and panel_check and panel_check.get("families") == 64)
    parity_rows = (parity or {}).get("checks", [])
    parity_ok = bool(parity_rows and parity.get("all_pass")
                     and len(parity_rows) == 128
                     and all(item.get("pass") for item in parity_rows))
    oracle_rows = (oracle or {}).get("checks", [])
    oracle_ok = bool(oracle_rows and oracle.get("all_pass")
                     and len(oracle_rows) == 128
                     and all(item.get("pass") for item in oracle_rows))
    diversity_ok = bool(
        routing and routing.get("checkpoints", {}).get("147m")
        and routing.get("checkpoints", {}).get("100m")
        and shuffled and shuffled.get("checkpoints", {}).get("147m")
        and shuffled.get("checkpoints", {}).get("100m"))
    split_ok = bool(split and all(
        len(block["calibration"]) == 16 and len(block["assessment"]) == 16
        and not (set(block["calibration"]) & set(block["assessment"]))
        for block in split.get("languages", {}).values())
        and len(split.get("languages", {})) == 2)
    selective_ok = bool(selective and selective.get("candidates")
                        and all(item.get("per_language", {}).get("en")
                                and item.get("per_language", {}).get("pl")
                                for item in selective["candidates"]))
    gate_any = bool(selective and selective.get("gate_any"))
    cost_ok = bool(selective and selective.get("candidates")
                   and all(item.get("cost_model", {}).get("en")
                           and item.get("cost_model", {}).get("pl")
                           for item in selective["candidates"]))
    uncertainty_ok = bool(selective and selective.get("candidates")
                          and all(
                              item["pooled"].get("reps") == 10000
                              and item["pooled"].get("seed") == 42
                              and all(item["per_language"][language][
                                  "bootstrap"].get("reps") == 10000
                                  for language in ("en", "pl"))
                              for item in selective["candidates"]))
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
            "Only tools/t0101*, tests/test_t0101*, the T0101 REP attempt and "
            "the append-only results index changed." if scope["pass"]
            else "Outside authorized scope: "
                 + ", ".join(scope["outside_allowed_scope"]),
            ["scope.json"]),
        "identity": _check(
            "passed" if identity_ok else "blocked",
            "Both T0099 checkpoints matched SHA/size, strict weights-only load, "
            "FP32 dtypes, config/parameter digests, parameters, stage and "
            "cursors; the T0100 panel labels and byte denominators matched."
            if identity_ok else "Weight or panel identity incomplete.",
            ["identity.json", "panel-check.json"]),
        "panel": _check(
            "passed" if panel_ok else "blocked",
            "The original T0100 panel is reused: 64 prose families (32 EN / "
            "32 PL), one frozen A input per family at both milestones, all "
            "label and denominator hashes verified." if panel_ok
            else "Panel coverage or hashes incomplete.",
            ["panel.json", "panel-check.json"]),
        "parity": _check(
            "passed" if parity_ok else ("failed" if parity_rows else "blocked"),
            "128 joint-vs-standalone R1/R2 checks, one A input per family per "
            "checkpoint, all within 1e-5." if parity_ok
            else "Parity missing or above tolerance.",
            ["parity.json"]),
        "routing_oracle": _check(
            "passed" if oracle_ok else ("failed" if oracle_rows else "blocked"),
            "128 routing records validated: exact position alignment, top-2 "
            "distinct IDs, router probability sums, selected-ID order and "
            "normalized weights." if oracle_ok
            else "Routing oracle missing or failed.",
            ["routing-oracle.json"]),
        "diversity": _check(
            "passed" if diversity_ok else "blocked",
            "0/1/2 shared experts, Jaccard, entropy/load/utilization, selected "
            "weight and margin changes, within-language/layer shuffled "
            "reference (100 permutations, seed 42), and per-target NLL change "
            "grouped by overlap per layer for both checkpoints." if diversity_ok
            else "Diversity or shuffled reference incomplete.",
            ["routing.json", "shuffled.json", "routing-families.json"]),
        "split_integrity": _check(
            "passed" if split_ok else "blocked",
            "Frozen SHA-256 split: 16 calibration and 16 assessment families "
            "per language, disjoint, before assessment scores." if split_ok
            else "Split incomplete or overlapping.",
            ["split.json", "thresholds.json"]),
        "selective_quality": _check(
            "passed" if selective_ok else "blocked",
            f"All always/random/entropy/margin candidates computed on the "
            f"assessment split; exploratory gate any_pass={gate_any}. A "
            "negative gate is a completed measurement." if selective_ok
            else "Selective-depth candidates incomplete.",
            ["selective.json"]),
        "cost_model": _check(
            "passed" if cost_ok else "blocked",
            "Optimistic savings from assessment exit fraction and T0100 "
            "standalone A-shape cost, with explicit token-independent, "
            "no-cache/state and no-overhead assumptions; no latency claim."
            if cost_ok else "Cost model incomplete.",
            ["selective.json", "cost.json"]),
        "uncertainty": _check(
            "passed" if uncertainty_ok else "blocked",
            "10,000 whole-family paired bootstrap resamples, seed 42, pooled "
            "and both languages; one-sided 95% upper bounds." if uncertainty_ok
            else "Bootstrap evidence incomplete.",
            ["selective.json"]),
        "resource_safety": _check(
            "passed" if safety_ok else ("failed" if supervisor else "blocked"),
            "Foreground supervisor sampled at most 5 s; memory level >=30, "
            "RSS <=5 GiB, MPS <=3 GiB, disk >=20 GB, no swap growth/orphan."
            if safety_ok else ("Supervisor evidence absent."
                               if supervisor is None
                               else "Resource gate failed."),
            ["supervisor.json", "device.json"]),
        "regression": _check(
            regression["status"],
            f"Focused T0101 tests exit {regression['focused_tests']['exit_code']}"
            f"; full CPU CI {regression['full_cpu_ci'].get('status')}.",
            ["regression.json"]),
    }
    try:
        import t0093_study as study
        scan = study.privacy_scan(out)
    except Exception as exc:
        scan = {"files_scanned": 0, "findings": [type(exc).__name__]}
    scan["schema"] = "splot-T0101-privacy-v1"
    write_json(out / "privacy-check.json", scan)
    privacy_ok = not scan.get("findings")
    checks["privacy"] = _check(
        "passed" if privacy_ok else "failed",
        f"{scan.get('files_scanned', 0)} evidence files scanned; no raw text, "
        "token IDs, routes, weights, logits, private paths or secrets."
        if privacy_ok else "Privacy findings remain.",
        ["privacy-check.json"])
    statuses = {key: value["status"] for key, value in checks.items()}
    if "failed" in statuses.values():
        status = "failed"
    elif all(value == "passed" for value in statuses.values()):
        status = "passed"
    else:
        status = "blocked"
    summary = [
        "# T0101/001 — recurrent expert diversity and conditional depth",
        "",
        f"**Task:** T0101/001 · issue #335 · **Class:** IMP+VAL",
        f"**Instruction commit:** `{task}`",
        f"**Tested/source commit:** `{source}`",
        "**Host:** Apple M4, 16 GiB, macOS arm64 · **Device:** CPU",
        f"**Attempt:** {ATTEMPT:03d} · **Status:** **{status}**",
        f"**UTC start/deadline:** {run.get('started_utc')} / "
        f"{run.get('deadline_utc')}",
        "",
        "## Outcome",
        "",
        "This screen measures whether the second recurrent pass changes expert "
        "routing in a way associated with its NLL gain, and whether R1 "
        "confidence can selectively skip R2 at matched quality. It is offline "
        "and hypothetical; no adaptive decoder is implemented and no latency "
        "or default claim follows.",
        "",
        "## Routing diversity",
        "",
        "Per-layer 0/1/2 overlap, Jaccard, entropy/load/utilization, selected "
        "weight and margin changes, and the 100-permutation shuffled reference "
        "are in `routing.json` and `shuffled.json`.",
        "",
        "## Selective-depth candidates",
        "",
        *_selective_rows(selective or {}),
        "",
        f"Exploratory gate any_pass: **{gate_any}**. The gate requires a "
        "one-sided 95% upper bound <=0.005 pooled and <=0.01 per language, "
        "with at least 25% assessment exits per language. All candidates are "
        "reported; this is not a multiple-testing confirmation.",
        "",
        "## Verification",
        "",
        f"- Checks: `{json.dumps(statuses, sort_keys=True)}`",
        f"- Worker stop: `{json.dumps(stop, sort_keys=True)}`",
        "",
        "## Limitations",
        "",
        "- One seed, one T512-trained partial trajectory, prose dev only.",
        "- Token-wise selection ignores recurrent state/cache dependence and "
        "actual implementation cost.",
        "- Routing associations are not causal routing benefit.",
        "- No 1B, long-context, production, latency or general claim.",
        "",
        "## Next action",
        "",
        "No merge, adoption, default change, adaptive decoder or automatic "
        "next task. A follow-up requires a reviewed specification and owner "
        "authorization.",
    ]
    (out / "summary.md").write_text("\n".join(summary) + "\n",
                                    encoding="utf-8")
    environment = {
        "schema": "splot-T0101-environment-v1",
        "host": "Apple M4 MacBook, 16 GiB", "device": "cpu",
        "python": sys.version.split()[0],
        "torch": (device or {}).get("torch_version"),
        "seed": 42, "precision": "fp32",
        "created_utc": run.get("started_utc"),
    }
    write_json(out / "environment.json", environment)
    result = {
        "schema_version": 1, "task_id": TASK, "attempt": ATTEMPT,
        "task_commit": task, "source_commit": source, "tested_commit": source,
        "status": status, "checks": checks,
        "deviations": [] if status == "passed" else [
            "Incomplete or failed checks are explicit; no incomplete-panel "
            "inference was made."],
        "limitations": [
            "One seed, T512-trained partial instrument, prose dev only.",
            "Offline token-wise selection; no state/cache or latency model.",
            "Routing associations are not causal benefit.",
        ],
        "external_artifacts": _external(identity),
    }
    write_json(out / "result.json", result)
    result["files"] = {path.name: sha_file(path)
                       for path in sorted(out.iterdir())
                       if path.is_file() and path.name != "result.json"}
    write_json(out / "result.json", result)
    return {"assembled": True, "path": str(out), "status": status,
            "checks": statuses, "gate_any": gate_any,
            "files": len(result["files"])}
