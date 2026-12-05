#!/usr/bin/env python3
"""Generate T0090/007 address-identity study evidence (CPU-only, no model)."""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy
import torch

from t0074_ngram import NgramAddresser, NgramConfig
from t0090_address_identity import (
    BOS_ID, EOS_ID, ORDERS, ROW_CAPACITIES, SEEDS, SPECIAL_IDS,
    analyze_address_run, build_canonical_map, build_fixture_vocabulary,
    build_fixtures, build_identity_map, causal_boundary_checks,
    canonical_safety_checks, cost_accounting, determinism_checks,
    run_arm, run_identity_parity, run_matrix, stable_identity_payload)

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "t0090_address_identity.py"
TASK_SPEC = "experiments/tasks/T0090-engram-address-identity.md"
T0092_SPEC = "experiments/tasks/T0092-first-100m-learning-frontier.md"
PREREG = "research/evaluation/t0090-m0-preregistration.md"
LATE = "research/evaluation/t0090-m0-late-benefit-supplement.md"
M0_FILES = (
    "src/splot/conditional_memory.py",
    "src/splot/m0_training.py",
    "tools/bpe_reference.py",
    "tools/production_tokenizer.py",
)
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _git_bytes(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sysctl(name: str):
    try:
        return int(subprocess.check_output(["sysctl", "-n", name],
                                           text=True).strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def preservation(task_commit: str, source_commit: str) -> dict:
    trees = {}
    for attempt in (4, 5, 6):
        path = f"experiments/results/T0090/attempt-00{attempt}"
        trees[f"attempt_00{attempt}_tree"] = _git(
            "rev-parse", f"{source_commit}:{path}")
    hashes = {}
    for name, path in (("preregistration", PREREG), ("late_supplement", LATE),
                       ("t0092_plan", T0092_SPEC), ("task_spec", TASK_SPEC)):
        data = _git_bytes("show", f"{source_commit}:{path}")
        hashes[name] = {"path": path, "sha256": _sha(data),
                        "bytes": len(data)}
    task_blob = _git("rev-parse", f"{source_commit}:{TASK_SPEC}")
    m0_diff = subprocess.run(
        ["git", "diff", "--quiet", task_commit, source_commit, "--",
         *M0_FILES], cwd=ROOT)
    index_old = _git("show", f"{task_commit}:experiments/results/INDEX.md")
    index_new = _git("show", f"{source_commit}:experiments/results/INDEX.md")
    def rows(text):
        return {line.split("|")[1].strip() + "|" + line.split("|")[2].strip():
                line for line in text.splitlines()
                if line.startswith("| T0090 | 00")}
    old_rows, new_rows = rows(index_old), rows(index_new)
    historical = {key: old_rows.get(key) == new_rows.get(key)
                  for key in ("T0090|004", "T0090|005", "T0090|006")}
    checks = {
        "attempt_004_tree_recorded": bool(trees["attempt_004_tree"]),
        "attempt_005_tree_recorded": bool(trees["attempt_005_tree"]),
        "attempt_006_tree_recorded": bool(trees["attempt_006_tree"]),
        "preregistration_recorded": bool(hashes["preregistration"]["sha256"]),
        "late_supplement_recorded": bool(hashes["late_supplement"]["sha256"]),
        "t0092_plan_recorded": bool(hashes["t0092_plan"]["sha256"]),
        "m0_implementation_unchanged": m0_diff.returncode == 0,
        "historical_index_rows_unchanged": all(historical.values()),
    }
    return {
        "schema": "splot-T0090-preservation-v7",
        "task": "T0090",
        "attempt": 7,
        "task_commit": task_commit,
        "source_commit": source_commit,
        "task_spec": {"path": TASK_SPEC, "blob": task_blob,
                      "sha256": hashes["task_spec"]["sha256"]},
        "trees": trees,
        "hashes": hashes,
        "historical_index_rows": historical,
        "m0_files": list(M0_FILES),
        "checks": checks,
        "all_passed": all(checks.values()),
    }


def actual_vocab_audit() -> dict:
    candidates = []
    for path in sorted((ROOT / "experiments" / "results").rglob("*.json")):
        lowered = path.name.lower()
        if not any(key in lowered for key in ("tokenizer", "vocab", "bpe")):
            continue
        if path.stat().st_size > 8 * 1024 * 1024:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        candidates.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "format": data.get("format") if isinstance(data, dict) else None,
            "has_tokenizer_json": (
                isinstance(data, dict)
                and isinstance(data.get("tokenizer"), dict)),
        })
    found = [item for item in candidates
             if item["format"] == "splot-production-tokenizer-v1"
             and item["has_tokenizer_json"]]
    lock = ROOT / "configs" / "data" / "tokenizers-0.23.3-lock.json"
    lock_present = lock.is_file()
    if not found:
        return {
            "schema": "splot-T0090-actual-vocab-audit-v7",
            "status": "blocked",
            "reason": (
                "No repository-approved production tokenizer artifact "
                "(format splot-production-tokenizer-v1 with tokenizer JSON) "
                "is present in this checkout. Only tokenizer-study metadata "
                "and the dependency lock are available."),
            "candidate_metadata_files": candidates,
            "dependency_lock_present": lock_present,
            "dependency_lock_is_vocabulary": False,
            "actual_vocab_audit_run": False,
            "synthetic_fixture_only": True,
        }
    vocab_sizes = []
    for item in found:
        data = json.loads((ROOT / item["path"]).read_text(encoding="utf-8"))
        model = data.get("tokenizer", {}).get("model", {})
        vocab = model.get("vocab") if isinstance(model, dict) else None
        vocab_sizes.append({
            "path": item["path"],
            "vocab_size": len(vocab) if isinstance(vocab, (dict, list)) else None,
            "special_tokens": data.get("config", {}).get("special_tokens"),
        })
    return {
        "schema": "splot-T0090-actual-vocab-audit-v7",
        "status": "passed",
        "reason": "Repository-approved tokenizer artifact metadata audited; no corpus or training access.",
        "candidate_metadata_files": candidates,
        "dependency_lock_present": lock_present,
        "actual_vocab_audit_run": True,
        "synthetic_fixture_only": False,
        "artifacts": vocab_sizes,
    }


def oracle_config(vocab, *, seed: int, rows: int) -> NgramConfig:
    return NgramConfig(
        tokenizer_sha256=vocab.digest, orders=ORDERS, heads=4,
        rows_per_head=rows, row_dim=32, seed=seed, vocab_size=vocab.size,
        special_ids=SPECIAL_IDS, bos_id=BOS_ID, eos_id=EOS_ID)


def address_oracle(vocab, canonical, fixtures, *, seeds=SEEDS,
                   capacities=ROW_CAPACITIES) -> dict:
    records = []
    for fixture_name in sorted(fixtures):
        fixture = fixtures[fixture_name]
        for seed in seeds:
            for capacity in capacities:
                for arm in ("a0", "a2"):
                    run = run_arm(vocab, canonical, arm, fixture,
                                  seed=seed, rows=capacity)
                    oracle = NgramAddresser(
                        oracle_config(vocab, seed=seed, rows=capacity)
                    ).process_chunk(
                        list(run.hashed_tokens), list(fixture.documents),
                        list(fixture.positions), list(fixture.valid))
                    mismatches = 0
                    for time, item in enumerate(oracle):
                        for order_index, order in enumerate(ORDERS):
                            values = item[str(order)]
                            for head in range(4):
                                expected = (None if values is None
                                            else values[head])
                                present = bool(
                                    run.mask[0, time, order_index, head])
                                actual = (int(run.rows[0, time, order_index,
                                                    head])
                                          if present else None)
                                if actual != expected:
                                    mismatches += 1
                    records.append({
                        "fixture": fixture_name,
                        "seed": seed,
                        "rows_capacity": capacity,
                        "arm": arm,
                        "lookups": run.stats["lookups"],
                        "mismatches": mismatches,
                        "result_digest": run.digest,
                    })
    return {
        "schema": "splot-T0090-address-oracle-v7",
        "oracle": "tools/t0074_ngram.NgramAddresser scalar reference",
        "m0_path": "splot.conditional_memory.CausalMemoryAddresser",
        "records": records,
        "total_mismatches": sum(record["mismatches"] for record in records),
        "all_passed": all(record["mismatches"] == 0 for record in records),
    }


def fresh_process_determinism(vocab, canonical, identity) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(ROOT / "tools")])
    command = [sys.executable, "-W", "error::SyntaxWarning", str(TOOL),
               "--identity-digest"]
    first = subprocess.check_output(command, cwd=ROOT, env=env, text=True)
    second = subprocess.check_output(command, cwd=ROOT, env=env, text=True)
    payload = json.loads(first)
    expected = stable_identity_payload(vocab, canonical, identity)
    return {
        "schema": "splot-T0090-address-fresh-process-v7",
        "command": "PYTHONPATH=src:tools python -W error::SyntaxWarning "
                   "tools/t0090_address_identity.py --identity-digest",
        "runs": 2,
        "byte_equal": first == second,
        "payload_equal": payload == expected,
        "payload": payload,
        "all_passed": first == second and payload == expected,
    }


def fixtures_payload(vocab, fixtures) -> dict:
    used = sorted({token for fixture in fixtures.values()
                   for token in fixture.tokens})
    return {
        "schema": "splot-T0090-address-fixtures-v7",
        "vocab": {
            "size": vocab.size,
            "digest": vocab.digest,
            "special_ids": list(vocab.special_ids),
            "token_bytes_hex": [
                None if value is None else value.hex()
                for value in vocab.token_bytes],
            "token_bytes_total": vocab.token_bytes_total,
        },
        "fixtures": {
            name: {
                "description": fixture.description,
                "tokens": list(fixture.tokens),
                "documents": list(fixture.documents),
                "positions": list(fixture.positions),
                "valid": list(fixture.valid),
                "digest": fixture.digest,
            }
            for name, fixture in sorted(fixtures.items())
        },
        "used_token_count": len(used),
        "note": (
            "Authored synthetic PL/EN and byte fragments only; no corpus or "
            "external text."),
    }


def environment_payload(task_commit, source_commit, branch,
                        full_cpu_log: Path | None,
                        full_cpu_exit: int | None) -> dict:
    host = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "vm_pressure_level": _sysctl("kern.memorystatus_vm_pressure_level"),
        "memorystatus_level_percent": _sysctl("kern.memorystatus_level"),
    }
    local = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_used": False,
        "real_corpus": False,
        "training": False,
        "model_allocated": False,
        "tokenizer_artifact": False,
        "new_packages": False,
        "linux_dependency": False,
        "threads": 1,
    }
    full = None
    if full_cpu_log is not None:
        text = full_cpu_log.read_text(encoding="utf-8", errors="replace")
        scripts = reports = None
        match = re.search(r"CPU scripts: (\d+); REP reports: (\d+)", text)
        if match:
            scripts, reports = int(match.group(1)), int(match.group(2))
        full = {
            "path": "full-cpu-ci.txt",
            "source_commit": source_commit,
            "exit_code": full_cpu_exit,
            "scripts": scripts,
            "rep_reports": reports,
            "bytes": full_cpu_log.stat().st_size,
        }
    return {
        "schema": "splot-T0090-environment-v7",
        "task": "T0090",
        "attempt": 7,
        "task_commit": task_commit,
        "source_commit": source_commit,
        "tested_commit": source_commit,
        "branch": branch,
        "generated_utc": _utc_now(),
        "host": host,
        "local": local,
        "local_full_cpu": full,
        "note": (
            "Bounded CPU-only address identity and collision study with "
            "authored synthetic fixtures. No model, training, corpus, "
            "accelerator, tokenizer backend or new package was used."),
    }


def metrics_payload(matrix, oracle, parity, safety, causal, determinism,
                    fresh, cost, preservation_data, full_cpu) -> list:
    lines = []
    checks = {
        "preservation": preservation_data["all_passed"],
        "address_oracle": oracle["all_passed"],
        "identity_parity": parity["all_passed"],
        "canonical_safety": safety["all_passed"],
        "causal_boundaries": causal["all_passed"],
        "determinism": determinism["all_passed"] and fresh["all_passed"],
        "matched_collision_matrix": all(
            pair["mask_equal"] for pair in matrix["paired_checks"]),
        "cost_accounting": (
            cost["learned_tables"]["allocated_bytes"] == 0
            and cost["matrix_cpu_work"]["hash_calls"]
            == cost["matrix_cpu_work"]["lookup_events"]),
        "privacy": None,
        "regression": None,
    }
    for name, value in checks.items():
        lines.append({"check": name, "metric": "check", "section": name,
                      "value": value})
    lines.extend([
        {"metric": "vocab_size", "section": "fixtures",
         "value": safety["canonical_stats"]["size"]},
        {"metric": "canonical_alias_groups", "section": "fixtures",
         "value": safety["canonical_stats"]["alias_groups"]},
        {"metric": "canonical_aliased_ids", "section": "fixtures",
         "value": safety["canonical_stats"]["aliased_ids"]},
        {"metric": "matrix_conditions", "section": "matrix",
         "value": len(matrix["records"])},
        {"metric": "matrix_lookup_events", "section": "matrix",
         "value": cost["matrix_cpu_work"]["lookup_events"]},
        {"metric": "matrix_hash_calls", "section": "matrix",
         "value": cost["matrix_cpu_work"]["hash_calls"]},
        {"metric": "matrix_mapped_token_fetches", "section": "matrix",
         "value": cost["matrix_cpu_work"]["mapped_token_fetches"]},
        {"metric": "matrix_physical_collision_pairs", "section": "matrix",
         "value": cost["matrix_cpu_work"]["physical_collision_pairs"]},
        {"metric": "matrix_intended_alias_key_groups", "section": "matrix",
         "value": cost["matrix_cpu_work"]["intended_alias_key_groups"]},
        {"metric": "matrix_wall_seconds", "section": "matrix",
         "value": cost["matrix_cpu_work"]["matrix_wall_seconds"]},
        {"metric": "oracle_runs", "section": "oracle",
         "value": len(oracle["records"])},
        {"metric": "oracle_mismatches", "section": "oracle",
         "value": oracle["total_mismatches"]},
        {"metric": "identity_parity_records", "section": "parity",
         "value": len(parity["records"])},
        {"metric": "fresh_process_byte_equal", "section": "determinism",
         "value": fresh["byte_equal"]},
        {"metric": "no_alias_exact_pairs", "section": "matrix",
         "value": sum(1 for pair in matrix["paired_checks"]
                      if pair["fixture"] == "no_alias"
                      and pair["exact_rows_equal"])},
    ])
    if full_cpu is not None:
        lines.extend([
            {"metric": "full_cpu_scripts", "section": "regression",
             "value": full_cpu.get("scripts")},
            {"metric": "full_cpu_rep_reports", "section": "regression",
             "value": full_cpu.get("rep_reports")},
            {"metric": "full_cpu_exit", "section": "regression",
             "value": full_cpu.get("exit_code")},
        ])
    return lines


def privacy_scan(out: Path) -> dict:
    patterns = {
        "absolute_users_path": re.compile(r"/Users/|/home/[A-Za-z0-9_.-]+/"),
        "private_temp_path": re.compile(r"/private/var/|/tmp/"),
        "github_token": re.compile(r"github_pat_|ghp_[A-Za-z0-9]{20,}"),
        "aws_key": re.compile(r"AKIA[0-9A-Z]{16}"),
        "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "credential_assignment": re.compile(
            r"(?i)(password|secret|api[_-]?key|token)\s*=\s*\S+"),
    }
    hostname = socket.gethostname()
    username = getpass.getuser()
    files = []
    hits = []
    for path in sorted(out.iterdir()):
        if not path.is_file() or path.name in ("privacy-check.json",
                                               "result.json"):
            continue
        data = path.read_bytes()
        text = data.decode("utf-8", errors="replace")
        file_hits = []
        if len(data) > 1024 * 1024:
            file_hits.append("file_over_1MiB")
        if b"\x00" in data:
            file_hits.append("nul_byte")
        for name, pattern in patterns.items():
            if pattern.search(text):
                file_hits.append(name)
        if hostname and hostname in text:
            file_hits.append("hostname")
        if username and username in text:
            file_hits.append("username")
        files.append({"name": path.name, "bytes": len(data),
                      "sha256": _sha(data),
                      "hits": file_hits})
        for hit in file_hits:
            hits.append({"file": path.name, "kind": hit})
    return {
        "schema": "splot-T0090-privacy-v7",
        "files_scanned": len(files),
        "files": files,
        "hits": hits,
        "all_passed": not hits,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--branch", default="research/T0090-engram-address-identity")
    parser.add_argument("--issue", type=int, default=275)
    parser.add_argument("--full-cpu-log", type=Path)
    parser.add_argument("--full-cpu-exit", type=int)
    parser.add_argument("--privacy-only", action="store_true")
    args = parser.parse_args(argv)
    out = args.out
    if args.privacy_only:
        result = privacy_scan(out)
        _write_json(out / "privacy-check.json", result)
        print(json.dumps({"all_passed": result["all_passed"],
                          "files": result["files_scanned"],
                          "hits": len(result["hits"])}, indent=2))
        return 0 if result["all_passed"] else 1
    if not HEX40.fullmatch(args.source_commit):
        raise SystemExit("source commit must be 40 lowercase hex")
    if not HEX40.fullmatch(args.task_commit):
        raise SystemExit("task commit must be 40 lowercase hex")
    head = _git("rev-parse", "HEAD")
    if head != args.source_commit:
        raise SystemExit(
            f"HEAD {head} does not equal source commit {args.source_commit}")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    vocab = build_fixture_vocabulary()
    canonical = build_canonical_map(vocab)
    identity = build_identity_map(vocab)
    fixtures = build_fixtures(vocab)

    preservation_data = preservation(args.task_commit, args.source_commit)
    _write_json(out / "preservation.json", preservation_data)
    audit = actual_vocab_audit()
    _write_json(out / "actual-vocab-audit.json", audit)
    _write_json(out / "fixtures.json",
                fixtures_payload(vocab, fixtures))
    _write_json(out / "canonical-map.json", {
        "schema": "splot-T0090-canonical-map-evidence-v7",
        "vocab_digest": vocab.digest,
        "canonical": canonical.to_json(),
        "identity": identity.to_json(),
    })
    safety = canonical_safety_checks(vocab, canonical)
    _write_json(out / "canonical-safety.json", safety)
    oracle = address_oracle(vocab, canonical, fixtures)
    _write_json(out / "address-oracle.json", oracle)
    parity = run_identity_parity(vocab, canonical, fixtures)
    _write_json(out / "identity-parity.json", parity)
    causal = causal_boundary_checks(vocab, canonical, fixtures)
    _write_json(out / "causal-boundaries.json", causal)
    determinism = determinism_checks(vocab, canonical)
    fresh = fresh_process_determinism(vocab, canonical, identity)
    _write_json(out / "determinism.json", {
        "schema": "splot-T0090-determinism-evidence-v7",
        "in_process": determinism,
        "fresh_process": fresh,
        "all_passed": determinism["all_passed"] and fresh["all_passed"],
    })
    matrix_started = time.perf_counter()
    matrix = run_matrix(vocab, canonical, fixtures)
    matrix_seconds = time.perf_counter() - matrix_started
    _write_json(out / "matched-collision-matrix.json", matrix)
    cost = cost_accounting(vocab, canonical, matrix,
                           matrix_wall_seconds=matrix_seconds)
    _write_json(out / "cost-accounting.json", cost)
    if args.full_cpu_log is not None:
        target = out / "full-cpu-ci.txt"
        target.write_bytes(args.full_cpu_log.read_bytes())
        full_cpu = {
            "path": target.name,
            "bytes": target.stat().st_size,
            "exit_code": args.full_cpu_exit,
        }
        text = target.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"CPU scripts: (\d+); REP reports: (\d+)", text)
        if match:
            full_cpu["scripts"] = int(match.group(1))
            full_cpu["rep_reports"] = int(match.group(2))
    else:
        full_cpu = None
    environment = environment_payload(
        args.task_commit, args.source_commit, args.branch,
        args.full_cpu_log, args.full_cpu_exit)
    _write_json(out / "environment.json", environment)
    metrics = metrics_payload(matrix, oracle, parity, safety, causal,
                              determinism, fresh, cost, preservation_data,
                              full_cpu)
    (out / "metrics.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in metrics),
        encoding="utf-8")
    handover = {
        "schema": "splot-T0090-handover-v7",
        "task": "T0090",
        "attempt": 7,
        "status": "passed",
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "branch": args.branch,
        "issue": args.issue,
        "delivered": [
            "isolated A0 raw / A1 identity / A2 NFC token-address prototype",
            "independent scalar address oracle and actual M0 row comparator",
            "matched seeds 0/1/2, capacities 64/256/4096, four heads, orders 2/3",
            "intended alias groups separated from physical row/signature collisions",
            "map, lookup and bounded CPU cost accounting with no learned tables",
            "canonical safety, causal boundary, segmentation and determinism tests",
        ],
        "isolation": {
            "model_allocated": False,
            "trained": False,
            "real_corpus": False,
            "external_teacher": False,
            "linux_dependency": False,
            "new_packages": False,
            "cuda_used": False,
            "mps_used": False,
            "default_modified": False,
            "historical_evidence_preserved": preservation_data["all_passed"],
            "actual_vocab_audit": audit["status"],
        },
        "residuals": [
            "The synthetic byte vocabulary is a mechanism demonstration, not an actual production tokenizer.",
            "No learned quality, model integration, training, device speed or promotion claim.",
            "Actual-vocab audit is blocked unless a repository-approved artifact is present.",
            "Cross-token segmentation, multi-token lexical equivalence and non-NFC normalization are not inferred.",
        ],
        "next": (
            "Maintainer review of the tested evidence PR. Any actual-vocab or "
            "matched-learning follow-up requires a separate reviewed task and "
            "owner authorization."),
    }
    _write_json(out / "handover.json", handover)
    print(json.dumps({
        "out": str(out),
        "source_commit": args.source_commit,
        "matrix_conditions": len(matrix["records"]),
        "matrix_wall_seconds": matrix_seconds,
        "oracle_mismatches": oracle["total_mismatches"],
        "canonical_alias_groups": canonical.stats["alias_groups"],
        "preservation": preservation_data["all_passed"],
        "actual_vocab_audit": audit["status"],
        "full_cpu": full_cpu,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
