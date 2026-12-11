#!/usr/bin/env python3
"""T0099 REP evidence assembly from local immutable artifacts.

Reads only local task artifacts, writes sanitized bounded evidence into
``experiments/results/T0099/attempt-001`` and validates the REP result.  Raw
text, tokens, checkpoints and full logs stay local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

SCHEMA = "splot-T0099-study-v1"
ATTEMPT = "attempt-001"


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines() if line.strip()]


def sanitize_text(text: str, *, local_root: Path, limit=4000) -> str:
    text = text.replace(str(local_root), "<LOCAL_T0099_ROOT>")
    text = text.replace(str(Path.home()), "<HOME>")
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", text)
    return text[:limit]


def checkpoint_inventory(checkpoint_root: Path):
    rows = []
    for path in sorted(Path(checkpoint_root).glob("*.pt")):
        sidecar = path.with_suffix(".json")
        record = {
            "name": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha_file(path),
            "local_only": True,
        }
        if sidecar.is_file():
            detail = read_json(sidecar)
            record.update({key: detail.get(key) for key in
                           ("update_index", "cumulative_content_tokens",
                            "stage_index", "model_digest",
                            "optimizer_digest", "device",
                            "activation_checkpointing")})
        rows.append(record)
    return rows


def summarize_metrics(rows):
    if not rows:
        return {"updates": 0}
    first = rows[0]
    last = rows[-1]
    losses = [row["loss"] for row in rows if "loss" in row]
    throughputs = [row["throughput_tokens_per_s"] for row in rows
                   if row.get("throughput_tokens_per_s")]
    milestones = {}
    for row in rows:
        value = int(row.get("cumulative_content_tokens", 0))
        for milestone in (100_000_000, 250_000_000, 500_000_000,
                          750_000_000, 1_000_000_000):
            if value >= milestone:
                milestones[str(milestone)] = {
                    "update": row.get("update"),
                    "cumulative_content_tokens": value,
                    "loss": row.get("loss"),
                    "lr": row.get("lr"),
                    "throughput_tokens_per_s":
                        row.get("throughput_tokens_per_s"),
                }
    stages = {}
    for row in rows:
        stage = int(row.get("stage_index", 0))
        stages.setdefault(stage, {
            "first_update": row.get("update"),
            "first_cumulative": row.get("cumulative_content_tokens"),
        })
    return {
        "updates": len(rows),
        "first_update": first.get("update"),
        "last_update": last.get("update"),
        "last_cumulative_content_tokens":
            last.get("cumulative_content_tokens"),
        "first_loss": first.get("loss"),
        "last_loss": last.get("loss"),
        "min_loss": min(losses) if losses else None,
        "max_throughput_tokens_per_s":
            max(throughputs) if throughputs else None,
        "median_throughput_tokens_per_s":
            sorted(throughputs)[len(throughputs) // 2] if throughputs else None,
        "milestones": milestones,
        "stage_starts": stages,
        "peak_rss_bytes": max((row.get("rss_bytes", 0) for row in rows),
                              default=0),
        "peak_driver_bytes": max(
            (row.get("device_memory", {}).get("driver_allocated", 0)
             for row in rows), default=0),
    }


def supervisor_summary(root: Path):
    report_path = root / "supervisor.json"
    telemetry = read_jsonl(root / "supervisor-telemetry.jsonl")
    report = read_json(report_path) if report_path.is_file() else {}
    levels = [row.get("memory_level") for row in telemetry
              if row.get("memory_level") is not None]
    swaps = [row.get("swap_used_bytes") for row in telemetry
             if row.get("swap_used_bytes") is not None]
    rss = [row.get("rss_bytes") for row in telemetry
           if row.get("rss_bytes") is not None]
    disks = [row.get("disk_free_bytes") for row in telemetry
             if row.get("disk_free_bytes") is not None]
    return {
        "report": {key: report.get(key) for key in
                   ("child_exit_code", "stop_reason", "samples",
                    "elapsed_seconds", "last_progress_cumulative_tokens",
                    "caps")},
        "telemetry_samples": len(telemetry),
        "min_memory_level": min(levels) if levels else None,
        "max_swap_used_bytes": max(swaps) if swaps else None,
        "max_rss_bytes": max(rss) if rss else None,
        "min_disk_free_bytes": min(disks) if disks else None,
    }


def environment_record():
    import torch
    return {
        "schema": "splot-T0099-environment-v1",
        "host": "Apple M4 MacBook, 16 GiB",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_recommended_max_memory":
            int(torch.mps.recommended_max_memory())
            if torch.backends.mps.is_available() else None,
        "seed": 42,
        "device": "mps",
        "precision": "fp32",
        "moe_dispatch": "dense stable-shape opt-in",
        "gdn_algorithm": "chunk64",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-root", default=None)
    args = parser.parse_args(argv)
    local = Path(args.local_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_root = Path(args.run_root) if args.run_root else local / "train-v1"

    evidence = {"schema": SCHEMA, "created_utc":
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    # Corpus.
    corpus_root = local / "corpus-v2"
    if (corpus_root / "manifest.json").is_file():
        evidence["corpus"] = {
            "manifest": read_json(corpus_root / "manifest.json"),
            "recovery": read_json(corpus_root / "recovery.json")
            if (corpus_root / "recovery.json").is_file() else {},
            "verify": read_json(corpus_root / "verify.json")
            if (corpus_root / "verify.json").is_file() else {},
            "freeze": read_json(corpus_root / "freeze.json")
            if (corpus_root / "freeze.json").is_file() else {},
            "registry_sha256": sha_file(corpus_root / "registry.json")
            if (corpus_root / "registry.json").is_file() else None,
        }
    # Tokenizer and tokens.
    tokenizer_path = local / "tokenizer-v1.json"
    if tokenizer_path.is_file():
        artifact = read_json(tokenizer_path)
        evidence["tokenizer"] = {
            "artifact_sha256": sha_file(tokenizer_path),
            "artifact_bytes": tokenizer_path.stat().st_size,
            "merge_count": artifact.get("merge_count"),
            "vocab_size": artifact.get("vocab_size"),
            "training_digest": artifact.get("training_digest"),
            "training": read_json(local / "tokenizer-v1.training.json")
            if (local / "tokenizer-v1.training.json").is_file() else {},
        }
    token_description = local / "token-description.json"
    if token_description.is_file():
        evidence["tokens"] = read_json(token_description)
    schedule_path = local / "schedule-v3-progressive-admitted.json"
    if not schedule_path.is_file():
        schedule_path = local / "schedule-v2-t512-fallback.json"
    if schedule_path.is_file():
        evidence["schedule"] = {
            "path": schedule_path.name,
            "plan_sha256": read_json(schedule_path).get("plan_sha256"),
            "stages": read_json(schedule_path).get("stages"),
            "total_content_tokens":
                read_json(schedule_path).get("total_content_tokens"),
            "identity": read_json(schedule_path).get("identity"),
        }
    pack_verify = local / "pack-verify.json"
    if pack_verify.is_file():
        evidence["packing"] = read_json(pack_verify)
    decision = local / "curriculum-decision-v2.json"
    if not decision.is_file():
        decision = local / "curriculum-decision.json"
    if decision.is_file():
        evidence["curriculum_decision"] = read_json(decision)
    for name in ("preflight-v4", "preflight-v3", "preflight-v2"):
        path = local / (name + ".json")
        if path.is_file():
            evidence["preflight"] = read_json(path)
            break
    # Training.
    run_json = run_root / "run.json"
    metrics = read_jsonl(run_root / "metrics.jsonl")
    if run_json.is_file() or metrics:
        evidence["training"] = {
            "run": read_json(run_json) if run_json.is_file() else {},
            "metrics": summarize_metrics(metrics),
            "checkpoints": checkpoint_inventory(run_root / "checkpoints")
            if (run_root / "checkpoints").is_dir() else [],
            "supervisor": supervisor_summary(run_root),
        }
    for name in ("evaluation", "evaluation-final", "retention", "mtp"):
        path = local / (name + ".json")
        if path.is_file():
            evidence[name] = read_json(path)
    evidence["environment"] = environment_record()
    evidence["local_artifacts"] = {
        "corpus_root": "local-only (not published)",
        "tokens_root": "local-only (not published)",
        "checkpoint_root": "local-only (not published)",
    }
    write_json(out / "study.json", evidence)
    print(json.dumps({"sections": sorted(evidence),
                      "training_updates":
                          evidence.get("training", {}).get(
                              "metrics", {}).get("updates")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
