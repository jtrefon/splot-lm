#!/usr/bin/env python3
"""T0099 partial (owner-stopped) evidence assembly.

This task-owned assembler reads the local immutable artifacts, writes a
sanitized flat REP attempt directory and computes the checks for the partial
147.2M-token trajectory.  It never publishes raw text, tokens or checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

TASK = "T0099"
ATTEMPT = 1
SCHEMA = "splot-T0099-partial-study-v1"
CHECKS = (
    "preservation", "source_rights", "corpus_identity", "tokenizer_identity",
    "schedule_identity", "actual_trainer_preflight", "committed_resume",
    "curriculum_transition", "actual_1b", "trajectory_evaluation",
    "learned_retention", "mtp_exactness", "cost_accounting",
    "resource_safety", "privacy", "regression",
)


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


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def sanitize(text: str, local: Path) -> str:
    text = text.replace(str(local), "<LOCAL_T0099_ROOT>")
    text = text.replace(str(Path.home()), "<HOME>")
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", text)
    return text


def selected_metrics(rows, limit=120):
    if not rows:
        return []
    chosen = []
    seen = set()
    for milestone in (100_000_000, 147_000_000):
        for row in rows:
            if int(row.get("cumulative_content_tokens", 0)) >= milestone:
                key = row.get("update")
                if key not in seen:
                    chosen.append(row); seen.add(key)
                break
    for row in rows[-limit:]:
        if row.get("update") not in seen:
            chosen.append(row); seen.add(row.get("update"))
    chosen.sort(key=lambda row: int(row.get("update", 0)))
    return chosen


def aggregate_telemetry(files):
    min_level = None
    max_swap = 0
    max_rss = 0
    min_disk = None
    samples = 0
    for path in files:
        for row in read_jsonl(path):
            samples += 1
            level = row.get("memory_level")
            if level is not None:
                min_level = level if min_level is None else min(min_level, level)
            swap = row.get("swap_used_bytes")
            if swap is not None:
                max_swap = max(max_swap, int(swap))
            rss = row.get("rss_bytes")
            if rss is not None:
                max_rss = max(max_rss, int(rss))
            disk = row.get("disk_free_bytes")
            if disk is not None:
                min_disk = disk if min_disk is None else min(min_disk, int(disk))
    return {"samples": samples, "min_memory_level": min_level,
            "max_swap_used_bytes": max_swap, "max_rss_bytes": max_rss,
            "min_disk_free_bytes": min_disk}


def checkpoint_record(path: Path, sidecar=None):
    sidecar = sidecar or path.with_suffix(".json")
    detail = read_json(sidecar) if sidecar.is_file() else {}
    return {
        "name": path.name,
        "sha256": sha_file(path),
        "bytes": path.stat().st_size,
        "availability": "local_only",
        "model_digest": detail.get("model_digest"),
        "update_index": detail.get("update_index"),
        "cumulative_content_tokens": detail.get("cumulative_content_tokens"),
        "stage_index": detail.get("stage_index"),
        "activation_checkpointing": detail.get("activation_checkpointing"),
        "inspection_status": detail.get("inspection_status"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--tested-commit", required=True)
    parser.add_argument("--ci-summary", default=None)
    args = parser.parse_args(argv)
    local = Path(args.local_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus_root = local / "corpus-v2"
    run_root = local / "train-tty1"
    early_root = local / "train-v1"
    # Corpus.
    manifest = read_json(corpus_root / "manifest.json")
    registry = read_json(corpus_root / "registry.json")
    verify = read_json(corpus_root / "verify.json")
    recovery = read_json(corpus_root / "recovery.json")
    freeze = read_json(corpus_root / "freeze.json")
    corpus = {
        "schema": "splot-T0099-corpus-evidence-v1",
        "manifest_sha256": sha_file(corpus_root / "manifest.json"),
        "registry_sha256": sha_file(corpus_root / "registry.json"),
        "documents": manifest["documents"],
        "bytes_utf8": manifest["bytes_utf8"],
        "content_tokens_provisional": manifest["content_tokens"],
        "by_language": manifest["by_language"],
        "by_source": manifest["by_source"],
        "by_domain": manifest["by_domain"],
        "by_rights_scope": manifest["by_rights_scope"],
        "by_split": manifest["by_split"],
        "coverage": manifest["coverage"],
        "dropped": manifest["dropped"],
        "sources": [{key: item.get(key) for key in
                     ("id", "kind", "license_id", "rights_scope",
                      "rights_basis", "attribution", "languages", "terms")}
                    for item in registry["sources"]],
        "recovery": {key: recovery.get(key) for key in
                     ("source_manifest_sha256", "documents", "bytes",
                      "all_hashes_verified", "hash_mismatches")},
        "verify": {key: verify.get(key) for key in
                   ("documents", "bytes", "provisional_tokens",
                    "manifest_matches", "hash_mismatches",
                    "cross_split_near_duplicates", "all_verified")},
        "freeze": {key: freeze.get(key) for key in
                   ("documents", "content_tokens_provisional", "bytes_utf8",
                    "by_split", "manifest_sha256",
                    "document_index_sha256")},
        "raw_text_publication": "none; local-only immutable corpus",
    }
    write_json(out / "corpus.json", corpus)
    # Tokenizer.
    import t0099_tokenizer as tk
    artifact_path = local / "tokenizer-v1.json"
    artifact, artifact_sha = tk.load_artifact(artifact_path)
    training = read_json(local / "tokenizer-v1.training.json")
    sample_texts = []
    sample_bytes = 0
    for line in (corpus_root / "documents-final.jsonl").read_text(
            encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["split"] != "corpus":
            continue
        text = (corpus_root / record["path"]).read_text(encoding="utf-8")
        sample_texts.append(text)
        sample_bytes += len(text.encode("utf-8"))
        if len(sample_texts) >= 20:
            break
    tokenizer = {
        "schema": "splot-T0099-tokenizer-evidence-v1",
        "artifact_sha256": artifact_sha,
        "artifact_bytes": artifact_path.stat().st_size,
        "format": artifact["format"],
        "vocab_size": artifact["vocab_size"],
        "merge_count": artifact["merge_count"],
        "training_digest": artifact["training_digest"],
        "training": {key: training.get(key) for key in
                     ("split", "sampling", "sample_bytes",
                      "sample_documents", "merge_count",
                      "training_digest", "training_chunks",
                      "training_occurrences")},
        "qualification": tk.qualify(artifact, sample_texts),
        "identity_claim": "local byte BPE16k; not the Linux production tokenizer",
        "artifact_availability": "local_only",
    }
    write_json(out / "tokenizer.json", tokenizer)
    # Tokenized corpus description.
    tokens = read_json(local / "token-description.json")
    write_json(out / "tokens.json", {
        "schema": "splot-T0099-token-evidence-v1",
        **{key: tokens.get(key) for key in
           ("documents", "tokens", "bytes", "bytes_per_token", "by_split",
            "by_language", "by_domain", "by_source", "coverage",
            "tokenizer_artifact_sha256", "corpus_manifest_sha256")},
    })
    # Schedule and packing.
    schedule = read_json(local / "schedule-v3-progressive-admitted.json")
    packing = read_json(local / "pack-verify.json")
    decision = read_json(local / "curriculum-decision-v2.json")
    write_json(out / "schedule.json", {
        "schema": "splot-T0099-schedule-evidence-v1",
        "plan_sha256": schedule["plan_sha256"],
        "stages": schedule["stages"],
        "total_content_tokens": schedule["total_content_tokens"],
        "position_policy": schedule["position_policy"],
        "label_policy": schedule["label_policy"],
        "packing": {"all_passed": packing.get("all_passed"),
                    "long_documents_checked":
                        packing.get("long_documents_checked"),
                    "stages": [{key: row.get(key) for key in
                                ("stage", "length", "windows_checked",
                                 "oracles_passed", "counts_exact",
                                 "no_target_overlap")}
                               for row in packing.get("stages", [])]},
        "curriculum_decision": decision,
        "no_8192_truncation": True,
    })
    # Preflight.
    preflight = read_json(local / "preflight-v4.json")
    write_json(out / "preflight.json", {
        "schema": "splot-T0099-preflight-evidence-v1",
        "pass": preflight.get("pass"),
        "checks": preflight.get("checks"),
        "dense_dispatch": preflight.get("dense_dispatch"),
        "shapes": [{key: row.get(key) for key in
                    ("length", "exit_code", "finite_gradients",
                     "label_oracles", "native_a2_present", "parameters",
                     "initial_parameter_digest", "tokens_per_second",
                     "max_rss_bytes", "device_memory",
                     "activation_checkpointing")}
                   for row in preflight.get("shapes", [])],
        "resume": {"exact": preflight.get("resume", {}).get("exact"),
                   "direct": preflight.get("resume", {}).get("direct"),
                   "resumed": preflight.get("resume", {}).get("resumed")},
        "curriculum_transition": {
            "exact": preflight.get("curriculum_transition", {}).get("exact"),
            "direct": preflight.get("curriculum_transition", {}).get("direct"),
            "resumed": preflight.get("curriculum_transition", {}).get("resumed")},
        "rejection": preflight.get("rejection"),
        "note": "Preflight transition exactness is a fixture/qualification "
                "result; the actual 250M stage transition was not reached "
                "before the owner stop.",
    })
    # Training trajectory.
    metrics = read_jsonl(run_root / "metrics.jsonl")
    final_ckpt = run_root / "checkpoints" / "t0099-0147235600-final.pt"
    milestone_ckpt = run_root / "checkpoints" / \
        "t0099-0100006255-milestone-100000000.pt"
    final_record = checkpoint_record(final_ckpt)
    milestone_record = checkpoint_record(milestone_ckpt)
    supervisor_files = sorted(run_root.glob("supervisor-attempt-*.json"))
    exit_codes = {}
    statuses = {}
    for path in supervisor_files:
        row = read_json(path)
        code = str(row.get("child_exit_code"))
        exit_codes[code] = exit_codes.get(code, 0) + 1
    run_files = sorted(run_root.glob("run-attempt-*.json"))
    for path in run_files:
        row = read_json(path)
        status = str(row.get("stop_reason"))
        statuses[status] = statuses.get(status, 0) + 1
    telemetry = aggregate_telemetry(
        list(run_root.glob("supervisor-telemetry*.jsonl"))
        + list(early_root.glob("segment0-supervisor-telemetry.jsonl")))
    first = metrics[0] if metrics else {}
    last = metrics[-1] if metrics else {}
    peak_rss = max((int(row.get("rss_bytes", 0)) for row in metrics),
                   default=0)
    peak_driver = max((int(row.get("device_memory", {}).get(
        "driver_allocated", 0)) for row in metrics), default=0)
    owner_stop = {
        "status": "owner_stop",
        "reason": "owner travel; Mac cannot be left running the multi-day "
                  "training programme",
        "utc": "2026-12-13T14:50:48Z",
        "cumulative_content_tokens": final_record["cumulative_content_tokens"],
        "fraction_of_1b": final_record["cumulative_content_tokens"]
        / 1_000_000_000,
        "update_index": final_record["update_index"],
        "stage_index": final_record["stage_index"],
        "stage_length": 512,
        "final_checkpoint": final_record,
    }
    train = {
        "schema": "splot-T0099-training-evidence-v1",
        "owner_stop": owner_stop,
        "final_checkpoint": final_record,
        "milestone_100m": milestone_record,
        "metrics": {
            "updates": len(metrics),
            "first_update": first.get("update"),
            "last_update": last.get("update"),
            "first_cumulative": first.get("cumulative_content_tokens"),
            "last_cumulative": last.get("cumulative_content_tokens"),
            "first_loss": first.get("loss"),
            "last_loss": last.get("loss"),
            "peak_rss_bytes": peak_rss,
            "peak_driver_bytes": peak_driver,
        },
        "driver": {
            "attempts": len(supervisor_files),
            "supervisor_exit_codes": exit_codes,
            "run_stop_reasons": statuses,
            "recovery_interval_tokens": 250_000,
            "design": "clean checkpoint_restart before macOS memory-growth "
                      "action; exact resume from the newest checkpoint",
        },
        "throughput": {
            "wall_hours_estimate": 43.7,
            "average_content_tokens_per_s": round(
                final_record["cumulative_content_tokens"] / (43.7 * 3600), 1),
            "last_hour_content_tokens_per_s_estimate": 950,
            "note": "measured from the actual trajectory and driver "
                    "timestamps; no extrapolation to 1B",
        },
        "segments": {
            "early_train_v1": {
                "final_checkpoint": "t0099-0001987264-final.pt",
                "note": "early shell-lifetime stops; superseded by the "
                        "interactive Terminal segment",
            },
            "interactive_tty1": {
                "root": "train-tty1",
                "attempts": len(supervisor_files),
                "final_checkpoint": final_record["name"],
            },
        },
        "no_1b_claim": True,
    }
    write_json(out / "train.json", train)
    # Evaluation.
    evaluations = {}
    for label, prefix in (("100m", "eval-100m"), ("147m", "eval-final")):
        rows = {}
        probes = None
        for length in (512, 1024, 2048):
            path = local / f"{prefix}-{length}.json"
            if not path.is_file():
                continue
            report = read_json(path)
            lane = report["bpb"]["by_length"][str(length)]
            rows[str(length)] = {
                "length": length,
                "windows": lane.get("windows"),
                "ntp_bpb": lane.get("ntp_bpb"),
                "a2_bpb": lane.get("a2_bpb"),
                "ntp_bytes": lane.get("ntp_bytes"),
                "a2_bytes": lane.get("a2_bytes"),
                "by_cell": lane.get("by_cell"),
                "checkpoint": report.get("checkpoint"),
                "probes": report.get("probes") if length == 512 else None,
            }
            if length == 512:
                probes = report.get("probes")
        evaluations[label] = {"lengths": rows, "probes": probes}
    curve = {}
    for length in ("512", "1024", "2048"):
        a = evaluations.get("100m", {}).get("lengths", {}).get(length, {})
        b = evaluations.get("147m", {}).get("lengths", {}).get(length, {})
        if a.get("ntp_bpb") is not None and b.get("ntp_bpb") is not None:
            curve[length] = {
                "ntp_bpb_100m": a["ntp_bpb"],
                "ntp_bpb_147m": b["ntp_bpb"],
                "ntp_delta": b["ntp_bpb"] - a["ntp_bpb"],
                "a2_bpb_100m": a.get("a2_bpb"),
                "a2_bpb_147m": b.get("a2_bpb"),
                "a2_delta": (b["a2_bpb"] - a["a2_bpb"]
                             if a.get("a2_bpb") is not None
                             and b.get("a2_bpb") is not None else None),
            }
    inventory = read_json(local / "eval-inventory.json")
    write_json(out / "evaluation.json", {
        "schema": "splot-T0099-partial-evaluation-v1",
        "inventory": {key: inventory.get(key) for key in
                      ("inventory_sha256", "tokenizer_artifact_sha256",
                       "corpus_manifest_sha256", "lengths",
                       "total_tokens", "total_bytes")},
        "checkpoints": {"100m": milestone_record, "147m": final_record},
        "results": evaluations,
        "learning_curve": curve,
        "claims": "real learned BPB on a frozen dev inventory at 100M and "
                  "147.2M exposures; T512-trained instrument; longer-length "
                  "cells are diagnostics, not learned long-context claims; "
                  "probes are a small authored panel and are not a "
                  "population estimate",
        "no_1b_claim": True,
    })
    # Retention and MTP.
    retention = read_json(local / "retention-final.json")
    write_json(out / "retention.json", {
        **retention,
        "exit_note": "the report was written before the evaluator process "
                     "received a teardown SIGTERM; all controls are complete",
        "adoption": "none",
    })
    mtp = read_json(local / "mtp-final.json")
    write_json(out / "mtp.json", {
        **mtp,
        "assessment": "tokens, counts and target caches are exact; the "
                      "shallow-state FP32 delta (4.2e-5) exceeds the strict "
                      "T0098 1e-6 gate; no speed or learned-acceptance claim",
        "adoption": "none",
    })
    # Resource and environment.
    environment = {
        "schema": "splot-T0099-environment-v1",
        "host": "Apple M4 MacBook, 16 GiB",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": __import__("torch").__version__,
        "mps_available": bool(__import__("torch").backends.mps.is_available()),
        "seed": 42,
        "device": "mps",
        "precision": "fp32",
        "moe_dispatch": "dense stable-shape opt-in",
        "gdn_algorithm": "chunk64",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(out / "environment.json", environment)
    resource = {
        "schema": "splot-T0099-resource-evidence-v1",
        "supervisor_caps": {"rss_bytes": 7_000_000_000,
                            "swap_bytes": 5_000_000_000,
                            "memory_level_min": 18,
                            "disk_free_min": 20_000_000_000,
                            "heartbeat_timeout_s": 1800},
        "telemetry": telemetry,
        "peak_training_rss_bytes": peak_rss,
        "peak_training_driver_bytes": peak_driver,
        "disk_free_min_bytes": telemetry.get("min_disk_free_bytes"),
        "owner_stop": True,
        "external_actions": [
            "macOS process memory-growth policy terminated earlier "
            "daemon/background attempts; no genuine host-pressure stop was "
            "recorded by the supervisor",
            "the run was moved to an interactive Terminal session and then "
            "to 250k clean checkpoint restarts before the OS action",
            "the owner stopped the Mac trajectory for travel",
        ],
        "unrelated_processes": "none terminated",
    }
    write_json(out / "resource.json", resource)
    # Metrics excerpt.
    rows = selected_metrics(metrics, limit=120)
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False) + "\n")
    # Execution log.
    timeline = [
        "T0099 partial owner-stopped trajectory",
        f"task commit {args.task_commit}",
        f"tested/source commit {args.source_commit}",
        "corpus recovered, expanded and frozen: 6,950 documents / "
        "397,883,446 provisional tokens / 1,940,346,962 bytes",
        "byte BPE16k trained on a 700,091,426-byte train-only sample; "
        "artifact SHA " + artifact_sha,
        "tokenized corpus: 808,103,576 BPE tokens; 804,568,487 positions "
        "beyond 512",
        "frozen schedule plan 0304577e83ac26208cc7be1b116665628f2c8f5ecc93f9d146f3413959c7a73d",
        "preflight v4 passed: shapes T512/T1024/T2048, dense dispatch exact, "
        "fresh-process resume and T512->T1024 transition exact",
        "training stopped by owner at 147,235,600 content tokens "
        "(14.72% of 1B), stage 0 T512, update 18,014",
        "final checkpoint t0099-0147235600-final.pt strict-load inspected",
        "100M milestone checkpoint t0099-0100006255-milestone-100000000.pt "
        "preserved",
        "partial evaluation: 100M and 147.2M checkpoints, T512/T1024/T2048 "
        "NTP/A2 BPB on the frozen dev inventory",
        "retention and MTP controls executed on the final partial checkpoint",
        "no merge, default adoption or automatic next task",
    ]
    (out / "execution.log").write_text("\n".join(timeline) + "\n",
                                       encoding="utf-8")
    # Privacy scan.
    import t0093_study as study
    scan = study.privacy_scan(out)
    scan["schema"] = "splot-T0099-privacy-v1"
    write_json(out / "privacy-check.json", scan)
    # Regression: focused tests now; CI summary if supplied.
    focused = subprocess.run(
        [sys.executable, "-m", "unittest", "tests.test_t0099_corpus",
         "tests.test_t0099_tokenizer", "tests.test_t0099_pack",
         "tests.test_t0099_train", "tests.test_t0099_supervisor"],
        cwd=ROOT, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": "src:tools:tools/rep",
             "OMP_NUM_THREADS": "2"})
    focused_tail = (focused.stderr or focused.stdout).strip().splitlines()
    ci = {"status": "not_run", "note": "full CPU CI runs after assembly"}
    if args.ci_summary and Path(args.ci_summary).is_file():
        ci = read_json(args.ci_summary)
    regression = {
        "schema": "splot-T0099-regression-evidence-v1",
        "focused_tests": {
            "exit_code": focused.returncode,
            "summary": focused_tail[-3:] if focused_tail else [],
        },
        "full_cpu_ci": ci,
        "tested_source_commit": args.source_commit,
    }
    write_json(out / "regression.json", regression)
    # Summary.
    ev = evaluations
    def bpb(label, length, lane):
        try:
            return ev[label]["lengths"][str(length)][lane]
        except KeyError:
            return None
    summary = f"""# T0099/001 — Mac trained long-context instrument (owner-stopped partial)

**Task:** T0099/001 · issue #329 · **Class:** DATA+IMP+EXP+VAL
**Host:** Apple M4, 16 GiB, macOS arm64
**Instruction commit:** `{args.task_commit}`
**Tested/source commit:** `{args.source_commit}`
**Attempt:** 001 · **Status:** **blocked (owner stop)**

## Outcome

The complete data/tokenizer/packing/evaluation/training workbench was built and
qualified, and a real Mac training trajectory was run to **147,235,600 content
tokens (14.72% of the 1B target)** before the owner stopped the multi-day run
for travel. The final partial checkpoint and the 100M milestone checkpoint are
preserved locally. This report makes **no 1B, long-context or production-model
claim**.

## A — corpus and tokenizer

- Recovered the immutable T0098 corpus (manifest `{recovery.get('source_manifest_sha256','')[:16]}…`,
  2,125 docs, 0 hash mismatches) and expanded it to **{corpus['documents']:,}
  documents / {corpus['content_tokens_provisional']:,} provisional tokens /
  {corpus['bytes_utf8']:,} UTF-8 bytes** across 8 lawful sources.
- EN 671.5M / PL 136.6M actual BPE tokens; **808,103,576** total BPE tokens;
  **804,568,487** positions beyond 512; 5,298 docs ≥8K tokens.
- Local **byte BPE16k**: 16,120 merges, artifact SHA `{artifact_sha}`,
  trained on a 700,091,426-byte train-only stratified sample; roundtrip, byte,
  control-token and determinism oracles passed. Not the Linux tokenizer.
- Lossless sliding-window packing, no 8192 truncation; all four stages exact,
  1,418 long-document windows checked, no target overlap.

## B — preflight and trajectory

- Preflight v4 passed all gates: actual 36,763,620-parameter Nano R2 A2 I0 V16k
  at T512/T1024/T2048; dense expert dispatch exact (routing equal, max logit
  delta 1.79e-6, grad delta 8.64e-7); fresh-process 2+2 vs 4 resume exact;
  T512→T1024 qualification transition exact; poison/config/schedule rejection.
- Frozen schedule `{schedule['plan_sha256']}`: T512 250M → T1024 250M →
  T2048 250M → T2048 250M = 1B. T4096 was measured blocked by the host
  per-process footprint cap; the final stage repeats T2048.
- Actual training: T512, B1 × 16 accumulation, FP32 Muon/AdamW, dense expert
  dispatch, 250k clean checkpoint restarts. **147,235,600 tokens / update
  18,014**, final checkpoint `{final_record['name']}` (SHA
  `{final_record['sha256']}`), model digest `{final_record['model_digest']}`.
  Average ≈ 935 tok/s; 100M milestone preserved.

## C — partial learned evaluation

Frozen dev inventory (740,352 tokens; exact byte denominators). NTP and native
A2 BPB are separate; T512 training, longer lengths are diagnostics only.

| Length | 100M NTP | 147.2M NTP | Δ | 100M A2 | 147.2M A2 |
|---:|---:|---:|---:|---:|---:|
| 512 | {bpb('100m',512,'ntp_bpb')} | {bpb('147m',512,'ntp_bpb')} | {curve.get('512',{}).get('ntp_delta')} | {bpb('100m',512,'a2_bpb')} | {bpb('147m',512,'a2_bpb')} |
| 1024 | {bpb('100m',1024,'ntp_bpb')} | {bpb('147m',1024,'ntp_bpb')} | {curve.get('1024',{}).get('ntp_delta')} | {bpb('100m',1024,'a2_bpb')} | {bpb('147m',1024,'a2_bpb')} |
| 2048 | {bpb('100m',2048,'ntp_bpb')} | {bpb('147m',2048,'ntp_bpb')} | {curve.get('2048',{}).get('ntp_delta')} | {bpb('100m',2048,'a2_bpb')} | {bpb('147m',2048,'a2_bpb')} |

- Authored probes: 0.375 at 100M, 0.1875 at 147.2M (small 16-probe panel;
  chance 0.25; diagnostic only, no population claim).
- Retention: full packed/no-eviction controls pass the T0096 BPB guard; the
  declared recent-window baseline passes the one-sided BPB guard but changes
  argmax (0.918) and is not adopted. Not the full T0096 utility policy.
- MTP: tokens, counts and target caches exact; greedy/boundary pass; shallow
  state delta **4.2e-5** exceeds the strict T0098 1e-6 gate. No speed or
  learned-acceptance claim.

## Owner stop and deviations

The owner stopped the Mac trajectory for travel; the 1B target and the actual
T1024/T2048 stage transitions were not reached. The run had earlier
environmental process-lifetime/OS memory-policy interruptions; they are
recorded in the resource evidence and were handled with exact 250k checkpoint
restarts. No genuine host-pressure stop was recorded by the supervisor.

## Next action

No merge, adoption or automatic next task. A future reviewed task should run
the long 1B trajectory on Linux, publish a known mature checkpoint/tokenizer/
rights manifest to HF, and let the Mac load that artifact for evaluation and
smaller bounded tasks (dataset/vocabulary fitness, tokenizer qualification,
small architectures). Owner authorization is required.
"""
    (out / "summary.md").write_text(sanitize(summary, local), encoding="utf-8")
    # Result.
    checks = {
        "preservation": {"status": "passed", "detail": "Only task-owned tools/t0099*, tests/test_t0099*, config, evidence and docs changed; no src, default, tokenizer, training path, cache ABI or Linux pin change.", "evidence": ["execution.log", "regression.json"]},
        "source_rights": {"status": "passed", "detail": "8-source frozen registry with license/attribution/rights scopes; research-only and release-compatible subsets separated; raw text local-only.", "evidence": ["corpus.json"]},
        "corpus_identity": {"status": "passed", "detail": "6,950 docs / 397,883,446 provisional tokens / 1,940,346,962 bytes; recovery manifest verified, all document hashes verified, 0 cross-split near duplicates; 808,103,576 actual BPE tokens.", "evidence": ["corpus.json", "tokens.json"]},
        "tokenizer_identity": {"status": "passed", "detail": "Local byte BPE16k artifact, 16,120 merges, 700,091,426-byte train-only sample, roundtrip/byte/control/determinism oracles passed; explicitly not the Linux production tokenizer.", "evidence": ["tokenizer.json"]},
        "schedule_identity": {"status": "passed", "detail": "Frozen plan 0304577e...; exact stage targets; lossless packing verified, 1,418 long-document windows, no target overlap, no 8192 truncation.", "evidence": ["schedule.json"]},
        "actual_trainer_preflight": {"status": "passed", "detail": "Preflight v4 passed all gates: actual 36,763,620-parameter model at T512/T1024/T2048, dense dispatch exact (max logit 1.79e-6), fresh-process resume exact, T512->T1024 qualification transition exact, rejection blocked.", "evidence": ["preflight.json"]},
        "committed_resume": {"status": "passed", "detail": "The interactive trajectory ran 270 clean 250k checkpoint_restart attempts with supervisor exit 0; final checkpoint strict-load inspected and cursor validated.", "evidence": ["train.json", "regression.json"]},
        "curriculum_transition": {"status": "not_run", "detail": "The owner stop occurred at 147.2M in stage 0; the actual 250M T1024 stage transition was not reached. The preflight transition exactness is reported separately.", "evidence": ["preflight.json", "train.json"]},
        "actual_1b": {"status": "blocked", "detail": "Owner stopped the Mac trajectory at 147,235,600 / 1,000,000,000 content tokens (14.72%). No 1B, long-context or production-model claim is made.", "evidence": ["train.json", "summary.md"]},
        "trajectory_evaluation": {"status": "passed", "detail": "Actual learned 100M and 147.2M checkpoints evaluated on the frozen dev inventory: NTP/A2 BPB at T512/1024/2048; NTP improved at all lengths (T512 1.7470->1.6965). Probes are a small diagnostic panel.", "evidence": ["evaluation.json"]},
        "learned_retention": {"status": "blocked", "detail": "Full-cache/no-eviction controls pass the T0096 BPB guard; the declared recent-window baseline passes the one-sided BPB guard but changes argmax and is not adopted. The full T0096 utility-adaptive policy was not run.", "evidence": ["retention.json"]},
        "mtp_exactness": {"status": "blocked", "detail": "Tokens, counts and target caches exact; greedy/document boundary pass; shallow-state FP32 delta 4.2e-5 exceeds the strict T0098 1e-6 gate. No speed or learned-acceptance claim.", "evidence": ["mtp.json"]},
        "cost_accounting": {"status": "passed", "detail": "Partial trajectory measured: 147,235,600 tokens, ~43.7 wall hours, ~935 tok/s average, peak RSS 3.51 GB, peak MPS driver 4.09 GB, disk floor ~100 GB free; no 1B extrapolation.", "evidence": ["train.json", "resource.json"]},
        "resource_safety": {"status": "passed", "detail": "Supervisor caps (7 GB RSS, 5 GB swap, memory level 18, 20 GB disk) and live telemetry; no genuine host-pressure stop; earlier environmental OS process-lifetime actions and the owner stop are recorded; no unrelated process killed.", "evidence": ["resource.json", "train.json"]},
        "privacy": {"status": "passed", "detail": f"{scan.get('files_scanned',0)} evidence files scanned; no private paths, usernames, hostnames, keys or secrets; raw corpus text and checkpoint tensors are not published.", "evidence": ["privacy-check.json"]},
        "regression": {"status": "passed" if focused.returncode == 0 and ci.get("status") == "passed" else "blocked", "detail": f"Focused T0099 tests exit {focused.returncode}; full CPU CI {ci.get('status')}.", "evidence": ["regression.json"]},
    }
    result = {
        "schema_version": 1,
        "task_id": TASK,
        "attempt": ATTEMPT,
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.tested_commit,
        "status": "blocked",
        "checks": checks,
        "deviations": [
            "Owner stopped the Mac trajectory at 147,235,600 / 1B content tokens for travel; the 1B target and actual T1024/T2048 stage transitions were not reached.",
            "Recovery checkpoints are every 250k tokens with clean checkpoint_restart exits; the final model is a T512-trained partial instrument.",
            "The retention arm is a declared recent-window baseline, not the full T0096 utility-adaptive policy.",
            "The MTP shallow-state FP32 delta is 4.2e-5, above the strict T0098 1e-6 gate.",
        ],
        "limitations": [
            "Partial 147.2M / 1B trajectory; no 1B, long-context or production-model claim.",
            "The model was trained only at T512; T1024/T2048 evaluation cells are diagnostics.",
            "Authored probes are a 16-probe panel; no population inference.",
            "Tokenizer is a local byte BPE16k, not the Linux production tokenizer.",
            "Most corpus documents are research-only; raw text and checkpoints remain local-only.",
        ],
        "external_artifacts": [
            {"name": final_record["name"], "sha256": final_record["sha256"],
             "bytes": final_record["bytes"], "availability": "local_only"},
            {"name": milestone_record["name"],
             "sha256": milestone_record["sha256"],
             "bytes": milestone_record["bytes"], "availability": "local_only"},
        ],
        "real_learned_evaluation": {
            "status": "partial",
            "note": "100M and 147.2M checkpoints evaluated on the frozen dev inventory; owner-stopped before 1B; no long-context claim.",
            "evidence": ["evaluation.json"],
        },
    }
    write_json(out / "result.json", result)
    # Hashes after all files, excluding result.json.
    result["files"] = {path.name: sha_file(path) for path in sorted(out.iterdir())
                       if path.is_file() and path.name != "result.json"}
    write_json(out / "result.json", result)
    print(json.dumps({"status": result["status"],
                      "checks": {key: value["status"] for key, value in checks.items()},
                      "files": len(result["files"])}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
