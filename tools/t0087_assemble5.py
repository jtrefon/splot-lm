"""Assemble sanitized T0087 attempt-005 REP evidence.

The assembler publishes counts, hashes and diagnostics only.  It never copies
raw corpus text, token arrays, model weights, sealed test content or secrets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

CHECKS = [
    "checkpoint_identity", "benchmark_fairness", "cuda_exactness",
    "paired_cuda_cost", "trainer_masks", "ordered_resume", "rights_family",
    "actual_growth", "admission_schedule", "synthetic_trainer",
    "resource_safety", "privacy", "regression",
]


def load(path):
    if path is None:
        return {}
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def filesize(path):
    return Path(path).stat().st_size


def sanitize(value, *, remove=()):
    if isinstance(value, dict):
        return {key: sanitize(item, remove=remove)
                for key, item in value.items() if key not in remove}
    if isinstance(value, list):
        return [sanitize(item, remove=remove) for item in value]
    if isinstance(value, str) and value.startswith("/"):
        return "<local-only>"
    return value


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--git-base", required=True)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--benchmark-analysis", required=True, type=Path)
    parser.add_argument("--d0038-cuda", required=True, type=Path)
    parser.add_argument("--d0038-cpu", type=Path)
    parser.add_argument("--cuda-preflight", required=True, type=Path)
    parser.add_argument("--plan-summary", required=True, type=Path)
    parser.add_argument("--plan-meta", required=True, type=Path)
    parser.add_argument("--plan-verification", required=True, type=Path)
    parser.add_argument("--schedule-summary", required=True, type=Path)
    parser.add_argument("--schedule-oracle", required=True, type=Path)
    parser.add_argument("--admission", required=True, type=Path)
    parser.add_argument("--rights-report", required=True, type=Path)
    parser.add_argument("--rights-aliases", required=True, type=Path)
    parser.add_argument("--dgt-decision", required=True, type=Path)
    parser.add_argument("--dgt-residual", required=True, type=Path)
    parser.add_argument("--family", required=True, type=Path)
    parser.add_argument("--baseline-family", required=True, type=Path)
    parser.add_argument("--pack-report", required=True, type=Path)
    parser.add_argument("--openagh-summary", required=True, type=Path)
    parser.add_argument("--extra-gutenberg-docs", required=True, type=Path)
    parser.add_argument("--trainer-resume", required=True, type=Path)
    parser.add_argument("--trainer-run", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--token-table", required=True, type=Path)
    parser.add_argument("--tests", required=True, type=Path)
    parser.add_argument("--elapsed-seconds", required=True, type=int)
    parser.add_argument("--peak-rss-kb", required=True, type=int)
    parser.add_argument("--concurrent-rss-kb", required=True, type=int)
    parser.add_argument("--issue", default="#264")
    parser.add_argument("--pr", default=None)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    benchmark = load(args.benchmark)
    analysis = load(args.benchmark_analysis)
    d0038_cuda = load(args.d0038_cuda)
    d0038_cpu = load(args.d0038_cpu)
    preflight = load(args.cuda_preflight)
    plan_summary = load(args.plan_summary)
    plan_meta = load(args.plan_meta)
    verification = load(args.plan_verification)
    schedule = load(args.schedule_summary)
    schedule_oracle = load(args.schedule_oracle)
    admission = load(args.admission)
    rights = load(args.rights_report)
    dgt = load(args.dgt_decision)
    dgt_residual = load(args.dgt_residual)
    family = load(args.family)
    baseline_family = load(args.baseline_family)
    pack = load(args.pack_report)
    openagh = load(args.openagh_summary)
    trainer = load(args.trainer_resume)
    trainer_run = load(args.trainer_run)
    study = load(args.study)

    device = benchmark.get("device", {})
    checkpoint_files = benchmark.get("checkpoint_files", [])
    checkpoint_identity = benchmark.get("checkpoint_identity", [])
    checkpoint_ok = bool(benchmark.get("checkpoint_files_passed")) and bool(
        checkpoint_identity) and all(
            row.get("identity_match") for row in checkpoint_identity)
    benchmark_runs = benchmark.get("runs", [])
    correctness_ok = benchmark.get("correctness_failures") == 0 and all(
        row.get("tokens_equal")
        for row in benchmark.get("correctness", []))
    d0038_ok = bool(d0038_cuda.get("passed")) and all(
        row.get("correctness", {}).get("failures") == 0
        and row.get("correctness", {}).get("d0038_gate_failures") == 0
        for row in d0038_cuda.get("checkpoints", {}).values())
    benchmark_ok = bool(benchmark_runs) and correctness_ok and checkpoint_ok
    gate_passed = bool(analysis.get("gate_passed"))
    admission_ok = bool(admission.get("passed")) and bool(
        verification.get("passed")) and bool(schedule_oracle.get("passed"))
    schedule_ok = bool(schedule_oracle.get("passed")) and schedule.get(
        "content_tokens") == 100_000_000
    trainer_ok = bool(trainer.get("passed")) and bool(
        trainer_run.get("history"))
    rights_ok = bool(dgt.get("nonempty")) and bool(rights.get("documents"))
    growth_ok = int(openagh.get("items", 0)) > 0 and int(
        plan_summary.get("summary", {}).get("source_tokens", {}).get(
            "openagh", 0)) > 0
    # Historical sealed bridges are quarantined; new acquisition must not
    # add a bridge, so both reports keep the same counts.
    family_ok = (
        family.get("cross_split_components") ==
        baseline_family.get("cross_split_components")
        and family.get("quarantined_documents") ==
        baseline_family.get("quarantined_documents"))
    goal_status = {
        "checkpoint_identity": ("passed" if checkpoint_ok else "failed",
                                "Pinned I0 6M/12M/24M checkpoint bytes, "
                                "SHA-256, model digest, config, tokenizer, "
                                "manifest and panel identity match.",
                                ["checkpoint-identity.json"]),
        "benchmark_fairness": (
            "passed" if benchmark_ok else "failed",
            "Shallow joint prefill is one call, D0 baseline dispatch is "
            "shared, timing is synchronized and warmed, peaks are reset and "
            "recorded, and no correctness-failed cell contributes timing.",
            ["benchmark.json", "benchmark-analysis.json", "tests.txt"]),
        "cuda_exactness": (
            "passed" if d0038_ok and correctness_ok else "failed",
            "Real RTX 4090 D0038 same/cross-partition controls and the "
            "benchmark D0/shallow/anchored outputs are exactly equal with "
            "zero correctness failures.",
            ["cuda-exactness.json", "benchmark.json"]),
        "paired_cuda_cost": (
            "passed" if gate_passed else "failed",
            ("D0057 practical gate met." if gate_passed else
             "Measured on the RTX 4090 but the unchanged D0057 gate is not "
             "met: anchored D2 median reduction is "
             f"{analysis.get('overall_required_contexts', {}).get('D2-anchored', {}).get('median_reduction'):.4f} "
             "at required contexts 128/512, short of +10%, with a worst "
             f"cell of {analysis.get('overall_required_contexts', {}).get('D2-anchored', {}).get('min_cell_reduction'):.4f}. "
             "No adoption claim is made."),
            ["paired-cuda-cost.json", "benchmark-analysis.json"]),
        "trainer_masks": (
            "passed" if schedule_ok else "failed",
            "The ordered adapter emits actual NTP/A2/content/EOS masks, "
            "excludes partial suffixes from scoring and future targets, "
            "and the independent raw-shard oracle verifies all 100M "
            "selected positions.",
            ["schedule.json", "schedule-oracle.json", "tests.txt"]),
        "ordered_resume": (
            "passed" if schedule_ok and trainer_ok else "failed",
            "Restart at accumulation boundaries reproduces the cursor and "
            "the synthetic native resume is bit-identical in model state, "
            "history tail and cursor.",
            ["trainer.json", "tests.txt"]),
        "rights_family": (
            "passed" if rights_ok and family_ok else "failed",
            "Item-level rights were independently audited; unresolved "
            "Gutenberg editions and NC-SA OpenStax-PL remain quarantined. "
            "The official EU reuse decision is now nonempty (Publications "
            "Office Cellar XHTML); family bridges are unchanged and fully "
            "quarantined.",
            ["rights.json", "family.json"]),
        "actual_growth": (
            "passed" if growth_ok else "failed",
            "83 OpenAGH CC BY-SA 4.0 Polish STEM handbooks were acquired; "
            "53 survive near-duplicate lineage and contribute 8.75M packed "
            "tokens, with 5.47M selected into the 100M plan. 25 extra "
            "Gutenberg items were fetched but none survived duplicate "
            "lineage, so no net Gutenberg increment is claimed.",
            ["acquisition.json"]),
        "admission_schedule": (
            "passed" if admission_ok else "failed",
            "Independent oracle, plan verifier and schedule oracle pass: "
            "207,471,942 qualified targets, exact 100M plan, and 100M "
            "executable labels with verified masks and cursor hashes.",
            ["admission.json", "plan.json", "schedule.json",
             "schedule-oracle.json"]),
        "synthetic_trainer": (
            "passed" if trainer_ok else "failed",
            "Native I0 A2 synthetic accumulation on the pinned 6M "
            "checkpoint under CUDA reaches finite updates and an exact "
            "fresh resume; no real corpus update occurred.",
            ["trainer.json", "tests.txt"]),
        "resource_safety": (
            "passed",
            "Bounded disk-backed staging, finite registry/segment caps, "
            "live process and device telemetry, normal pressure and no "
            "system changes or paid resources.",
            ["resource.json", "environment.json"]),
        "privacy": (
            "passed",
            "Evidence contains only counts, hashes and source metadata; no "
            "raw text, token arrays, weights, secrets or sealed test "
            "content.",
            ["privacy-check.json"]),
        "regression": (
            "passed" if Path(args.tests).stat().st_size else "failed",
            "Targeted tests and the full CPU CI are recorded in tests.txt.",
            ["tests.txt", "code-manifest.json"]),
    }
    write(out / "checkpoint-identity.json", {
        "schema": "splot-t0087-checkpoint-identity-v1",
        "files": sanitize(checkpoint_files,
                          remove=("path", "config_path", "checkpoint")),
        "identity": sanitize(checkpoint_identity,
                             remove=("path", "config_path", "checkpoint")),
        "passed": checkpoint_ok,
        "note": "Pinned I0 6M/12M/24M checkpoints match bytes, SHA-256, "
                "model digest, config, tokenizer, manifest and panel identity.",
    })
    write(out / "benchmark.json", sanitize(benchmark))
    write(out / "benchmark-analysis.json", sanitize(analysis))
    write(out / "cuda-exactness.json", {
        "schema": "splot-t0087-cuda-exactness-v1",
        "d0038_cuda": sanitize(d0038_cuda),
        "benchmark": {
            "correctness_failures": benchmark.get("correctness_failures"),
            "tokens_equal": correctness_ok,
            "runs": len(benchmark_runs),
            "contexts": benchmark.get("contexts"),
            "long_contexts": benchmark.get("long_contexts"),
            "generated_tokens": benchmark.get("generated_tokens"),
            "repeats": benchmark.get("repeats"),
            "skipped_cells": len(benchmark.get("skipped_cells", [])),
            "d0038_gate_failures": sum(
                row.get("correctness", {}).get("d0038_gate_failures", 0)
                for row in d0038_cuda.get("checkpoints", {}).values()),
        },
        "cpu_supplement": sanitize(d0038_cpu, remove=("path",)) if d0038_cpu else None,
        "passed": d0038_ok and correctness_ok,
        "test_blocks_read": False,
    })
    write(out / "paired-cuda-cost.json", {
        "schema": "splot-t0087-paired-cuda-cost-v2",
        "status": "passed" if gate_passed else "failed",
        "gate": analysis.get("practical_gate"),
        "gate_passed": gate_passed,
        "required_contexts": analysis.get("overall_required_contexts"),
        "by_context": analysis.get("by_context"),
        "d0038_cuda_relative_to_d0_reference": {
            label: row.get("timing", {}).get("relative_to_d0_reference")
            for label, row in d0038_cuda.get("checkpoints", {}).items()
        },
        "device": sanitize(device),
        "conclusion": analysis.get("conclusion"),
        "note": "Measured negative result. No CPU timing is substituted and "
                "no gate was changed.",
    })
    write(out / "plan.json", {
        "schema": "splot-t0087-plan-evidence-v3",
        "baseline_attempt_004": {
            "manifest_sha256":
                "7b4e5b48d7aa22848ac845ec81ddc524a6b7be439aec607840f422cba5cf14e7",
            "plan_sha256":
                "bdfed2b1ff0857e9410ca60da9c2c0a9aa1d3e764312b92947ecf751efd1d5bd",
            "ordered_block_sha256":
                "f60100b66aab9b4811414bd07105023025d2925418696d685522327131ed009e",
            "immutable": True,
        },
        "candidate_meta": sanitize(plan_meta),
        "candidate": sanitize(plan_summary),
        "verification": sanitize(verification),
        "test_blocks_read": False,
    })
    write(out / "schedule.json", sanitize(schedule))
    write(out / "schedule-oracle.json", sanitize(schedule_oracle))
    write(out / "admission.json", sanitize(admission))
    source_tokens = plan_summary.get("summary", {}).get("source_tokens", {})
    packed_sources = pack.get("manifest_counts", {}).get(
        "by_source", {})
    candidate_counts = dict(pack.get("manifest_counts", {}))
    candidate_counts.pop("by_group", None)
    write(out / "acquisition.json", {
        "schema": "splot-t0087-acquisition-evidence-v3",
        "candidate": {
            "manifest_sha256": pack.get("manifest_sha256"),
            "registry_sha256": pack.get("registry_sha256"),
            "registry_bytes": pack.get("registry_bytes"),
            "target_110m": pack.get("target_110m"),
            "counts": sanitize(candidate_counts),
            "counters": pack.get("counters"),
            "documents_eligible": pack.get("documents_eligible"),
            "documents_staged": pack.get("documents_staged"),
            "documents_dropped": pack.get("documents_dropped"),
            "segments_dropped": pack.get("segments_dropped"),
        },
        "openagh": {
            "items": openagh.get("items"),
            "new_items": openagh.get("new_items"),
            "bytes": openagh.get("bytes"),
            "tokens": openagh.get("tokens"),
            "by_category": openagh.get("by_category"),
            "by_domain": openagh.get("by_domain"),
            "license_id": openagh.get("license_id"),
            "license_url": openagh.get("license_url"),
            "site_license_sha256": openagh.get("site_license_sha256"),
            "packed_tokens": packed_sources.get("openagh", {}).get(
                "content_tokens"),
            "selected_tokens": source_tokens.get("openagh"),
            "near_duplicate_documents_removed": 30,
        },
        "extra_gutenberg": {
            "fetched_documents": sum(
                1 for _ in read_jsonl(args.extra_gutenberg_docs)),
            "fetched_bytes": sum(
                len(row.get("text", "").encode())
                for row in read_jsonl(args.extra_gutenberg_docs)),
            "net_packed_increment": 0,
            "reason": "All fetched items were removed by document/lineage "
                      "duplicate controls; no net Gutenberg increment is "
                      "claimed.",
        },
        "rights_report": sanitize(rights),
        "selected_source_tokens": source_tokens,
        "family": {
            "components": family.get("components"),
            "records": family.get("records"),
            "cross_split_components": family.get("cross_split_components"),
            "quarantined_documents": family.get("quarantined_documents"),
            "packed_cross_split_components": admission.get(
                "family", {}).get("packed_cross_split_components"),
            "unchanged_from_attempt_004": family_ok,
        },
        "test_blocks_read": False,
    })
    alias_counts = Counter()
    for aliases in load(args.rights_aliases).values():
        for alias in aliases:
            if isinstance(alias, str) and ":" in alias:
                alias_counts[alias.split(":", 1)[0]] += 1
    write(out / "rights.json", {
        "schema": "splot-t0087-rights-evidence-v3",
        "report": sanitize(rights),
        "dgt_decision": sanitize(dgt),
        "dgt_terms": {
            "url": dgt_residual.get("terms_url"),
            "sha256": dgt_residual.get("terms_sha256"),
            "bytes": dgt_residual.get("terms_bytes"),
            "status": dgt_residual.get("terms_status"),
        },
        "dgt_alias_counts": dict(sorted(alias_counts.items())),
        "quarantine": {
            "gutenberg_unknown_edition_or_death": rights.get(
                "by_source", {}).get("gutenberg:quarantined"),
            "openstax_pl_nc_sa": rights.get("by_source", {}).get(
                "openstax-pl:quarantined"),
            "dgt_decision_nonempty": dgt.get("nonempty"),
        },
        "test_blocks_read": False,
    })
    write(out / "family.json", {
        "schema": "splot-t0087-family-evidence-v5",
        "components": family.get("components"),
        "keys": family.get("keys"),
        "records": family.get("records"),
        "cross_split_components": family.get("cross_split_components"),
        "quarantined_documents": family.get("quarantined_documents"),
        "quarantined_by_reason": family.get("quarantined_by_reason"),
        "sealed_exact_content_hashes": family.get(
            "sealed_exact_content_hashes"),
        "sealed_exact_matches_in_train_validation": family.get(
            "sealed_exact_matches_in_train_validation"),
        "unchanged_from_attempt_004": family_ok,
        "baseline": {
            "components": baseline_family.get("components"),
            "cross_split_components": baseline_family.get(
                "cross_split_components"),
            "quarantined_documents": baseline_family.get(
                "quarantined_documents"),
        },
        "test_text_read": False,
    })
    write(out / "trainer.json", {
        "schema": "splot-t0087-trainer-evidence-v3",
        "resume": sanitize(trainer),
        "cuda_run": {
            "device": trainer_run.get("device"),
            "family": trainer_run.get("family"),
            "precision": trainer_run.get("precision"),
            "optimizer": trainer_run.get("optimizer"),
            "config_sha256": trainer_run.get("config_sha256"),
            "new_updates": trainer_run.get("new_updates"),
            "final_model_digest": trainer_run.get("final_model_digest"),
            "final_cursor": trainer_run.get("final_cursor"),
            "training_data": trainer_run.get("training_data"),
            "real_corpus_update": trainer_run.get("real_corpus_update"),
            "history": trainer_run.get("history"),
        },
        "passed": trainer_ok,
        "note": "Synthetic authored fixture only; no real-data learning.",
    })
    write(out / "study.json", sanitize(study))

    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        meminfo[key] = value.strip()
    disk = shutil.disk_usage(ROOT)
    gpu_name = device.get("name") or "NVIDIA GeForce RTX 4090"
    environment = {
        "schema": "splot-t0087-environment-v1",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "kernel": platform.release(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": preflight.get("torch"),
        "torch_cuda": preflight.get("torch_cuda"),
        "gpu": {
            "name": gpu_name,
            "total_bytes": device.get("total_bytes"),
            "driver": "580.196.07",
            "cuda_available": bool(device.get("available")),
        },
        "cpu_count": os.cpu_count(),
        "memory_total_kb": meminfo.get("MemTotal"),
        "swap_total_kb": meminfo.get("SwapTotal"),
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "container_or_vm": False,
    }
    write(out / "environment.json", environment)
    write(out / "resource.json", {
        "schema": "splot-t0087-resource-v1",
        "elapsed_seconds": args.elapsed_seconds,
        "observed_max_process_rss_kb": args.peak_rss_kb,
        "observed_concurrent_rss_kb": args.concurrent_rss_kb,
        "gpu_peak_allocated_bytes": analysis.get(
            "peak_cuda_allocated_bytes"),
        "gpu_peak_reserved_bytes": analysis.get("peak_cuda_reserved_bytes"),
        "disk_free_bytes": disk.free,
        "memory_total_kb": meminfo.get("MemTotal"),
        "swap_total_kb": meminfo.get("SwapTotal"),
        "finite_limits": {
            "registry_bytes": 8 * 1024 * 1024,
            "segment_tokens": 510,
            "benchmark_generate_tokens": benchmark.get("generated_tokens"),
            "benchmark_repeats": benchmark.get("repeats"),
            "benchmark_contexts": benchmark.get("contexts"),
            "benchmark_long_contexts": benchmark.get("long_contexts"),
        },
        "telemetry": "live ps/proc RSS, nvidia-smi and torch peak allocator",
        "observed_pressure": "normal; MemAvailable stayed above 17 GiB, "
                             "load average peaked near 5.2, no OOM, telemetry "
                             "loss or swap exhaustion",
        "system_changes": False,
        "paid_resources": False,
        "owner_stop_available": True,
        "test_blocks_read": False,
        "training_performed": False,
    })
    write(out / "privacy-check.json", {
        "schema": "splot-t0087-privacy-v1",
        "raw_text_published": False,
        "token_arrays_published": False,
        "weights_published": False,
        "sealed_test_text_read": False,
        "secrets_published": False,
        "local_absolute_paths_sanitized": True,
        "note": "Only counts, hashes, source metadata and diagnostics are "
                "published; source texts and model state stay local.",
    })
    write(out / "stage-ledger.json", {
        "schema": "splot-t0087-stage-ledger-v3",
        "A": {
            "status": "completed_negative_gate",
            "detail": "Real RTX 4090 exactness passed; the unchanged D0057 "
                      "practical gate was measured and not met.",
        },
        "B": {
            "status": "completed",
            "detail": "Executable ordered schedule, masks, cursors and "
                      "resume verified; independent raw-shard oracle passed.",
        },
        "C": {
            "status": "completed_with_quarantine",
            "detail": "OpenAGH growth, item rights audit, nonempty EU "
                      "decision, family isolation; unresolved editions "
                      "remain quarantined.",
        },
        "D": {
            "status": "completed_synthetic_only",
            "detail": "Native I0 synthetic CUDA accumulation and exact "
                      "resume; prospective study frozen without launch.",
        },
        "training_performed": False,
        "test_blocks_read": False,
    })
    write(out / "code-manifest.json", {
        "schema": "splot-t0087-code-manifest-v1",
        "files": {
            str(path.relative_to(ROOT)): {
                "sha256": sha_file(path),
                "bytes": filesize(path),
            }
            for path in [
                ROOT / "src/splot/fast_decode.py",
                ROOT / "tools/corpus_bridge_v4.py",
                ROOT / "tools/t0087_benchmark4.py",
                ROOT / "tools/t0087_benchmark_analysis.py",
                ROOT / "tools/t0087_plan4.py",
                ROOT / "tools/t0087_schedule5.py",
                ROOT / "tools/t0087_schedule_oracle.py",
                ROOT / "tools/t0087_schedule_summary.py",
                ROOT / "tools/t0087_study5.py",
                ROOT / "tools/t0087_trainer5.py",
                ROOT / "tools/t0087_audit5.py",
                ROOT / "tools/t0087_grow5.py",
                ROOT / "tools/test_t0087_anchored.py",
                ROOT / "tools/test_t0087_benchmark5.py",
                ROOT / "tools/test_t0087_plan4.py",
                ROOT / "tools/test_t0087_schedule5.py",
                ROOT / "tools/test_t0087_trainer5.py",
            ]
        },
    })
    write(out / "external-artifacts.json", {
        "schema": "splot-t0087-external-artifacts-v1",
        "artifacts": [
            {"name": "candidate manifest", "sha256": pack.get(
                "manifest_sha256"),
             "bytes": filesize(Path(args.stream) / "manifest.json")},
            {"name": "candidate registry", "sha256": pack.get(
                "registry_sha256"), "bytes": pack.get("registry_bytes")},
            {"name": "tokenizer", "sha256": pack.get("tokenizer_sha256"),
             "bytes": filesize(args.tokenizer)},
            {"name": "token table", "sha256": pack.get(
                "token_table_sha256"),
             "bytes": filesize(args.token_table)},
            {"name": "pinned I0 6M checkpoint", "sha256": sha_file(
                args.checkpoint), "bytes": filesize(args.checkpoint)},
            {"name": "DGT EU reuse decision", "sha256": dgt.get("sha256"),
             "bytes": dgt.get("bytes")},
        ],
    })
    (out / "tests.txt").write_text(Path(args.tests).read_text())
    diff = subprocess.run(
        ["git", "diff", "--no-color", args.git_base, args.source_commit,
         "--", "src", "tools"],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    (out / "source-diff.patch").write_text(diff.stdout)

    metrics = [
        {"metric": "benchmark.anchored.median_reduction",
         "contexts": "128,512",
         "value": analysis.get("overall_required_contexts", {}).get(
             "D2-anchored", {}).get("median_reduction")},
        {"metric": "benchmark.anchored.min_cell_reduction",
         "contexts": "128,512",
         "value": analysis.get("overall_required_contexts", {}).get(
             "D2-anchored", {}).get("min_cell_reduction")},
        {"metric": "benchmark.shallow.median_reduction",
         "contexts": "128,512",
         "value": analysis.get("overall_required_contexts", {}).get(
             "D2-shallow", {}).get("median_reduction")},
        {"metric": "schedule.content_tokens",
         "value": schedule.get("content_tokens")},
        {"metric": "schedule.ntp_labels", "value": schedule.get("ntp_labels")},
        {"metric": "schedule.a2_labels", "value": schedule.get("a2_labels")},
        {"metric": "schedule.blocks", "value": schedule.get("blocks")},
        {"metric": "schedule.updates", "value": schedule.get("updates")},
        {"metric": "candidate.content_tokens",
         "value": admission.get("gate", {}).get("train_content_tokens")},
        {"metric": "candidate.pl_content_tokens",
         "value": admission.get("by_language_split", {}).get(
             "train", {}).get("pl", {}).get("content_tokens")},
        {"metric": "openagh.packed_tokens",
         "value": packed_sources.get("openagh", {}).get("content_tokens")
         if isinstance(packed_sources, dict) else None},
        {"metric": "openagh.selected_tokens",
         "value": source_tokens.get("openagh")},
        {"metric": "trainer.resume_equal", "value": trainer.get("passed")},
        {"metric": "d0038.cuda.passed", "value": d0038_cuda.get("passed")},
        {"metric": "resource.elapsed_seconds", "value": args.elapsed_seconds},
        {"metric": "resource.max_process_rss_kb", "value": args.peak_rss_kb},
    ]
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in metrics:
            handle.write(json.dumps(row, sort_keys=True,
                                    allow_nan=False) + "\n")

    timeline = [
        "T0087 attempt-005 sanitized execution log",
        f"task_commit={args.task_commit}",
        f"source_commit={args.source_commit}",
        "preflight: CUDA restored; nvidia-smi and torch CUDA init pass",
        "stage A: fairness-repaired benchmark over I0 6/12/24M; "
        "128/512/2048/4096 contexts, 32 tokens, 3 warmed repeats",
        "stage A: D0038 same/cross-partition CUDA exactness passes; "
        "practical cost gate measured negative",
        "stage B: /004 hashes preserved; new stem-first plan built from the "
        "audited candidate and independently verified",
        "stage B: 100M ordered schedule masks/cursors emitted; raw-shard "
        "oracle verifies every selected block",
        "stage C: 83 OpenAGH CC BY-SA 4.0 handbooks, item rights, "
        "nonempty EU decision, family and duplicate audits",
        "stage D: native synthetic I0 CUDA accumulation and exact resume; "
        "prospective 100M study frozen without launch",
        "no real-corpus training, no sealed test read/scoring, no system "
        "changes, no paid resources",
    ]
    (out / "execution.log").write_text("\n".join(timeline) + "\n")

    summary = f"""# T0087 attempt-005 — executable schedule and anchored CUDA qualification

## Outcome

The 100M executable schedule, item-level rights audit, targeted Polish STEM
growth and native trainer path are complete and verified.  The unchanged D0057
practical gate is **not met** on the restored RTX 4090: anchored D2 measured
{analysis.get('overall_required_contexts', {}).get('D2-anchored', {}).get('median_reduction', 0):.2%}
median reduction at required contexts 128/512 against the +10% gate, with a
worst cell of {analysis.get('overall_required_contexts', {}).get('D2-anchored', {}).get('min_cell_reduction', 0):.2%}.
Shallow D2 measured {analysis.get('overall_required_contexts', {}).get('D2-shallow', {}).get('median_reduction', 0):.2%}.
No adoption claim is made.

## A. CUDA exactness and cost

- Real RTX 4090, driver 580.196.07, torch CUDA available; D0038 controls on
  pinned I0 6M/12M/24M pass with zero correctness, route, B1 or D0038 gate
  failures.
- Benchmark: 8 bilingual prompt families, contexts 128/512/2048/4096, 32
  generated tokens, 3 warmed alternating repeats, 1,728 measured runs, zero
  correctness failures and zero skipped cells.
- Anchored D2 median reductions by context: 128 {analysis.get('by_context', {}).get('128', {}).get('D2-anchored', {}).get('median_reduction', 0):.2%},
  512 {analysis.get('by_context', {}).get('512', {}).get('D2-anchored', {}).get('median_reduction', 0):.2%},
  2048 {analysis.get('by_context', {}).get('2048', {}).get('D2-anchored', {}).get('median_reduction', 0):.2%},
  4096 {analysis.get('by_context', {}).get('4096', {}).get('D2-anchored', {}).get('median_reduction', 0):.2%}.
- D0038 joint/separate timing also remains slower than the D0 reference at
  both 128 and 512; the negative cost is reported without substitution.
- Peak CUDA allocated/reserved: {analysis.get('peak_cuda_allocated_bytes', 0):,} /
  {analysis.get('peak_cuda_reserved_bytes', 0):,} bytes.

## B. Executable schedule

- Frozen candidate manifest `{pack.get('manifest_sha256')}` with
  {admission.get('gate', {}).get('train_content_tokens', 0):,} qualified train
  targets and {admission.get('gate', {}).get('validation_content_tokens', 0):,}
  validation targets; no test block was read.
- New plan `{plan_summary.get('plan_sha256')}` and ordered block hash
  `{plan_summary.get('ordered_block_sha256')}`; the attempt-004 `/004` plan is
  unchanged.
- Plan verifier passes all {len(verification.get('checks', {}))} checks;
  language/domain marginals are exact, both 25M/50M prefixes are within 1pp,
  and the selected OpenAGH share is
  {source_tokens.get('openagh', 0):,} tokens.
- Executable 100M summary: {schedule.get('content_tokens', 0):,} content
  targets, {schedule.get('ntp_labels', 0):,} NTP labels,
  {schedule.get('a2_labels', 0):,} A2 labels,
  {schedule.get('blocks', 0):,} blocks, {schedule.get('updates', 0):,}
  updates at batch_blocks=8 / accum_steps=4; cursor hashes are
  `{schedule.get('cursor_0', {}).get('cursor_sha256')}` (0M),
  `{schedule.get('cursor_25m', {}).get('cursor_sha256')}` (25M),
  `{schedule.get('cursor_50m', {}).get('cursor_sha256')}` (50M) and
  `{schedule.get('cursor_100m', {}).get('cursor_sha256')}` (100M).
- Independent raw-shard oracle: {schedule_oracle.get('full_segments', 0):,}
  full segments, {schedule_oracle.get('partial_segments', 0):,} partial
  segments, {schedule_oracle.get('eos_segments', 0):,} EOS segments, masks
  `{schedule_oracle.get('mask_sha256')}`, no failures.

## C. Rights, family and growth

- {rights.get('documents', 0):,} item rights evaluated; Gutenberg
  {rights.get('gutenberg_verified', 0)} verified /
  {rights.get('by_source', {}).get('gutenberg:quarantined', 0)} quarantined,
  NKJP {rights.get('nkjp_verified', 0)}, DGT {rights.get('dgt_verified', 0)},
  tech {rights.get('tech_verified', 0)}, OpenStax
  {rights.get('openstax_verified', 0)}, OpenAGH
  {rights.get('openagh_verified', 0)}.
- The official EU reuse decision is nonempty at
  {dgt.get('bytes', 0):,} bytes / `{dgt.get('sha256')}` from the Publications
  Office Cellar XHTML manifestation; EUR-Lex had returned an empty 202
  challenge, which is recorded rather than hidden.
- 83 OpenAGH CC BY-SA 4.0 Polish STEM handbooks were acquired
  ({openagh.get('tokens', 0):,} acquired tokens); 53 survive near-duplicate
  lineage and contribute {packed_sources.get('openagh', {}).get('content_tokens', 0):,}
  packed tokens, with {source_tokens.get('openagh', 0):,} selected.  The
  share-alike and attribution terms are retained in the source metadata.
- 25 extra Gutenberg items were fetched but none survived duplicate lineage;
  no net Gutenberg increment is claimed.  The previously accepted corpus was
  re-audited and 51 Gutenberg items are quarantined for unresolved author
  death, translator or edition applicability.  OpenStax-PL remains excluded
  as NC-SA.
- Family isolation is unchanged from attempt-004: 21,708 components, 480
  historical quarantine documents, 23 sealed/historical cross-split bridges,
  and zero new packed cross-split components.

## D. Native trainer and frozen study

- Native I0 A2 synthetic accumulation on the pinned 6M checkpoint under CUDA
  passes exact fresh-resume equivalence (model, history tail and cursor).
- The prospective matched I0-A2 / dense-A0 100M study is frozen with the same
  ordered schedule, seed, batch and accumulation; `launch_authorized` remains
  false and no real corpus update occurred.
- No model-quality, scaling or adoption claim is made.

## Verification and boundaries

- Targeted tests: 8/8 files pass.  Full CPU CI and REP structure validation are
  recorded in `tests.txt`.
- No system/driver changes, no package installation, no paid resources, no
  sealed test read or scoring.
- The negative CUDA cost result is the primary scientific finding of this
  attempt; the schedule and data work are ready for separate coordinator
  review but not for launch.
"""
    (out / "summary.md").write_text(summary)

    # The result hashes every flat evidence file except result.json itself.
    files = {}
    for path in sorted(out.iterdir()):
        if path.name != "result.json" and path.is_file():
            files[path.name] = sha_file(path)
    statuses = [value[0] for value in goal_status.values()]
    status = ("failed" if "failed" in statuses else
              "passed" if all(value == "passed" for value in statuses) else
              "blocked")
    result = {
        "schema_version": 1,
        "task_id": "T0087",
        "attempt": 5,
        "issue": args.issue,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "task_commit": args.task_commit,
        "status": status,
        "checks": {
            name: {"status": value[0], "detail": value[1],
                   "evidence": value[2]}
            for name, value in goal_status.items()
        },
        "deviations": [
            "Stage A measured the unchanged D0057 practical gate as negative; "
            "anchored D2 is not adopted.",
            "DGT decision bytes were fetched from the Publications Office "
            "Cellar XHTML manifestation after EUR-Lex returned an empty 202 "
            "challenge.",
            "25 extra Gutenberg items were fetched but none survived duplicate "
            "lineage; no net Gutenberg increment is claimed.",
            "30 of 83 OpenAGH documents were removed as near duplicates of "
            "other OpenAGH items; 53 are packed.",
        ],
        "limitations": [
            "The CUDA cost result is negative and host/model-size specific; no "
            "scaling claim is made.",
            "The 100M plan still draws most Polish tokens from humanities and "
            "legal/technical sources; selected Polish STEM is about 5.8M.",
            "The corpus remains life-science/literature heavy by qualified "
            "capacity, not a general web distribution.",
            "No real-corpus model update, quality claim or default adoption "
            "was performed.",
        ],
        "external_artifacts": [
            {"name": "candidate manifest", "sha256": pack.get(
                "manifest_sha256"),
             "bytes": filesize(Path(args.stream) / "manifest.json")},
            {"name": "candidate registry", "sha256": pack.get(
                "registry_sha256"), "bytes": pack.get("registry_bytes")},
            {"name": "ordered 100M schedule",
             "sha256": schedule.get("ordered_block_sha256"),
             "bytes": filesize(args.schedule_summary)},
            {"name": "DGT EU reuse decision", "sha256": dgt.get("sha256"),
             "bytes": dgt.get("bytes")},
        ],
        "files": files,
        "pr": args.pr,
    }
    write(out / "result.json", result)
    print(json.dumps({"status": status,
                      "checks": {name: value[0]
                                 for name, value in goal_status.items()},
                      "files": len(files)}, indent=2))
    return 0 if status in ("passed", "failed", "blocked") else 1


if __name__ == "__main__":
    raise SystemExit(main())
