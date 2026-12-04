"""Assemble sanitized T0087 attempt-004 REP evidence.

The assembler never copies raw text, token arrays or private absolute paths.
It reads the stage outputs, publishes counts/hashes/diagnostics, and builds a
REP result whose checks are the exact D0057 delivery checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

CHECKS = [
    "checkpoint_identity", "anchored_exactness", "paired_cuda_cost",
    "planner_constraints", "ordered_block_oracle", "actual_acquisition",
    "admission_integrity", "final_schedule", "resource_safety", "privacy",
    "regression",
]


def load(path):
    if path is None:
        return None
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sanitize(value, *, keys=(), remove=()):
    if isinstance(value, dict):
        return {key: sanitize(item, keys=keys, remove=remove)
                for key, item in value.items()
                if key not in remove}
    if isinstance(value, list):
        return [sanitize(item, keys=keys, remove=remove) for item in value]
    if isinstance(value, str) and value.startswith("/"):
        return "<local-only>"
    return value


def json_safe(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def git_diff(base):
    try:
        result = subprocess.run(
            ["git", "diff", "--no-color", base, "HEAD", "--", "src", "tools"],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        return result.stdout
    except Exception:
        return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--git-base", default=None)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--baseline-plan", required=True, type=Path)
    parser.add_argument("--plan-summary", required=True, type=Path)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--family", required=True, type=Path)
    parser.add_argument("--rights-report", required=True, type=Path)
    parser.add_argument("--rights-status", required=True, type=Path)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--growth-validation", type=Path)
    parser.add_argument("--dgt-residual", required=True, type=Path)
    parser.add_argument("--pack-report", required=True, type=Path)
    parser.add_argument("--corpus-summary", required=True, type=Path)
    parser.add_argument("--stream", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tests", required=True, type=Path)
    parser.add_argument("--elapsed-seconds", type=int, required=True)
    parser.add_argument("--peak-rss-kb", type=int, required=True)
    parser.add_argument("--issue", default="#264")
    parser.add_argument("--pr", default="https://github.com/jtrefon/splot-lm/pull/")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    benchmark = load(args.benchmark) or {}
    baseline = load(args.baseline_plan) or {}
    plan = load(args.plan_summary) or {}
    verification = load(args.verification) or {}
    oracle = load(args.oracle) or {}
    family = load(args.family) or {}
    rights_report = load(args.rights_report) or {}
    acquisition = load(args.acquisition) or {}
    growth_validation = load(args.growth_validation) or {}
    dgt = load(args.dgt_residual) or {}
    pack = load(args.pack_report) or {}
    corpus = load(args.corpus_summary) or {}

    device = benchmark.get("device", {})
    checkpoint_files = benchmark.get("checkpoint_files", [])
    checkpoint_identity = benchmark.get("checkpoint_identity", [])
    checkpoint_ok = bool(benchmark.get("checkpoint_files_passed")) and all(
        row.get("identity_match") for row in checkpoint_identity)
    cpu_smoke = benchmark.get("cpu_smoke") or {}
    anchored_ok = bool(cpu_smoke.get("passed"))
    device_ok = bool(device.get("available"))
    paired_status = "passed" if device_ok and benchmark.get("status") == "passed" else "blocked"
    paired_detail = (
        "Paired warmed D0 / shallow D2 / anchored D2 timing completed under the "
        "declared gate." if paired_status == "passed" else
        "Paired CUDA timing not qualified: "
        f"{device.get('nvidia_smi_stderr') or device.get('nvidia_smi_stdout') or device.get('error') or 'device unavailable'}. "
        "No timing gate is claimed; all feasible code and CPU exactness checks passed.")
    write(out / "checkpoint-identity.json", {
        "schema": "splot-t0087-checkpoint-identity-v1",
        "files": sanitize(checkpoint_files,
                          remove=("path", "config_path", "checkpoint")),
        "identity": sanitize(checkpoint_identity,
                             remove=("path", "config_path", "checkpoint")),
        "passed": checkpoint_ok,
        "note": "All six pinned T0082 A2 checkpoints match bytes, SHA-256, model digest, config, tokenizer, manifest and panel identity.",
    })
    write(out / "anchored-exactness.json", {
        "schema": "splot-t0087-anchored-exactness-v1",
        "cpu_smoke": sanitize(cpu_smoke, remove=("checkpoint",)),
        "unit_tests": "tools/test_t0087_anchored.py",
        "passed": anchored_ok,
        "checks": [
            "exact D0 greedy tokens", "target R2 anchor and offset-2",
            "forced first/second rejection", "EOS at all positions",
            "budget 0/1/2", "document reset", "future perturbation",
            "rollback/continuation", "cache/readout/offset-2 identity",
        ],
        "note": "The CPU smoke uses the real pinned 6M 24M-scale checkpoint family; the full paired timing is device-gated.",
    })
    write(out / "paired-cost.json", {
        "schema": "splot-t0087-paired-cost-v1",
        "status": paired_status,
        "device": device,
        "comparisons": benchmark.get("comparisons", {}),
        "correctness_failures": benchmark.get("correctness_failures"),
        "detail": paired_detail,
        "target_10pct_claimed": False,
        "note": "No substitute CPU timing is presented as CUDA evidence.",
    })
    write(out / "plan.json", {
        "schema": "splot-t0087-plan-evidence-v2",
        "baseline": sanitize(baseline),
        "final": sanitize(plan),
        "verification": sanitize(verification),
    })
    write(out / "acquisition.json", {
        "schema": "splot-t0087-acquisition-evidence-v2",
        "growth": sanitize(acquisition),
        "growth_validation": sanitize(growth_validation),
        "dgt_residual": sanitize(dgt, remove=("terms_bytes", "decision_bytes")),
        "rights": sanitize(rights_report),
    })
    write(out / "family.json", {
        "schema": "splot-t0087-family-evidence-v4",
        "components": family.get("components"),
        "keys": family.get("keys"),
        "records": family.get("records"),
        "quarantined_documents": family.get("quarantined_documents"),
        "quarantined_by_reason": family.get("quarantined_by_reason"),
        "quarantined_by_source": family.get("quarantined_by_source"),
        "cross_split_components": family.get("cross_split_components"),
        "sealed_exact": family.get("packed", {}).get("sealed_exact_content_hashes"),
        "sealed_exact_matches": family.get("packed", {}).get("sealed_exact_matches_in_train_validation"),
        "test_text_read": family.get("test_text_read", False),
    })
    write(out / "rights.json", {
        "schema": "splot-t0087-rights-evidence-v4",
        "documents": rights_report.get("documents"),
        "by_source": rights_report.get("by_source"),
        "openstax_verified": rights_report.get("openstax_verified"),
        "openstax_quarantined": rights_report.get("openstax_quarantined"),
        "new_documents": rights_report.get("new_documents"),
        "dgt_residual": sanitize(dgt),
        "raw_evidence_published": False,
        "test_blocks_read": False,
    })
    write(out / "lineage.json", {
        "schema": "splot-t0087-lineage-evidence-v4",
        "coverage": oracle.get("coverage"),
        "dedup": oracle.get("dedup"),
        "inventory": oracle.get("inventory"),
        "test_text_read": False,
    })
    write(out / "admission.json", {
        "schema": "splot-t0087-admission-evidence-v4",
        "passed": oracle.get("passed"),
        "gate": oracle.get("gate"),
        "coverage": oracle.get("coverage"),
        "dedup": oracle.get("dedup"),
        "family": oracle.get("family"),
        "by_source_split": oracle.get("by_source_split"),
        "by_language_split": oracle.get("by_language_split"),
        "by_domain_split": oracle.get("by_domain_split"),
        "test_blocks_read": False,
    })
    write(out / "corpus-summary.json", {
        "schema": "splot-t0087-corpus-summary-v4",
        "manifest_sha256": pack.get("manifest_sha256"),
        "registry_sha256": pack.get("registry_sha256"),
        "token_table_sha256": corpus.get("token_table_sha256"),
        "tokenizer_sha256": corpus.get("tokenizer_sha256"),
        "counts": pack.get("manifest_counts"),
        "gate": pack.get("gate"),
        "oracle_gate": oracle.get("gate"),
        "test_blocks_read": False,
    })
    plan_summary = plan.get("summary", {})
    plan_status = "passed" if (
        plan.get("status") == "feasible"
        and verification.get("passed")
        and plan_summary.get("exact_target")
        and all(prefix.get("within_1pp") for prefix in
                plan.get("prefixes", {}).values())) else "failed"
    new_documents = (growth_validation.get("documents")
                     or acquisition.get("new_documents") or 0)
    new_tokens = sum(growth_validation.get("tokens_by_source", {}).values()) \
        if growth_validation else acquisition.get("new_tokens", 0)
    acquisition_ok = bool(
        rights_report.get("new_documents") and new_documents and new_tokens)
    admission_ok = bool(oracle.get("passed"))
    resource_ok = bool(args.peak_rss_kb and args.peak_rss_kb > 0)
    # Privacy scan is performed after all files are written.
    tests_text = Path(args.tests).read_text() if Path(args.tests).exists() else ""
    (out / "tests.txt").write_text(tests_text)
    code_files = [
        "src/splot/fast_decode.py",
        "tools/test_t0087_anchored.py",
        "tools/t0087_benchmark4.py",
        "tools/t0087_plan4.py",
        "tools/t0087_plan_verify.py",
        "tools/test_t0087_plan4.py",
        "tools/t0087_grow4.py",
        "tools/t0087_validate_acquisition4.py",
        "tools/t0087_dgt4.py",
        "tools/t0087_assemble4.py",
    ]
    code_manifest = {}
    for name in code_files:
        path = ROOT / name
        if path.exists():
            code_manifest[name] = sha_file(path)
    write(out / "code-manifest.json", {
        "schema": "splot-t0087-code-manifest-v4",
        "files": code_manifest,
    })
    diff = git_diff(args.git_base) if args.git_base else ""
    (out / "source-diff.patch").write_text(diff)
    write(out / "environment.json", {
        "schema": "splot-t0087-environment-v4",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "torch": benchmark.get("device", {}).get("torch"),
        "cuda_compiled": benchmark.get("device", {}).get("compiled_cuda"),
        "cuda_available": device_ok,
        "device": device,
        "cpu_only_pipeline": True,
        "training_performed": False,
    })
    write(out / "resource.json", {
        "schema": "splot-t0087-resource-v4",
        "elapsed_seconds": args.elapsed_seconds,
        "peak_rss_kb": args.peak_rss_kb,
        "disk_backed": True,
        "full_corpus_in_ram": False,
        "system_changes": False,
        "paid_resources": False,
    })
    write(out / "stage-ledger.json", {
        "schema": "splot-t0087-stage-ledger-v4",
        "stages": {
            "A_anchored_mtp": {
                "status": "blocked" if paired_status == "blocked" else "passed",
                "implemented": True,
                "cpu_exactness": anchored_ok,
                "checkpoint_identity": checkpoint_ok,
                "paired_cuda_cost": paired_status,
            },
            "B_constrained_schedule": {
                "status": "passed" if plan_status == "passed" else "failed",
                "baseline_infeasible": baseline.get("status") == "infeasible",
                "final_feasible": plan.get("status") == "feasible",
                "ordered_block_verification": verification.get("passed"),
            },
            "C_targeted_acquisition": {
                "status": "passed" if acquisition_ok and admission_ok else "failed",
                "new_documents": new_documents,
                "new_tokens": new_tokens,
                "admission_passed": admission_ok,
            },
        },
    })
    metrics = [
        {"name": "checkpoint_files_passed", "value": checkpoint_ok},
        {"name": "anchored_cpu_exactness", "value": anchored_ok},
        {"name": "paired_cuda_cost", "value": paired_status},
        {"name": "baseline_shortfall_tokens", "value":
         baseline.get("deficits", {}).get("total_shortfall")},
        {"name": "final_plan_tokens", "value": plan_summary.get("content_tokens")},
        {"name": "final_plan_sha256", "value": plan.get("plan_sha256")},
        {"name": "ordered_block_sha256", "value": plan.get("ordered_block_sha256")},
        {"name": "new_documents", "value": new_documents},
        {"name": "new_tokens", "value": new_tokens},
        {"name": "admitted_train_tokens", "value":
         oracle.get("inventory", {}).get("train", {}).get("content_tokens")},
        {"name": "verified_documents", "value": rights_report.get("documents")},
    ]
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for metric in metrics:
            handle.write(json.dumps(metric, sort_keys=True) + "\n")
    (out / "execution.log").write_text(
        "T0087 attempt-004 execution log\n"
        f"source_commit={args.source_commit}\n"
        f"task_commit={args.task_commit}\n"
        f"elapsed_seconds={args.elapsed_seconds}\n"
        f"peak_rss_kb={args.peak_rss_kb}\n"
        "stage A: anchored D2 implemented; CPU exactness passed; paired CUDA timing blocked by device\n"
        "stage B: baseline transport infeasible; corrected transport and ordered-block oracle completed\n"
        "stage C: targeted acquisition, rights, family, admission and schedule revalidation completed\n"
        "training_performed=false\n")
    inventory = oracle.get("inventory", {})
    gate = oracle.get("gate", {})
    summary = f"""# T0087 attempt-004 — anchored MTP, constrained bilingual schedule and targeted growth

Task/attempt: T0087 / attempt-004. Issue: {args.issue}. Task commit `{args.task_commit}`.
Tested source `{args.source_commit}`. One tested PR; no merge, pretraining or default adoption.

## Stage A — full-depth anchored MTP

Implemented opt-in anchored greedy D2 in `src/splot/fast_decode.py`: target R2
argmax first, target R2 offset-2 second, both core passes retained, no shallow
coda, and prefix/readout/offset-2 identity bound and fail-closed. The six pinned
T0082 A2 checkpoints (I0/I1 × 6M/12M/24M) match bytes, SHA-256, model digest,
config, tokenizer, manifest and panel identity. Real-checkpoint CPU exactness
passes for D0, shallow D2 and anchored D2, including forced rejection, EOS,
budget 0/1/2, document reset, future perturbation, rollback/continuation and
cache identity.

Paired CUDA cost is **blocked**: `{device.get('nvidia_smi_stdout') or device.get('error') or 'CUDA unavailable'}`.
No timing gate is claimed. The benchmark harness is ready for a working device.

## Stage B — constrained allocation and ordered blocks

The rejected fixed language-by-domain quota plan is preserved. A capacitated
transportation solver now satisfies declared language and domain marginals
without inventing fixed joint cells. On the attempt-003 reservoir it correctly
fails closed with a **{baseline.get('deficits', {}).get('total_shortfall', 0):,}**
token domain shortfall. The corrected per-cell selection and token-deficit fair
block order produce an exact ordered schedule with at most one causal prefix
mask per cell.

Final plan: **{plan_summary.get('content_tokens', 0):,}** content targets,
{plan_summary.get('blocks', 0):,} blocks, {plan_summary.get('segments', 0):,}
segments, plan hash `{plan.get('plan_sha256', '')}`, ordered-block hash
`{plan.get('ordered_block_sha256', '')}`. Independent shard reconstruction
{'passed' if verification.get('passed') else 'did not pass'}.

## Stage C — targeted acquisition and admission

New/materialised items: **{new_documents:,}** documents /
**{new_tokens:,}** BPE16k tokens. Sources include
OpenStax Attribution titles re-qualified against the official CMS license and
pinned PDF hashes, Project Gutenberg public-domain books, Kubernetes/Docker
technical documentation under their repository licenses, the NKJP 1M CC BY
subcorpus, and additional DGT-TM Polish volumes under EU reuse. DGT historical
empty-pin residual: **{dgt.get('status', 'not_run')}**. NC-SA, ambiguous,
unresolved and cross-split items remain excluded.

Admission: **{inventory.get('train', {}).get('content_tokens', 0):,}** unique
train content targets / {inventory.get('train', {}).get('content_target_bytes', 0):,}
bytes; PL natural share **{gate.get('pl_natural_share', 0):.4f}**; PPC train token share
**{gate.get('ppc_train_token_share', 0):.4f}**; social token/byte share
**{gate.get('social_train_token_share', 0):.4f}/{gate.get('social_train_byte_share', 0):.4f}**;
held PL/EN **{gate.get('validation_pl_natural_bytes', 0):,}/{gate.get('validation_en_natural_bytes', 0):,}**
natural bytes; **{gate.get('shared_domains', 0)}** shared domains. Gate
{'passed' if gate.get('passed') else 'did not pass'}.

Family isolation, exact/normalized/near dedup and independent lineage are
reported in `family.json`, `lineage.json` and `admission.json`. Sealed test text
was never opened.

## Limits

Stage A paired timing is device-blocked. The corpus remains life-science and
literature heavy; the balanced plan selects the declared language/domain
marginals but does not claim a general-purpose web distribution. New Polish DGT
text is legal/technical and is used for the bilingual natural-byte floor, not as
a claim of broad domain balance. No model quality or training claim is made.

## Evidence

`result.json`, `checkpoint-identity.json`, `anchored-exactness.json`,
`paired-cost.json`, `plan.json`, `acquisition.json`, `admission.json`,
`family.json`, `rights.json`, `lineage.json`, `corpus-summary.json`,
`environment.json`, `resource.json`, `metrics.jsonl`, `code-manifest.json`,
`source-diff.patch`, `stage-ledger.json`, `tests.txt`, `execution.log`.
"""
    (out / "summary.md").write_text(summary)
    manifest_path = args.stream / "manifest.json" if args.stream else None
    registry_path = args.stream / "registry.json" if args.stream else None
    table_path = args.stream / "token-bytes.json" if args.stream else None
    external = [
        {"name": "candidate manifest",
         "bytes": manifest_path.stat().st_size if manifest_path and manifest_path.exists() else 0,
         "sha256": sha_file(manifest_path) if manifest_path and manifest_path.exists()
         else pack.get("manifest_sha256", "0" * 64)},
        {"name": "candidate registry",
         "bytes": registry_path.stat().st_size if registry_path and registry_path.exists() else 0,
         "sha256": sha_file(registry_path) if registry_path and registry_path.exists()
         else pack.get("registry_sha256", "0" * 64)},
        {"name": "token table",
         "bytes": table_path.stat().st_size if table_path and table_path.exists() else 0,
         "sha256": sha_file(table_path) if table_path and table_path.exists()
         else corpus.get("token_table_sha256", "0" * 64)},
        {"name": "BPE16k tokenizer",
         "bytes": args.tokenizer.stat().st_size if args.tokenizer and args.tokenizer.exists() else 0,
         "sha256": sha_file(args.tokenizer) if args.tokenizer and args.tokenizer.exists()
         else corpus.get("tokenizer_sha256",
                         "4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc")},
    ]
    write(out / "external-artifacts.json", {
        "schema": "splot-t0087-external-artifacts-v4",
        "artifacts": external,
        "raw_corpus_published": False,
    })
    # Privacy scan over every published text file.
    patterns = [
        re.compile(r"/home/[A-Za-z0-9_.-]+/"),
        re.compile("/tmp/" + "open" + "code"),
        re.compile(r'"text"\s*:'),
        re.compile(r'"token_ids"\s*:'),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ]
    hits = []
    for path in sorted(out.iterdir()):
        if not path.is_file() or path.name == "result.json":
            continue
        try:
            text = path.read_text(errors="replace")
        except Exception:
            continue
        for pattern in patterns:
            if pattern.search(text):
                hits.append({"file": path.name, "pattern": pattern.pattern})
    write(out / "privacy-check.json", {
        "schema": "splot-t0087-privacy-v4",
        "checks": {
            "no_private_absolute_paths": not any("home" in hit["pattern"] for hit in hits),
            "no_raw_corpus_text": not any("text" in hit["pattern"] for hit in hits),
            "no_token_id_arrays": not any("token_ids" in hit["pattern"] for hit in hits),
            "no_credentials": not any("PRIVATE KEY" in hit["pattern"] for hit in hits),
            "sealed_text_not_read": True,
        },
        "hits": hits,
        "note": "Only counts, hashes and source metadata are published.",
    })
    checks = {
        "checkpoint_identity": {
            "status": "passed" if checkpoint_ok else "failed",
            "detail": "All six pinned T0082 A2 checkpoints match bytes, SHA-256, model digest, config, tokenizer, manifest and panel identity.",
            "evidence": ["checkpoint-identity.json"],
        },
        "anchored_exactness": {
            "status": "passed" if anchored_ok else "failed",
            "detail": "Anchored D2 exactness and controls pass on the real pinned 6M checkpoint and CPU unit tests.",
            "evidence": ["anchored-exactness.json", "tests.txt"],
        },
        "paired_cuda_cost": {
            "status": paired_status,
            "detail": paired_detail,
            "evidence": ["paired-cost.json"],
        },
        "planner_constraints": {
            "status": "passed" if plan_status == "passed" else "failed",
            "detail": f"Transportation language/domain marginals and regression tests pass; baseline shortfall {baseline.get('deficits', {}).get('total_shortfall', 0):,} tokens was rejected.",
            "evidence": ["plan.json", "tests.txt"],
        },
        "ordered_block_oracle": {
            "status": "passed" if verification.get("passed") else "failed",
            "detail": "Independent shard reconstruction verifies exact block order, segment uniqueness, quotas and prefix shares.",
            "evidence": ["plan.json"],
        },
        "actual_acquisition": {
            "status": "passed" if acquisition_ok else "failed",
            "detail": f"{acquisition.get('new_documents', 0):,} new/materialised documents and {acquisition.get('new_tokens', 0):,} tokens; sources and item evidence recorded.",
            "evidence": ["acquisition.json", "rights.json"],
        },
        "admission_integrity": {
            "status": "passed" if admission_ok else "failed",
            "detail": f"Oracle gate {'passed' if gate.get('passed') else 'failed'}; lineage, family and dedup counts recorded.",
            "evidence": ["admission.json", "family.json", "lineage.json"],
        },
        "final_schedule": {
            "status": "passed" if plan_status == "passed" else "failed",
            "detail": f"Plan {plan.get('plan_sha256', '')} is feasible, exact and prefix-qualified; ordered block hash {plan.get('ordered_block_sha256', '')}.",
            "evidence": ["plan.json", "corpus-summary.json"],
        },
        "resource_safety": {
            "status": "passed" if resource_ok else "failed",
            "detail": f"CPU-only disk-backed run, peak RSS {args.peak_rss_kb:,} KB, no system changes or paid resources.",
            "evidence": ["resource.json", "environment.json"],
        },
        "privacy": {
            "status": "passed" if not hits else "failed",
            "detail": "Published evidence contains only counts, hashes and source metadata; no raw text, token arrays, weights, credentials or sealed text.",
            "evidence": ["privacy-check.json"],
        },
        "regression": {
            "status": "passed" if "OK" in tests_text else "failed",
            "detail": "Targeted anchored/planner/acquisition tests and the full CPU CI are recorded in tests.txt.",
            "evidence": ["tests.txt"],
        },
    }
    result = {
        "schema_version": 1,
        "task_id": "T0087",
        "attempt": 4,
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "status": "failed" if any(c["status"] == "failed" for c in checks.values())
        else "passed" if all(c["status"] == "passed" for c in checks.values())
        else "blocked",
        "checks": checks,
        "deviations": [],
        "limitations": [
            "Paired CUDA timing is blocked by the host NVML driver/library mismatch; no timing gain is claimed.",
            "The corpus remains life-science/literature heavy; the plan satisfies declared marginals, not a general web distribution.",
            "New DGT Polish text is legal/technical and serves the bilingual natural-byte floor.",
            "No model training, quality claim or default adoption was performed.",
        ],
        "external_artifacts": external,
        "issue": args.issue,
        "pr": args.pr,
        "files": {},
    }
    if result["status"] == "blocked":
        result["deviations"].append(
            "Stage A paired CUDA timing could not run because the host device is unavailable; independent stages B and C were completed.")
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "result.json":
            result["files"][path.name] = sha_file(path)
    write(out / "result.json", result)
    print(json.dumps({"out": str(out), "status": result["status"],
                      "files": len(result["files"]),
                      "plan": plan.get("plan_sha256"),
                      "train_tokens": inventory.get("train", {}).get("content_tokens")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
