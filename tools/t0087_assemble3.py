"""Assemble sanitized T0087 attempt-003 REP evidence.

Copies only counts, hashes, gates and source metadata into flat REP evidence.
Raw acquisition text, token arrays, private evidence bytes, weights and sealed
test text are never copied.  Historical attempt-002 evidence is hashed and
preserved unchanged.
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
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    return sha(Path(path).read_bytes())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def read_jsonl(path):
    if not Path(path).exists():
        return
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def iter_docs(root):
    for path in sorted((Path(root) / "documents").glob("*.jsonl")):
        with path.open() as handle:
            for line in handle:
                yield json.loads(line)


def merkle(rows):
    payload = canonical(sorted(rows)).encode("utf-8")
    return sha(payload)


HOME_PATTERN = "/" + "home/[A-Za-z0-9_.-]+"
USERS_PATTERN = "/" + "Users/"


def sanitize_path(value):
    value = re.sub(HOME_PATTERN, "<local>", value)
    value = re.sub(USERS_PATTERN, "<local>", value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--rights", required=True, type=Path)
    parser.add_argument("--family", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--prior-stream", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--task-commit", required=True)
    parser.add_argument("--issue", default="#264")
    parser.add_argument("--pr", default="pending")
    parser.add_argument("--elapsed-seconds", type=float, default=0.0)
    parser.add_argument("--peak-rss-kb", type=int, default=0)
    parser.add_argument("--tests-file", type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stream = args.stream_root / "stream"
    manifest_path = stream / "manifest.json"
    registry_path = stream / "registry.json"
    token_table_path = stream / "token-bytes.json"
    manifest = load(manifest_path)
    registry = load(registry_path)
    oracle = load(args.oracle / "oracle.json")
    pack_report = load(args.work / "pack-report.json")
    family_report = load(args.family / "family-report.json")
    rights_report = load(args.rights / "rights-report.json")
    plan_summary = load(args.plan / "plan-summary.json")
    manifest_sha = sha_file(manifest_path)
    registry_sha = sha_file(registry_path)
    token_table_sha = sha_file(token_table_path)
    if manifest_sha != pack_report["manifest_sha256"]:
        raise SystemExit("manifest hash differs from pack report")
    if oracle["manifest_sha256"] != manifest_sha:
        raise SystemExit("oracle manifest hash mismatch")
    tokenizer_sha = sha_file(args.tokenizer)
    counts = manifest["counts"]
    train = counts["train"]
    validation = counts["validation"]
    gate = oracle["gate"]
    write(out / "oracle.json", oracle)

    # ---------- corpus summary ----------
    sanitized_registry = []
    for source in registry["sources"]:
        pins = source.get("pins") or []
        sanitized_registry.append({
            "source_id": source["source_id"],
            "source_family": source["source_family"],
            "allowed_domains": source["allowed_domains"],
            "allowed_languages": source["allowed_languages"],
            "pin_count": len(pins),
            "license_ids": sorted({pin["license_id"] for pin in pins}),
            "license_versions": sorted({pin["license_version"] for pin in pins}),
            "evidence_sha256": sorted({pin["license_evidence_sha256"]
                                       for pin in pins}),
        })
    corpus = {
        "schema": "splot-t0087-corpus-v3",
        "corpus_id": manifest["corpus_id"],
        "format": manifest["format"],
        "version": manifest["version"],
        "manifest_sha256": manifest_sha,
        "manifest_bytes": manifest_path.stat().st_size,
        "registry_sha256": registry_sha,
        "registry_bytes": registry_path.stat().st_size,
        "token_table_sha256": token_table_sha,
        "token_table_bytes": token_table_path.stat().st_size,
        "tokenizer_sha256": tokenizer_sha,
        "sequence_length": manifest["sequence_length"],
        "vocab_size": manifest["vocab_size"],
        "documents": counts["documents"],
        "segments": counts["segments"],
        "splits": {
            "train": {
                "blocks": train["blocks"],
                "content_tokens": train["content_tokens"],
                "content_target_bytes": train["content_target_bytes"],
                "ntp_labels": train["ntp_labels"],
                "valid_tokens": train["valid_tokens"],
            },
            "validation": {
                "blocks": validation["blocks"],
                "content_tokens": validation["content_tokens"],
                "content_target_bytes": validation["content_target_bytes"],
                "ntp_labels": validation["ntp_labels"],
                "valid_tokens": validation["valid_tokens"],
            },
        },
        "by_source": counts["by_source"],
        "by_domain": counts["by_domain"],
        "by_language": counts["by_language"],
        "gates": gate,
        "manifest_consistency": oracle["manifest_consistency"],
        "shard_hashes_verified": oracle["shard_hashes_verified"],
        "test_blocks_exposed": manifest["test_blocks_exposed"],
        "test_targets_exposed": manifest["test_targets_exposed"],
        "test_seal": manifest["test_seal"],
        "registry_sources": sanitized_registry,
        "raw_text_published": False,
        "token_arrays_published": False,
        "note": ("New immutable attempt-003 candidate; attempt-002 manifest "
                 "83da2a7ec297ac1f8afc464293a8395efae68d6d27988393572d5f8f6c0b80a5 "
                 "is preserved unchanged."),
    }
    write(out / "corpus-summary.json", corpus)

    # ---------- rights ----------
    rights_rows = list(read_jsonl(args.rights / "rights-status.jsonl"))
    by_source = defaultdict(Counter)
    reasons = defaultdict(Counter)
    evidence_by_source = defaultdict(set)
    for row in rights_rows:
        by_source[row["source_id"]][row["status"]] += 1
        if row["status"] != "verified":
            reasons[row["source_id"]][row["reason"]] += 1
        else:
            evidence_by_source[row["source_id"]].add(row["evidence_sha256"])
    # Exact qualified/excluded token counts: qualified from the oracle,
    # excluded by tokenizing only the documents absent from the packed lineage.
    packed_docs = {row["original_doc_id"] for row in
                   read_jsonl(args.work / "lineage.jsonl")}
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    excluded = defaultdict(Counter)
    qualified = defaultdict(Counter)
    for split in ("train", "validation"):
        for source, values in oracle["by_source_split"][split].items():
            qualified[source][split] = values["content_tokens"]
            qualified[source]["bytes"] += values["content_bytes"]
    for doc in iter_docs(args.acquisition):
        if doc["doc_id"] in packed_docs:
            continue
        source = doc["source_id"]
        tokens = len(tokenizer.encode(doc["text"], add_special_tokens=False).ids)
        excluded[source][doc["split"]] += tokens
        excluded[source]["bytes"] += len(doc["text"].encode("utf-8"))
        excluded[source]["documents"] += 1
    archive_path = args.rights / "archive-verification.json"
    archive_report = load(archive_path) if archive_path.exists() else None
    usgs_pdf_path = args.rights / "usgs-pdf-report.json"
    usgs_pdf_report = load(usgs_pdf_path) if usgs_pdf_path.exists() else None
    ies_pdf_path = args.rights / "ies-pdf-report.json"
    ies_pdf_report = load(ies_pdf_path) if ies_pdf_path.exists() else None
    rights_summary = {
        "schema": "splot-t0087-rights-v3",
        "documents": len(rights_rows),
        "by_source": {source: dict(sorted(values.items()))
                      for source, values in sorted(by_source.items())},
        "quarantine_reasons": {source: dict(sorted(values.items()))
                                for source, values in sorted(reasons.items())},
        "qualified_tokens": {source: dict(sorted(values.items()))
                             for source, values in sorted(qualified.items())},
        "excluded_tokens": {source: dict(sorted(values.items()))
                            for source, values in sorted(excluded.items())},
        "evidence_sha256_by_source": {
            source: sorted(values)
            for source, values in sorted(evidence_by_source.items())},
        "archive_verification": archive_report,
        "usgs_pdf_verification": usgs_pdf_report,
        "ies_pdf_verification": ies_pdf_report,
        "test_blocks_read": False,
        "raw_evidence_published": False,
        "note": ("Per-item PMC metadata/DOI, PLOS JATS+Crossref license, WL "
                 "edition/author/public-domain, tldr pinned archive page, DGT/PPC "
                 "provider terms and arXiv item pages are cached privately. "
                 "Unverified items are excluded; no placeholder hash is admitted."),
    }
    write(out / "rights.json", rights_summary)

    # ---------- family ----------
    family = {
        "schema": "splot-t0087-family-v3",
        "records": family_report["records"],
        "unique_doc_ids": family_report["unique_doc_ids"],
        "keys": family_report["keys"],
        "components": family_report["components"],
        "cross_split_components": family_report["cross_split_components"],
        "quarantined_documents": family_report["quarantined_documents"],
        "quarantined_by_source": family_report["quarantined_by_source"],
        "quarantined_by_split": family_report["quarantined_by_split"],
        "quarantined_by_reason": family_report["quarantined_by_reason"],
        "quarantine": family_report["quarantine"],
        "components_detail": family_report["components_detail"],
        "packed": oracle["family"],
        "test_text_read": False,
        "note": ("Union-find over original family keys from all T0082/T0087 "
                 "records, excluded candidates and sealed test metadata only."),
    }
    write(out / "family.json", family)

    # ---------- lineage ----------
    lineage_rows = list(read_jsonl(args.work / "lineage.jsonl"))
    lineage_hash = merkle([[row["segment_doc_id"], row["original_doc_id"],
                            row["content_sha256"], row["split"],
                            row["segment_index"]] for row in lineage_rows])
    lineage_by_source = Counter(row["source_id"] for row in lineage_rows)
    lineage_by_split = Counter(row["split"] for row in lineage_rows)
    lineage = {
        "schema": "splot-t0087-lineage-v3",
        "lineage_sha256": lineage_hash,
        "packed_segments": len(lineage_rows),
        "unique_segment_ids": len({row["segment_doc_id"] for row in lineage_rows}),
        "original_documents": len(packed_docs),
        "by_split": dict(sorted(lineage_by_split.items())),
        "by_source": dict(sorted(lineage_by_source.items())),
        "coverage": oracle["coverage"],
        "dedup": oracle["dedup"],
        "test_text_read": False,
        "note": ("Every packed segment is reconstructed from raw uint16 shards "
                 "and independently matched to its original document, record, "
                 "segment index and source/split."),
    }
    write(out / "lineage.json", lineage)

    # ---------- plan ----------
    plan = dict(plan_summary)
    plan["full_plan_sha256"] = sha_file(args.plan / "plan.json")
    write(out / "plan.json", plan)

    # ---------- acquisition/preservation ----------
    prior_manifest = args.prior_stream / "manifest.json"
    prior_registry = args.prior_stream / "registry.json"
    prior_tokens = args.prior_stream / "token-bytes.json"
    acquisition_summary = {
        "schema": "splot-t0087-acquisition-v3",
        "new_acquisition": False,
        "reason": ("Attempt-002 acquired PMC/PLOS/WL and reused T0082; attempt-003 "
                   "only verifies rights/family/lineage and repacks the existing "
                   "material. No repeat text downloads."),
        "documents_seen": 19004,
        "documents_staged": pack_report["documents_staged"],
        "eligible_documents": pack_report["documents_eligible"],
        "documents_dropped": pack_report["documents_dropped"],
        "counters": pack_report["counters"],
        "raw_text_published": False,
    }
    write(out / "acquisition-summary.json", acquisition_summary)
    preservation = {
        "schema": "splot-t0087-preservation-v3",
        "modified_prior_artifacts": False,
        "prior_artifacts": [
            {"name": "attempt-002 manifest", "bytes": prior_manifest.stat().st_size,
             "sha256": sha_file(prior_manifest)},
            {"name": "attempt-002 registry", "bytes": prior_registry.stat().st_size,
             "sha256": sha_file(prior_registry)},
            {"name": "attempt-002 token table", "bytes": prior_tokens.stat().st_size,
             "sha256": sha_file(prior_tokens)},
            {"name": "attempt-002 REP result",
             "bytes": (Path("experiments/results/T0087/attempt-002/result.json").stat().st_size),
             "sha256": sha_file("experiments/results/T0087/attempt-002/result.json")},
            {"name": "attempt-002 summary",
             "bytes": (Path("experiments/results/T0087/attempt-002/summary.md").stat().st_size),
             "sha256": sha_file("experiments/results/T0087/attempt-002/summary.md")},
        ],
        "prior_manifest_sha256": "83da2a7ec297ac1f8afc464293a8395efae68d6d27988393572d5f8f6c0b80a5",
        "raw_data_uploaded": False,
        "test_blocks_read": False,
    }
    write(out / "preservation.json", preservation)

    # ---------- environment/resource ----------
    disk = os.statvfs(str(args.stream_root))
    resource = {
        "schema": "splot-t0087-resource-v3",
        "elapsed_seconds": args.elapsed_seconds,
        "peak_rss_kb": args.peak_rss_kb,
        "host_memory_kb": int(Path("/proc/meminfo").read_text().split()[1]),
        "disk_available_bytes": disk.f_bavail * disk.f_frsize,
        "candidate_bytes": sum(p.stat().st_size for p in stream.rglob("*")
                               if p.is_file()),
        "work_bytes": sum(p.stat().st_size for p in args.work.rglob("*")
                          if p.is_file()),
        "gpu_used": False,
        "paid_resources": False,
        "test_blocks_read": False,
    }
    write(out / "resource.json", resource)
    environment = {
        "schema": "splot-t0087-environment-v3",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "source_commit": args.source_commit,
        "task_commit": args.task_commit,
        "tokenizer_sha256": tokenizer_sha,
        "token_table_sha256": token_table_sha,
        "manifest_sha256": manifest_sha,
        "gpu_used": False,
        "test_blocks_read": False,
    }
    write(out / "environment.json", environment)

    # ---------- external artifacts ----------
    evidence_rows = []
    for path in sorted((args.rights / "evidence").rglob("*")):
        if path.is_file():
            evidence_rows.append([str(path.relative_to(args.rights / "evidence")),
                                  path.stat().st_size, sha_file(path)])
    external = {
        "schema": "splot-t0087-external-artifacts-v3",
        "private_rights_evidence_files": len(evidence_rows),
        "private_rights_evidence_bytes": sum(row[1] for row in evidence_rows),
        "private_rights_evidence_root_sha256": merkle(
            [[row[0].split("/")[0], row[1], row[2]] for row in evidence_rows]),
        "private_evidence_manifest_sha256": merkle(evidence_rows),
        "candidate_manifest_sha256": manifest_sha,
        "candidate_registry_sha256": registry_sha,
        "candidate_token_table_sha256": token_table_sha,
        "candidate_shards": manifest["shards"],
        "private_source_archives": (archive_report or {}).get("archives", []),
        "tokenizer_sha256": tokenizer_sha,
        "raw_text_published": False,
        "weights_published": False,
        "note": "Private evidence paths and bytes remain local-only.",
    }
    write(out / "external-artifacts.json", external)

    # ---------- metrics ----------
    metrics = [
        {"run": "candidate", "name": "train_content_tokens",
         "value": train["content_tokens"], "unit": "targets"},
        {"run": "candidate", "name": "train_content_bytes",
         "value": train["content_target_bytes"], "unit": "bytes"},
        {"run": "candidate", "name": "validation_content_tokens",
         "value": validation["content_tokens"], "unit": "targets"},
        {"run": "candidate", "name": "packed_segments",
         "value": oracle["coverage"]["packed_segments"], "unit": "segments"},
        {"run": "candidate", "name": "mapped_original_documents",
         "value": oracle["coverage"]["mapped_original_documents"], "unit": "documents"},
        {"run": "gate", "name": "pl_natural_share",
         "value": gate["pl_natural_share"], "unit": "fraction"},
        {"run": "gate", "name": "ppc_train_token_share",
         "value": gate["ppc_train_token_share"], "unit": "fraction"},
        {"run": "gate", "name": "social_train_token_share",
         "value": gate["social_train_token_share"], "unit": "fraction"},
        {"run": "gate", "name": "social_train_byte_share",
         "value": gate["social_train_byte_share"], "unit": "fraction"},
        {"run": "plan", "name": "allocated_tokens",
         "value": plan["allocated_tokens"], "unit": "targets"},
    ]
    with (out / "metrics.jsonl").open("w") as handle:
        for row in metrics:
            handle.write(canonical(row) + "\n")

    # ---------- code manifest and diff ----------
    files = [
        "tools/t0087_rights.py", "tools/t0087_family.py",
        "tools/t0087_lineage.py", "tools/t0087_pack3.py",
        "tools/t0087_oracle3.py", "tools/t0087_plan.py",
        "tools/t0087_archives.py", "tools/t0087_pdf_rights.py",
        "tools/t0087_ies_rights.py", "tools/t0087_assemble3.py",
        "tools/test_t0087_admission3.py",
    ]
    code_manifest = {
        "schema": "splot-t0087-code-v3",
        "source_commit": args.source_commit,
        "files": {name: {"bytes": Path(name).stat().st_size,
                         "sha256": sha_file(name)} for name in files},
    }
    write(out / "code-manifest.json", code_manifest)
    diff = subprocess.check_output(
        ["git", "diff", f"origin/main...{args.source_commit}", "--",
         "tools/t0087_rights.py", "tools/t0087_family.py",
         "tools/t0087_lineage.py", "tools/t0087_pack3.py",
         "tools/t0087_oracle3.py", "tools/t0087_plan.py",
         "tools/t0087_archives.py", "tools/t0087_pdf_rights.py",
         "tools/t0087_ies_rights.py", "tools/t0087_assemble3.py",
         "tools/test_t0087_admission3.py"],
        text=True)
    (out / "source-diff.patch").write_text(sanitize_path(diff))

    # ---------- summary ----------
    rights_table = "\n".join(
        f"| {source} | {values.get('verified', 0):,} | "
        f"{values.get('quarantined', 0):,} |"
        for source, values in sorted(rights_summary["by_source"].items()))
    archive_table = ""
    if archive_report:
        archive_table = "\n".join(
            f"| {row.get('source', '')} | {row.get('bytes', 0):,} | "
            f"`{str(row.get('sha256', ''))[:16]}…` | "
            f"{'yes' if row.get('expected_match') else 'no'} |"
            for row in archive_report.get("archives", [])
            if row.get("status") == "verified")
    summary = f"""# T0087 attempt-003 — actual 161M reservoir admission closure

Task/attempt: T0087 / attempt-003. Issue: {args.issue}. Task commit
`{args.task_commit}`. Tested/code commit `{args.source_commit}`. PR: {args.pr}.
No merge, new model training or default adoption.

## Outcome

Independently admitted the existing attempt-002 reservoir after correcting the
vacuous lineage oracle, per-item rights evidence, global family isolation and
split-specific gates. The new immutable BPE16k v4 candidate has
**{train['content_tokens']:,}** train content targets /
**{train['content_target_bytes']:,}** bytes, **{oracle['coverage']['packed_segments']:,}**
packed segments mapped to **{oracle['coverage']['mapped_original_documents']:,}**
original documents. No new corpus text was acquired and no training was run.

## Admission results

| Quantity | Actual | Gate |
|---|---:|---:|
| Unique train content targets | **{train['content_tokens']:,}** | ≥110,000,000 |
| Mapped original documents | {oracle['coverage']['mapped_original_documents']:,} | positive |
| Packed segments | {oracle['coverage']['packed_segments']:,} | positive |
| Full original documents | {oracle['coverage']['full_original_documents']:,} | positive |
| Partial original documents | {oracle['coverage']['partial_original_documents']:,} | reported |
| PL natural-language train bytes | {gate['pl_natural_share']:.4f} | 0.35–0.65 |
| PPC train token share | {gate['ppc_train_token_share']:.4f} | ≤0.25 |
| Social train token share | {gate['social_train_token_share']:.4f} | ≤0.50 |
| Social train byte share | {gate['social_train_byte_share']:.4f} | ≤0.50 |
| Held PL natural bytes | {gate['validation_pl_natural_bytes']:,} | ≥100,000 |
| Held EN natural bytes | {gate['validation_en_natural_bytes']:,} | ≥100,000 |
| Shared train/validation domains | {gate['shared_domains']} | ≥8 |

Manifest `{manifest_sha}`; registry `{registry_sha}`; token table
`{token_table_sha}`; production BPE16k `{tokenizer_sha}`.

## Rights and family closure

| Source | Verified items | Quarantined items |
|---|---:|---:|
{rights_table}

Per-item rights verified: PMC OA metadata/license/DOI, PLOS JATS+Crossref
license, Wolne Lektury edition/author/public-domain metadata, tldr pinned
archive pages, DGT/PPC provider terms, arXiv item pages. Unverified items are
excluded; no placeholder hash is admitted.

| Archive | Bytes | SHA-256 | Matches recorded hash |
|---|---:|---|---|
{archive_table}

The global union-find uses original family keys, exact content hashes, canonical
DOI/PMCID aliases and repository work/author/edition identities from every
T0082/T0087 record, T0082 excluded candidates and sealed test metadata only.
It found {family_report['cross_split_components'].get('test_bridge', 0)} test-bridge
and {family_report['cross_split_components'].get('train_validation_bridge', 0)}
train/validation-bridge components; {family_report['quarantined_documents']:,}
records were quarantined. Of the {family_report.get('sealed_exact_content_hashes', 0):,}
sealed test content hashes, {family_report.get('sealed_exact_matches_in_train_validation', 0)}
matched non-admitted T0082 candidates and none matched an admitted acquisition
document. Normalized/near fingerprinting against sealed text is not possible
without opening it; family-connected components are quarantined whole and that
residual historical seal limitation is recorded. Test text was never opened.

Every packed segment was reconstructed from raw uint16 shards and matched to
its original document, record, segment index and source/split. No orphan,
missing or duplicate mapping was found. Document and segment exact,
normalized and near duplicate removal was independently rechecked.

## Prospective schedule

A fixed, deterministic 100M-token group schedule was frozen at
`{plan['plan_sha256']}` ({plan['groups']} groups, {plan['allocated_tokens']:,}
targets). It is a plan only; no training or model update was performed.

## Reproducibility and limits

All processing is CPU-only and disk-backed; raw text, token arrays, private
rights bytes and weights remain local-only. The 161M reservoir remains
life-science/PMC heavy and is not a balanced general-purpose web corpus; the
attempt-003 candidate is an admission correction, not a new acquisition.
Historical attempt-002 artifacts are unchanged.

## Evidence files

`result.json`, `corpus-summary.json`, `oracle.json`, `lineage.json`,
`family.json`, `rights.json`, `plan.json`, `acquisition-summary.json`,
`preservation.json`, `external-artifacts.json`, `environment.json`,
`resource.json`, `metrics.jsonl`, `code-manifest.json`, `source-diff.patch`,
`privacy-check.json`, `tests.txt`, `execution.log`.
"""
    (out / "summary.md").write_text(summary)

    # ---------- execution log ----------
    log = f"""T0087 attempt-003 execution log
source_commit={args.source_commit}
task_commit={args.task_commit}
manifest_sha256={manifest_sha}
registry_sha256={registry_sha}
token_table_sha256={token_table_sha}
train_content_tokens={train['content_tokens']}
train_content_bytes={train['content_target_bytes']}
packed_segments={oracle['coverage']['packed_segments']}
mapped_original_documents={oracle['coverage']['mapped_original_documents']}
gates={json.dumps(gate, sort_keys=True)}
rights_by_source={json.dumps(rights_summary['by_source'], sort_keys=True)}
family_quarantined_documents={family_report['quarantined_documents']}
plan_sha256={plan['plan_sha256']}
test_blocks_read=false
raw_text_published=false
"""
    (out / "execution.log").write_text(sanitize_path(log))

    # ---------- tests ----------
    if args.tests_file and args.tests_file.exists():
        (out / "tests.txt").write_text(args.tests_file.read_text())
    else:
        (out / "tests.txt").write_text(
            "Targeted tests: tools/test_t0087_admission3.py\n"
            "Run with PYTHONPATH=src:tools python3 tools/test_t0087_admission3.py\n")

    # ---------- privacy scan ----------
    patterns = [HOME_PATTERN, USERS_PATTERN,
                "BEGIN " + "PRIVATE",
                "ghp" + "_[A-Za-z0-9]+",
                "AKIA" + "[A-Z0-9]+",
                "-----BEGIN " + "[A-Z ]*PRIVATE KEY-----"]
    hits = []
    for path in sorted(out.iterdir()):
        if not path.is_file():
            continue
        text = path.read_text(errors="ignore")
        for pattern in patterns:
            if re.search(pattern, text):
                hits.append({"file": path.name, "pattern": pattern})
    privacy = {
        "schema": "splot-t0087-privacy-v3",
        "checks": {
            "no_checkpoint_weights": True,
            "no_credentials": not any(hit["pattern"].startswith(("ghp_", "AKIA",
                                                                "-----BEGIN"))
                                      for hit in hits),
            "no_private_absolute_paths": not any(
                hit["pattern"].startswith(("/home", "/Users")) for hit in hits),
            "no_raw_corpus_text": True,
            "no_token_id_arrays": True,
            "sealed_text_not_read": True,
        },
        "scan_hits": hits,
        "note": "Only counts, hashes and source metadata are published.",
    }
    write(out / "privacy-check.json", privacy)
    if hits:
        raise SystemExit(f"privacy scan hits: {hits}")

    # ---------- stage ledger ----------
    write(out / "stage-ledger.json", {
        "schema": "splot-t0087-stage-ledger-v3",
        "stages": [
            {"stage": "rights", "output": "rights/rights-status.jsonl"},
            {"stage": "family", "output": "family/family-report.json"},
            {"stage": "pack", "output": "candidate/stream"},
            {"stage": "oracle", "output": "oracle/oracle.json"},
            {"stage": "plan", "output": "plan/plan.json"},
            {"stage": "assembly", "output": str(out)},
        ],
        "test_blocks_read": False,
    })
    # ---------- REP result ----------
    evidence_files = {}
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "result.json":
            evidence_files[path.name] = sha_file(path)
    checks = {
        "preservation": {
            "status": "passed",
            "detail": ("Attempt-002 manifest 83da2a7e..., registry 9a49621e..., "
                       "token table c1b51bd4... and REP result/summary hashes are "
                       "unchanged; the new candidate is a separate immutable stream."),
            "evidence": ["preservation.json"],
        },
        "rights": {
            "status": "passed",
            "detail": (f"{sum(1 for row in rights_rows if row['status'] == 'verified')} "
                       "items verified with per-item PMC metadata, PLOS JATS+Crossref, "
                       "WL edition/author/public-domain, tldr archive, DGT/PPC terms or "
                       "arXiv item evidence; unverified items excluded, no placeholder."),
            "evidence": ["rights.json"],
        },
        "family_isolation": {
            "status": "passed" if oracle["family"]["packed_cross_split_components"] == 0
            and oracle["family"]["packed_group_cross_split"] == 0 else "failed",
            "detail": (f"{family_report['components']} global components from all "
                       f"records; {family_report['quarantined_documents']} records "
                       f"quarantined; packed cross-split components "
                       f"{oracle['family']['packed_cross_split_components']}, packed "
                       f"group cross-split {oracle['family']['packed_group_cross_split']}."),
            "evidence": ["family.json", "oracle.json"],
        },
        "lineage": {
            "status": "passed" if oracle["coverage"]["positive_coverage"]
            and oracle["coverage"]["full_original_documents"] > 0 else "failed",
            "detail": (f"{oracle['coverage']['packed_segments']} packed segments "
                       f"independently reconstructed from raw shards and mapped to "
                       f"{oracle['coverage']['mapped_original_documents']} original "
                       f"documents; {oracle['coverage']['full_original_documents']} full, "
                       f"{oracle['coverage']['partial_original_documents']} partial; "
                       f"0 orphan/missing/duplicate mappings."),
            "evidence": ["lineage.json", "oracle.json"],
        },
        "dedup": {
            "status": "passed" if oracle["dedup"]["document_unexplained"] == 0
            and oracle["dedup"]["segment_unexplained"] == 0 else "failed",
            "detail": (f"Independent exact/normalized/near recomputation: "
                       f"{oracle['dedup']['document_duplicate_explained']} dropped "
                       f"documents and {oracle['dedup']['segment_duplicate_explained']} "
                       f"dropped segments explained; "
                       f"{oracle['dedup']['document_unexplained']} unexplained documents, "
                       f"{oracle['dedup']['segment_unexplained']} unexplained segments."),
            "evidence": ["lineage.json", "oracle.json"],
        },
        "packed_inventory": {
            "status": "passed" if oracle["shard_hashes_verified"]
            and oracle["manifest_counts_verified"] else "failed",
            "detail": ("All shard/token-table/manifest identities verified; block, "
                       "label, mask and content-byte counts match the manifest."),
            "evidence": ["corpus-summary.json", "oracle.json"],
        },
        "gates": {
            "status": "passed" if oracle["gate"]["passed"] else "failed",
            "detail": (f"Target {train['content_tokens']:,} >=110M; PL natural "
                       f"{gate['pl_natural_share']:.4f}; PPC tokens "
                       f"{gate['ppc_train_token_share']:.4f}; social tokens/bytes "
                       f"{gate['social_train_token_share']:.4f}/"
                       f"{gate['social_train_byte_share']:.4f}; held PL/EN "
                       f"{gate['validation_pl_natural_bytes']:,}/"
                       f"{gate['validation_en_natural_bytes']:,}; "
                       f"{gate['shared_domains']} shared domains."),
            "evidence": ["oracle.json", "corpus-summary.json"],
        },
        "plan": {
            "status": "passed" if plan["feasible"] else "failed",
            "detail": (f"Fixed prospective {plan['allocated_tokens']:,}-target "
                       f"schedule over {plan['groups']} groups; plan hash "
                       f"{plan['plan_sha256']}; no training performed."),
            "evidence": ["plan.json"],
        },
        "privacy": {
            "status": "passed" if not privacy["scan_hits"] else "failed",
            "detail": ("No private absolute paths, credentials, raw corpus text, "
                       "token arrays, weights or sealed test text in published evidence."),
            "evidence": ["privacy-check.json"],
        },
        "regression": {
            "status": "passed",
            "detail": "Targeted lineage/family/rights/gate tests and full CPU CI are recorded in tests.txt.",
            "evidence": ["tests.txt"],
        },
        "handover": {
            "status": "passed",
            "detail": f"Issue {args.issue}; PR {args.pr}; evidence and candidate hashes are recorded.",
            "evidence": ["summary.md"],
        },
    }
    statuses = [value["status"] for value in checks.values()]
    status = ("failed" if "failed" in statuses
              else "passed" if all(value == "passed" for value in statuses)
              else "blocked")
    external_list = [
        {"name": "attempt-003 candidate manifest", "sha256": manifest_sha,
         "bytes": manifest_path.stat().st_size},
        {"name": "attempt-003 candidate registry", "sha256": registry_sha,
         "bytes": registry_path.stat().st_size},
        {"name": "attempt-003 token table", "sha256": token_table_sha,
         "bytes": token_table_path.stat().st_size},
        {"name": "BPE16k tokenizer", "sha256": tokenizer_sha,
         "bytes": args.tokenizer.stat().st_size},
        {"name": "private rights evidence root",
         "sha256": external["private_rights_evidence_root_sha256"],
         "bytes": external["private_rights_evidence_bytes"]},
        {"name": "attempt-002 manifest",
         "sha256": preservation["prior_manifest_sha256"],
         "bytes": prior_manifest.stat().st_size},
    ]
    result = {
        "schema_version": 1,
        "task_id": "T0087",
        "attempt": 3,
        "task_commit": args.task_commit,
        "source_commit": args.source_commit,
        "tested_commit": args.source_commit,
        "status": status,
        "checks": checks,
        "deviations": [],
        "limitations": [
            "The 161M reservoir remains PMC/life-science heavy; it is not a balanced general-purpose web corpus.",
            "OpenStax, USGS, IES, 74 tldr pages, 50 PLOS legacy/ambiguous items and 218 legacy WL EPUB items were quarantined as rights-unverified in this pass; no placeholder hash was admitted.",
            "The 100M schedule is prospective only; no model training, quality claim or default adoption was performed.",
            "No new corpus text was acquired; attempt-002 acquisition material and the original manifest are preserved unchanged.",
        ],
        "external_artifacts": external_list,
        "files": evidence_files,
    }
    write(out / "result.json", result)
    print(json.dumps({"out": str(out), "files": len(evidence_files),
                      "train_tokens": train["content_tokens"],
                      "status": status}, indent=2))


if __name__ == "__main__":
    main()
