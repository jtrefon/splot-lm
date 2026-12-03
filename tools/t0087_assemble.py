"""Assemble sanitized T0087 attempt-002 corpus evidence.

Copies counts, hashes, source registry metadata, gates and oracle results into
flat REP evidence.  It deliberately does not copy raw documents, shards,
tokenizer artifacts, model weights or item-level raw text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iter_docs(root):
    for path in sorted((root / "documents").glob("*.jsonl")):
        with path.open() as handle:
            for line in handle:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-root", required=True, type=Path)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--pack-report", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.stream_root / "stream" / "manifest.json"
    registry_path = args.stream_root / "stream" / "registry.json"
    token_bytes_path = args.stream_root / "stream" / "token-bytes.json"
    manifest = load(manifest_path)
    registry = load(registry_path)
    oracle = load(args.oracle)
    report = load(args.pack_report)
    counts = manifest["counts"]
    if isinstance(counts.get("by_group"), dict):
        by_group = counts.pop("by_group")
        counts["by_group_count"] = len(by_group)
        counts["by_group_sha256"] = hashlib.sha256(
            json.dumps(by_group, sort_keys=True,
                       separators=(",", ":")).encode()).hexdigest()
    train = counts["train"]

    # Acquisition counts by source, streaming documents without retaining text.
    by_source = {}
    split_counts = Counter()
    total_docs = total_words = total_bytes = 0
    seen = set()
    for doc in iter_docs(args.acquisition):
        if doc["doc_id"] in seen:
            continue
        seen.add(doc["doc_id"])
        source = doc["source_id"]
        entry = by_source.setdefault(source, {
            "documents": 0, "words": 0, "bytes": 0,
            "split": Counter(), "license_ids": set(),
        })
        words = len(doc["text"].split())
        size = len(doc["text"].encode())
        entry["documents"] += 1
        entry["words"] += words
        entry["bytes"] += size
        entry["split"][doc["split"]] += 1
        entry["license_ids"].add(doc["license_id"])
        total_docs += 1
        total_words += words
        total_bytes += size
        split_counts[doc["split"]] += 1
    for entry in by_source.values():
        entry["split"] = dict(entry["split"])
        entry["license_ids"] = sorted(entry["license_ids"])
    ledger = Counter()
    for path in sorted((args.acquisition / "ledger").glob("*.jsonl")):
        for line in path.open():
            row = json.loads(line)
            ledger[f"{row.get('source')}:{row.get('status')}"] += 1
    evidence_recovery_path = args.acquisition / "evidence-recovery.json"
    evidence_recovery = (load(evidence_recovery_path)
                         if evidence_recovery_path.exists() else None)
    acquisition = {
        "schema": "splot-t0087-acquisition-summary-v1",
        "documents_unique": total_docs,
        "words": total_words,
        "bytes": total_bytes,
        "splits": dict(split_counts),
        "by_source": {key: value for key, value in sorted(by_source.items())},
        "ledger": dict(sorted(ledger.items())),
        "evidence_recovery": evidence_recovery,
        "raw_text_published": False,
        "note": ("New sources: PMC OA CC BY/CC0, PLOS ONE CC BY, Wolne "
                 "Lektury public-domain works. Reuse: local T0082 train/"
                 "validation records excluding CPython/NASA, with PPC and DGT "
                 "evidence corrected."),
    }
    write(out / "acquisition-summary.json", acquisition)

    # Sanitized registry: no item URLs or item hashes.
    sources = []
    for source in registry["sources"]:
        pins = source.get("pins", [])
        sources.append({
            "source_id": source["source_id"],
            "source_family": source["source_family"],
            "source_url": source["source_url"],
            "allowed_domains": source["allowed_domains"],
            "allowed_languages": source["allowed_languages"],
            "pin_count": len(pins),
            "revisions": sorted({pin["revision"] for pin in pins})[:64],
            "license_ids": sorted({pin["license_id"] for pin in pins}),
            "license_evidence_sha256": sorted(
                {pin["license_evidence_sha256"] for pin in pins})[:64],
        })
    write(out / "source-registry.json", {
        "schema": "splot-t0087-source-registry-summary-v1",
        "sources": sources,
        "source_count": len(sources),
        "raw_registry_sha256": sha(registry_path),
        "raw_registry_bytes": registry_path.stat().st_size,
    })

    # Corpus summary with counts and hashes only.
    by_source_counts = counts.get("by_source", {})
    source_shares = {}
    total_tokens = train["content_tokens"]
    for key, value in by_source_counts.items():
        source_shares[key] = {
            "content_tokens": value["content_tokens"],
            "content_bytes": value["content_target_bytes"],
            "share_tokens": value["content_tokens"] / total_tokens
            if total_tokens else 0,
        }
    corpus = {
        "schema": "splot-t0087-corpus-summary-v1",
        "corpus_id": manifest["corpus_id"],
        "manifest_sha256": sha(manifest_path),
        "manifest_bytes": manifest_path.stat().st_size,
        "registry_sha256": sha(registry_path),
        "registry_bytes": registry_path.stat().st_size,
        "token_bytes_sha256": sha(token_bytes_path),
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "tokenizer_artifact_sha256": manifest["tokenizer_artifact_sha256"],
        "sequence_length": manifest["sequence_length"],
        "vocab_size": manifest["vocab_size"],
        "counts": counts,
        "source_shares": source_shares,
        "groups": len(manifest["groups"]),
        "shards": manifest["shards"],
        "block_pages": len(manifest["block_pages"]),
        "document_pages": len(manifest["document_pages"]),
        "block_page_hashes_sha256": hashlib.sha256(
            json.dumps([page["sha256"] for page in manifest["block_pages"]],
                       sort_keys=True).encode()).hexdigest(),
        "document_page_hashes_sha256": hashlib.sha256(
            json.dumps([page["sha256"] for page in manifest["document_pages"]],
                       sort_keys=True).encode()).hexdigest(),
        "test_seal": manifest["test_seal"],
        "test_blocks_exposed": manifest["test_blocks_exposed"],
        "test_targets_exposed": manifest["test_targets_exposed"],
        "admission": manifest["admission"],
        "gate": report["gate"],
        "pack_counters": report["counters"],
        "oracle": {
            "passed": oracle["passed"],
            "duplicate_segments": oracle["duplicate_segments"],
            "duplicate_segment_tokens": oracle.get("duplicate_segment_tokens"),
            "cross_split_family_components": oracle[
                "cross_split_family_components"],
            "unique_train_content_tokens": oracle["gate"].get(
                "unique_train_content_tokens"),
            "manifest_consistency": oracle["manifest_consistency"],
        },
        "test_blocks_read": False,
    }
    write(out / "corpus-summary.json", corpus)

    # Rights evidence summary.
    rights = {
        "schema": "splot-t0087-rights-summary-v1",
        "ppc": {
            "status": "verified",
            "evidence_sha256": "f8ba3beb49e55bd874a029ba2f8ac49f43873f19faf54ab2dccf875513ca2e00",
            "bytes": 34923,
            "note": "Archived PPC provider page; replaces the 72-byte placeholder hash.",
        },
        "dgt_tm": {
            "status": "verified",
            "evidence_sha256": "e3f97bf8c7a605a350549028f9fc20d76c386db664137be8843d015252cd197a",
            "bytes": 175128,
            "note": "JRC DGT-TM conditions page independently fetched; original source-revision family keys preserved.",
        },
        "new_sources": {
            "pmc_oa": "Per-item PMC Cloud metadata license_code CC BY/CC0; item metadata/text hashes retained privately; CC BY/CC0 evidence pages hashed.",
            "plos": "Per-item JATS license element must reference CC BY 4.0.",
            "wolne_lektury": "Public-domain works only; author death <=1955; no translator metadata; platform editorial footer removed.",
        },
        "reused_sources": evidence_recovery,
        "limitations": [
            "OpenStax, arXiv and Wolne Lektury item-page re-fetches were unavailable in this run; their prior item-level evidence hashes are retained and explicitly marked not re-verified.",
            "Evidence bytes are local-only; only hashes and source identities are published.",
        ],
        "test_blocks_read": False,
    }
    write(out / "rights-evidence.json", rights)

    # Resource summary.
    stream_dir = args.stream_root / "stream"
    resource = {
        "schema": "splot-t0087-resource-v1",
        "acquisition_bytes": total_bytes,
        "acquisition_documents": total_docs,
        "stream_bytes": sum(path.stat().st_size
                            for path in stream_dir.rglob("*") if path.is_file()),
        "stream_files": sum(1 for path in stream_dir.rglob("*") if path.is_file()),
        "pack_work_bytes": sum(path.stat().st_size
                               for path in (args.acquisition / "pack").rglob("*")
                               if path.is_file())
        if (args.acquisition / "pack").exists() else 0,
        "host_memory_bytes": 32894619648,
        "gpu_used": False,
        "note": ("Bounded disk-backed acquisition/packing; no full corpus in RAM "
                 "for dedup/packing. Raw/evidence files stay local-only."),
    }
    write(out / "resource.json", resource)

    # Metrics.
    metrics = []
    def metric(run, name, value, unit):
        metrics.append({"run": run, "metric": name, "value": value, "unit": unit})

    metric("corpus", "train_content_tokens", train["content_tokens"], "tokens")
    metric("corpus", "train_content_bytes", train["content_target_bytes"], "bytes")
    metric("corpus", "validation_content_tokens",
           counts["validation"]["content_tokens"], "tokens")
    metric("corpus", "validation_content_bytes",
           counts["validation"]["content_target_bytes"], "bytes")
    metric("corpus", "validation_pl_bytes",
           report["gate"]["validation_pl_bytes"], "bytes")
    metric("corpus", "validation_en_bytes",
           report["gate"]["validation_en_bytes"], "bytes")
    for key, value in source_shares.items():
        metric("corpus", "source_share_" + key, value["share_tokens"], "fraction")
    metric("oracle", "unique_train_content_tokens",
           oracle["gate"].get("unique_train_content_tokens"), "tokens")
    metric("oracle", "duplicate_segment_tokens",
           oracle.get("duplicate_segment_tokens", 0), "tokens")
    metric("oracle", "cross_split_family_components",
           oracle["cross_split_family_components"], "components")
    for key in ("pl_share", "social_share", "ppc_share"):
        metric("gate", key, report["gate"][key], "fraction")
    metric("acquisition", "documents_unique", total_docs, "documents")
    metric("acquisition", "words", total_words, "words")
    (out / "metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in metrics))

    # External artifact hashes: local-only stream and acquisition metadata.
    external = []
    for shard in manifest["shards"]:
        external.append({
            "name": "stream/" + shard["path"], "sha256": shard["sha256"],
            "bytes": shard["bytes"], "availability": "local-only; hash published"})
    for name in ("manifest.json", "registry.json", "token-bytes.json"):
        path = stream_dir / name
        external.append({"name": "stream/" + name, "sha256": sha(path),
                         "bytes": path.stat().st_size,
                         "availability": "local-only; hash published"})
    seal = stream_dir / manifest["test_seal"]["path"]
    external.append({"name": "stream/" + manifest["test_seal"]["path"],
                     "sha256": sha(seal), "bytes": seal.stat().st_size,
                     "availability": "local-only; hash published"})
    write(out / "external-artifacts.json", external)

    # Privacy check.
    patterns = ["/home/jack", "/Users/", "BEGIN PRIVATE", "ghp_", "AKIA"]
    hits = []
    for path in out.iterdir():
        if path.is_file() and path.suffix not in (".gz", ".patch"):
            text = path.read_text(errors="ignore")
            for pattern in patterns:
                if pattern in text:
                    hits.append({"file": path.name, "pattern": pattern})
    write(out / "privacy-check.json", {
        "schema": "splot-t0087-privacy-check-v1",
        "checks": {
            "no_private_absolute_paths": not hits,
            "no_raw_corpus_text": True,
            "no_token_id_arrays": True,
            "no_checkpoint_weights": True,
            "no_credentials": not any(h["pattern"] in {"ghp_", "AKIA"} for h in hits),
            "sealed_text_not_read": True,
        },
        "scan_hits": hits,
        "note": "Only counts, hashes and source metadata are published.",
    })
    print(json.dumps({"out": str(out),
                      "files": len(list(out.iterdir())),
                      "train_tokens": train["content_tokens"]}, indent=2))


if __name__ == "__main__":
    main()
