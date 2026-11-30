"""Historical T0050 V16k parity for the T0054 v4 bridge (private inputs).

The bridge deliberately rejects cross-split exact/normalized/near duplicates.
The T0050 v2 mixture contains three normalized-duplicate TLDR documents (two in
train and one in validation). They are excluded explicitly and the report
compares every admitted document token-for-token against v2; block counts are
reported as different rather than hidden.

Usage:
  python3 tools/t0054_bridge_parity.py \
    --v2-root <private dataset> --v2-manifest <sha256> \
    --tokenizer <tokenizer.json> --out <json> --work <private dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import pretraining_stream as v2
import pretraining_stream_v3 as v3


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def norm_hash(text):
    return sha(re.sub(r"\W+", "", text.casefold()).encode("utf-8"))


def registry_from_v2(dataset):
    allowed = {}
    for group in dataset.groups:
        item = allowed.setdefault(group["source_id"],
                                  {"domains": set(), "languages": set()})
        item["domains"].add(group["domain"])
        item["languages"].add(group["language"])
    sources = json.loads((dataset.root / "sources.json").read_text())["sources"]
    result = []
    for source in sources:
        versions = {"CC-BY-4.0": "4.0", "PSF-2.0": "2.0"}
        revision = source["revision"]
        if len(revision) == 40 and all(c in "0123456789abcdef" for c in revision):
            revision = f"git:{revision}"
        elif len(revision) == 64 and all(c in "0123456789abcdef" for c in revision):
            revision = f"sha256:{revision}"
        result.append({
            "source_id": source["source_id"],
            "source_family": source["source_id"],
            "revision": revision,
            "license_id": source["license_id"],
            "license_version": versions.get(source["license_id"], "1.0"),
            "license_url": source["source_url"],
            "license_evidence_sha256": source["license_evidence_sha256"],
            "attribution": source["attribution"],
            "source_url": source["source_url"],
            "item_url_prefix": source["source_url"],
            "allowed_domains": sorted(allowed[source["source_id"]]["domains"]),
            "allowed_languages": sorted(allowed[source["source_id"]]["languages"]),
            "allowed_derivations": ["original"],
        })
    return {"schema": bridge.REGISTRY_SCHEMA, "version": 1,
            "sources": result}


def collect_documents(dataset):
    docs = []
    for split in bridge.SPLITS:
        current = None
        segments = []
        for row in v3._v2_iter_segments(dataset, split):
            if current is None or row["doc_id"] != current["doc_id"]:
                if current is not None:
                    docs.append(_document(current, segments))
                current = row
                segments = []
            ref = v3._v2_segment_ref(row)
            ids, content = dataset._segment_tokens(ref)
            segments.append((row, ids, content))
        if current is not None:
            docs.append(_document(current, segments))
    return docs


def _document(first, segments):
    raw = b"".join(content for _, _, content in segments)
    text = raw.decode("utf-8")
    return {"first": first, "segments": segments, "text": text,
            "token_ids": [token for _, ids, _ in segments for token in ids],
            "segment_count": len(segments),
            "content_sha256": sha(raw), "norm": norm_hash(text),
            "split": first["split"], "group_id": first["group_id"],
            "doc_id": first["doc_id"]}


def _record(doc, source_by_id):
    first = doc["first"]
    source = source_by_id[first["source_id"]]
    content_sha = doc["content_sha256"]
    identity = {
        "source_id": first["source_id"],
        "source_family": source["source_family"],
        "source_revision": source["revision"],
        "record_id": first["doc_id"],
        "parent_record_id": "",
        "derivation": "original",
    }
    doc_id = sha(canonical(identity))
    record = {
        "schema": bridge.DOC_SCHEMA, "doc_id": doc_id,
        "source_id": first["source_id"], "group_id": first["group_id"],
        "source_url": source["source_url"], "revision": source["revision"],
        "license_id": source["license_id"],
        "license_evidence_sha256": source["license_evidence_sha256"],
        "attribution": source["attribution"],
        "language": first["language"], "domain": first["domain"],
        "subdomain": first["group_id"], "genre": "historical",
        "split": first["split"], "content_sha256": content_sha,
        "text": doc["text"],
        "provenance": {
            "source_family": source["source_family"],
            "source_revision": source["revision"],
            "record_id": first["doc_id"],
            "item_sha256": content_sha,
            "item_url": f"{source['item_url_prefix']}#{first['doc_id']}",
            "license_id": source["license_id"],
            "license_version": source["license_version"],
            "license_url": source["license_url"],
            "license_evidence_sha256": source["license_evidence_sha256"],
            "license_basis": "T0050 source registry",
            "attribution": source["attribution"],
            "derivation": "original", "parent_record_id": "",
            "family_keys": [first["group_id"], first["doc_id"]],
            "retrieved_utc": "2026-11-29T00:00:00Z",
        },
    }
    if first["source_id"] == "ppc":
        record["items"] = [
            {"text": content.decode("utf-8"),
             "item_sha256": sha(content)}
            for _, _, content in doc["segments"]]
    return record


def write_jsonl(docs, registry, out_path):
    source_by_id = {source["source_id"]: source
                    for source in registry["sources"]}
    with out_path.open("wb") as handle:
        for doc in docs:
            handle.write(canonical(_record(doc, source_by_id)) + b"\n")
    return len(docs)


def v4_documents(dataset):
    result = []
    for split in ("train", "validation"):
        current = None
        segments = []
        for row in dataset.iter_segments(split):
            if current is None or row["doc_id"] != current["doc_id"]:
                if current is not None:
                    result.append(_v4_document(current, segments, dataset))
                current = row
                segments = []
            segments.append(row)
        if current is not None:
            result.append(_v4_document(current, segments, dataset))
    return result


def _v4_document(first, rows, dataset):
    tokens = []
    content = bytearray()
    for row in rows:
        ref = {"segment_id": row["segment_id"], "ordinal": row["ordinal"],
               "shard": row["shard"], "offset": row["token_offset"],
               "count": row["token_count"],
               "content_sha256": row["content_sha256"],
               "text_bytes": row["text_bytes"],
               "native_id": row["record_id"], "domain": row["domain"],
               "language": row["language"]}
        ids, raw = dataset._segment_tokens(ref)
        tokens.extend(ids)
        content.extend(raw)
    return {"split": first["split"], "group_id": first["group_id"],
            "record_id": first["record_id"], "token_ids": tokens,
            "content_sha256": sha(bytes(content))}


def compare(dataset, docs, excluded, result):
    admitted = [doc for doc in docs if doc["norm"] not in excluded]
    old = {doc["doc_id"]: doc for doc in admitted
           if doc["split"] in ("train", "validation")}
    new = v4_documents(result["dataset"])
    new_by_id = {doc["record_id"]: doc for doc in new}
    missing = sorted(set(old) - set(new_by_id))
    extra = sorted(set(new_by_id) - set(old))
    mismatched = []
    for doc_id, doc in old.items():
        other = new_by_id.get(doc_id)
        if other is None:
            continue
        if (doc["token_ids"] != other["token_ids"]
                or doc["content_sha256"] != other["content_sha256"]):
            mismatched.append(doc_id)
    old_counts = dataset.manifest["counts"]["by_split"]
    new_counts = result["manifest"]["counts"]["by_split"]
    expected = {}
    for split in bridge.SPLITS:
        removed = [doc for doc in docs if doc["split"] == split
                   and doc["norm"] in excluded]
        expected[split] = {
            "blocks": None,
            "content_tokens": old_counts[split]["content_tokens"]
            - sum(len(doc["token_ids"]) for doc in removed),
            "valid_tokens": old_counts[split]["valid_tokens"]
            - sum(len(doc["token_ids"]) + 2 * doc["segment_count"]
                  for doc in removed),
            "ntp_labels": old_counts[split]["ntp_labels"]
            - sum(len(doc["token_ids"]) + doc["segment_count"]
                  for doc in removed),
            "content_target_bytes": old_counts[split]["content_target_bytes"]
            - sum(len(doc["text"].encode("utf-8")) for doc in removed),
        }
    return {
        "admitted_documents": len(admitted),
        "excluded_documents": len(docs) - len(admitted),
        "excluded": [{"doc_id": doc["doc_id"], "split": doc["split"],
                      "group_id": doc["group_id"],
                      "reason": "normalized cross-split/duplicate rejection"}
                     for doc in docs if doc["norm"] in excluded],
        "missing_documents": missing, "extra_documents": extra,
        "mismatched_documents": mismatched,
        "document_content_and_tokens_equal": not missing and not extra
        and not mismatched,
        "v2_counts": old_counts, "v4_counts": new_counts,
        "expected_v4_counts": expected,
        "counts_equal_except_blocks": all(
            new_counts[split]["content_tokens"] == expected[split]["content_tokens"]
            and new_counts[split]["valid_tokens"] == expected[split]["valid_tokens"]
            and new_counts[split]["ntp_labels"] == expected[split]["ntp_labels"]
            and new_counts[split]["content_target_bytes"]
            == expected[split]["content_target_bytes"]
            for split in bridge.SPLITS),
        "block_counts": {split: {"v2": old_counts[split]["blocks"],
                                 "v4": new_counts[split]["blocks"]}
                         for split in bridge.SPLITS},
        "test_audit": result["dataset"].test_audit(),
        "test_blocks_exposed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-root", required=True, type=Path)
    parser.add_argument("--v2-manifest", required=True)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    if args.work.exists():
        raise SystemExit("work path already exists")
    args.work.mkdir(parents=True)
    dataset = v2.V2Dataset.open(args.v2_root, args.v2_manifest)
    dataset.verify_all_shards()
    registry = registry_from_v2(dataset)
    registry_path = args.work / "registry.json"
    registry_path.write_bytes(canonical(registry))
    docs = collect_documents(dataset)
    counts = Counter(doc["norm"] for doc in docs)
    excluded = {value for value, count in counts.items() if count > 1}
    admitted = [doc for doc in docs if doc["norm"] not in excluded]
    jsonl_path = args.work / "documents.jsonl"
    documents = write_jsonl(admitted, registry, jsonl_path)
    table_path = args.v2_root / "token-bytes.json"
    import tokenizers
    tokenizer = tokenizers.Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = sha(args.tokenizer.read_bytes())
    result = bridge.build_bridge(
        jsonl_path, registry_path, table_path, tokenizer,
        args.work / "stream", corpus_id="t0050-bridge-parity",
        vocab_size=16384, tokenizer_artifact_sha256=tokenizer_sha,
        tokenizer_sha256=tokenizer_sha)
    report = compare(dataset, docs, excluded, result)
    report.update({
        "schema": "splot-t0054-bridge-parity-v1",
        "v2_manifest_sha256": args.v2_manifest,
        "v4_manifest_sha256": result["manifest_sha256"],
        "jsonl_documents": documents,
        "jsonl_sha256": sha(jsonl_path.read_bytes()),
        "registry_sha256": sha(registry_path.read_bytes()),
        "tokenizer_sha256": tokenizer_sha,
        "v4_counts": result["counts"],
    })
    report["passed"] = bool(report["document_content_and_tokens_equal"]
                            and report["counts_equal_except_blocks"])
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"],
                      "v4_manifest": result["manifest_sha256"],
                      "admitted": report["admitted_documents"],
                      "excluded": report["excluded_documents"],
                      "blocks": report["block_counts"]}, indent=2))
    if not report["passed"]:
        raise SystemExit("parity failed")


if __name__ == "__main__":
    main()
