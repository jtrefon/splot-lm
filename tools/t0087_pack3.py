"""T0087 attempt-003 corrected admission packer.

Reads the immutable attempt-002 acquisition documents, keeps only items with
verified per-item rights and no cross-split family component, performs
held-first exact/normalized/near document and segment dedup, writes canonical
segments plus a per-segment lineage table, and builds a new v4 candidate with
the accepted bridge.  Historical attempt-002 streams are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge

SPLITS = ("train", "validation")
SPLIT_ORDER = {"validation": 0, "train": 1}
SEGMENT_TOKENS = 510


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def iter_docs(root):
    for path in sorted((root / "documents").glob("*.jsonl")):
        with path.open() as handle:
            for line in handle:
                yield json.loads(line)


def read_jsonl(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


class NearIndex:
    """Exact independent SimHash band index for one split-ordered stream."""

    def __init__(self):
        self.bands = defaultdict(list)
        self.entries = 0

    def match(self, value):
        for band in range(8):
            bucket = (value >> (band * 8)) & 0xFF
            for previous, identity in self.bands[(band, bucket)]:
                if (value ^ previous).bit_count() <= 3:
                    return identity
        return None

    def add(self, value, identity):
        for band in range(8):
            self.bands[(band, (value >> (band * 8)) & 0xFF)].append(
                (value, identity))
        self.entries += 1


def segment_doc(doc, ids, table, segment_index, start, end):
    chunk = ids[start:end]
    raw = b"".join(table[token] for token in chunk)
    text = raw.decode("utf-8")
    digest = sha(raw)
    record_id = f"{doc['provenance']['record_id']}:s{segment_index:05d}"
    parent_record_id = doc["provenance"]["record_id"]
    segment = dict(doc)
    segment["text"] = text
    segment["content_sha256"] = digest
    segment["provenance"] = dict(doc["provenance"])
    segment["provenance"]["record_id"] = record_id
    segment["provenance"]["parent_record_id"] = parent_record_id
    segment["provenance"]["item_sha256"] = digest
    segment["provenance"]["raw_bytes"] = len(raw)
    segment["provenance"]["notes"] = (
        (doc["provenance"].get("notes") or "")[:1800]
        + f"; packed segment {segment_index} tokens {start}:{end} of "
          f"original {doc['doc_id']}")
    identity = {
        "source_id": segment["source_id"],
        "source_revision": segment["revision"],
        "record_id": record_id,
        "parent_record_id": parent_record_id,
        "derivation": segment["provenance"]["derivation"],
    }
    # Match the bridge's allow-adapter identity serialization exactly.
    segment["doc_id"] = sha(json.dumps(
        identity, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return segment, digest, text, len(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--rights", required=True, type=Path)
    parser.add_argument("--family", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--token-table", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--target", type=int, default=110_000_000)
    parser.add_argument("--corpus-id", default="t0087-attempt-003-v1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--block-page-size", type=int, default=512)
    parser.add_argument("--document-page-size", type=int, default=512)
    parser.add_argument("--max-page-bytes", type=int, default=8 << 20)
    args = parser.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = sha(args.tokenizer.read_bytes())
    table, _ = bridge.load_token_table(args.token_table, 16384)

    rights = {row["doc_id"]: row for row in read_jsonl(
        args.rights / "rights-status.jsonl")}
    family_report = load(args.family / "family-report.json")
    family_quarantine = {
        row["doc_id"] for row in family_report.get("quarantine", [])
        if row.get("origin") == "t0087-acquisition"}
    verified = {row["doc_id"] for row in rights.values()
                if row["status"] == "verified"}
    eligible = verified - family_quarantine

    db_path = work / "stage.sqlite"
    counters = Counter()
    dropped_docs = []
    dropped_segments = []
    lineage = []
    if args.resume and db_path.exists():
        connection = sqlite3.connect(db_path)
        counters = Counter(load(work / "counters.json") if
                            (work / "counters.json").exists() else {})
        dropped_docs = list(read_jsonl(work / "dropped-docs.jsonl"))
        dropped_segments = list(read_jsonl(work / "dropped-segments.jsonl"))
        start_state = load(work / "state.json") if (work / "state.json").exists() else {}
    else:
        if db_path.exists():
            db_path.unlink()
        connection = sqlite3.connect(db_path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            "CREATE TABLE records(seq INTEGER PRIMARY KEY, split_order INTEGER, "
            "split TEXT, group_id TEXT, doc_id TEXT UNIQUE, source_id TEXT, "
            "payload BLOB, exact TEXT, normalized TEXT, simhash INTEGER, "
            "text_bytes INTEGER, content_sha256 TEXT, record_id TEXT)")
        connection.execute(
            "CREATE TABLE segments(seq INTEGER PRIMARY KEY, split_order INTEGER, "
            "split TEXT, group_id TEXT, doc_id TEXT UNIQUE, parent_doc_id TEXT, "
            "source_id TEXT, segment_index INTEGER, token_start INTEGER, "
            "token_end INTEGER, payload BLOB, exact TEXT, normalized TEXT, "
            "simhash INTEGER, content_sha256 TEXT, text_bytes INTEGER)")
        start_state = {}

    # ---------- document stage ----------
    if not start_state.get("documents_done"):
        exact = {}
        normalized = {}
        near = NearIndex()
        seq = 0
        docs_seen = 0
        # Held split first: validation wins any document collision.
        for split in ("validation", "train"):
            for doc in iter_docs(args.acquisition):
                if doc["split"] != split:
                    continue
                docs_seen += 1
                if args.max_docs and docs_seen > args.max_docs:
                    break
                doc_id = doc["doc_id"]
                if doc_id not in eligible:
                    counters["ineligible_document"] += 1
                    if doc_id in family_quarantine:
                        counters["family_quarantined_document"] += 1
                    else:
                        counters["rights_quarantined_document"] += 1
                    continue
                row = rights[doc_id]
                if not bridge.REVISION_RE.match(doc["revision"]):
                    doc["revision"] = "sha256:" + sha(
                        doc["revision"].encode("utf-8"))
                    doc["provenance"]["source_revision"] = doc["revision"]
                update = {
                    "license_id": row.get("license_id", doc["license_id"]),
                    "license_version": row.get("license_version",
                                               doc["provenance"].get(
                                                   "license_version", "")),
                    "license_url": row.get("license_url",
                                           doc["provenance"].get(
                                               "license_url", "")),
                    "license_evidence_sha256": row["evidence_sha256"],
                    "license_basis": row.get("license_basis", ""),
                }
                doc["license_id"] = update["license_id"]
                doc["license_evidence_sha256"] = update["license_evidence_sha256"]
                doc["provenance"]["license_id"] = update["license_id"]
                doc["provenance"]["license_version"] = update["license_version"]
                doc["provenance"]["license_url"] = update["license_url"]
                doc["provenance"]["license_evidence_sha256"] = \
                    update["license_evidence_sha256"]
                doc["provenance"]["license_basis"] = update["license_basis"]
                note = (doc["provenance"].get("notes") or "")
                note += (f"; attempt-003 rights evidence "
                         f"{update['license_evidence_sha256']}")
                doc["provenance"]["notes"] = note[:4000]
                raw = doc["text"].encode("utf-8")
                exact_hash = sha(raw)
                norm_hash = bridge._normalized_hash(doc["text"])
                simhash = bridge._simhash64(doc["text"])
                match = None
                reason = ""
                if exact_hash in exact:
                    match = exact[exact_hash]
                    reason = "exact"
                elif norm_hash in normalized:
                    match = normalized[norm_hash]
                    reason = "normalized"
                else:
                    match = near.match(simhash)
                    if match is not None:
                        reason = "near"
                if match is not None:
                    counters[f"{reason}_document"] += 1
                    dropped_docs.append({
                        "doc_id": doc_id,
                        "source_id": doc["source_id"],
                        "split": split,
                        "reason": reason,
                        "matched_doc_id": match,
                    })
                    continue
                exact[exact_hash] = doc_id
                normalized[norm_hash] = doc_id
                near.add(simhash, doc_id)
                payload = canonical(doc).encode("utf-8")
                connection.execute(
                    "INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (seq, SPLIT_ORDER[split], split, doc["group_id"], doc_id,
                     doc["source_id"], payload, exact_hash, norm_hash,
                     simhash - (1 << 64) if simhash >= (1 << 63) else simhash,
                     len(raw), doc["content_sha256"],
                     doc["provenance"]["record_id"]))
                seq += 1
                if seq % 2000 == 0:
                    connection.commit()
                    print(f"staged {seq} documents", flush=True)
        connection.commit()
        write(work / "counters.json", dict(counters))
        write(work / "state.json", {"documents_done": True,
                                    "documents": seq,
                                    "documents_seen": docs_seen})
        with (work / "dropped-docs.jsonl").open("w") as handle:
            for row in dropped_docs:
                handle.write(canonical(row) + "\n")
        print(json.dumps({"documents": seq, "counters": dict(counters)},
                         indent=2), flush=True)

    # ---------- segment stage ----------
    state = load(work / "state.json") if (work / "state.json").exists() else {}
    if not state.get("segments_done"):
        connection.execute("DROP TABLE IF EXISTS candidates")
        connection.execute(
            "CREATE TABLE candidates(seq INTEGER PRIMARY KEY, split_order INTEGER, "
            "split TEXT, group_id TEXT, segment_doc_id TEXT UNIQUE, "
            "parent_doc_id TEXT, source_id TEXT, segment_index INTEGER, "
            "token_start INTEGER, token_end INTEGER, payload BLOB, exact TEXT, "
            "normalized TEXT, simhash INTEGER, content_sha256 TEXT, "
            "text_bytes INTEGER, kept INTEGER DEFAULT 0)")
        rows = connection.execute(
            "SELECT doc_id,split,group_id,source_id,payload FROM records "
            "ORDER BY split_order,group_id,doc_id").fetchall()
        seg_seq = 0
        for doc_id, split, group_id, source_id, payload in rows:
            doc = json.loads(payload)
            ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids
            if not ids:
                counters["empty_tokenization"] += 1
                continue
            raw_all = b"".join(table[token] for token in ids)
            if raw_all != doc["text"].encode("utf-8"):
                raise SystemExit(f"tokenization is not lossless for {doc_id}")
            start = 0
            index = 0
            while start < len(ids):
                end = min(len(ids), start + SEGMENT_TOKENS)
                while True:
                    chunk = ids[start:end]
                    raw = b"".join(table[token] for token in chunk)
                    try:
                        raw.decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        if end - 1 <= start:
                            end = None
                            break
                        end -= 1
                if end is None:
                    counters["undecodable_segment_token"] += 1
                    break
                segment, digest, text, size = segment_doc(
                    doc, ids, table, index, start, end)
                norm = bridge._normalized_hash(text)
                sim = bridge._simhash64(text)
                connection.execute(
                    "INSERT INTO candidates VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                    (seg_seq, SPLIT_ORDER[split], split, group_id,
                     segment["doc_id"], doc_id, source_id, index, start, end,
                     canonical(segment).encode("utf-8"), digest, norm,
                     sim - (1 << 64) if sim >= (1 << 63) else sim,
                     digest, size))
                seg_seq += 1
                index += 1
                start = end
            if seg_seq and seg_seq % 20000 == 0:
                connection.commit()
                print(f"prepared {seg_seq} candidate segments", flush=True)
        connection.commit()
        # Dedup in exactly the bridge's JSONL order, so a later bridge
        # rejection cannot silently change the admitted set.
        seg_exact = {}
        seg_normalized = {}
        seg_near = NearIndex()
        doc_totals = Counter()
        doc_kept = Counter()
        dropped_segments = []
        cursor = connection.execute(
            "SELECT seq,split,group_id,segment_doc_id,parent_doc_id,"
            "exact,normalized,simhash FROM candidates "
            "ORDER BY split_order,group_id,segment_doc_id")
        for (seq_value, split, group_id, segment_doc_id, parent_doc_id,
             exact_hash, norm_hash, simhash) in cursor:
            simhash &= (1 << 64) - 1
            doc_totals[parent_doc_id] += 1
            match = None
            reason = ""
            if exact_hash in seg_exact:
                match, reason = seg_exact[exact_hash], "exact"
            elif norm_hash in seg_normalized:
                match, reason = seg_normalized[norm_hash], "normalized"
            else:
                match = seg_near.match(simhash)
                if match is not None:
                    reason = "near"
            if match is not None:
                counters[f"{reason}_segment"] += 1
                dropped_segments.append({
                    "segment_doc_id": segment_doc_id,
                    "original_doc_id": parent_doc_id,
                    "split": split,
                    "reason": reason,
                    "matched_segment": match,
                })
                continue
            connection.execute("UPDATE candidates SET kept=1 WHERE seq=?",
                               (seq_value,))
            seg_exact[exact_hash] = segment_doc_id
            seg_normalized[norm_hash] = segment_doc_id
            seg_near.add(simhash, segment_doc_id)
            doc_kept[parent_doc_id] += 1
        connection.commit()
        full_docs = sum(1 for doc_id, total in doc_totals.items()
                        if doc_kept[doc_id] == total)
        partial_docs = sum(1 for doc_id, total in doc_totals.items()
                           if 0 < doc_kept[doc_id] < total)
        empty_docs = sum(1 for doc_id, total in doc_totals.items()
                         if doc_kept[doc_id] == 0)
        counters["full_documents"] = full_docs
        counters["partial_documents"] = partial_docs
        counters["empty_documents"] = empty_docs
        kept_segments = sum(doc_kept.values())
        write(work / "counters.json", dict(counters))
        write(work / "state.json", {"documents_done": True,
                                    "segments_done": True,
                                    "documents": len(rows),
                                    "segments": kept_segments})
        with (work / "dropped-docs.jsonl").open("w") as handle:
            for row in dropped_docs:
                handle.write(canonical(row) + "\n")
        with (work / "dropped-segments.jsonl").open("w") as handle:
            for row in dropped_segments:
                handle.write(canonical(row) + "\n")
        # Explicit lineage rows; no text payloads are retained here.
        with (work / "lineage.jsonl").open("w") as handle:
            for row in connection.execute(
                    "SELECT segment_doc_id,parent_doc_id,source_id,split,"
                    "segment_index,token_start,token_end,content_sha256,"
                    "text_bytes FROM candidates WHERE kept=1 "
                    "ORDER BY split_order,group_id,segment_doc_id"):
                handle.write(canonical({
                    "segment_doc_id": row[0],
                    "original_doc_id": row[1],
                    "source_id": row[2],
                    "split": row[3],
                    "segment_index": row[4],
                    "token_start": row[5],
                    "token_end": row[6],
                    "content_sha256": row[7],
                    "text_bytes": row[8],
                }) + "\n")
        print(json.dumps({"documents": len(rows), "segments": kept_segments,
                          "full_documents": full_docs,
                          "partial_documents": partial_docs,
                          "empty_documents": empty_docs,
                          "counters": dict(counters)}, indent=2), flush=True)

    # ---------- registry and JSONL ----------
    # Shared pins are used where the source-level terms are identical for all
    # items (tldr, DGT, PPC); per-item pins are kept for PMC/PLOS/WL metadata.
    sources = {}
    for (payload,) in connection.execute(
            "SELECT payload FROM candidates WHERE kept=1"):
        seg = json.loads(payload)
        source_id = seg["source_id"]
        provenance = seg["provenance"]
        entry = sources.setdefault(source_id, {
            "source_id": source_id,
            "source_family": provenance["source_family"],
            "source_url": seg["source_url"],
            "allowed_domains": set(),
            "allowed_languages": set(),
            "pins": {},
        })
        entry["allowed_domains"].add(seg["domain"])
        entry["allowed_languages"].add(seg["language"])
        if source_id in ("tldr", "dgt-tm", "ppc"):
            evidence = sha(canonical({
                "source": source_id,
                "license_id": seg["license_id"],
                "license_version": provenance["license_version"],
                "license_url": provenance["license_url"],
            }).encode("utf-8"))
        else:
            evidence = seg["license_evidence_sha256"]
        key = (seg["revision"], seg["license_id"],
               provenance["license_version"], provenance["license_url"],
               evidence, seg["attribution"], provenance["derivation"])
        entry["pins"][key] = {
            "revision": seg["revision"],
            "license_id": seg["license_id"],
            "license_version": provenance["license_version"],
            "license_url": provenance["license_url"],
            "license_evidence_sha256": evidence,
            "attribution": seg["attribution"],
            "item_url_prefix": "https://",
            "allowed_derivations": [provenance["derivation"]],
        }
    values = []
    for source_id in sorted(sources):
        entry = sources[source_id]
        values.append({
            "source_id": source_id,
            "source_family": entry["source_family"],
            "source_url": entry["source_url"],
            "allowed_domains": sorted(entry["allowed_domains"]),
            "allowed_languages": sorted(entry["allowed_languages"]),
            "pins": sorted(entry["pins"].values(),
                           key=lambda pin: (pin["revision"], pin["license_id"],
                                            pin["license_evidence_sha256"])),
        })
    registry = {"schema": "splot-bridge-registry-v1", "version": 1,
                "sources": values}
    registry_raw = canonical(registry).encode("utf-8")
    registry_path = work / "registry.json"
    registry_path.write_bytes(registry_raw)
    if len(registry_raw) > bridge.MAX_REGISTRY_BYTES:
        raise SystemExit(f"registry exceeds bridge cap: {len(registry_raw)}")

    input_path = work / "segments.jsonl"
    with input_path.open("wb") as handle:
        for (payload,) in connection.execute(
                "SELECT payload FROM candidates WHERE kept=1 "
                "ORDER BY split_order,group_id,segment_doc_id"):
            seg = json.loads(payload)
            # Shared-source evidence pins must match the registry exactly.
            if seg["source_id"] in ("tldr", "dgt-tm", "ppc"):
                evidence = sha(canonical({
                    "source": seg["source_id"],
                    "license_id": seg["license_id"],
                    "license_version": seg["provenance"]["license_version"],
                    "license_url": seg["provenance"]["license_url"],
                }).encode("utf-8"))
                seg["license_evidence_sha256"] = evidence
                seg["provenance"]["license_evidence_sha256"] = evidence
            handle.write(canonical(seg).encode("utf-8") + b"\n")

    stream_out = out / "stream"
    if stream_out.exists():
        raise SystemExit("candidate stream exists; preserve it and use a new path")
    result = bridge.build_bridge(
        input_path, registry_path, args.token_table, tokenizer, stream_out,
        corpus_id=args.corpus_id, vocab_size=16384,
        tokenizer_artifact_sha256=tokenizer_sha, tokenizer_sha256=tokenizer_sha,
        allow_adapter=True,
        block_page_size=args.block_page_size,
        document_page_size=args.document_page_size,
        max_page_bytes=args.max_page_bytes)
    manifest = result["manifest"]
    report = {
        "schema": "splot-t0087-pack3-v1",
        "manifest_sha256": result["manifest_sha256"],
        "corpus_id": args.corpus_id,
        "tokenizer_sha256": tokenizer_sha,
        "token_table_sha256": sha(args.token_table.read_bytes()),
        "registry_sha256": sha(registry_raw),
        "registry_bytes": len(registry_raw),
        "counters": dict(counters),
        "documents_eligible": len(eligible),
        "documents_staged": connection.execute(
            "SELECT COUNT(*) FROM records").fetchone()[0],
        "documents_dropped": len(dropped_docs),
        "segments_dropped": len(dropped_segments),
        "manifest_counts": manifest["counts"],
        "target": args.target,
        "shortfall": max(0, args.target -
                         manifest["counts"]["train"]["content_tokens"]),
        "target_110m": (manifest["counts"]["train"]["content_tokens"]
                        >= args.target),
        "test_blocks_read": False,
    }
    write(work / "pack-report.json", report)
    print(json.dumps({
        "manifest_sha256": report["manifest_sha256"],
        "target_110m": report["target_110m"],
        "train_content_tokens": manifest["counts"]["train"]["content_tokens"],
        "train_content_bytes": manifest["counts"]["train"]["content_target_bytes"],
        "documents": manifest["counts"]["documents"],
        "segments": manifest["counts"]["segments"],
        "counters": dict(counters),
        "registry_bytes": len(registry_raw),
    }, indent=2), flush=True)
    if not report["target_110m"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
