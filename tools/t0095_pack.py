"""T0095 corpus packer: raw canonical documents -> v4 stream.

The packer stages canonical documents in SQLite, applies held-first
exact/normalized/near document dedup, tokenizes with the frozen BPE16k
tokenizer, applies the same dedup to 510-token segments, and builds the
existing ``splot-pretraining-stream-v4`` format.  Duplicates are counted and
dropped rather than treated as fatal; the final bridge build re-checks the
admitted set and fails closed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge

SPLIT_ORDER = {"validation": 0, "train": 1}
SEGMENT_TOKENS = 510
SPECIAL_LITERALS = ("<pad>", "<bos>", "<eos>", "<unk>", "<res0>", "<res1>",
                    "<res2>", "<res3>")


class PackError(RuntimeError):
    pass


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


class NearIndex:
    """64-bit SimHash index with four 16-bit bands.

    Hamming distance <= 3 implies at least one identical 16-bit band, so the
    candidate check is exact for the bridge's near-duplicate threshold.
    """

    def __init__(self):
        self.bands = [defaultdict(list) for _ in range(4)]
        self.entries = 0

    def match(self, value):
        for band in range(4):
            bucket = (value >> (band * 16)) & 0xFFFF
            for previous, identity in self.bands[band][bucket]:
                if (value ^ previous).bit_count() <= 3:
                    return identity
        return None

    def add(self, value, identity):
        for band in range(4):
            self.bands[band][(value >> (band * 16)) & 0xFFFF].append(
                (value, identity))
        self.entries += 1


def build_registry(study, used_sources):
    values = []
    for source_id in sorted(used_sources):
        source = study["sources"][source_id]
        values.append({
            "source_id": source_id,
            "source_family": source["source_family"],
            "revision": source["revision"],
            "license_id": source["license_id"],
            "license_version": source["license_version"],
            "license_url": source["license_url"],
            "license_evidence_sha256": source["license_evidence_sha256"],
            "attribution": source["attribution"],
            "allowed_domains": sorted(bridge.DOMAINS),
            "allowed_languages": [source["language"]],
            "allowed_derivations": ["original"],
            "item_url_prefix": "https://",
            "source_url": source["source_url"],
        })
    return {"schema": "splot-bridge-registry-v1", "version": 1,
            "sources": values}


def iter_raw(raw_dir, sources):
    for source_id in sources:
        path = Path(raw_dir) / f"{source_id}.jsonl"
        if not path.is_file():
            raise PackError(f"raw source missing: {path}")
        with path.open("rb") as handle:
            for line in handle:
                if line.strip():
                    yield source_id, json.loads(line)


def stage_documents(connection, study, raw_dir, registry, sources, counters,
                    max_docs=None):
    seq = 0
    for source_id, doc in iter_raw(raw_dir, sources):
        source, raw, identity = bridge._validate_document(
            doc, registry, 16384, allow_adapter=False)
        if doc["source_id"] != source_id:
            raise PackError("raw source/file mismatch")
        split = doc["split"]
        if split not in SPLIT_ORDER:
            raise PackError("unexpected split")
        exact = sha_bytes(raw)
        normalized = bridge._normalized_hash(doc["text"])
        simhash = bridge._simhash64(doc["text"])
        connection.execute(
            "INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,?,?,0)",
            (seq, SPLIT_ORDER[split], split, doc["group_id"], doc["doc_id"],
             source_id, canonical(doc).encode("utf-8"), exact, normalized,
             simhash - (1 << 64) if simhash >= (1 << 63) else simhash))
        seq += 1
        counters["documents_staged"] += 1
        if seq % 5000 == 0:
            connection.commit()
            print(f"staged {seq} documents", flush=True)
        if max_docs is not None and seq >= max_docs:
            break
    connection.commit()
    return seq


def dedup_documents(connection, counters, dropped_path):
    exact = {}
    normalized = {}
    near = NearIndex()
    kept = 0
    cursor = connection.execute(
        "SELECT seq,split,doc_id,source_id,exact,normalized,simhash "
        "FROM docs ORDER BY split_order,group_id,doc_id")
    with Path(dropped_path).open("wb") as dropped:
        for seq, split, doc_id, source_id, exact_hash, norm_hash, simhash in cursor:
            simhash &= (1 << 64) - 1
            reason = None
            if exact_hash in exact:
                reason = "exact_document"
            elif norm_hash in normalized:
                reason = "normalized_document"
            else:
                match = near.match(simhash)
                if match is not None:
                    reason = "near_document"
            if reason is not None:
                counters[reason] += 1
                dropped.write(canonical({
                    "doc_id": doc_id, "source_id": source_id, "split": split,
                    "reason": reason,
                }).encode("utf-8") + b"\n")
                connection.execute("UPDATE docs SET payload=NULL WHERE seq=?",
                                   (seq,))
                continue
            exact[exact_hash] = doc_id
            normalized[norm_hash] = doc_id
            near.add(simhash, doc_id)
            connection.execute("UPDATE docs SET kept=1 WHERE seq=?", (seq,))
            kept += 1
    connection.commit()
    counters["documents_kept"] = kept
    return kept


def segment_document(doc, ids, table, index, start, end):
    chunk = ids[start:end]
    raw = b"".join(table[token] for token in chunk)
    text = raw.decode("utf-8")
    digest = sha_bytes(raw)
    parent_record_id = doc["provenance"]["record_id"]
    final = end == len(ids)
    record_id = (f"{parent_record_id}:s{index:05d}:"
                 f"{'end' if final else 'cont'}")
    segment = dict(doc)
    segment["text"] = text
    segment["content_sha256"] = digest
    identity = {
        "source_id": doc["source_id"],
        "source_family": doc["provenance"]["source_family"],
        "source_revision": doc["revision"],
        "record_id": record_id,
        "parent_record_id": parent_record_id,
        "derivation": doc["provenance"]["derivation"],
    }
    segment["doc_id"] = sha_bytes(canonical(identity).encode("utf-8"))
    provenance = dict(doc["provenance"])
    provenance["record_id"] = record_id
    provenance["parent_record_id"] = parent_record_id
    provenance["item_sha256"] = digest
    provenance["raw_bytes"] = len(raw)
    provenance["notes"] = (
        (doc["provenance"].get("notes") or "")[:1600]
        + f"; segment {index} tokens {start}:{end} of {len(ids)}")
    provenance["family_keys"] = [doc["group_id"], parent_record_id]
    segment["provenance"] = provenance
    return segment, digest, text, len(raw)


def write_segments(connection, tokenizer, table, counters, segments_path,
                   max_segments=None):
    exact = {}
    normalized = {}
    near = NearIndex()
    written = 0
    tokens = 0
    text_bytes = 0
    cursor = connection.execute(
        "SELECT payload FROM docs WHERE kept=1 "
        "ORDER BY split_order,group_id,doc_id")
    with Path(segments_path).open("wb") as handle:
        for (payload,) in cursor:
            doc = json.loads(payload)
            ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids
            if not ids:
                counters["empty_tokenization"] += 1
                continue
            raw_all = b"".join(table[token] for token in ids)
            if raw_all != doc["text"].encode("utf-8"):
                counters["nonlossless_document"] += 1
                continue
            start = 0
            index = 0
            while start < len(ids):
                end = min(len(ids), start + SEGMENT_TOKENS)
                while True:
                    try:
                        b"".join(table[token] for token in ids[start:end]).decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        if end - 1 <= start:
                            end = None
                            break
                        end -= 1
                if end is None:
                    counters["undecodable_segment_token"] += 1
                    break
                segment, digest, text, size = segment_document(
                    doc, ids, table, index, start, end)
                norm = bridge._normalized_hash(text)
                simhash = bridge._simhash64(text)
                reason = None
                if digest in exact:
                    reason = "exact_segment"
                elif norm in normalized:
                    reason = "normalized_segment"
                else:
                    match = near.match(simhash)
                    if match is not None:
                        reason = "near_segment"
                if reason is not None:
                    counters[reason] += 1
                else:
                    exact[digest] = segment["doc_id"]
                    normalized[norm] = segment["doc_id"]
                    near.add(simhash, segment["doc_id"])
                    handle.write(canonical(segment).encode("utf-8") + b"\n")
                    written += 1
                    tokens += len(ids[start:end])
                    text_bytes += size
                    if written % 20000 == 0:
                        handle.flush()
                        print(f"wrote {written} segments {tokens} tokens",
                              flush=True)
                    if max_segments is not None and written >= max_segments:
                        break
                index += 1
                start = end
            if max_segments is not None and written >= max_segments:
                break
    counters["segments_kept"] = written
    counters["content_tokens"] = tokens
    counters["content_bytes"] = text_bytes
    return written, tokens, text_bytes


def _iter_source_docs(raw_dir, source_id):
    path = Path(raw_dir) / f"{source_id}.jsonl"
    if not path.is_file():
        raise PackError(f"raw source missing: {path}")
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def streaming_pack(study, raw_dir, sources, registry, tokenizer, table,
                   counters, segments_path, max_segments=None):
    """Three-pass packer with in-memory dedup indexes.

    Pass one and two apply held-first document dedup.  Pass three tokenizes
    only kept documents and applies held-first segment dedup while writing the
    bridge JSONL.  No full-corpus SQLite copy is written.
    """
    exact = {}
    normalized = {}
    near = NearIndex()
    by_source = {}
    for split in ("validation", "train"):
        for source_id in sources:
            entry = by_source.setdefault(source_id, {
                "documents_seen": 0, "documents_kept": 0,
                "content_tokens": 0, "content_bytes": 0,
                "segments_kept": 0})
            for doc in _iter_source_docs(raw_dir, source_id):
                if doc["split"] != split:
                    continue
                entry["documents_seen"] += 1
                counters["documents_seen"] += 1
                bridge._validate_document(doc, registry, 16384,
                                          allow_adapter=False)
                if any(value in doc["text"] for value in SPECIAL_LITERALS):
                    counters["nonlossless_document"] += 1
                    continue
                raw = doc["text"].encode("utf-8")
                exact_hash = sha_bytes(raw)
                norm = bridge._normalized_hash(doc["text"])
                simhash = bridge._simhash64(doc["text"])
                reason = None
                if exact_hash in exact:
                    reason = "exact_document"
                elif norm in normalized:
                    reason = "normalized_document"
                elif near.match(simhash) is not None:
                    reason = "near_document"
                if reason is not None:
                    counters[reason] += 1
                    continue
                exact[exact_hash] = doc["doc_id"]
                normalized[norm] = doc["doc_id"]
                near.add(simhash, doc["doc_id"])
                entry["documents_kept"] += 1
                counters["documents_kept"] += 1
                if counters["documents_kept"] % 50000 == 0:
                    print(f"deduped {counters['documents_kept']} documents",
                          flush=True)
    segment_exact = {}
    segment_normalized = {}
    segment_near = NearIndex()
    written = tokens = text_bytes = 0
    with Path(segments_path).open("wb") as handle:
        for split in ("validation", "train"):
            for source_id in sources:
                entry = by_source[source_id]
                for doc in _iter_source_docs(raw_dir, source_id):
                    if doc["split"] != split:
                        continue
                    raw = doc["text"].encode("utf-8")
                    if exact.get(sha_bytes(raw)) != doc["doc_id"]:
                        continue
                    ids = tokenizer.encode(doc["text"],
                                           add_special_tokens=False).ids
                    if not ids:
                        counters["empty_tokenization"] += 1
                        continue
                    raw_all = b"".join(table[token] for token in ids)
                    if raw_all != raw:
                        counters["nonlossless_document"] += 1
                        continue
                    start = 0
                    index = 0
                    while start < len(ids):
                        end = min(len(ids), start + SEGMENT_TOKENS)
                        while True:
                            try:
                                b"".join(table[token]
                                         for token in ids[start:end]).decode("utf-8")
                                break
                            except UnicodeDecodeError:
                                if end - 1 <= start:
                                    end = None
                                    break
                                end -= 1
                        if end is None:
                            counters["undecodable_segment_token"] += 1
                            break
                        segment, digest, text, size = segment_document(
                            doc, ids, table, index, start, end)
                        norm = bridge._normalized_hash(text)
                        simhash = bridge._simhash64(text)
                        reason = None
                        if digest in segment_exact:
                            reason = "exact_segment"
                        elif norm in segment_normalized:
                            reason = "normalized_segment"
                        elif segment_near.match(simhash) is not None:
                            reason = "near_segment"
                        if reason is not None:
                            counters[reason] += 1
                        else:
                            segment_exact[digest] = segment["doc_id"]
                            segment_normalized[norm] = segment["doc_id"]
                            segment_near.add(simhash, segment["doc_id"])
                            handle.write(canonical(segment).encode("utf-8") + b"\n")
                            written += 1
                            tokens += len(ids[start:end])
                            text_bytes += size
                            entry["segments_kept"] += 1
                            entry["content_tokens"] += len(ids[start:end])
                            entry["content_bytes"] += size
                            if written % 50000 == 0:
                                handle.flush()
                                print(f"wrote {written} segments {tokens} tokens",
                                      flush=True)
                            if max_segments is not None and written >= max_segments:
                                break
                        index += 1
                        start = end
                    if max_segments is not None and written >= max_segments:
                        break
                if max_segments is not None and written >= max_segments:
                    break
            if max_segments is not None and written >= max_segments:
                break
    counters["segments_kept"] = written
    counters["content_tokens"] = tokens
    counters["content_bytes"] = text_bytes
    counters["by_source"] = by_source
    return written, tokens, text_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--token-table", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--corpus-id", required=True)
    parser.add_argument("--source", action="append", default=None)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--max-segments", type=int, default=None)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--mode", choices=("streaming", "sqlite"),
                        default="streaming")
    args = parser.parse_args()
    study = load(args.study)
    sources = args.source or sorted(study["sources"])
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    registry = build_registry(study, sources)
    registry_raw = canonical(registry).encode("utf-8")
    validated_registry = bridge._validate_registry(registry)
    if len(registry_raw) > bridge.MAX_REGISTRY_BYTES:
        raise SystemExit("registry exceeds bridge cap")
    registry_path = work / "registry.json"
    registry_path.write_bytes(registry_raw)

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = sha_bytes(args.tokenizer.read_bytes())
    table, _ = bridge.load_token_table(args.token_table, 16384)

    counters = Counter()
    segments_path = work / "segments.jsonl"
    if args.mode == "streaming":
        if args.max_docs is not None:
            raise SystemExit("--max-docs requires sqlite mode")
        staged = counters["documents_seen"]
        written, tokens, text_bytes = streaming_pack(
            study, args.raw, sources, validated_registry, tokenizer, table,
            counters, segments_path, max_segments=args.max_segments)
    else:
        db_path = work / "pack.sqlite"
        if db_path.exists():
            db_path.unlink()
        connection = sqlite3.connect(db_path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            "CREATE TABLE docs(seq INTEGER PRIMARY KEY, split_order INTEGER, "
            "split TEXT, group_id TEXT, doc_id TEXT UNIQUE, source_id TEXT, "
            "payload BLOB, exact TEXT, normalized TEXT, simhash INTEGER, "
            "kept INTEGER DEFAULT 0)")
        staged = stage_documents(connection, study, args.raw, validated_registry,
                                 sources, counters, max_docs=args.max_docs)
        dedup_documents(connection, counters, work / "dropped-docs.jsonl")
        written, tokens, text_bytes = write_segments(
            connection, tokenizer, table, counters, segments_path,
            max_segments=args.max_segments)
        connection.close()
        db_path.unlink()
    report = {
        "schema": "splot-t0095-pack-report-v1",
        "corpus_id": args.corpus_id,
        "sources": sources,
        "documents_staged": counters["documents_seen"],
        "documents_kept": counters["documents_kept"],
        "segments_kept": written,
        "content_tokens": tokens,
        "content_bytes": text_bytes,
        "counters": dict(counters),
        "registry_sha256": sha_bytes(registry_raw),
        "registry_bytes": len(registry_raw),
        "tokenizer_sha256": tokenizer_sha,
        "token_table_sha256": sha_bytes(Path(args.token_table).read_bytes()),
        "near_dedup": ("external_prepass" if args.mode == "streaming"
                       else "packer_then_bridge"),
    }
    write(work / "pack-report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if args.skip_build:
        return
    if Path(args.out).exists():
        raise SystemExit("output stream exists; preserve it and choose a new path")
    result = bridge.build_bridge(
        segments_path, registry_path, args.token_table, tokenizer, args.out,
        corpus_id=args.corpus_id, vocab_size=16384,
        tokenizer_artifact_sha256=tokenizer_sha, tokenizer_sha256=tokenizer_sha,
        skip_near_dedup=True)
    write(work / "stream-result.json", {
        "manifest_sha256": result["manifest_sha256"],
        "counts": result["counts"],
    })
    print(json.dumps({"manifest_sha256": result["manifest_sha256"],
                      "counts": result["counts"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
