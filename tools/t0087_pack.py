"""T0087 attempt-002 disk-backed dedup, family split and v4 packing.

Reads the acquisition document JSONL files, rejects exact/normalized/near
duplicates and cross-split transitive family components in SQLite, writes a
canonical document JSONL and pinned source registry, then calls the accepted v4
bridge to tokenize and pack.  No full text corpus is held in RAM.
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
SEQUENCE_SPLIT_ORDER = {"train": 0, "validation": 1}


def canonical(value):
    return bridge.canonical(value)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def iter_docs(root):
    for path in sorted((root / "documents").glob("*.jsonl")):
        with path.open() as handle:
            for line in handle:
                yield json.loads(line)


def build_registry(records, path):
    sources = {}
    for doc in records:
        sid = doc["source_id"]
        prov = doc["provenance"]
        entry = sources.setdefault(sid, {
            "source_id": sid,
            "source_family": prov["source_family"],
            "source_url": doc["source_url"],
            "allowed_domains": set(),
            "allowed_languages": set(),
            "pins": {},
        })
        entry["allowed_domains"].add(doc["domain"])
        entry["allowed_languages"].add(doc["language"])
        key = (doc["revision"], doc["license_id"],
               prov["license_version"], prov["license_url"],
               doc["license_evidence_sha256"], doc["attribution"],
               prov["derivation"])
        entry["pins"][key] = {
            "revision": doc["revision"],
            "license_id": doc["license_id"],
            "license_version": prov["license_version"],
            "license_url": prov["license_url"],
            "license_evidence_sha256": doc["license_evidence_sha256"],
            "attribution": doc["attribution"],
            "item_url_prefix": "https://",
            "allowed_derivations": [prov["derivation"]],
        }
    values = []
    for sid in sorted(sources):
        entry = sources[sid]
        values.append({
            "source_id": sid,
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
    raw = canonical(registry)
    Path(path).write_bytes(raw)
    return raw


def resolve_family_components(edges):
    """Return quarantined docs and component count for a cross-split check."""
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    by_doc = defaultdict(list)
    split_of = {}
    for key, doc_id, split in edges:
        by_doc[doc_id].append(key)
        split_of[doc_id] = split
    for doc_id, keys in by_doc.items():
        first = keys[0]
        for key in keys[1:]:
            union(first, key)
    components = defaultdict(set)
    for doc_id, keys in by_doc.items():
        components[find(keys[0])].add(doc_id)
    quarantined = []
    for doc_ids in components.values():
        splits = {split_of[doc_id] for doc_id in doc_ids}
        if len(splits) > 1:
            quarantined.extend(sorted(doc_ids))
    return sorted(quarantined), len(components)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--token-table", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--target", type=int, default=110_000_000)
    parser.add_argument("--corpus-id", default="t0087-attempt-002-v1")
    parser.add_argument("--segment-dedup", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--block-page-size", type=int, default=512)
    parser.add_argument("--document-page-size", type=int, default=512)
    parser.add_argument("--max-page-bytes", type=int, default=8 << 20)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = args.acquisition / "pack"
    work.mkdir(parents=True, exist_ok=True)
    db_path = work / "staging.sqlite"
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = sha_bytes(args.tokenizer.read_bytes())
    resume = bool(args.resume and db_path.exists())
    if resume:
        connection = sqlite3.connect(db_path)
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        source_table = "segments" if "segments" in tables else "records"
        counters = Counter(load(work / "counters.json") if
                            (work / "counters.json").exists() else {})
    else:
        if db_path.exists():
            db_path.unlink()
        connection = sqlite3.connect(db_path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("CREATE TABLE records(seq INTEGER PRIMARY KEY, "
                           "split_order INTEGER, split TEXT, group_id TEXT, "
                           "doc_id TEXT UNIQUE, source_id TEXT, payload BLOB, "
                           "exact TEXT, normalized TEXT, simhash INTEGER)")
        connection.execute("CREATE TABLE exact(hash TEXT PRIMARY KEY, doc_id TEXT)")
        connection.execute("CREATE TABLE normalized(hash TEXT PRIMARY KEY, doc_id TEXT)")
        connection.execute("CREATE TABLE near_band(band INTEGER, value INTEGER, "
                           "simhash INTEGER)")
        connection.execute("CREATE INDEX near_index ON near_band(band,value)")
        connection.execute("CREATE TABLE family(key TEXT, doc_id TEXT, split TEXT)")
        connection.execute("CREATE INDEX family_key ON family(key)")
        connection.execute("CREATE TABLE doc_component(doc_id TEXT, root TEXT)")
        counters = Counter()
        seq = 0
        # Held split first: held records win exact/normalized/near collisions.
        for split in ("validation", "train"):
            for doc in iter_docs(args.acquisition):
                if doc["split"] != split:
                    continue
                if not bridge.REVISION_RE.match(doc["revision"]):
                    doc["revision"] = "sha256:" + sha_bytes(
                        doc["revision"].encode("utf-8"))
                    doc["provenance"]["source_revision"] = doc["revision"]
                identity = {
                    "source_id": doc["source_id"],
                    "source_revision": doc["revision"],
                    "record_id": doc["provenance"]["record_id"],
                    "parent_record_id": doc["provenance"]["parent_record_id"],
                    "derivation": doc["provenance"]["derivation"],
                }
                doc["doc_id"] = sha_bytes(json.dumps(
                    identity, sort_keys=True, separators=(",", ":")).encode("utf-8"))
                group_id = str(doc["group_id"])
                if not group_id.startswith(doc["source_id"] + ":"):
                    group_id = f'{doc["source_id"]}:{group_id}'
                    doc["group_id"] = group_id
                    doc["provenance"]["family_keys"] = sorted(
                        set(doc["provenance"]["family_keys"]) | {group_id})
                raw = doc["text"].encode("utf-8")
                exact = sha_bytes(raw)
                normalized = bridge._normalized_hash(doc["text"])
                simhash = bridge._simhash64(doc["text"])
                duplicate = False
                if connection.execute("SELECT 1 FROM exact WHERE hash=?",
                                      (exact,)).fetchone():
                    duplicate = True
                    counters["exact_duplicate"] += 1
                elif connection.execute("SELECT 1 FROM normalized WHERE hash=?",
                                        (normalized,)).fetchone():
                    duplicate = True
                    counters["normalized_duplicate"] += 1
                else:
                    for band in range(8):
                        bucket = (simhash >> (band * 8)) & 0xFF
                        rows = connection.execute(
                            "SELECT simhash FROM near_band WHERE band=? AND value=?",
                            (band, bucket)).fetchall()
                        for (previous,) in rows:
                            previous &= (1 << 64) - 1
                            if (simhash ^ previous).bit_count() <= 3:
                                duplicate = True
                                break
                        if duplicate:
                            break
                    if duplicate:
                        counters["near_duplicate"] += 1
                if duplicate:
                    continue
                payload = canonical(doc)
                connection.execute(
                    "INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (seq, SEQUENCE_SPLIT_ORDER[split], split, doc["group_id"],
                     doc["doc_id"], doc["source_id"], payload, exact, normalized,
                     simhash - (1 << 64) if simhash >= (1 << 63) else simhash))
                connection.execute("INSERT INTO exact VALUES(?,?)", (exact, doc["doc_id"]))
                connection.execute("INSERT INTO normalized VALUES(?,?)",
                                   (normalized, doc["doc_id"]))
                stored = simhash - (1 << 64) if simhash >= (1 << 63) else simhash
                for band in range(8):
                    connection.execute(
                        "INSERT INTO near_band(band,value,simhash) VALUES(?,?,?)",
                        (band, (simhash >> (band * 8)) & 0xFF, stored))
                keys = set(doc["provenance"]["family_keys"])
                keys.add(doc["group_id"])
                keys.add(doc["component_id"])
                for key in keys:
                    connection.execute("INSERT INTO family VALUES(?,?,?)",
                                       (key, doc["doc_id"], split))
                seq += 1
                if seq % 5000 == 0:
                    print(f"staged {seq}", flush=True)
        connection.commit()
        # Transitive family components; drop any component that crosses splits.
        edges = connection.execute("SELECT key,doc_id,split FROM family").fetchall()
        quarantined, component_count = resolve_family_components(edges)
        counters["family_components"] = component_count
        if quarantined:
            for start in range(0, len(quarantined), 500):
                chunk = quarantined[start:start + 500]
                placeholders = ",".join("?" for _ in chunk)
                connection.execute(
                    f"DELETE FROM records WHERE doc_id IN ({placeholders})", chunk)
            counters["quarantined_cross_split_docs"] = len(quarantined)
            connection.commit()
        source_table = "records"
        if args.segment_dedup:
            table, _ = bridge.load_token_table(args.token_table, 16384)
            connection.execute("CREATE TABLE segments(seq INTEGER PRIMARY KEY, "
                               "split_order INTEGER, split TEXT, group_id TEXT, "
                               "doc_id TEXT UNIQUE, source_id TEXT, payload BLOB)")
            seen_segments = set()
            seen_norm = set()
            near_bands = defaultdict(list)
            seg_seq = 0
            for (payload,) in connection.execute(
                    "SELECT payload FROM records ORDER BY "
                    "CASE split WHEN 'validation' THEN 0 ELSE 1 END, "
                    "group_id,doc_id"):
                doc = json.loads(payload)
                ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids
                start = 0
                while start < len(ids):
                    end = min(len(ids), start + 510)
                    chunk = ids[start:end]
                    raw = b"".join(table[token] for token in chunk)
                    try:
                        text = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        # Token tables are byte-lossless; reduce a partial final
                        # token rather than dropping content.
                        while end - 1 > start:
                            end -= 1
                            raw = b"".join(table[token] for token in chunk[:end - start])
                            try:
                                text = raw.decode("utf-8")
                                break
                            except UnicodeDecodeError:
                                continue
                        else:
                            start = end
                            continue
                    digest = sha_bytes(raw)
                    start = end
                    norm = bridge._normalized_hash(text)
                    sim = bridge._simhash64(text)
                    near = False
                    if norm in seen_norm:
                        counters["normalized_segments"] += 1
                        near = True
                    else:
                        for band in range(8):
                            bucket = (sim >> (band * 8)) & 0xFF
                            for previous in near_bands[(band, bucket)]:
                                if (sim ^ previous).bit_count() <= 3:
                                    near = True
                                    break
                            if near:
                                break
                    if digest in seen_segments or near:
                        counters["duplicate_segments"] += 1
                        continue
                    seen_segments.add(digest)
                    seen_norm.add(norm)
                    for band in range(8):
                        near_bands[(band, (sim >> (band * 8)) & 0xFF)].append(sim)
                    seg = dict(doc)
                    seg["text"] = text
                    seg["content_sha256"] = digest
                    record_id = f"{doc['provenance']['record_id']}:s{seg_seq:05d}"
                    seg["provenance"]["record_id"] = record_id
                    seg["provenance"]["item_sha256"] = digest
                    seg["provenance"]["raw_bytes"] = len(raw)
                    seg["provenance"]["notes"] = (
                        (doc["provenance"].get("notes") or "")[:2000]
                        + f"; packed segment {seg_seq}")
                    identity = {
                        "source_id": seg["source_id"],
                        "source_revision": seg["revision"],
                        "record_id": record_id,
                        "parent_record_id": seg["provenance"]["parent_record_id"],
                        "derivation": seg["provenance"]["derivation"],
                    }
                    seg["doc_id"] = sha_bytes(json.dumps(
                        identity, sort_keys=True, separators=(",", ":")).encode())
                    seg_payload = canonical(seg)
                    connection.execute(
                        "INSERT INTO segments VALUES(?,?,?,?,?,?,?)",
                        (seg_seq, SEQUENCE_SPLIT_ORDER[seg["split"]], seg["split"],
                         seg["group_id"], seg["doc_id"], seg["source_id"], seg_payload))
                    seg_seq += 1
            connection.commit()
            source_table = "segments"
        write(work / "counters.json", dict(counters))
    input_path = work / "records.jsonl"
    with input_path.open("wb") as handle:
        for (payload,) in connection.execute(
                f"SELECT payload FROM {source_table} "
                "ORDER BY split_order,group_id,doc_id"):
            handle.write(payload + b"\n")
    registry_path = work / "registry.json"

    def record_iter():
        for (payload,) in connection.execute(f"SELECT payload FROM {source_table}"):
            yield json.loads(payload)

    registry_raw = build_registry(record_iter(), registry_path)
    kept = connection.execute(f"SELECT COUNT(*) FROM {source_table}").fetchone()[0]
    print(json.dumps({"staged": kept, "counters": dict(counters),
                      "registry_bytes": len(registry_raw)}, indent=2),
          flush=True)
    stream_out = out / "stream"
    result = bridge.build_bridge(
        input_path, registry_path, args.token_table, tokenizer, stream_out,
        corpus_id=args.corpus_id, vocab_size=16384,
        tokenizer_artifact_sha256=tokenizer_sha, tokenizer_sha256=tokenizer_sha,
        allow_adapter=True,
        block_page_size=args.block_page_size,
        document_page_size=args.document_page_size,
        max_page_bytes=args.max_page_bytes)
    dataset = result["dataset"]
    manifest = result["manifest"]
    train = manifest["counts"]["train"]
    val_segments = list(dataset.iter_segments("validation"))
    val_pl = sum(row["text_bytes"] for row in val_segments if row["language"] == "pl")
    val_en = sum(row["text_bytes"] for row in val_segments if row["language"] == "en")
    train_domains = set(manifest["counts"]["by_domain"])
    val_domains = {row["domain"] for row in val_segments}
    shared = train_domains & val_domains
    train_bytes = train["content_target_bytes"]
    social_bytes = manifest["counts"]["by_domain"].get(
        "social_science", {}).get("content_target_bytes", 0)
    ppc_bytes = manifest["counts"]["by_source"].get(
        "ppc", {}).get("content_target_bytes", 0)
    pl_bytes = manifest["counts"]["by_language"].get(
        "pl", {}).get("content_target_bytes", 0)
    gate = {
        "train_content_tokens": train["content_tokens"],
        "train_content_bytes": train_bytes,
        "train_documents": manifest["counts"]["documents"],
        "validation_blocks": manifest["counts"]["validation"]["blocks"],
        "validation_pl_bytes": val_pl,
        "validation_en_bytes": val_en,
        "shared_domains": len(shared),
        "train_domains": sorted(train_domains),
        "validation_domains": sorted(val_domains),
        "pl_share": pl_bytes / train_bytes if train_bytes else 0,
        "social_share": social_bytes / train_bytes if train_bytes else 0,
        "ppc_share": ppc_bytes / train_bytes if train_bytes else 0,
        "target": args.target,
        "shortfall": max(0, args.target - train["content_tokens"]),
        "target_110m": train["content_tokens"] >= args.target,
        "domains_8": len(shared) >= 8,
        "pl_35_65": .35 <= (pl_bytes / train_bytes) <= .65 if train_bytes else False,
        "pl_en_val_100k": val_pl >= 100000 and val_en >= 100000,
        "social_50": (social_bytes / train_bytes) <= .50 if train_bytes else False,
        "ppc_25": (ppc_bytes / train_bytes) <= .25 if train_bytes else False,
    }
    gate["passed"] = all(gate[key] for key in
                         ("target_110m", "domains_8", "pl_35_65",
                          "pl_en_val_100k", "social_50", "ppc_25"))
    write(work / "pack-report.json", {
        "schema": "splot-t0087-pack-v1",
        "manifest_sha256": dataset.manifest_sha256,
        "counters": dict(counters),
        "gate": gate,
        "manifest_counts": manifest["counts"],
        "test_blocks_read": False,
    })
    print(json.dumps({"manifest_sha256": dataset.manifest_sha256,
                      "gate": gate}, indent=2))
    if not gate["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
