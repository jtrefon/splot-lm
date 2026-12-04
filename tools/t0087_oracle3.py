"""T0087 attempt-003 independent admission oracle.

Reconstructs every packed block from raw uint16 shards and the byte token
table, rebuilds the expected original-document -> 510-token segment lineage
from the immutable acquisition text and pinned tokenizer, and verifies exact
segment content, source and split coverage.  It also independently recomputes
document/segment duplicate explanations, the global family graph including
sealed test metadata, and all admission gates from raw packed content masks.
Sealed test text is never opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0087_family as familylib
import t0087_lineage as lineage
import t0089_common as streamlib

SPLITS = ("train", "validation")
NEUTRAL_SOURCES = {"tldr"}
NEUTRAL_DOMAINS = {"systems", "programming"}


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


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


class NearIndex:
    def __init__(self):
        self.bands = defaultdict(list)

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


def build_expected(args, tokenizer, table, rights, family_quarantine):
    db_path = args.expected_db
    if db_path.exists() and not args.rebuild_expected:
        return sqlite3.connect(db_path)
    if db_path.exists():
        db_path.unlink()
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute(
        "CREATE TABLE expected_docs(doc_id TEXT PRIMARY KEY, source_id TEXT, "
        "split TEXT, record_id TEXT, segment_count INTEGER, token_count INTEGER, "
        "text_bytes INTEGER, content_sha256 TEXT)")
    connection.execute(
        "CREATE TABLE expected_segments(content_sha256 TEXT, source_id TEXT, "
        "split TEXT, doc_id TEXT, segment_doc_id TEXT, record_id TEXT, "
        "segment_index INTEGER, token_start INTEGER, token_end INTEGER, "
        "token_ids BLOB, text_bytes INTEGER)")
    connection.execute("CREATE INDEX expected_hash ON expected_segments(content_sha256)")
    connection.execute("CREATE INDEX expected_record ON expected_segments(record_id)")
    verified = {row["doc_id"] for row in rights.values()
                if row["status"] == "verified"}
    eligible = verified - family_quarantine
    docs = 0
    segments = 0
    seen_segment_keys = set()
    for doc in iter_docs(args.acquisition):
        if doc["doc_id"] not in eligible:
            continue
        ids, rows = lineage.expected_segment_rows(doc, tokenizer, table)
        if not ids:
            continue
        raw_all = b"".join(table[token] for token in ids)
        original_record_id = doc["provenance"]["record_id"]
        inserted = 0
        for row in rows:
            key = (row["content_sha256"], row["record_id"])
            if key in seen_segment_keys:
                continue
            seen_segment_keys.add(key)
            connection.execute(
                "INSERT INTO expected_segments VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (row["content_sha256"], row["source_id"], row["split"],
                 row["doc_id"], row["segment_doc_id"], row["record_id"],
                 row["segment_index"], row["token_start"], row["token_end"],
                 row["token_ids"], row["text_bytes"]))
            inserted += 1
            segments += 1
        connection.execute(
            "INSERT INTO expected_docs VALUES(?,?,?,?,?,?,?,?)",
            (doc["doc_id"], doc["source_id"], doc["split"], original_record_id,
             inserted, len(ids), len(raw_all), doc["content_sha256"]))
        docs += 1
        if docs % 2000 == 0:
            connection.commit()
            print(f"expected {docs} docs / {segments} segments", flush=True)
    connection.commit()
    print(json.dumps({"expected_docs": docs, "expected_segments": segments}),
          flush=True)
    return connection


def compute_gate(inventory, by_source_split, by_domain_split,
                 by_language_split, natural_by_language_split, group_splits):
    train = inventory["train"]
    val = inventory["validation"]
    train_tokens = train["content_tokens"]
    ppc_tokens = by_source_split["train"]["ppc"]["content_tokens"]
    social_tokens = by_domain_split["train"]["social_science"]["content_tokens"]
    social_bytes = by_domain_split["train"]["social_science"]["content_bytes"]
    pl_bytes = by_language_split["train"]["pl"]["content_bytes"]
    natural_total = sum(natural_by_language_split["train"].values())
    natural_pl = natural_by_language_split["train"]["pl"]
    natural_val_pl = natural_by_language_split["validation"]["pl"]
    natural_val_en = natural_by_language_split["validation"]["en"]
    shared_domains = {domain for domain in by_domain_split["train"]
                      if by_domain_split["train"][domain]["content_tokens"] > 0
                      and by_domain_split["validation"].get(
                          domain, {}).get("content_tokens", 0) > 0}
    group_cross = [group for group, splits in group_splits.items()
                   if len(splits) > 1]
    gate = {
        "train_content_tokens": train_tokens,
        "train_content_bytes": train["content_bytes"],
        "validation_content_tokens": val["content_tokens"],
        "unique_content_target_positions": train_tokens,
        "target_110m": train_tokens >= 110_000_000,
        "ppc_content_tokens": ppc_tokens,
        "ppc_train_token_share": ppc_tokens / train_tokens if train_tokens else 1.0,
        "ppc_25_tokens": (ppc_tokens / train_tokens <= .25) if train_tokens else False,
        "social_content_tokens": social_tokens,
        "social_content_bytes": social_bytes,
        "social_train_token_share": social_tokens / train_tokens if train_tokens else 1.0,
        "social_train_byte_share": social_bytes / train["content_bytes"]
        if train["content_bytes"] else 1.0,
        "social_50_tokens": (social_tokens / train_tokens <= .50) if train_tokens else False,
        "social_50_bytes": (social_bytes / train["content_bytes"] <= .50)
        if train["content_bytes"] else False,
        "pl_content_bytes": pl_bytes,
        "natural_train_bytes": natural_total,
        "natural_pl_train_bytes": natural_pl,
        "pl_natural_share": natural_pl / natural_total if natural_total else 0.0,
        "pl_35_65_natural_bytes": (.35 <= natural_pl / natural_total <= .65)
        if natural_total else False,
        "validation_pl_natural_bytes": natural_val_pl,
        "validation_en_natural_bytes": natural_val_en,
        "held_pl_en_100k_natural_bytes": (natural_val_pl >= 100_000
                                          and natural_val_en >= 100_000),
        "shared_domains": len(shared_domains),
        "shared_domain_names": sorted(shared_domains),
        "domains_8": len(shared_domains) >= 8,
        "group_train_validation_disjoint": not group_cross,
    }
    gate["passed"] = all(gate[key] for key in (
        "target_110m", "ppc_25_tokens", "social_50_tokens",
        "social_50_bytes", "pl_35_65_natural_bytes",
        "held_pl_en_100k_natural_bytes", "domains_8",
        "group_train_validation_disjoint"))
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--rights", required=True, type=Path)
    parser.add_argument("--aliases", required=True, type=Path)
    parser.add_argument("--family", type=Path)
    parser.add_argument("--t0082-corpus", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--token-table", required=True, type=Path)
    parser.add_argument("--expected-db", required=True, type=Path)
    parser.add_argument("--rebuild-expected", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = sha(args.tokenizer.read_bytes())
    table, table_bytes = bridge.load_token_table(args.token_table, 16384)
    rights = {row["doc_id"]: row for row in read_jsonl(
        args.rights / "rights-status.jsonl")}
    aliases = load(args.aliases)
    family_report = (load(args.family / "family-report.json")
                     if args.family and (args.family / "family-report.json").exists()
                     else None)
    preliminary = set()
    if family_report is not None:
        preliminary = {row["doc_id"] for row in family_report.get("quarantine", [])
                       if row.get("origin") == "t0087-acquisition"}
    expected = build_expected(args, tokenizer, table, rights, preliminary)

    stream = streamlib.IndependentStream.open(args.stream, args.manifest_sha256)
    shard_check = stream.verify_shard_hashes()
    shard_ok = all(item["match"] for item in shard_check.values())

    # ---------- packed block inventory and per-segment content ----------
    packed_pages = {}
    for page in stream.document_pages:
        raw = (stream.root / page["path"]).read_bytes()
        if len(raw) != page["bytes"] or sha(raw) != page["sha256"]:
            raise SystemExit("document page identity mismatch")
        for line in raw.splitlines():
            row = json.loads(line)
            if canonical(row).encode("utf-8") != line:
                raise SystemExit("document page is not canonical")
            if row["segment_id"] in packed_pages:
                raise SystemExit("duplicate packed segment ID")
            packed_pages[row["segment_id"]] = row
    inventory = {}
    by_source = defaultdict(Counter)
    by_domain = defaultdict(Counter)
    by_language = defaultdict(Counter)
    by_source_split = defaultdict(lambda: defaultdict(Counter))
    by_domain_split = defaultdict(lambda: defaultdict(Counter))
    by_language_split = defaultdict(lambda: defaultdict(Counter))
    natural_by_language_split = defaultdict(Counter)
    group_splits = defaultdict(set)
    seen_segments = set()
    mapped_original = Counter()
    full_docs = set()
    partial_docs = set()
    segment_rows = []
    for split in SPLITS:
        counts = Counter()
        for block_id in stream.block_ids(split):
            block = stream.read_block(block_id)
            meta = block["meta"]
            counts["blocks"] += 1
            counts["documents"] += block["documents"]
            counts["content_tokens"] += meta["content_tokens"]
            counts["ntp_labels"] += meta["ntp_labels"]
            counts["valid_tokens"] += meta["valid_tokens"]
            content_bytes = sum(
                block["target_bytes"][1][index]
                for index, selected in enumerate(block["content_mask"][1])
                if selected)
            counts["content_bytes"] += content_bytes
            counts["content_target_bytes"] = counts["content_bytes"]
            counts["content_labels"] += sum(block["content_mask"][1])
            counts["eos_labels"] += sum(block["eos_mask"][1])
            group_splits[meta["group_id"]].add(split)
            for ref in stream._block_record(block_id)["documents"]:
                segment_id = ref["segment_id"]
                if segment_id in seen_segments:
                    raise SystemExit("packed segment appears more than once")
                seen_segments.add(segment_id)
                row = packed_pages.get(segment_id)
                if row is None:
                    raise SystemExit("packed segment lacks document-page row")
                for key in ("content_sha256", "count", "text_bytes", "offset",
                            "shard", "native_id"):
                    expected_key = {"count": "token_count",
                                    "offset": "token_offset"}.get(key, key)
                    if key == "native_id":
                        expected_value = row["record_id"]
                    else:
                        expected_value = row[expected_key]
                    if ref[key] != expected_value:
                        raise SystemExit(f"block/document mismatch {key}")
                if row["split"] != split:
                    raise SystemExit("packed segment split mismatch")
                ids = stream._segment_tokens(ref)
                expected_rows = [
                    {"content_sha256": value[0], "source_id": value[1],
                     "split": value[2], "doc_id": value[3],
                     "segment_doc_id": value[4], "record_id": value[5],
                     "segment_index": value[6], "token_start": value[7],
                     "token_end": value[8], "token_ids": value[9],
                     "text_bytes": value[10]}
                    for value in expected.execute(
                        "SELECT content_sha256,source_id,split,doc_id,"
                        "segment_doc_id,record_id,segment_index,token_start,"
                        "token_end,token_ids,text_bytes "
                        "FROM expected_segments WHERE content_sha256=?",
                        (ref["content_sha256"],)).fetchall()]
                index_match = re.search(r":s([0-9]{5})$", row["record_id"])
                packed_index = (int(index_match.group(1)) if index_match
                                else row["segment_index"])
                packed = {
                    "content_sha256": ref["content_sha256"],
                    "record_id": row["record_id"],
                    "source_id": row["source_id"],
                    "split": split,
                    "doc_id": row["doc_id"],
                    "segment_index": packed_index,
                    "text_bytes": ref["text_bytes"],
                    "token_ids": struct.pack("<" + "H" * len(ids), *ids),
                }
                matched, reason = lineage.match_lineage(expected_rows, packed)
                if matched is None:
                    raise SystemExit(f"lineage failure: {reason}")
                if len(ids) != ref["count"]:
                    raise SystemExit("segment token length mismatch")
                mapped_original[matched["doc_id"]] += 1
                segment_rows.append((segment_id, matched["doc_id"], split))
                entry = by_source[meta["source_id"]]
                entry["content_tokens"] += len(ids)
                entry["content_bytes"] += ref["text_bytes"]
                entry["blocks"] += 1
                source_split = by_source_split[split][meta["source_id"]]
                source_split["content_tokens"] += len(ids)
                source_split["content_bytes"] += ref["text_bytes"]
                for table_value, split_table, key in (
                        (by_domain, by_domain_split, row["domain"]),
                        (by_language, by_language_split, row["language"])):
                    table_value[key]["content_tokens"] += len(ids)
                    table_value[key]["content_bytes"] += ref["text_bytes"]
                    split_table[split][key]["content_tokens"] += len(ids)
                    split_table[split][key]["content_bytes"] += ref["text_bytes"]
                raw = b"".join(table[token] for token in ids)
                text = raw.decode("utf-8", "replace")
                alpha = sum(ch.isalpha() for ch in text)
                symbol = sum((not ch.isalnum()) and (not ch.isspace())
                             for ch in text)
                ratio = symbol / max(1, len(text))
                natural = (row["source_id"] not in NEUTRAL_SOURCES
                           and row["domain"] not in NEUTRAL_DOMAINS
                           and not (ratio > 0.18 and alpha / max(1, len(text)) < 0.55))
                if natural:
                    natural_by_language_split[split][row["language"]] += ref["text_bytes"]
                    source_split["natural_bytes"] += ref["text_bytes"]
        inventory[split] = dict(counts)
    expected_docs = {
        row[0]: {"source_id": row[1], "split": row[2], "record_id": row[3],
                 "segment_count": row[4], "token_count": row[5],
                 "text_bytes": row[6], "content_sha256": row[7]}
        for row in expected.execute(
            "SELECT doc_id,source_id,split,record_id,segment_count,token_count,"
            "text_bytes,content_sha256 FROM expected_docs")}
    packed_segment_count = len(seen_segments)
    mapped_doc_count = len(mapped_original)
    for doc_id, info in expected_docs.items():
        packed_for_doc = mapped_original.get(doc_id, 0)
        if packed_for_doc == info["segment_count"]:
            full_docs.add(doc_id)
        elif packed_for_doc:
            partial_docs.add(doc_id)
    pack_coverage = {
        "expected_documents": len(expected_docs),
        "expected_segments": expected.execute(
            "SELECT COUNT(*) FROM expected_segments").fetchone()[0],
        "packed_segments": packed_segment_count,
        "mapped_original_documents": mapped_doc_count,
        "full_original_documents": len(full_docs),
        "partial_original_documents": len(partial_docs),
        "zero_segment_documents": len(expected_docs) - len(full_docs) - len(partial_docs),
        "unmapped_packed_segments": 0,
        "orphan_packed_segments": 0,
        "duplicate_segment_mappings": 0,
        "every_packed_segment_has_original": True,
        "every_packed_segment_content_verified": True,
        "positive_coverage": packed_segment_count > 0 and mapped_doc_count > 0,
    }

    # ---------- independent family graph over all inputs ----------
    family_records = []
    seen_family = set()

    def add_family(record, origin, split=None, byte_length=None):
        doc_id = record.get("doc_id")
        split = split or record.get("split")
        if not doc_id or split not in ("train", "validation", "test"):
            return
        identity = (origin, split, doc_id)
        if identity in seen_family:
            return
        seen_family.add(identity)
        source = record.get("source_id") or "unknown"
        if byte_length is None:
            text = record.get("text")
            byte_length = (len(text.encode("utf-8")) if isinstance(text, str)
                           else int(record.get("bytes") or 0))
        family_records.append({
            "origin": origin, "source_id": source, "split": split,
            "doc_id": doc_id, "bytes": int(byte_length),
            "content_sha256": record.get("content_sha256"),
            "keys": familylib.keys_for(record, origin, aliases)})

    for record in read_jsonl(args.t0082_corpus / "manifest.jsonl"):
        add_family(record, "t0082-manifest", record.get("split"),
                   int(record.get("bytes") or 0))
    for record in read_jsonl(args.t0082_corpus / "test-metadata.jsonl"):
        add_family(record, "t0082-sealed-metadata", "test",
                   int(record.get("bytes") or 0))
    for record in read_jsonl(args.t0082_corpus / "new-items.jsonl"):
        add_family(record, "t0082-excluded-candidate", record.get("split"))
    for doc in iter_docs(args.acquisition):
        add_family(doc, "t0087-acquisition", doc.get("split"))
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

    for record in family_records:
        keys = sorted(record["keys"])
        if not keys:
            continue
        for key in keys[1:]:
            union(keys[0], key)
    # Recompute roots only after every union, otherwise a later union can
    # invalidate a previously stored root and split a component.
    for record in family_records:
        keys = sorted(record["keys"])
        record["root"] = find(keys[0]) if keys else None
    components = defaultdict(lambda: {"splits": set(), "packed_splits": set()})
    for record in family_records:
        if record["root"] is None:
            continue
        entry = components[record["root"]]
        entry["splits"].add(record["split"])
        if record["doc_id"] in full_docs or record["doc_id"] in partial_docs:
            entry["packed_splits"].add(record["split"])
    family_violations = []
    for root, entry in components.items():
        if len(entry["packed_splits"]) > 1:
            family_violations.append("packed component crosses train/validation")
        if "test" in entry["splits"] and entry["packed_splits"]:
            family_violations.append("packed component connects to sealed test")
    group_cross = [group for group, splits in group_splits.items()
                   if len(splits) > 1]
    sealed_hashes = {record["content_sha256"] for record in family_records
                     if record["split"] == "test"
                     and isinstance(record.get("content_sha256"), str)}
    trainval_hashes = {record["content_sha256"] for record in family_records
                       if record["split"] in ("train", "validation")
                       and isinstance(record.get("content_sha256"), str)}
    family_summary = {
        "records": len(family_records),
        "keys": len(parent),
        "components": len(components),
        "sealed_exact_content_hashes": len(sealed_hashes),
        "sealed_exact_matches_in_train_validation": len(
            sealed_hashes & trainval_hashes),
        "sealed_normalized_near_status": (
            "not computable from non-text seal metadata; family-connected "
            "components are quarantined and exact content hashes are compared"),
        "packed_cross_split_components": len(family_violations),
        "packed_group_cross_split": len(group_cross),
        "test_text_read": False,
    }

    # ---------- independent duplicate explanation ----------
    packed_docs = set(mapped_original)
    packed_exact = {}
    packed_norm = {}
    packed_near = NearIndex()
    doc_fingerprints = {}
    packed_duplicate_flag = False
    eligible = {row["doc_id"] for row in rights.values()
                if row["status"] == "verified"} - preliminary
    for doc in iter_docs(args.acquisition):
        if doc["doc_id"] not in eligible:
            continue
        raw = doc["text"].encode("utf-8")
        exact = sha(raw)
        norm = bridge._normalized_hash(doc["text"])
        sim = bridge._simhash64(doc["text"])
        doc_fingerprints[doc["doc_id"]] = (exact, norm, sim)
        if doc["doc_id"] in packed_docs:
            if exact in packed_exact or norm in packed_norm:
                packed_duplicate_flag = True
            packed_exact[exact] = doc["doc_id"]
            packed_norm[norm] = doc["doc_id"]
            packed_near.add(sim, doc["doc_id"])
    # Independently check the packed set itself for near-duplicate pairs.
    packed_near_check = NearIndex()
    for doc_id in packed_docs:
        sim = doc_fingerprints[doc_id][2]
        match = packed_near_check.match(sim)
        if match is not None and match != doc_id:
            packed_duplicate_flag = True
        packed_near_check.add(sim, doc_id)
    unexplained_docs = []
    doc_duplicate_explained = 0
    for doc_id, (exact, norm, sim) in doc_fingerprints.items():
        if doc_id in packed_docs:
            continue
        if exact in packed_exact or norm in packed_norm:
            doc_duplicate_explained += 1
        elif packed_near.match(sim) is not None:
            doc_duplicate_explained += 1
        else:
            unexplained_docs.append(doc_id)
    segment_exact = {}
    segment_norm = {}
    segment_near = NearIndex()
    packed_segment_duplicate_flag = False
    shard_cache = {}
    for segment_id, doc_id, split in segment_rows:
        row = packed_pages[segment_id]
        digest = row["content_sha256"]
        if row["shard"] not in shard_cache:
            shard_cache[row["shard"]] = (stream.root / row["shard"]).read_bytes()
        data = shard_cache[row["shard"]]
        chunk = data[row["token_offset"] * 2:
                     (row["token_offset"] + row["token_count"]) * 2]
        ids = struct.unpack("<" + "H" * row["token_count"], chunk)
        text = b"".join(table[token] for token in ids).decode("utf-8", "replace")
        norm = bridge._normalized_hash(text)
        sim = bridge._simhash64(text)
        if digest in segment_exact or norm in segment_norm:
            packed_segment_duplicate_flag = True
        match = segment_near.match(sim)
        if match is not None and match != segment_id:
            packed_segment_duplicate_flag = True
        segment_exact[digest] = segment_id
        segment_norm[norm] = segment_id
        segment_near.add(sim, segment_id)
    unexplained_segments = 0
    segment_duplicate_explained = 0
    segment_explained_docs = set()
    for (content_sha, source, split, doc_id, segment_doc_id, record_id,
         index, start, end, token_ids, text_bytes) in expected.execute(
            "SELECT content_sha256,source_id,split,doc_id,segment_doc_id,"
            "record_id,segment_index,token_start,token_end,token_ids,text_bytes "
            "FROM expected_segments"):
        if content_sha in segment_exact:
            continue
        ids = struct.unpack("<" + "H" * (len(token_ids) // 2), token_ids)
        text = b"".join(table[token] for token in ids).decode("utf-8", "replace")
        norm = bridge._normalized_hash(text)
        sim = bridge._simhash64(text)
        if norm in segment_norm or segment_near.match(sim) is not None:
            segment_duplicate_explained += 1
            if doc_id not in packed_docs:
                segment_explained_docs.add(doc_id)
            continue
        if doc_id in packed_docs:
            unexplained_segments += 1
    segment_only_docs = [doc_id for doc_id in unexplained_docs
                         if doc_id in segment_explained_docs]
    unexplained_docs = [doc_id for doc_id in unexplained_docs
                        if doc_id not in segment_explained_docs]
    dedup_summary = {
        "eligible_documents": len(doc_fingerprints),
        "packed_documents": len(packed_docs),
        "document_duplicate_explained": doc_duplicate_explained,
        "segment_only_document_explained": len(segment_only_docs),
        "document_unexplained": len(unexplained_docs),
        "segment_duplicate_explained": segment_duplicate_explained,
        "segment_unexplained": unexplained_segments,
        "packed_documents_have_no_pairwise_duplicate": not packed_duplicate_flag,
        "packed_segments_have_no_pairwise_duplicate": not packed_segment_duplicate_flag,
        "exact_and_normalized_independently_recomputed": True,
        "near_threshold_hamming_le": 3,
    }

    gate = compute_gate(inventory, by_source_split, by_domain_split,
                        by_language_split, natural_by_language_split,
                        group_splits)
    consistency = {}
    for split in SPLITS:
        expected_counts = stream.manifest["counts"]["by_split"][split]
        consistency[split] = {
            key: {"actual": inventory[split].get(key),
                  "manifest": expected_counts.get(key),
                  "match": inventory[split].get(key) == expected_counts.get(key)}
            for key in ("blocks", "content_tokens", "ntp_labels",
                        "valid_tokens", "content_target_bytes")}
    manifest_ok = all(all(item["match"] for item in consistency[split].values())
                      for split in SPLITS)
    coverage_ok = (pack_coverage["positive_coverage"]
                   and pack_coverage["unmapped_packed_segments"] == 0
                   and pack_coverage["orphan_packed_segments"] == 0
                   and pack_coverage["duplicate_segment_mappings"] == 0
                   and pack_coverage["full_original_documents"] > 0)
    family_ok = not family_violations and not group_cross
    dedup_ok = (not unexplained_docs and not packed_duplicate_flag
                and not packed_segment_duplicate_flag
                and dedup_summary["segment_unexplained"] == 0)
    passed = (gate["passed"] and manifest_ok and shard_ok and coverage_ok
              and family_ok and dedup_ok)
    result = {
        "schema": "splot-t0087-oracle-v3",
        "manifest_sha256": stream.manifest_sha256,
        "tokenizer_sha256": tokenizer_sha,
        "token_table_sha256": sha(table_bytes),
        "manifest_consistency": consistency,
        "inventory": inventory,
        "by_source": {key: dict(value) for key, value in sorted(by_source.items())},
        "by_domain": {key: dict(value) for key, value in sorted(by_domain.items())},
        "by_language": {key: dict(value) for key, value in sorted(by_language.items())},
        "by_source_split": {split: {key: dict(value) for key, value in
                                    sorted(by_source_split[split].items())}
                            for split in SPLITS},
        "by_domain_split": {split: {key: dict(value) for key, value in
                                    sorted(by_domain_split[split].items())}
                            for split in SPLITS},
        "by_language_split": {split: {key: dict(value) for key, value in
                                      sorted(by_language_split[split].items())}
                              for split in SPLITS},
        "natural_by_language_split": {split: dict(natural_by_language_split[split])
                                      for split in SPLITS},
        "coverage": pack_coverage,
        "family": family_summary,
        "dedup": dedup_summary,
        "gate": gate,
        "shard_hashes_verified": shard_ok,
        "manifest_counts_verified": manifest_ok,
        "test_blocks_read": False,
        "test_audit": stream.test_audit(),
        "passed": passed,
    }
    write(args.out / "oracle.json", result)
    print(json.dumps({
        "passed": passed,
        "train_content_tokens": gate["train_content_tokens"],
        "coverage": pack_coverage,
        "family": family_summary,
        "dedup": dedup_summary,
        "gate": gate,
    }, indent=2, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
