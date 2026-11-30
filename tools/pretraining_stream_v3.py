"""Hardened pretraining-stream-v3 reader/writer.

v3 preserves the v2 binary token layout and document-safe packing while adding:

* item-level ``splot-doc-v2`` provenance (source, native ID, domain, language);
* a source registry that declares allowed domains/languages per source, so a
  source may legitimately contain mixed items and unknown metadata fails closed;
* disk-backed exact, normalized and near-duplicate admission plus segment-ID
  uniqueness;
* bounded page caches and streaming integrity validation (no full-corpus rows
  or per-file history retained);
* pinned dataset-directory descriptors, regular-file/inode checks and byte/hash
  checks that reject post-open path swaps or content mutation;
* strict schedule cursors and a full checkpoint identity over config, objective,
  optimizer, dataset/tokenizer/table/source registries, backend, dispatch,
  precision, schedule, order chain, history and RNG.

The original ``pretraining_stream.py`` v2 implementation is not imported for
writing or modified by this module. v3 intentionally reuses only constants and
the token vocabulary shape needed for cross-format parity checks.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import stat as stat_module
import struct
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

FORMAT = "splot-pretraining-stream-v3"
VERSION = 1
SEQUENCE_LENGTH = 512
VOCAB_SIZE = 16384
TOKEN_DTYPE = "uint16"
MAX_SEGMENT_TOKENS = 510
MAX_RECORD_BYTES = 4 * 1024 * 1024
MAX_SHARD_BYTES = 256 * 1024 * 1024
MAX_PAGE_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_SOURCES_BYTES = 4 * 1024 * 1024
MAX_TABLE_BYTES = 8 * 1024 * 1024
MAX_BLOCK_PAGES = 65536
MAX_DOCUMENT_PAGES = 65536
MAX_GROUPS = 65536
MAX_DOCUMENTS = 100_000_000
MAX_ITEMS_PER_DOCUMENT = 4096
PAGE_CACHE_BYTES = 8 * 1024 * 1024
PAGE_CACHE_PAGES = 8
DEFAULT_BLOCK_PAGE = 2048
DEFAULT_DOCUMENT_PAGE = 4096
PAD, BOS, EOS, UNK = 0, 1, 2, 3
RESERVED = (4, 5, 6, 7)
SPECIAL_IDS = {0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>",
               4: "<res0>", 5: "<res1>", 6: "<res2>", 7: "<res3>"}
IGNORE = -100
SPLITS = ("train", "validation", "test")
SPLIT_ORDER = {name: index for index, name in enumerate(SPLITS)}
DOMAINS = ("general", "literature", "history", "geography", "math",
           "physical_science", "life_science", "engineering", "programming",
           "systems", "social_science", "education")
LANGUAGES = ("pl", "en", "code", "mixed")
SCHEDULE_VERSION = 2
DOC_SCHEMA = "splot-doc-v2"
SOURCE_SCHEMA = "splot-pretraining-sources-v3"
LABEL_SEMANTICS = ("offset1 and offset2 targets stay inside one document; "
                   "BOS predicts first content token, final content predicts EOS, "
                   "boundary/padding targets are -100; no cross-document labels")


class StreamError(ValueError):
    """Invalid manifest, index, shard, record, block or schedule state."""


def _require(condition, message):
    if not condition:
        raise StreamError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _hex64(value, name):
    _require(isinstance(value, str) and len(value) == 64
             and all(c in "0123456789abcdef" for c in value),
             f"{name} must be 64 lowercase hex characters")
    return value


def _int(value, name, minimum=0, maximum=None):
    _require(type(value) is int and value >= minimum, f"{name} must be int >= {minimum}")
    if maximum is not None:
        _require(value <= maximum, f"{name} exceeds {maximum}")
    return value


def _float(value, name):
    _require(type(value) in (int, float) and math.isfinite(value) and value > 0,
             f"{name} must be finite and positive")
    return float(value)


def _safe_rel(name):
    _require(isinstance(name, str) and name and not name.startswith("/"),
             "unsafe relative path")
    parts = name.split("/")
    _require(all(part not in ("", ".", "..") for part in parts), "unsafe path")
    _require("\\" not in name and "\x00" not in name, "unsafe path")
    _require(not re.search(r"(^|/)\.", name), "hidden path is not allowed")
    return name


def _read_fd(fd, max_bytes):
    chunks = []
    total = 0
    while True:
        block = os.read(fd, 1 << 20)
        if not block:
            break
        total += len(block)
        _require(total <= max_bytes, "file exceeds its byte bound")
        chunks.append(block)
    return b"".join(chunks)


def _hash_fd(fd):
    hasher = hashlib.sha256()
    os.lseek(fd, 0, os.SEEK_SET)
    while True:
        block = os.read(fd, 1 << 20)
        if not block:
            break
        hasher.update(block)
    return hasher.hexdigest()


def _token_table(values):
    _require(isinstance(values, (list, tuple)) and len(values) == VOCAB_SIZE,
             "token table vocabulary mismatch")
    table = []
    for value in values:
        if isinstance(value, str):
            try:
                value = bytes.fromhex(value)
            except ValueError as exc:
                raise StreamError("token table value is not hex") from exc
        _require(isinstance(value, bytes), "token table values must be bytes")
        table.append(value)
    return tuple(table)


def _simhash64(text):
    words = re.findall(r"\S+", text.lower())
    if not words:
        return 0
    width = min(13, len(words))
    counters = [0] * 64
    for index in range(max(1, len(words) - width + 1)):
        shingle = " ".join(words[index:index + width])
        value = int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"),
                                               digest_size=8).digest(), "big")
        for bit in range(64):
            counters[bit] += 1 if (value >> bit) & 1 else -1
    result = 0
    for bit in range(64):
        if counters[bit] >= 0:
            result |= 1 << bit
    return result


def _near_duplicate(connection, split, value):
    """Return True when a same-split SimHash within Hamming distance 3 exists."""
    for band in range(8):
        bucket = (value >> (band * 8)) & 0xFF
        rows = connection.execute(
            "SELECT simhash FROM near_band WHERE split=? AND band=? AND value=?",
            (split, band, bucket)).fetchall()
        for (previous,) in rows:
            previous = previous & ((1 << 64) - 1)
            if (value ^ previous).bit_count() <= 3:
                return True
    return False


def _insert_near(connection, split, value):
    stored = value - (1 << 64) if value >= (1 << 63) else value
    for band in range(8):
        connection.execute(
            "INSERT INTO near_band(split,band,value,simhash) VALUES(?,?,?,?)",
            (split, band, (value >> (band * 8)) & 0xFF, stored))


def _source_registry(sources):
    _require(isinstance(sources, list) and sources, "sources are empty")
    _require(len(sources) <= 4096, "too many sources")
    seen = set()
    normalized = []
    for source in sources:
        _require(isinstance(source, dict), "source record is invalid")
        source_id = source.get("source_id")
        _require(isinstance(source_id, str) and source_id, "source ID is invalid")
        _require(source_id not in seen, "duplicate source ID")
        seen.add(source_id)
        allowed_domains = source.get("allowed_domains")
        allowed_languages = source.get("allowed_languages")
        _require(isinstance(allowed_domains, list) and allowed_domains
                 and all(item in DOMAINS for item in allowed_domains),
                 "source allowed_domains are invalid")
        _require(isinstance(allowed_languages, list) and allowed_languages
                 and all(item in LANGUAGES and item != "mixed"
                         for item in allowed_languages),
                 "source allowed_languages are invalid")
        _require(len(set(allowed_domains)) == len(allowed_domains)
                 and len(set(allowed_languages)) == len(allowed_languages),
                 "source metadata has duplicates")
        for key in ("attribution", "license_id", "revision", "source_url"):
            _require(isinstance(source.get(key), str) and source[key],
                     f"source {key} is invalid")
        _hex64(source.get("license_evidence_sha256"), "license evidence SHA")
        normalized.append({**source,
                           "allowed_domains": list(allowed_domains),
                           "allowed_languages": list(allowed_languages)})
    return normalized


def build_stream(records, out_dir, *, corpus_id, sources, sampling_weights,
                 token_table, tokenizer_artifact_sha256, tokenizer_sha256=None,
                 block_page_size=DEFAULT_BLOCK_PAGE,
                 document_page_size=DEFAULT_DOCUMENT_PAGE,
                 max_shard_bytes=MAX_SHARD_BYTES,
                 max_page_bytes=MAX_PAGE_BYTES,
                 near_dedup=True):
    """Build a deterministic v3 stream from strict ``splot-doc-v2`` records."""
    out_dir = Path(out_dir)
    _require(out_dir.parent.is_dir() and not out_dir.parent.is_symlink(),
             "output parent must be a real directory")
    _require(not out_dir.exists(), "output path already exists")
    _int(block_page_size, "block_page_size", 1, 65536)
    _int(document_page_size, "document_page_size", 1, 65536)
    _int(max_shard_bytes, "max_shard_bytes", 1 << 16, MAX_SHARD_BYTES)
    _int(max_page_bytes, "max_page_bytes", 1 << 12, MAX_PAGE_BYTES)
    _require(isinstance(corpus_id, str) and corpus_id, "corpus_id is invalid")
    _hex64(tokenizer_artifact_sha256, "tokenizer_artifact_sha256")
    if tokenizer_sha256 is not None:
        _hex64(tokenizer_sha256, "tokenizer_sha256")
    table = _token_table(token_table)
    for index, name in SPECIAL_IDS.items():
        _require(table[index] in (b"", name.encode("ascii")),
                 "special token bytes are invalid")
    sources = _source_registry(sources)
    source_by_id = {source["source_id"]: source for source in sources}
    weights = {}
    for group_id, weight in sampling_weights.items():
        _require(isinstance(group_id, str) and group_id, "group ID is invalid")
        weights[group_id] = _float(weight, f"weight {group_id}")
    sources_bytes = canonical({"schema": SOURCE_SCHEMA, "version": 1,
                               "sources": sources})
    table_bytes = canonical({"schema": "splot-token-bytes-v1", "version": 1,
                             "vocab_size": VOCAB_SIZE,
                             "special_ids": {name: index for index, name
                                             in SPECIAL_IDS.items()},
                             "token_bytes": [value.hex() for value in table]})
    _require(len(sources_bytes) <= MAX_SOURCES_BYTES,
             "source registry exceeds its byte cap")
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging-",
                                    dir=out_dir.parent))
    connection = None
    try:
        (staging / "sources.json").write_bytes(sources_bytes)
        (staging / "token-bytes.json").write_bytes(table_bytes)
        (staging / "blocks").mkdir()
        (staging / "documents").mkdir()
        connection = sqlite3.connect(staging / "admission.sqlite")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("CREATE TABLE exact(split TEXT, sha TEXT, "
                           "PRIMARY KEY(split,sha))")
        connection.execute("CREATE TABLE normalized(split TEXT, sha TEXT, "
                           "PRIMARY KEY(split,sha))")
        connection.execute("CREATE TABLE segments(segment_id TEXT PRIMARY KEY)")
        connection.execute("CREATE TABLE documents(doc_id TEXT PRIMARY KEY)")
        connection.execute("CREATE TABLE near_band(split TEXT, band INTEGER, "
                           "value INTEGER, simhash INTEGER)")
        connection.execute("CREATE INDEX near_index ON near_band(split,band,value)")
        all_shards = []
        shard_state = {}
        block_pages = []
        document_pages = []
        counts = {split: {"blocks": 0, "valid_tokens": 0, "content_tokens": 0,
                          "ntp_labels": 0, "content_target_bytes": 0}
                  for split in SPLITS}
        by_domain, by_language, by_source = {}, {}, {}
        groups = {}
        block_count = 0
        segment_count = 0
        document_count = 0
        order_key = None
        current_group = None
        current_block = None
        block_page = None
        document_page = None
        duplicate_stats = {"exact": 0, "normalized": 0, "near": 0,
                           "segment": 0, "document": 0}

        def close_shard(split):
            state = shard_state.pop(split, None)
            if state is None:
                return
            state["handle"].flush()
            os.fsync(state["handle"].fileno())
            state["handle"].close()
            meta = state["meta"]
            meta["sha256"] = state["hasher"].hexdigest()
            meta["tokens"] = state["tokens"]
            _require(meta["bytes"] == meta["tokens"] * 2,
                     "shard byte count is inconsistent")
            all_shards.append(meta)

        def shard_for(split, need_bytes):
            state = shard_state.get(split)
            if state is not None and state["bytes"] + need_bytes > max_shard_bytes:
                close_shard(split)
                state = None
            if state is None:
                index = sum(1 for item in all_shards if item["split"] == split) \
                    + (1 if split in shard_state else 0)
                path = f"tokens-{split}-{index:03d}.bin"
                handle = (staging / path).open("wb")
                state = {"handle": handle, "hasher": hashlib.sha256(),
                         "bytes": 0, "tokens": 0,
                         "meta": {"split": split, "path": path, "bytes": 0,
                                  "tokens": 0, "sha256": None}}
                shard_state[split] = state
            return state

        def write_tokens(split, ids):
            state = shard_for(split, len(ids) * 2)
            payload = struct.pack("<" + "H" * len(ids), *ids)
            state["handle"].write(payload)
            state["hasher"].update(payload)
            state["bytes"] += len(payload)
            state["meta"]["bytes"] += len(payload)
            state["tokens"] += len(ids)
            return state["meta"]["path"], state["tokens"] - len(ids)

        def flush_block_page():
            nonlocal block_page
            if block_page is None:
                return
            block_page["handle"].flush()
            os.fsync(block_page["handle"].fileno())
            block_page["handle"].close()
            data = (staging / block_page["path"]).read_bytes()
            _require(len(data) <= max_page_bytes, "block page exceeds cap")
            block_pages.append({"path": block_page["path"],
                                "sha256": sha256_bytes(data), "bytes": len(data),
                                "count": block_page["count"],
                                "first_block_id": block_page["first"],
                                "last_block_id": block_page["last"],
                                "split": block_page["split"]})
            block_page = None

        def flush_document_page():
            nonlocal document_page
            if document_page is None:
                return
            document_page["handle"].flush()
            os.fsync(document_page["handle"].fileno())
            document_page["handle"].close()
            data = (staging / document_page["path"]).read_bytes()
            _require(len(data) <= max_page_bytes, "document page exceeds cap")
            document_pages.append({"path": document_page["path"],
                                   "sha256": sha256_bytes(data),
                                   "bytes": len(data),
                                   "count": document_page["count"],
                                   "first_segment": document_page["first"],
                                   "last_segment": document_page["last"],
                                   "split": document_page["split"]})
            document_page = None

        def new_block_page(split):
            nonlocal block_page
            flush_block_page()
            path = f"blocks/blocks-{len(block_pages):05d}.jsonl"
            block_page = {"handle": (staging / path).open("wb"), "path": path,
                          "count": 0, "bytes": 0, "first": block_count,
                          "last": None, "split": split}

        def new_document_page(split, first_segment):
            nonlocal document_page
            flush_document_page()
            path = f"documents/documents-{len(document_pages):05d}.jsonl"
            document_page = {"handle": (staging / path).open("wb"), "path": path,
                             "count": 0, "bytes": 0, "first": first_segment,
                             "last": None, "split": split}

        def flush_block():
            nonlocal current_block, block_count
            if current_block is None:
                return
            block = current_block
            block["block_id"] = block_count
            block["domains"] = sorted({ref["domain"] for ref in block["documents"]})
            block["languages"] = sorted({ref["language"]
                                         for ref in block["documents"]})
            block["domain"] = (block["domains"][0] if len(block["domains"]) == 1
                               else "mixed")
            block["language"] = (block["languages"][0]
                                 if len(block["languages"]) == 1 else "mixed")
            split = block["split"]
            if block_page is None or block_page["split"] != split:
                new_block_page(split)
            line = canonical(block)
            _require(len(line) + 1 <= max_page_bytes, "block record exceeds page cap")
            block_page["handle"].write(line + b"\n")
            block_page["count"] += 1
            block_page["bytes"] += len(line) + 1
            block_page["last"] = block_count
            _require(block_page["bytes"] <= max_page_bytes, "block page exceeds cap")
            group = groups[block["group_id"]]
            if group["block_count"] == 0:
                group["first_block_id"] = block_count
            group["block_count"] += 1
            entity = counts[split]
            entity["blocks"] += 1
            for table_value, key in ((by_domain, block["domains"]),
                                     (by_language, block["languages"]),
                                     (by_source, [block["source_id"]])):
                for item in key:
                    entry = table_value.setdefault(item, {})
                    entry["blocks"] = entry.get("blocks", 0) + 1
            block_count += 1
            if (block_page["count"] >= block_page_size
                    or block_page["bytes"] >= max_page_bytes):
                flush_block_page()
            current_block = None

        for record in records:
            _require(isinstance(record, dict), "document record is invalid")
            _require(set(record) == {"schema", "doc_id", "family_id", "source_id",
                                     "group_id", "split", "items"},
                     "document schema/keys are invalid")
            _require(record["schema"] == DOC_SCHEMA, "document schema is invalid")
            doc_id = _hex64(record.get("doc_id"), "doc_id")
            source_id = record.get("source_id")
            group_id = record.get("group_id")
            family_id = record.get("family_id")
            split = record.get("split")
            _require(source_id in source_by_id, "document source is unknown")
            _require(isinstance(group_id, str) and group_id, "group ID is invalid")
            _require(isinstance(family_id, str) and family_id, "family ID is invalid")
            _require(split in SPLITS, "document split is invalid")
            _require(group_id in weights, "group sampling weight is missing")
            record_key = (SPLIT_ORDER[split], group_id, doc_id)
            if order_key is not None:
                _require(record_key >= order_key,
                         "records must be sorted by split, group and document")
            order_key = record_key
            items = record.get("items")
            _require(isinstance(items, list) and 1 <= len(items) <= MAX_ITEMS_PER_DOCUMENT,
                     "document items are invalid")
            source = source_by_id[source_id]
            content = bytearray()
            parsed = []
            seen_local_segments = set()
            for index, item in enumerate(items):
                _require(isinstance(item, dict), "item is invalid")
                _require(set(item) == {"segment_id", "native_id", "domain",
                                       "language", "token_ids",
                                       "content_sha256", "text_bytes"},
                         "item schema/keys are invalid")
                segment_id = item.get("segment_id")
                _require(isinstance(segment_id, str) and segment_id,
                         "segment ID is invalid")
                _require(segment_id not in seen_local_segments,
                         "duplicate segment inside document")
                seen_local_segments.add(segment_id)
                native_id = item.get("native_id")
                _require(isinstance(native_id, str) and native_id,
                         "native ID is invalid")
                domain = item.get("domain")
                language = item.get("language")
                _require(domain in source["allowed_domains"],
                         "item domain is not allowed by its source")
                _require(language in source["allowed_languages"],
                         "item language is not allowed by its source")
                ids = item.get("token_ids")
                _require(isinstance(ids, list)
                         and 1 <= len(ids) <= MAX_SEGMENT_TOKENS,
                         "segment token count is invalid")
                _require(all(type(token) is int and 8 <= token < VOCAB_SIZE
                             for token in ids), "segment has an invalid token")
                raw = b"".join(table[token] for token in ids)
                _hex64(item.get("content_sha256"), "segment content SHA")
                _require(item["content_sha256"] == sha256_bytes(raw),
                         "segment content hash mismatch")
                _require(type(item.get("text_bytes")) is int
                         and item["text_bytes"] == len(raw),
                         "segment byte count mismatch")
                content.extend(raw)
                _require(len(content) <= MAX_RECORD_BYTES,
                         "document content exceeds the record cap")
                parsed.append({"segment_id": segment_id, "native_id": native_id,
                               "domain": domain, "language": language,
                               "token_ids": list(ids),
                               "content_sha256": item["content_sha256"],
                               "text_bytes": len(raw), "segment_index": index})
            raw = bytes(content)
            exact = sha256_bytes(raw)
            normalized = sha256_bytes(re.sub(r"\s+", " ",
                                             raw.decode("utf-8")).strip().encode("utf-8"))
            try:
                connection.execute("INSERT INTO documents(doc_id) VALUES(?)",
                                   (doc_id,))
            except sqlite3.IntegrityError as exc:
                duplicate_stats["document"] += 1
                raise StreamError("duplicate document ID") from exc
            for table_name, value, label in (("exact", exact, "exact"),
                                             ("normalized", normalized, "normalized")):
                try:
                    connection.execute(
                        f"INSERT INTO {table_name}(split,sha) VALUES(?,?)",
                        (split, value))
                except sqlite3.IntegrityError as exc:
                    duplicate_stats[label] += 1
                    raise StreamError(f"{label} duplicate document") from exc
            if near_dedup:
                value = _simhash64(raw.decode("utf-8"))
                if _near_duplicate(connection, split, value):
                    duplicate_stats["near"] += 1
                    raise StreamError("near-duplicate document")
                _insert_near(connection, split, value)
            for segment in parsed:
                try:
                    connection.execute("INSERT INTO segments(segment_id) VALUES(?)",
                                       (segment["segment_id"],))
                except sqlite3.IntegrityError as exc:
                    duplicate_stats["segment"] += 1
                    raise StreamError("duplicate segment ID") from exc
            if current_group is not None and current_group != group_id:
                flush_block()
            current_group = group_id
            document_count += 1
            for segment in parsed:
                ids = segment["token_ids"]
                shard_path, offset = write_tokens(split, ids)
                ordinal = segment_count
                segment_count += 1
                segment_ref = {"segment_id": segment["segment_id"],
                               "ordinal": ordinal, "shard": shard_path,
                               "offset": offset, "count": len(ids),
                               "content_sha256": segment["content_sha256"],
                               "text_bytes": segment["text_bytes"],
                               "native_id": segment["native_id"],
                               "domain": segment["domain"],
                               "language": segment["language"]}
                row = {"schema": "splot-segment-v2",
                       "segment_id": segment["segment_id"], "ordinal": ordinal,
                       "doc_id": doc_id, "family_id": family_id,
                       "native_id": segment["native_id"],
                       "source_id": source_id, "group_id": group_id,
                       "split": split, "domain": segment["domain"],
                       "language": segment["language"],
                       "segment_index": segment["segment_index"],
                       "shard": shard_path, "token_offset": offset,
                       "token_count": len(ids),
                       "content_sha256": segment["content_sha256"],
                       "text_bytes": segment["text_bytes"]}
                line = canonical(row)
                _require(len(line) + 1 <= max_page_bytes,
                         "document record exceeds page cap")
                if document_page is None or document_page["split"] != split:
                    new_document_page(split, segment["segment_id"])
                document_page["handle"].write(line + b"\n")
                document_page["count"] += 1
                document_page["bytes"] += len(line) + 1
                document_page["last"] = segment["segment_id"]
                _require(document_page["bytes"] <= max_page_bytes,
                         "document page exceeds cap")
                if (document_page["count"] >= document_page_size
                        or document_page["bytes"] >= max_page_bytes):
                    flush_document_page()
                if current_block is not None:
                    used = current_block["content_tokens"] + 2 * len(
                        current_block["documents"])
                    if used + len(ids) + 2 > SEQUENCE_LENGTH:
                        flush_block()
                if current_block is None:
                    current_block = {"split": split, "source_id": source_id,
                                     "group_id": group_id, "documents": [],
                                     "content_tokens": 0, "valid_tokens": 0,
                                     "ntp_labels": 0}
                current_block["documents"].append(segment_ref)
                current_block["content_tokens"] += len(ids)
                current_block["valid_tokens"] += len(ids) + 2
                current_block["ntp_labels"] += len(ids) + 1
                entity = counts[split]
                entity["content_tokens"] += len(ids)
                entity["valid_tokens"] += len(ids) + 2
                entity["ntp_labels"] += len(ids) + 1
                entity["content_target_bytes"] += segment["text_bytes"]
                if group_id not in groups:
                    groups[group_id] = {"group_id": group_id, "split": split,
                                        "source_id": source_id,
                                        "weight": weights[group_id],
                                        "first_block_id": None,
                                        "block_count": 0,
                                        "content_tokens": 0, "ntp_labels": 0,
                                        "documents": 0}
                group = groups[group_id]
                _require(group["split"] == split
                         and group["source_id"] == source_id,
                         "group metadata is inconsistent")
                group["content_tokens"] += len(ids)
                group["ntp_labels"] += len(ids) + 1
                for table_value, key in ((by_domain, segment["domain"]),
                                         (by_language, segment["language"]),
                                         (by_source, source_id)):
                    item = table_value.setdefault(key, {"content_tokens": 0,
                                                        "ntp_labels": 0,
                                                        "content_target_bytes": 0})
                    item["content_tokens"] += len(ids)
                    item["ntp_labels"] += len(ids) + 1
                    item["content_target_bytes"] += segment["text_bytes"]
            if group_id in groups:
                groups[group_id]["documents"] += 1
        flush_block()
        flush_block_page()
        flush_document_page()
        for split in SPLITS:
            close_shard(split)
        _require(document_count <= MAX_DOCUMENTS, "too many documents")
        _require(len(block_pages) <= MAX_BLOCK_PAGES, "too many block pages")
        _require(len(document_pages) <= MAX_DOCUMENT_PAGES, "too many document pages")
        _require(len(groups) <= MAX_GROUPS, "too many groups")
        connection.commit()
        connection.close()
        connection = None
        os.unlink(staging / "admission.sqlite")
        ordered_groups = sorted(groups.values(),
                                key=lambda item: (SPLIT_ORDER[item["split"]],
                                                  item["group_id"]))
        _require(sum(group["block_count"] for group in ordered_groups) == block_count,
                 "group block counts do not cover the corpus")
        counts["blocks"] = block_count
        counts["valid_tokens"] = sum(counts[s]["valid_tokens"] for s in SPLITS)
        counts["content_tokens"] = sum(counts[s]["content_tokens"] for s in SPLITS)
        counts["ntp_labels"] = sum(counts[s]["ntp_labels"] for s in SPLITS)
        counts["content_target_bytes"] = sum(counts[s]["content_target_bytes"]
                                             for s in SPLITS)
        counts["documents"] = document_count
        counts["segments"] = segment_count
        counts["by_split"] = {split: counts[split] for split in SPLITS}
        counts["by_domain"] = by_domain
        counts["by_language"] = by_language
        counts["by_source"] = by_source
        counts["by_group"] = {group["group_id"]: {
            "split": group["split"], "blocks": group["block_count"],
            "content_tokens": group["content_tokens"],
            "ntp_labels": group["ntp_labels"],
            "documents": group["documents"]} for group in ordered_groups}
        manifest = {
            "format": FORMAT, "version": VERSION, "corpus_id": corpus_id,
            "sequence_length": SEQUENCE_LENGTH, "vocab_size": VOCAB_SIZE,
            "token_dtype": TOKEN_DTYPE,
            "tokenizer_artifact_sha256": tokenizer_artifact_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "sources_sha256": sha256_bytes(sources_bytes),
            "sources_bytes": len(sources_bytes),
            "token_bytes_sha256": sha256_bytes(table_bytes),
            "token_bytes_bytes": len(table_bytes),
            "shards": sorted(all_shards, key=lambda item: (item["split"], item["path"])),
            "block_pages": block_pages,
            "document_pages": document_pages,
            "groups": [{key: group[key] for key in
                        ("group_id", "split", "source_id", "weight",
                         "first_block_id", "block_count", "content_tokens",
                         "ntp_labels", "documents")}
                       for group in ordered_groups],
            "sampling_weights": {key: weights[key] for key in sorted(weights)},
            "counts": counts,
            "admission": {"schema": "splot-stream-admission-v1", "version": 1,
                          "near_dedup": bool(near_dedup),
                          "exact_normalized_near_segment_document_reject": True,
                          "duplicate_rejections": duplicate_stats},
            "test_blocks_exposed": False,
            "test_targets_exposed": False,
            "label_semantics": LABEL_SEMANTICS,
            "schedule_version": SCHEDULE_VERSION,
        }
        manifest_bytes = canonical(manifest)
        _require(len(manifest_bytes) <= MAX_MANIFEST_BYTES,
                 "manifest exceeds its byte cap")
        (staging / "manifest.json").write_bytes(manifest_bytes)
        manifest_sha = sha256_bytes(manifest_bytes)
        dataset = V3Dataset.open(staging, manifest_sha)
        dataset.verify_all_shards()
        _fsync_dir(staging)
        os.replace(staging, out_dir)
        _fsync_dir(out_dir.parent)
        dataset.close()
        return {"manifest_sha256": manifest_sha, "manifest": manifest,
                "counts": counts,
                "dataset": V3Dataset.open(out_dir, manifest_sha)}
    except BaseException:
        for state in locals().get("shard_state", {}).values():
            try:
                state["handle"].close()
            except Exception:
                pass
        for key in ("block_page", "document_page"):
            page = locals().get(key)
            if page is not None:
                try:
                    page["handle"].close()
                except Exception:
                    pass
        if connection is not None:
            connection.close()
        shutil.rmtree(staging, ignore_errors=True)
        raise


_token_table_cache = ()


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Shard:
    split: str
    path: str
    bytes: int
    tokens: int
    sha256: str


@dataclass(frozen=True)
class Page:
    path: str
    sha256: str
    bytes: int
    count: int
    first: object
    last: object
    split: str


class _BoundedCache:
    def __init__(self, max_bytes=PAGE_CACHE_BYTES, max_pages=PAGE_CACHE_PAGES):
        self.max_bytes = max_bytes
        self.max_pages = max_pages
        self.items = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key):
        if key not in self.items:
            self.misses += 1
            return None
        value = self.items.pop(key)
        self.items[key] = value
        self.hits += 1
        return value

    def put(self, key, value, size):
        if key in self.items:
            self.bytes -= self.items[key][1]
            self.items.pop(key)
        self.items[key] = (value, size)
        self.bytes += size
        while len(self.items) > self.max_pages or self.bytes > self.max_bytes:
            _, (_, old_size) = self.items.popitem(last=False)
            self.bytes -= old_size
            self.evictions += 1

    def stats(self):
        return {"pages": len(self.items), "bytes": self.bytes,
                "max_pages": self.max_pages, "max_bytes": self.max_bytes,
                "hits": self.hits, "misses": self.misses,
                "evictions": self.evictions}


class V3Dataset:
    """Verified v3 reader with bounded caches and pinned-directory access."""

    def __init__(self, root, manifest_sha, manifest, table, sources, shards,
                 block_pages, document_pages, groups, weights, root_fd,
                 expected_files):
        self.root = Path(root)
        self.manifest_sha256 = manifest_sha
        self.manifest = manifest
        self.table = table
        self.sources = sources
        self.shards = shards
        self.block_pages = block_pages
        self.document_pages = document_pages
        self.groups = groups
        self.weights = weights
        self._root_fd = root_fd
        self._expected_files = expected_files
        self._block_cache = _BoundedCache()
        self._document_cache = _BoundedCache()
        self._verified_shards = {}
        self._page_starts = [page.first for page in block_pages]
        self._closed = False

    @classmethod
    def open(cls, root, manifest_sha):
        root = Path(root)
        _require(root.is_dir() and not root.is_symlink(), "dataset root is invalid")
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            manifest_raw = _read_root_file(root_fd, "manifest.json", MAX_MANIFEST_BYTES)
            _require(sha256_bytes(manifest_raw) == manifest_sha,
                     "manifest SHA mismatch")
            manifest = json.loads(manifest_raw.decode("utf-8"))
            _require(canonical(manifest) == manifest_raw,
                     "manifest is not canonical")
            required = {"format", "version", "corpus_id", "sequence_length",
                        "vocab_size", "token_dtype", "tokenizer_artifact_sha256",
                        "tokenizer_sha256", "sources_sha256", "sources_bytes",
                        "token_bytes_sha256", "token_bytes_bytes",
                        "shards", "block_pages", "document_pages", "groups",
                        "sampling_weights", "counts", "admission",
                        "test_blocks_exposed", "test_targets_exposed",
                        "label_semantics", "schedule_version"}
            _require(set(manifest) == required, "manifest fields are invalid")
            _require(manifest["format"] == FORMAT
                     and manifest["version"] == VERSION,
                     "unsupported stream format/version")
            _require(manifest["sequence_length"] == SEQUENCE_LENGTH
                     and manifest["vocab_size"] == VOCAB_SIZE
                     and manifest["token_dtype"] == TOKEN_DTYPE,
                     "stream dimensions or token dtype mismatch")
            _require(manifest["label_semantics"] == LABEL_SEMANTICS,
                     "label semantics mismatch")
            _require(manifest["schedule_version"] == SCHEDULE_VERSION,
                     "schedule version mismatch")
            _require(manifest["test_blocks_exposed"] is False
                     and manifest["test_targets_exposed"] is False,
                     "test exposure flag is invalid")
            _hex64(manifest["tokenizer_artifact_sha256"], "tokenizer artifact SHA")
            if manifest["tokenizer_sha256"] is not None:
                _hex64(manifest["tokenizer_sha256"], "tokenizer SHA")
            sources_raw = _read_root_file(root_fd, "sources.json", MAX_SOURCES_BYTES)
            _require(len(sources_raw) == manifest["sources_bytes"]
                     and sha256_bytes(sources_raw) == manifest["sources_sha256"],
                     "source registry identity mismatch")
            sources_value = json.loads(sources_raw.decode("utf-8"))
            _require(canonical(sources_value) == sources_raw,
                     "source registry is not canonical")
            _require(sources_value.get("schema") == SOURCE_SCHEMA
                     and sources_value.get("version") == 1,
                     "source registry schema is invalid")
            sources_list = _source_registry(sources_value["sources"])
            sources = {source["source_id"]: source for source in sources_list}
            _require(len(sources) == len(sources_list), "duplicate source ID")
            table_raw = _read_root_file(root_fd, "token-bytes.json", MAX_TABLE_BYTES)
            _require(len(table_raw) == manifest["token_bytes_bytes"]
                     and sha256_bytes(table_raw) == manifest["token_bytes_sha256"],
                     "token table identity mismatch")
            table_value = json.loads(table_raw.decode("utf-8"))
            _require(canonical(table_value) == table_raw,
                     "token table is not canonical")
            _require(table_value.get("schema") == "splot-token-bytes-v1"
                     and table_value.get("version") == 1
                     and table_value.get("vocab_size") == VOCAB_SIZE,
                     "token table schema is invalid")
            table = _token_table(table_value.get("token_bytes"))
            for index, name in SPECIAL_IDS.items():
                _require(table[index] in (b"", name.encode("ascii")),
                         "special token bytes are invalid")
            shards = {}
            expected = {"manifest.json": _root_stat(root_fd, "manifest.json"),
                        "sources.json": _root_stat(root_fd, "sources.json"),
                        "token-bytes.json": _root_stat(root_fd, "token-bytes.json")}
            for item in manifest["shards"]:
                _require(set(item) == {"split", "path", "bytes", "tokens", "sha256"},
                         "shard entry is invalid")
                _require(item["split"] in SPLITS, "shard split is invalid")
                _safe_rel(item["path"])
                _int(item["bytes"], "shard bytes", 0)
                _int(item["tokens"], "shard tokens", 0)
                _require(item["bytes"] == item["tokens"] * 2,
                         "shard byte/token mismatch")
                _require(item["path"] not in shards, "duplicate shard path")
                shards[item["path"]] = Shard(**item)
                expected[item["path"]] = _root_stat(root_fd, item["path"])
            block_pages = []
            for item in manifest["block_pages"]:
                _require(set(item) == {"path", "sha256", "bytes", "count",
                                       "first_block_id", "last_block_id", "split"},
                         "block page entry is invalid")
                _safe_rel(item["path"])
                _require(item["split"] in SPLITS, "block page split is invalid")
                _int(item["bytes"], "block page bytes", 0)
                _int(item["count"], "block page count", 0)
                _int(item["first_block_id"], "first block ID", 0)
                _int(item["last_block_id"], "last block ID", 0)
                page = Page(item["path"], item["sha256"], item["bytes"],
                            item["count"], item["first_block_id"],
                            item["last_block_id"], item["split"])
                _require(page.count > 0, "empty block page")
                _require(page.last == page.first + page.count - 1,
                         "block page range is inconsistent")
                block_pages.append(page)
                expected[page.path] = _root_stat(root_fd, page.path)
            block_pages.sort(key=lambda page: page.first)
            for previous, current in zip(block_pages, block_pages[1:]):
                _require(previous.last < current.first, "block pages overlap")
            _require(len(block_pages) <= MAX_BLOCK_PAGES, "too many block pages")
            document_pages = []
            for item in manifest["document_pages"]:
                _require(set(item) == {"path", "sha256", "bytes", "count",
                                       "first_segment", "last_segment", "split"},
                         "document page entry is invalid")
                _safe_rel(item["path"])
                _require(item["split"] in SPLITS, "document page split is invalid")
                _int(item["bytes"], "document page bytes", 0)
                _int(item["count"], "document page count", 0)
                document_pages.append(Page(item["path"], item["sha256"],
                                           item["bytes"], item["count"],
                                           item["first_segment"],
                                           item["last_segment"], item["split"]))
                expected[item["path"]] = _root_stat(root_fd, item["path"])
            _require(len(document_pages) <= MAX_DOCUMENT_PAGES,
                     "too many document pages")
            groups = []
            seen_groups = set()
            for item in manifest["groups"]:
                _require(set(item) == {"group_id", "split", "source_id", "weight",
                                       "first_block_id", "block_count",
                                       "content_tokens", "ntp_labels",
                                       "documents"}, "group entry is invalid")
                group_id = item["group_id"]
                _require(isinstance(group_id, str) and group_id,
                         "group ID is invalid")
                _require(group_id not in seen_groups, "duplicate group ID")
                seen_groups.add(group_id)
                _require(item["source_id"] in sources, "group source is unknown")
                _require(item["split"] in SPLITS, "group split is invalid")
                _int(item["first_block_id"], "group first block", 0)
                _int(item["block_count"], "group block count", 0)
                _int(item["documents"], "group documents", 0)
                _float(item["weight"], "group weight")
                groups.append(dict(item))
            _require(len(groups) <= MAX_GROUPS, "too many groups")
            groups.sort(key=lambda item: (SPLIT_ORDER[item["split"]],
                                          item["first_block_id"]))
            by_split = manifest["counts"]["by_split"]
            expected_start = 0
            for split in SPLITS:
                split_groups = [group for group in groups if group["split"] == split]
                _require(sum(group["block_count"] for group in split_groups)
                         == by_split[split]["blocks"],
                         "group/split block counts disagree")
                for group in split_groups:
                    _require(group["first_block_id"] == expected_start,
                             "group block ranges are not contiguous")
                    expected_start += group["block_count"]
            _require(expected_start == manifest["counts"]["blocks"],
                     "group ranges do not cover the corpus")
            weights = manifest["sampling_weights"]
            _require(isinstance(weights, dict), "sampling weights are invalid")
            _require(set(weights) == seen_groups,
                     "sampling weights do not cover groups")
            for group_id, weight in weights.items():
                _float(weight, f"weight {group_id}")
            names = {Path(shard.path).name for shard in shards.values()}
            _require(len(names) == len(shards), "duplicate shard file name")
            _require(manifest["counts"]["documents"] <= MAX_DOCUMENTS,
                     "document count exceeds cap")
            return cls(root, manifest_sha, manifest, table, sources, shards,
                       block_pages, document_pages, groups, weights, root_fd,
                       expected)
        except BaseException:
            os.close(root_fd)
            raise

    def close(self):
        if not self._closed:
            os.close(self._root_fd)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # -- pinned file access --------------------------------------------------
    def _file(self, rel, max_bytes):
        _safe_rel(rel)
        expected = self._expected_files.get(rel)
        _require(expected is not None, "file is not registered")
        try:
            fd = os.open(rel, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self._root_fd)
        except OSError as exc:
            raise StreamError(f"cannot open regular file: {rel}") from exc
        try:
            stat = os.fstat(fd)
            _require((stat.st_dev, stat.st_ino, stat.st_size,
                      stat.st_mtime_ns) == expected,
                     "file identity changed after open")
            data = _read_fd(fd, max_bytes)
            _require(len(data) == stat.st_size, "file byte count changed")
            return data
        finally:
            os.close(fd)

    def _read_page(self, page, cache):
        hit = cache.get(page.path)
        if hit is not None:
            return hit[0]
        data = self._file(page.path, max(MIN_PAGE_READ_BYTES, page.bytes))
        _require(len(data) == page.bytes
                 and sha256_bytes(data) == page.sha256,
                 "page identity mismatch")
        rows = []
        for line in data.splitlines():
            _require(line, "page contains a blank line")
            try:
                value = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise StreamError("page line is invalid JSON") from exc
            _require(canonical(value) == line, "page line is not canonical")
            rows.append(value)
        _require(len(rows) == page.count, "page row count mismatch")
        cache.put(page.path, rows, len(data))
        return rows

    def _verify_shard(self, path):
        shard = self.shards.get(path)
        _require(shard is not None, "shard is not registered")
        expected = self._expected_files[path]
        cached = self._verified_shards.get(path)
        stat = _root_stat(self._root_fd, path)
        _require(stat == expected, "shard path identity changed")
        if cached is not None:
            _require(cached == stat, "shard changed after verification")
            return shard
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self._root_fd)
        except OSError as exc:
            raise StreamError("cannot open shard") from exc
        try:
            actual = os.fstat(fd)
            _require((actual.st_dev, actual.st_ino, actual.st_size,
                      actual.st_mtime_ns) == expected,
                     "shard identity changed")
            _require(_hash_fd(fd) == shard.sha256, "shard hash changed")
        finally:
            os.close(fd)
        self._verified_shards[path] = stat
        return shard

    def verify_all_shards(self):
        for path in self.shards:
            self._verify_shard(path)

    # -- block/document access ----------------------------------------------
    def block_count(self, split):
        _require(split in ("train", "validation"), "test split is not exposed")
        return self.manifest["counts"]["by_split"][split]["blocks"]

    def test_audit(self):
        rows = self.manifest["counts"]["by_split"]["test"]
        return {"test_blocks_audited": rows["blocks"],
                "test_valid_tokens": rows["valid_tokens"],
                "test_content_tokens": rows["content_tokens"],
                "test_blocks_exposed": False,
                "test_targets_exposed": False}

    def _block_page(self, block_id):
        _int(block_id, "block ID", 0)
        index = bisect.bisect_right(self._page_starts, block_id) - 1
        _require(index >= 0, "block ID is below the index")
        page = self.block_pages[index]
        _require(page.first <= block_id <= page.last, "block ID is not in a page")
        return page

    def _block_record(self, block_id):
        page = self._block_page(block_id)
        _require(page.split != "test", "test blocks are not exposed")
        rows = self._read_page(page, self._block_cache)
        offset = block_id - page.first
        _require(0 <= offset < len(rows), "block page offset is invalid")
        block = rows[offset]
        _require(block.get("block_id") == block_id, "block ID mismatch")
        _require(set(block) == {"block_id", "split", "source_id", "group_id",
                                "domain", "language", "domains", "languages",
                                "documents", "content_tokens", "valid_tokens",
                                "ntp_labels"}, "block schema is invalid")
        _require(block["split"] == page.split and block["split"] != "test",
                 "block split mismatch")
        _require(isinstance(block["documents"], list) and block["documents"],
                 "block has no documents")
        return block

    def _segment_tokens(self, ref):
        _require(set(ref) == {"segment_id", "ordinal", "shard", "offset",
                              "count", "content_sha256", "text_bytes",
                              "native_id", "domain", "language"},
                 "segment reference schema is invalid")
        shard = self._verify_shard(ref["shard"])
        _require(type(ref["offset"]) is int and type(ref["count"]) is int
                 and ref["count"] > 0 and ref["offset"] >= 0
                 and ref["offset"] + ref["count"] <= shard.tokens,
                 "segment reference is out of bounds")
        try:
            fd = os.open(ref["shard"], os.O_RDONLY | os.O_NOFOLLOW,
                         dir_fd=self._root_fd)
        except OSError as exc:
            raise StreamError("cannot open shard") from exc
        try:
            actual = os.fstat(fd)
            _require((actual.st_dev, actual.st_ino, actual.st_size,
                      actual.st_mtime_ns)
                     == self._expected_files[ref["shard"]],
                     "shard path identity changed")
            try:
                raw = os.pread(fd, ref["count"] * 2, ref["offset"] * 2)
            except OSError as exc:
                raise StreamError("shard read failed") from exc
        finally:
            os.close(fd)
        _require(len(raw) == ref["count"] * 2, "segment read is truncated")
        ids = list(struct.unpack("<" + "H" * ref["count"], raw))
        _require(all(8 <= token < VOCAB_SIZE for token in ids),
                 "segment contains an invalid token")
        content = b"".join(self.table[token] for token in ids)
        _require(sha256_bytes(content) == ref["content_sha256"],
                 "segment content hash mismatch")
        _require(len(content) == ref["text_bytes"],
                 "segment content byte count mismatch")
        return ids, content

    @staticmethod
    def _labels(tokens):
        length = len(tokens)
        labels1 = [IGNORE] * length
        labels2 = [IGNORE] * length
        for index in range(length):
            if index + 1 < length:
                labels1[index] = tokens[index + 1]
            if index + 2 < length:
                labels2[index] = tokens[index + 2]
        return labels1, labels2

    def _materialize_block(self, block):
        input_ids, document_ids, positions, valid = [], [], [], []
        control_mask, byte_lengths, byte_offsets = [], [], []
        labels1, labels2 = [], []
        for document_index, ref in enumerate(block["documents"]):
            content_ids, _ = self._segment_tokens(ref)
            tokens = [BOS] + content_ids + [EOS]
            start = len(input_ids)
            input_ids.extend(tokens)
            document_ids.extend([ref["ordinal"]] * len(tokens))
            positions.extend(range(len(tokens)))
            valid.extend([True] * len(tokens))
            control_mask.extend([True] + [False] * len(content_ids) + [True])
            byte_lengths.extend([0] + [len(self.table[token])
                                       for token in content_ids] + [0])
            offset = 0
            offsets = [0]
            for token in content_ids:
                offset += len(self.table[token])
                offsets.append(offset)
            byte_offsets.extend([0] + offsets[:-1] + [offset])
            one, two = self._labels(tokens)
            labels1.extend(one)
            labels2.extend(two)
        _require(len(input_ids) <= SEQUENCE_LENGTH, "block exceeds sequence length")
        pad = SEQUENCE_LENGTH - len(input_ids)
        input_ids.extend([PAD] * pad)
        document_ids.extend([-1] * pad)
        positions.extend([0] * pad)
        valid.extend([False] * pad)
        control_mask.extend([True] * pad)
        byte_lengths.extend([0] * pad)
        byte_offsets.extend([-1] * pad)
        labels1.extend([IGNORE] * pad)
        labels2.extend([IGNORE] * pad)
        block_result = {"input_ids": input_ids, "document_ids": document_ids,
                        "position_ids": positions, "valid": valid,
                        "control_mask": control_mask,
                        "token_byte_lengths": byte_lengths,
                        "token_byte_offsets": byte_offsets,
                        "labels": {1: labels1, 2: labels2},
                        "block_id": block["block_id"], "split": block["split"],
                        "source_id": block["source_id"],
                        "group_id": block["group_id"], "domain": block["domain"],
                        "language": block["language"],
                        "domains": block["domains"],
                        "languages": block["languages"],
                        "content_tokens": block["content_tokens"],
                        "valid_tokens": block["valid_tokens"],
                        "ntp_labels": block["ntp_labels"],
                        "documents": block["documents"]}
        validate_block(block_result, SEQUENCE_LENGTH, VOCAB_SIZE,
                       self.table, block)
        return block_result

    def read_block(self, block_id):
        return self._materialize_block(self._block_record(block_id))

    def iter_blocks(self, split):
        _require(split in ("train", "validation"), "test split is not exposed")
        for page in self.block_pages:
            if page.split != split:
                continue
            rows = self._read_page(page, self._block_cache)
            for row in rows:
                yield self._materialize_block(row)

    def iter_segments(self, split):
        _require(split in ("train", "validation"), "test segments are not exposed")
        for page in self.document_pages:
            if page.split != split:
                continue
            for row in self._read_page(page, self._document_cache):
                yield row

    def iter_documents(self, split):
        current = None
        for row in self.iter_segments(split):
            if current is None or row["doc_id"] != current["doc_id"]:
                if current is not None:
                    yield current
                current = {"doc_id": row["doc_id"],
                           "family_id": row["family_id"],
                           "source_id": row["source_id"],
                           "group_id": row["group_id"], "split": row["split"],
                           "segments": []}
            current["segments"].append(row)
        if current is not None:
            yield current

    def group(self, group_id):
        for item in self.groups:
            if item["group_id"] == group_id:
                return item
        raise StreamError("unknown group")

    def integrity(self):
        """Streaming integrity: hashes every file without retaining file rows."""
        aggregate = hashlib.sha256()
        files = 0
        total_bytes = 0
        for name in ("manifest.json", "sources.json", "token-bytes.json"):
            data = self._file(name, MAX_TABLE_BYTES if name == "token-bytes.json"
                              else MAX_MANIFEST_BYTES)
            aggregate.update(canonical({"path": name, "sha256": sha256_bytes(data),
                                        "bytes": len(data)}))
            files += 1
            total_bytes += len(data)
        for page in list(self.block_pages) + list(self.document_pages):
            data = self._file(page.path, max(MIN_PAGE_READ_BYTES, page.bytes))
            _require(sha256_bytes(data) == page.sha256,
                     "page hash changed during integrity")
            aggregate.update(canonical({"path": page.path,
                                        "sha256": page.sha256,
                                        "bytes": len(data)}))
            files += 1
            total_bytes += len(data)
        for shard in self.shards.values():
            self._verify_shard(shard.path)
            aggregate.update(canonical({"path": shard.path,
                                        "sha256": shard.sha256,
                                        "bytes": shard.bytes}))
            files += 1
            total_bytes += shard.bytes
        return {"manifest_sha256": self.manifest_sha256,
                "files": files, "bytes": total_bytes,
                "aggregate_sha256": aggregate.hexdigest(),
                "page_cache": {"block": self._block_cache.stats(),
                               "document": self._document_cache.stats()},
                "test_blocks_exposed": False}

    def memory_accounting(self, batch_size):
        _int(batch_size, "batch_size", 1, 1024)
        return {"index_pages": len(self.block_pages) + len(self.document_pages),
                "block_page_rows_max": max((page.count for page in self.block_pages),
                                           default=0),
                "document_page_rows_max": max((page.count for page in self.document_pages),
                                              default=0),
                "block_page_bytes_max": max((page.bytes for page in self.block_pages),
                                            default=0),
                "token_shards": len(self.shards),
                "token_shard_bytes_max": max((shard.bytes
                                              for shard in self.shards.values()),
                                             default=0),
                "batch_sequence_elements": batch_size * SEQUENCE_LENGTH,
                "page_cache": {"block": self._block_cache.stats(),
                               "document": self._document_cache.stats()},
                "full_corpus_materialized": False}

    def schedule(self, split, batch_size, seed):
        return Schedule(self, split, batch_size, seed)


MIN_PAGE_READ_BYTES = 4096


def _root_stat(root_fd, rel):
    _safe_rel(rel)
    try:
        stat = os.stat(rel, dir_fd=root_fd, follow_symlinks=False)
    except OSError as exc:
        raise StreamError(f"missing stream file: {rel}") from exc
    _require(stat_module.S_ISREG(stat.st_mode), f"not a regular file: {rel}")
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _read_root_file(root_fd, rel, max_bytes):
    expected = _root_stat(root_fd, rel)
    try:
        fd = os.open(rel, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root_fd)
    except OSError as exc:
        raise StreamError(f"cannot open regular file: {rel}") from exc
    try:
        _require(os.fstat(fd).st_ino == expected[1], "file identity changed")
        data = _read_fd(fd, max_bytes)
        _require(len(data) == expected[2], "file byte count changed")
        return data
    finally:
        os.close(fd)


def validate_block(block, sequence, vocab, table, ref=None):
    _require(isinstance(block, dict), "block is not an object")
    _require(sequence == SEQUENCE_LENGTH and vocab == VOCAB_SIZE,
             "block dimensions mismatch")
    for key in ("input_ids", "document_ids", "position_ids", "valid",
                "control_mask", "token_byte_lengths", "token_byte_offsets"):
        _require(isinstance(block[key], list) and len(block[key]) == sequence,
                 f"block {key} length is invalid")
    for value in block["valid"] + block["control_mask"]:
        _require(type(value) is bool, "block masks must be bool")
    for key in ("input_ids", "document_ids", "position_ids",
                "token_byte_lengths", "token_byte_offsets"):
        _require(all(type(value) is int for value in block[key]),
                 f"block {key} must be integers")
    valid = block["valid"]
    valid_n = sum(valid)
    _require(valid_n >= 3 and valid == [True] * valid_n + [False] * (sequence - valid_n),
             "valid mask is not a true prefix")
    for index in range(valid_n, sequence):
        _require(block["input_ids"][index] == PAD
                 and block["document_ids"][index] == -1
                 and block["position_ids"][index] == 0
                 and block["control_mask"][index] is True
                 and block["token_byte_lengths"][index] == 0
                 and block["token_byte_offsets"][index] == -1,
                 "padding metadata is inconsistent")
    _require(set(block["labels"]) == {1, 2}, "block labels schema is invalid")
    for key in (1, 2):
        _require(isinstance(block["labels"][key], list)
                 and len(block["labels"][key]) == sequence
                 and all(type(value) is int for value in block["labels"][key]),
                 "block labels are invalid")
    start = 0
    while start < valid_n:
        end = start + 1
        while end < valid_n and block["document_ids"][end] == block["document_ids"][start]:
            end += 1
        _require(end - start >= 3, "document run is too short")
        _require(block["input_ids"][start] == BOS
                 and block["input_ids"][end - 1] == EOS,
                 "document run lacks BOS/EOS")
        _require(block["control_mask"][start] is True
                 and block["control_mask"][end - 1] is True,
                 "BOS/EOS control mask is invalid")
        _require(block["position_ids"][start:end] == list(range(end - start)),
                 "document positions are not contiguous")
        for index in range(start + 1, end - 1):
            _require(8 <= block["input_ids"][index] < vocab,
                     "content token ID is invalid")
            _require(block["control_mask"][index] is False,
                     "content token is marked control")
            _require(block["token_byte_lengths"][index]
                     == len(table[block["input_ids"][index]]),
                     "content byte length is invalid")
        for key, offset in ((1, 1), (2, 2)):
            for index in range(start, end):
                expected = (block["input_ids"][index + offset]
                            if index + offset < end else IGNORE)
                _require(block["labels"][key][index] == expected,
                         "label crosses a document or padding boundary")
        start = end
    for key in (1, 2):
        _require(all(value == IGNORE for value in block["labels"][key][valid_n:]),
                 "padding labels must be IGNORE")
    if ref is not None:
        _require(block["content_tokens"] == sum(item["count"]
                                                for item in ref["documents"]),
                 "block content count mismatch")
        _require(block["valid_tokens"] == valid_n, "block valid count mismatch")
        _require(block["ntp_labels"] == sum(item["count"] + 1
                                            for item in ref["documents"]),
                 "block NTP label count mismatch")


class Schedule:
    """Deterministic weighted without-replacement schedule with full cursors."""

    def __init__(self, dataset, split, batch_size, seed):
        _require(split in ("train", "validation"), "test split is not exposed")
        _int(batch_size, "batch_size", 1, 1024)
        _int(seed, "seed", 0)
        self.dataset = dataset
        self.split = split
        self.batch_size = batch_size
        self.seed = seed
        self.groups = [group for group in dataset.groups if group["split"] == split]
        _require(self.groups, "split has no groups")
        self.total_blocks = sum(group["block_count"] for group in self.groups)
        _require(self.total_blocks > 0, "split has no blocks")
        self.batches_per_epoch = math.ceil(self.total_blocks / batch_size)
        self.weights = {group["group_id"]: dataset.weights[group["group_id"]]
                        for group in self.groups}
        self.weight_sum = sum(self.weights.values())
        self.weights_sha256 = sha256_bytes(canonical(self.weights))

    @staticmethod
    def _coprime(value, modulus):
        value = value % modulus
        if value == 0:
            value = 1
        while math.gcd(value, modulus) != 1:
            value += 1
        return value

    def _group_permutation(self, group, epoch):
        count = group["block_count"]
        _require(count > 0, "empty group")
        digest = hashlib.sha256(
            f"{self.seed}:{epoch}:{group['group_id']}:perm".encode()).digest()
        step = self._coprime(int.from_bytes(digest[:8], "big"), count)
        offset = int.from_bytes(digest[8:16], "big") % count
        return step, offset

    def epoch_order(self, epoch):
        _int(epoch, "epoch", 0)
        cursors = {}
        drawn = {}
        for group in self.groups:
            step, offset = self._group_permutation(group, epoch)
            cursors[group["group_id"]] = (group, step, offset, 0)
            drawn[group["group_id"]] = 0
        total = 0
        while total < self.total_blocks:
            best = None
            best_score = None
            for group in self.groups:
                group_id = group["group_id"]
                if drawn[group_id] >= group["block_count"]:
                    continue
                score = (self.weights[group_id] / self.weight_sum) * (total + 1) \
                    - drawn[group_id]
                if best is None or score > best_score or (
                        score == best_score and group_id < best["group_id"]):
                    best = group
                    best_score = score
            _require(best is not None, "weighted schedule exhausted early")
            group_id = best["group_id"]
            group, step, offset, index = cursors[group_id]
            position = (step * index + offset) % group["block_count"]
            block_id = group["first_block_id"] + position
            cursors[group_id] = (group, step, offset, index + 1)
            drawn[group_id] += 1
            total += 1
            yield {"block_id": block_id, "epoch": epoch,
                   "group_id": group_id, "group_draw": drawn[group_id],
                   "repeat": epoch + 1}

    def batch_with_meta(self, step):
        _int(step, "step", 0)
        epoch, index = divmod(step, self.batches_per_epoch)
        start = index * self.batch_size
        result = []
        for position, item in enumerate(self.epoch_order(epoch)):
            if position < start:
                continue
            result.append(item)
            if len(result) == self.batch_size:
                break
        _require(len(result) == self.batch_size,
                 "batch is incomplete at the end of an epoch")
        return result

    def batch(self, step):
        meta = self.batch_with_meta(step)
        blocks = [self.dataset.read_block(item["block_id"]) for item in meta]
        return [item["block_id"] for item in meta], blocks, meta

    def cursor(self, step):
        _int(step, "step", 0)
        epoch, index = divmod(step, self.batches_per_epoch)
        drawn = {group["group_id"]: 0 for group in self.groups}
        last = None
        for position, item in enumerate(self.epoch_order(epoch)):
            if position >= index * self.batch_size:
                break
            drawn[item["group_id"]] += 1
            last = item["block_id"]
        next_block = None
        for position, item in enumerate(self.epoch_order(epoch)):
            if position == index * self.batch_size:
                next_block = item["block_id"]
                break
        _require(next_block is not None, "cursor points past the epoch")
        return {"schema": "splot-pretraining-cursor-v2", "version": 1,
                "epoch": epoch, "batch_index": index,
                "blocks_consumed": index * self.batch_size,
                "next_block_id": next_block, "last_block_id": last,
                "drawn": {key: drawn[key] for key in sorted(drawn)}}

    def state(self, step, order_sha256=None):
        epoch, index = divmod(step, self.batches_per_epoch)
        return {"schema": "splot-pretraining-schedule-v2",
                "version": SCHEDULE_VERSION, "split": self.split,
                "seed": self.seed, "batch_size": self.batch_size,
                "step": step, "epoch": epoch, "batch_index": index,
                "batch_count": self.batches_per_epoch,
                "block_count": self.total_blocks,
                "weights_sha256": self.weights_sha256,
                "cursor": self.cursor(step),
                "order_sha256": order_sha256}

    def validate_resume(self, state, step):
        _require(isinstance(state, dict), "resume state is invalid")
        expected = self.state(step, state.get("order_sha256")
                              if isinstance(state, dict) else None)
        for key in ("schema", "version", "split", "seed", "batch_size",
                    "block_count", "batch_count", "weights_sha256", "cursor"):
            _require(state.get(key) == expected[key],
                     f"resume identity mismatch: {key}")
        _require(state.get("step") == step, "resume step mismatch")

    def target_order_sha256(self, steps, start_step=0):
        _int(steps, "steps", 0)
        _int(start_step, "start_step", 0)
        digest = hashlib.sha256()
        for step in range(start_step, start_step + steps):
            _, blocks, _ = self.batch(step)
            for block in blocks:
                digest.update(canonical(block["labels"][1]))
        return digest.hexdigest()


def checkpoint_identity(dataset, schedule, *, phase, backend, dispatch,
                        precision, config_sha256, objective, optimizer,
                        order_sha256, order_count, history_sha256,
                        history_count, rng_sha256, step):
    """Full v3 checkpoint identity; every field is recomputed on resume."""
    _require(phase in ("train", "validation", "qualification"), "phase is invalid")
    _require(backend in ("cpu", "cuda"), "backend is invalid")
    _require(dispatch in ("reference", "dense", "grouped"), "dispatch is invalid")
    _require(precision == "fp32", "only fp32 checkpoint identity is supported")
    _hex64(config_sha256, "config SHA")
    _hex64(order_sha256, "order SHA")
    _hex64(history_sha256, "history SHA")
    _hex64(rng_sha256, "RNG SHA")
    _require(isinstance(objective, str) and objective, "objective is invalid")
    _require(isinstance(optimizer, dict) and optimizer, "optimizer is invalid")
    identity = {
        "schema": "splot-pretraining-checkpoint-v3", "version": 1,
        "manifest_sha256": dataset.manifest_sha256,
        "tokenizer_artifact_sha256": dataset.manifest["tokenizer_artifact_sha256"],
        "tokenizer_sha256": dataset.manifest["tokenizer_sha256"],
        "sources_sha256": dataset.manifest["sources_sha256"],
        "corpus_id": dataset.manifest["corpus_id"],
        "config_sha256": config_sha256, "objective": objective,
        "optimizer": optimizer,
        "seed": schedule.seed, "batch_size": schedule.batch_size,
        "split": schedule.split, "phase": phase, "backend": backend,
        "dispatch": dispatch, "precision": precision,
        "schedule_version": SCHEDULE_VERSION,
        "weights_sha256": schedule.weights_sha256,
        "block_count": schedule.total_blocks,
        "batches_per_epoch": schedule.batches_per_epoch,
        "step": _int(step, "step", 0),
        "order_sha256": order_sha256, "order_count": _int(order_count,
                                                          "order_count", 0),
        "history_sha256": history_sha256,
        "history_count": _int(history_count, "history_count", 0),
        "rng_sha256": rng_sha256,
        "schedule_cursor": schedule.cursor(step),
    }
    identity["identity_sha256"] = sha256_bytes(canonical(identity))
    return identity


def _v2_iter_segments(dataset, split):
    """Read v2 document rows for any split, including isolated test pages."""
    _require(split in SPLITS, "split is invalid")
    for page in dataset.document_pages:
        if page.split != split:
            continue
        _, rows = dataset._read_page(page, dataset._document_page_cache)
        for row in rows:
            yield row


def _v2_blocks(dataset, split):
    """Materialize v2 blocks for any split without using the test guard."""
    for page in dataset.block_pages:
        if page.split != split:
            continue
        _, rows = dataset._read_page(page, dataset._block_page_cache)
        for row in rows:
            yield dataset._materialize_block(row)


def _v2_segment_ref(row):
    return {"segment_id": row["segment_id"], "ordinal": row["ordinal"],
            "shard": row["shard"], "offset": row["token_offset"],
            "count": row["token_count"],
            "content_sha256": row["content_sha256"],
            "text_bytes": row["text_bytes"]}


def _v2_records(dataset, split):
    current = None
    for row in _v2_iter_segments(dataset, split):
        if current is None or row["doc_id"] != current["doc_id"]:
            if current is not None:
                yield current
            current = {"schema": DOC_SCHEMA, "doc_id": row["doc_id"],
                       "family_id": row["family_id"],
                       "source_id": row["source_id"],
                       "group_id": row["group_id"], "split": row["split"],
                       "items": []}
        ids, content = dataset._segment_tokens(_v2_segment_ref(row))
        _require(sha256_bytes(content) == row["content_sha256"],
                 "v2 segment changed during migration")
        current["items"].append({"segment_id": row["segment_id"],
                                 "native_id": row["native_id"],
                                 "domain": row["domain"],
                                 "language": row["language"],
                                 "token_ids": ids,
                                 "content_sha256": row["content_sha256"],
                                 "text_bytes": row["text_bytes"]})
    if current is not None:
        yield current


def migrate_v2(v2_root, v2_manifest_sha, out_dir, *, corpus_id,
               near_dedup=True):
    """Build a strict v3 stream from an existing verified v2 T0050 dataset."""
    import pretraining_stream as v2

    dataset = v2.V2Dataset.open(Path(v2_root), v2_manifest_sha)
    dataset.verify_all_shards()
    allowed = {}
    for group in dataset.groups:
        source = allowed.setdefault(group["source_id"],
                                    {"domains": set(), "languages": set()})
        source["domains"].add(group["domain"])
        source["languages"].add(group["language"])
    source_rows = json.loads((Path(v2_root) / "sources.json").read_text())["sources"]
    sources = []
    for row in source_rows:
        entry = dict(row)
        entry.pop("domain", None)
        entry.pop("language", None)
        entry["allowed_domains"] = sorted(allowed[row["source_id"]]["domains"])
        entry["allowed_languages"] = sorted(allowed[row["source_id"]]["languages"])
        sources.append(entry)

    def records():
        for split in SPLITS:
            yield from _v2_records(dataset, split)

    result = build_stream(records(), out_dir, corpus_id=corpus_id,
                          sources=sources,
                          sampling_weights=dataset.weights,
                          token_table=dataset.table,
                          tokenizer_artifact_sha256=dataset.manifest[
                              "tokenizer_artifact_sha256"],
                          tokenizer_sha256=dataset.manifest["tokenizer_sha256"],
                          near_dedup=near_dedup)
    if hasattr(dataset, "close"):
        dataset.close()
    result["v2_manifest_sha256"] = v2_manifest_sha
    return result


def _content_order(dataset, split):
    hasher = hashlib.sha256()
    tokens = 0
    segments = 0
    is_v3 = dataset.manifest.get("format") == FORMAT
    rows = dataset.iter_segments(split) if is_v3 else _v2_iter_segments(dataset, split)
    for row in rows:
        ref = ({"segment_id": row["segment_id"], "ordinal": row["ordinal"],
                "shard": row["shard"], "offset": row["token_offset"],
                "count": row["token_count"], "content_sha256": row["content_sha256"],
                "text_bytes": row["text_bytes"], "native_id": row["native_id"],
                "domain": row["domain"], "language": row["language"]}
               if is_v3 else _v2_segment_ref(row))
        ids, content = dataset._segment_tokens(ref)
        hasher.update(struct.pack("<" + "H" * len(ids), *ids))
        tokens += len(ids)
        segments += 1
    return {"sha256": hasher.hexdigest(), "content_tokens": tokens,
            "segments": segments}


def compare_v2_v3(v2_root, v2_manifest_sha, v3_dataset):
    """Exact content/label/byte-order parity for train and validation."""
    import pretraining_stream as v2

    old = v2.V2Dataset.open(Path(v2_root), v2_manifest_sha)
    old.verify_all_shards()
    report = {"splits": {}, "block_packing": {}, "test": {}}
    for split in ("train", "validation"):
        left = list(_v2_blocks(old, split))
        right = list(v3_dataset.iter_blocks(split))
        equal = len(left) == len(right)
        first_difference = None
        for index, (a, b) in enumerate(zip(left, right)):
            same = (a["input_ids"] == b["input_ids"]
                    and a["labels"] == b["labels"]
                    and a["document_ids"] == b["document_ids"]
                    and a["position_ids"] == b["position_ids"]
                    and a["valid"] == b["valid"]
                    and a["control_mask"] == b["control_mask"]
                    and a["token_byte_lengths"] == b["token_byte_lengths"]
                    and a["token_byte_offsets"] == b["token_byte_offsets"])
            if not same:
                equal = False
                first_difference = index
                break
        old_content = _content_order(old, split)
        new_content = _content_order(v3_dataset, split)
        old_counts = old.manifest["counts"]["by_split"][split]
        new_counts = v3_dataset.manifest["counts"]["by_split"][split]
        report["splits"][split] = {
            "v2_blocks": len(left), "v3_blocks": len(right),
            "blocks_identical": equal,
            "first_block_difference": first_difference,
            "v2_content_order": old_content, "v3_content_order": new_content,
            "content_order_equal": old_content["sha256"] == new_content["sha256"],
            "v2_counts": old_counts, "v3_counts": new_counts,
            "counts_equal": all(old_counts[key] == new_counts[key]
                                for key in ("blocks", "valid_tokens",
                                            "content_tokens", "ntp_labels",
                                            "content_target_bytes")),
        }
        report["block_packing"][split] = {
            "v2_first_ids": [block["block_id"] for block in left[:3]],
            "v3_first_ids": [block["block_id"] for block in right[:3]],
        }
    for split in ("test",):
        old_counts = old.manifest["counts"]["by_split"][split]
        new_counts = v3_dataset.manifest["counts"]["by_split"][split]
        report["test"][split] = {
            "v2_counts": old_counts, "v3_counts": new_counts,
            "counts_equal": all(old_counts[key] == new_counts[key]
                                for key in ("blocks", "valid_tokens",
                                            "content_tokens", "ntp_labels",
                                            "content_target_bytes")),
            "test_blocks_exposed": False,
        }
    old_train = old.manifest["counts"]["by_split"]["train"]
    new_train = v3_dataset.manifest["counts"]["by_split"]["train"]
    report["train_only"] = {
        "v2_by_language": old.manifest["counts"]["by_language"],
        "v3_by_language": v3_dataset.manifest["counts"]["by_language"],
        "v2_train_content_bytes": old_train["content_target_bytes"],
        "v3_train_content_bytes": new_train["content_target_bytes"],
    }
    if hasattr(old, "close"):
        old.close()
    return report
