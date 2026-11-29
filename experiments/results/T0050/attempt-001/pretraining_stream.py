"""Bounded binary pretraining-stream-v2 reader/writer.

The format stores document token streams in little-endian uint16 binary shards,
with canonical paged block/document indexes. Training reads one page and one
batch at a time; the complete corpus is never materialized. Test blocks can be
audited but are never returned.

This module is independent of the pilot-v1 code. It does not import or modify
the Apple/MPS acquisition path or the model architecture.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

FORMAT = "splot-pretraining-stream-v2"
VERSION = 1
SEQUENCE_LENGTH = 512
VOCAB_SIZE = 16384
TOKEN_DTYPE = "uint16"
MAX_SEGMENT_TOKENS = 510
MAX_RECORD_BYTES = 4 * 1024 * 1024
MAX_SHARD_BYTES = 256 * 1024 * 1024
MAX_PAGE_BYTES = 4 * 1024 * 1024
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
SCHEDULE_VERSION = 1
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


def sha256_file(path, chunk=1 << 20) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _read_regular(path, label, max_bytes):
    path = Path(path)
    _require(not path.is_symlink() and path.is_file(), f"{label} must be a regular file")
    size = path.stat().st_size
    _require(size <= max_bytes, f"{label} exceeds its byte bound")
    data = path.read_bytes()
    _require(len(data) <= max_bytes, f"{label} exceeds its byte bound")
    return data


def _read_json(path, label, max_bytes):
    data = _read_regular(path, label, max_bytes)
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StreamError(f"{label} is invalid JSON") from exc
    _require(canonical(value) == data, f"{label} is not canonical")
    return value, data


def _safe_rel(name):
    _require(isinstance(name, str) and name and not name.startswith("/"),
             "unsafe relative path")
    parts = name.split("/")
    _require(all(part not in ("", ".", "..") for part in parts), "unsafe path")
    _require("\\" not in name and "\x00" not in name, "unsafe path")
    return name


def _int(value, name, minimum=0, maximum=None):
    _require(type(value) is int and value >= minimum, f"{name} must be int >= {minimum}")
    if maximum is not None:
        _require(value <= maximum, f"{name} exceeds {maximum}")
    return value


def _float(value, name):
    _require(type(value) in (int, float) and math.isfinite(value) and value > 0,
             f"{name} must be finite and positive")
    return float(value)


def _hex64(value, name):
    _require(isinstance(value, str) and len(value) == 64
             and all(c in "0123456789abcdef" for c in value),
             f"{name} must be 64 lowercase hex characters")
    return value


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


def token_table_from_artifact(path):
    """Read the token-bytes table produced with the v1 or v2 tokenizer schema."""
    value, _ = _read_json(path, "token-bytes.json", 8 * 1024 * 1024)
    actual = value.get("actual_vocab_size", value.get("vocab_size"))
    _require(actual == VOCAB_SIZE and value.get("version") == 1,
             "token table schema is invalid")
    table = _token_table(value.get("token_bytes"))
    for index, name in SPECIAL_IDS.items():
        _require(table[index] in (b"", name.encode("ascii")),
                 "special token bytes are invalid")
    return table, value


def _record_segments(record, tokenizer, table):
    text = record.get("text")
    segments = record.get("segments")
    if segments is None:
        _require(isinstance(text, str) and text, "record requires text or segments")
        raw = text.encode("utf-8")
        _require(len(raw) <= MAX_RECORD_BYTES, "document exceeds the record cap")
        try:
            ids = tokenizer.encode(text, add_special_tokens=False).ids
        except Exception as exc:
            raise StreamError("tokenizer failed on a document") from exc
        _require(all(type(token) is int and 8 <= token < VOCAB_SIZE for token in ids),
                 "tokenizer produced an invalid content token")
        segments = []
        for start in range(0, len(ids), MAX_SEGMENT_TOKENS):
            chunk = list(ids[start:start + MAX_SEGMENT_TOKENS])
            content = b"".join(table[token] for token in chunk)
            segments.append({"token_ids": chunk,
                             "content_sha256": sha256_bytes(content),
                             "text_bytes": len(content)})
    _require(isinstance(segments, list) and segments, "record segments are empty")
    result = []
    total_bytes = 0
    all_content = bytearray()
    for index, segment in enumerate(segments):
        _require(isinstance(segment, dict), "segment schema is invalid")
        ids = segment.get("token_ids")
        _require(isinstance(ids, list) and 1 <= len(ids) <= MAX_SEGMENT_TOKENS,
                 "segment token count is invalid")
        _require(all(type(token) is int and 8 <= token < VOCAB_SIZE for token in ids),
                 "segment has an invalid content token")
        content = b"".join(table[token] for token in ids)
        expected_sha = segment.get("content_sha256")
        if expected_sha is not None:
            _require(expected_sha == sha256_bytes(content),
                     "segment content hash mismatch")
        expected_bytes = segment.get("text_bytes")
        if expected_bytes is not None:
            _require(type(expected_bytes) is int and expected_bytes == len(content),
                     "segment byte count mismatch")
        segment_id = segment.get("segment_id")
        if segment_id is None:
            segment_id = sha256_bytes((record["doc_id"] + ":" + str(index)).encode())
        _require(isinstance(segment_id, str) and segment_id, "segment ID is invalid")
        result.append({"segment_id": segment_id, "token_ids": list(ids),
                       "content_sha256": sha256_bytes(content),
                       "text_bytes": len(content), "segment_index": index})
        total_bytes += len(content)
        all_content.extend(content)
    _require(total_bytes <= MAX_RECORD_BYTES, "document content exceeds the record cap")
    if text is not None:
        raw = text.encode("utf-8")
        _require(bytes(all_content) == raw, "token bytes do not reconstruct document text")
    return result, bytes(all_content)


def build_stream(records: Iterable[dict], tokenizer, token_table, out_dir, *,
                 corpus_id, sources, sampling_weights,
                 tokenizer_artifact_sha256, tokenizer_sha256=None,
                 block_page_size=DEFAULT_BLOCK_PAGE,
                 document_page_size=DEFAULT_DOCUMENT_PAGE,
                 max_shard_bytes=MAX_SHARD_BYTES,
                 max_page_bytes=MAX_PAGE_BYTES):
    """Build a deterministic v2 stream from splot-doc-v1 records.

    Records must arrive sorted by (split order, group_id, doc_id). Each record
    carries either UTF-8 text or explicit tokenized segments. Blocks pack whole
    segments and never split a segment.
    """
    out_dir = Path(out_dir)
    _require(out_dir.parent.is_dir() and not out_dir.parent.is_symlink(),
             "output parent must be a real directory")
    _require(not out_dir.exists(), "output path already exists")
    _int(block_page_size, "block_page_size", 1, 65536)
    _int(document_page_size, "document_page_size", 1, 65536)
    _int(max_shard_bytes, "max_shard_bytes", 1 << 16, MAX_SHARD_BYTES)
    _int(max_page_bytes, "max_page_bytes", 1 << 12, MAX_PAGE_BYTES)
    table = _token_table(token_table)
    for index, name in SPECIAL_IDS.items():
        _require(table[index] in (b"", name.encode("ascii")),
                 "special token bytes are invalid")
    _require(isinstance(corpus_id, str) and corpus_id, "corpus_id is invalid")
    _hex64(tokenizer_artifact_sha256, "tokenizer_artifact_sha256")
    if tokenizer_sha256 is not None:
        _hex64(tokenizer_sha256, "tokenizer_sha256")
    _require(isinstance(sources, list) and sources, "sources are empty")
    source_by_id = {}
    for source in sources:
        _require(isinstance(source, dict), "source record is invalid")
        source_id = source.get("source_id")
        _require(isinstance(source_id, str) and source_id, "source ID is invalid")
        _require(source_id not in source_by_id, "duplicate source ID")
        _require(source.get("domain") in DOMAINS, "source domain is invalid")
        _require(source.get("language") in LANGUAGES, "source language is invalid")
        source_by_id[source_id] = source
    weights = {}
    for group_id, weight in sampling_weights.items():
        _require(isinstance(group_id, str) and group_id, "group ID is invalid")
        weights[group_id] = _float(weight, f"weight {group_id}")
    sources_bytes = canonical({"schema": "splot-pretraining-sources-v2",
                               "version": 1, "sources": sources})
    table_value = {"schema": "splot-token-bytes-v1", "version": 1,
                   "vocab_size": VOCAB_SIZE,
                   "special_ids": {name: index for index, name in SPECIAL_IDS.items()},
                   "token_bytes": [value.hex() for value in table]}
    table_bytes = canonical(table_value)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging-",
                                    dir=out_dir.parent))
    try:
        (staging / "token-bytes.json").write_bytes(table_bytes)
        (staging / "sources.json").write_bytes(sources_bytes)
        (staging / "blocks").mkdir()
        (staging / "documents").mkdir()
        all_shards = []
        shard_state = {}
        shard_counts = {split: 0 for split in SPLITS}
        block_pages = []
        document_pages = []
        counts = {split: {"blocks": 0, "valid_tokens": 0, "content_tokens": 0,
                          "ntp_labels": 0, "content_target_bytes": 0}
                  for split in SPLITS}
        by_domain, by_language, by_source = {}, {}, {}
        groups = {}
        block_count = 0
        segment_count = 0
        seen_docs, seen_segments = set(), set()
        order_key = None
        current_group = None
        current_block = None
        block_page = None
        document_page = None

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
            offset = state["tokens"] - len(ids)
            return state["meta"]["path"], offset

        def flush_block_page():
            nonlocal block_page
            if block_page is None:
                return
            block_page["handle"].flush()
            os.fsync(block_page["handle"].fileno())
            block_page["handle"].close()
            data = (staging / block_page["path"]).read_bytes()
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
            for table_value, key in ((by_domain, block["domain"]),
                                     (by_language, block["language"]),
                                     (by_source, block["source_id"])):
                table_value[key]["blocks"] += 1
            block_count += 1
            if block_page["count"] >= block_page_size or block_page["bytes"] >= max_page_bytes:
                flush_block_page()
            current_block = None

        for record in records:
            _require(isinstance(record, dict), "document record is invalid")
            doc_id = _hex64(record.get("doc_id"), "doc_id")
            _require(doc_id not in seen_docs, "duplicate document ID")
            seen_docs.add(doc_id)
            source_id = record.get("source_id")
            group_id = record.get("group_id")
            family_id = record.get("family_id", doc_id)
            split = record.get("split")
            domain = record.get("domain")
            language = record.get("language")
            _require(source_id in source_by_id, "document source is unknown")
            source = source_by_id[source_id]
            _require(isinstance(group_id, str) and group_id, "group ID is invalid")
            _require(split in SPLITS, "document split is invalid")
            _require(domain == source["domain"] and language == source["language"],
                     "document metadata disagrees with source")
            _require(isinstance(family_id, str) and family_id, "family ID is invalid")
            record_key = (SPLIT_ORDER[split], group_id, doc_id)
            if order_key is not None:
                _require(record_key >= order_key,
                         "records must be sorted by split, group and document")
            order_key = record_key
            segments, content = _record_segments(record, tokenizer, table)
            content_sha = sha256_bytes(content)
            if record.get("content_sha256") is not None:
                _require(record["content_sha256"] == content_sha,
                         "document content hash mismatch")
            if record.get("text_bytes") is not None:
                _require(record["text_bytes"] == len(content),
                         "document byte count mismatch")
            _require(group_id in weights, "group sampling weight is missing")
            if group_id not in groups:
                groups[group_id] = {"group_id": group_id, "split": split,
                                    "source_id": source_id, "domain": domain,
                                    "language": language,
                                    "weight": weights[group_id],
                                    "first_block_id": None, "block_count": 0,
                                    "content_tokens": 0, "ntp_labels": 0}
            group = groups[group_id]
            _require(group["split"] == split and group["source_id"] == source_id
                     and group["domain"] == domain and group["language"] == language,
                     "group metadata is inconsistent")
            if current_group is not None and current_group != group_id:
                flush_block()
            current_group = group_id
            for segment in segments:
                _require(segment["segment_id"] not in seen_segments,
                         "duplicate segment ID")
                seen_segments.add(segment["segment_id"])
                ids = segment["token_ids"]
                content_bytes = b"".join(table[token] for token in ids)
                _require(sha256_bytes(content_bytes) == segment["content_sha256"],
                         "segment content changed before writing")
                shard_path, offset = write_tokens(split, ids)
                ordinal = segment_count
                segment_count += 1
                segment_ref = {"segment_id": segment["segment_id"],
                               "ordinal": ordinal, "shard": shard_path,
                               "offset": offset, "count": len(ids),
                               "content_sha256": segment["content_sha256"],
                               "text_bytes": len(content_bytes)}
                row = {"schema": "splot-segment-v1",
                       "segment_id": segment["segment_id"], "ordinal": ordinal,
                       "doc_id": doc_id, "family_id": family_id,
                       "native_id": record.get("native_id"),
                       "source_id": source_id, "group_id": group_id,
                       "split": split, "domain": domain,
                       "language": language,
                       "segment_index": segment["segment_index"],
                       "shard": shard_path, "token_offset": offset,
                       "token_count": len(ids),
                       "content_sha256": segment["content_sha256"],
                       "text_bytes": len(content_bytes)}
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
                    used = current_block["content_tokens"] + 2 * len(current_block["documents"])
                    if used + len(ids) + 2 > SEQUENCE_LENGTH:
                        flush_block()
                if current_block is None:
                    current_block = {"split": split, "source_id": source_id,
                                     "group_id": group_id, "domain": domain,
                                     "language": language, "documents": [],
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
                entity["content_target_bytes"] += len(content_bytes)
                group["content_tokens"] += len(ids)
                group["ntp_labels"] += len(ids) + 1
                for table_value, key in ((by_domain, domain), (by_language, language),
                                         (by_source, source_id)):
                    item = table_value.setdefault(key, {"blocks": 0,
                                                        "content_tokens": 0,
                                                        "ntp_labels": 0,
                                                        "content_target_bytes": 0})
                    item["content_tokens"] += len(ids)
                    item["ntp_labels"] += len(ids) + 1
                    item["content_target_bytes"] += len(content_bytes)
        flush_block()
        flush_block_page()
        flush_document_page()
        for split in SPLITS:
            close_shard(split)
        ordered_groups = sorted(groups.values(),
                                key=lambda item: (SPLIT_ORDER[item["split"]],
                                                  item["group_id"]))
        _require(sum(group["block_count"] for group in ordered_groups) == block_count,
                 "group block counts do not cover the corpus")
        manifest = {
            "format": FORMAT, "version": VERSION, "corpus_id": corpus_id,
            "sequence_length": SEQUENCE_LENGTH, "vocab_size": VOCAB_SIZE,
            "token_dtype": TOKEN_DTYPE,
            "tokenizer_artifact_sha256": tokenizer_artifact_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "token_bytes_sha256": sha256_bytes(table_bytes),
            "token_bytes_bytes": len(table_bytes),
            "sources_sha256": sha256_bytes(sources_bytes),
            "sources_bytes": len(sources_bytes),
            "shards": sorted(all_shards, key=lambda item: (item["split"], item["path"])),
            "block_pages": block_pages,
            "document_pages": document_pages,
            "groups": ordered_groups,
            "sampling_weights": {key: weights[key] for key in sorted(weights)},
            "counts": {
                "blocks": block_count,
                "valid_tokens": sum(counts[s]["valid_tokens"] for s in SPLITS),
                "content_tokens": sum(counts[s]["content_tokens"] for s in SPLITS),
                "ntp_labels": sum(counts[s]["ntp_labels"] for s in SPLITS),
                "content_target_bytes": sum(counts[s]["content_target_bytes"] for s in SPLITS),
                "documents": len(seen_docs), "segments": segment_count,
                "by_split": counts, "by_domain": by_domain,
                "by_language": by_language, "by_source": by_source,
                "by_group": {group["group_id"]: {
                    "split": group["split"], "blocks": group["block_count"],
                    "content_tokens": group["content_tokens"],
                    "ntp_labels": group["ntp_labels"]} for group in ordered_groups},
            },
            "test_blocks_exposed": False,
            "test_targets_exposed": False,
            "label_semantics": LABEL_SEMANTICS,
            "schedule_version": SCHEDULE_VERSION,
        }
        manifest_bytes = canonical(manifest)
        (staging / "manifest.json").write_bytes(manifest_bytes)
        manifest_sha = sha256_bytes(manifest_bytes)
        dataset = V2Dataset.open(staging, manifest_sha)
        dataset.verify_all_shards()
        os.replace(staging, out_dir)
        dataset = V2Dataset.open(out_dir, manifest_sha)
        return {"manifest_sha256": manifest_sha, "manifest": manifest,
                "counts": manifest["counts"], "dataset": dataset}
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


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


class V2Dataset:
    """Verified reader with paged indexes and lazy, one-page block access."""

    def __init__(self, root, manifest_sha, manifest, table, sources,
                 shards, block_pages, document_pages, groups, weights,
                 block_page_size_actual):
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
        self._block_page_cache = {}
        self._document_page_cache = {}
        self._verified_shards = set()
        self._page_starts = [page.first for page in block_pages]

    @classmethod
    def open(cls, root, manifest_sha):
        root = Path(root)
        _require(root.is_dir() and not root.is_symlink(), "dataset root is invalid")
        manifest, manifest_bytes = _read_json(root / "manifest.json",
                                               "manifest.json", 8 * 1024 * 1024)
        _require(sha256_bytes(manifest_bytes) == manifest_sha,
                 "manifest SHA mismatch")
        required = {"format", "version", "corpus_id", "sequence_length",
                    "vocab_size", "token_dtype", "tokenizer_artifact_sha256",
                    "tokenizer_sha256", "token_bytes_sha256", "token_bytes_bytes",
                    "sources_sha256", "sources_bytes", "shards", "block_pages",
                    "document_pages", "groups", "sampling_weights", "counts",
                    "test_blocks_exposed", "test_targets_exposed",
                    "label_semantics", "schedule_version"}
        _require(set(manifest) == required, "manifest fields are invalid")
        _require(manifest["format"] == FORMAT and manifest["version"] == VERSION,
                 "unsupported stream format/version")
        _require(manifest["sequence_length"] == SEQUENCE_LENGTH
                 and manifest["vocab_size"] == VOCAB_SIZE
                 and manifest["token_dtype"] == TOKEN_DTYPE,
                 "stream dimensions or token dtype mismatch")
        _require(manifest["label_semantics"] == LABEL_SEMANTICS,
                 "label semantics mismatch")
        _require(manifest["test_blocks_exposed"] is False
                 and manifest["test_targets_exposed"] is False,
                 "test exposure flag is invalid")
        _hex64(manifest["tokenizer_artifact_sha256"], "tokenizer artifact SHA")
        if manifest["tokenizer_sha256"] is not None:
            _hex64(manifest["tokenizer_sha256"], "tokenizer SHA")
        table_raw = _read_regular(root / "token-bytes.json", "token-bytes.json",
                                  8 * 1024 * 1024)
        _require(len(table_raw) == manifest["token_bytes_bytes"]
                 and sha256_bytes(table_raw) == manifest["token_bytes_sha256"],
                 "token table identity mismatch")
        table_value = json.loads(table_raw.decode("utf-8"))
        _require(table_value.get("schema") == "splot-token-bytes-v1"
                 and table_value.get("version") == 1
                 and table_value.get("vocab_size") == VOCAB_SIZE,
                 "token table schema is invalid")
        table = _token_table(table_value.get("token_bytes"))
        for index, name in SPECIAL_IDS.items():
            _require(table[index] in (b"", name.encode("ascii")),
                     "special token bytes are invalid")
        sources_raw = _read_regular(root / "sources.json", "sources.json",
                                    8 * 1024 * 1024)
        _require(len(sources_raw) == manifest["sources_bytes"]
                 and sha256_bytes(sources_raw) == manifest["sources_sha256"],
                 "source registry identity mismatch")
        sources_value = json.loads(sources_raw.decode("utf-8"))
        _require(sources_value.get("schema") == "splot-pretraining-sources-v2"
                 and sources_value.get("version") == 1, "source registry schema is invalid")
        sources = sources_value["sources"]
        _require(isinstance(sources, list) and sources, "source registry is empty")
        source_by_id = {source["source_id"]: source for source in sources}
        _require(len(source_by_id) == len(sources), "duplicate source ID")
        shards = {}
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
            page = Page(item["path"], item["sha256"], item["bytes"], item["count"],
                        item["first_block_id"], item["last_block_id"], item["split"])
            _require(page.count > 0, "empty block page")
            _require(page.last == page.first + page.count - 1,
                     "block page range is inconsistent")
            block_pages.append(page)
        block_pages.sort(key=lambda page: page.first)
        for previous, current in zip(block_pages, block_pages[1:]):
            _require(previous.last < current.first, "block pages overlap")
        document_pages = []
        for item in manifest["document_pages"]:
            _require(set(item) == {"path", "sha256", "bytes", "count",
                                   "first_segment", "last_segment", "split"},
                     "document page entry is invalid")
            _safe_rel(item["path"])
            _require(item["split"] in SPLITS, "document page split is invalid")
            _int(item["bytes"], "document page bytes", 0)
            _int(item["count"], "document page count", 0)
            document_pages.append(Page(item["path"], item["sha256"], item["bytes"],
                                       item["count"], item["first_segment"],
                                       item["last_segment"], item["split"]))
        groups = []
        seen_groups = set()
        for item in manifest["groups"]:
            _require(set(item) == {"group_id", "split", "source_id", "domain",
                                   "language", "weight", "first_block_id",
                                   "block_count", "content_tokens", "ntp_labels"},
                     "group entry is invalid")
            group_id = item["group_id"]
            _require(isinstance(group_id, str) and group_id, "group ID is invalid")
            _require(group_id not in seen_groups, "duplicate group ID")
            seen_groups.add(group_id)
            _require(item["source_id"] in source_by_id, "group source is unknown")
            _require(item["split"] in SPLITS, "group split is invalid")
            _require(item["domain"] == source_by_id[item["source_id"]]["domain"]
                     and item["language"] == source_by_id[item["source_id"]]["language"],
                     "group metadata disagrees with source")
            _int(item["first_block_id"], "group first block", 0)
            _int(item["block_count"], "group block count", 0)
            _float(item["weight"], "group weight")
            groups.append(dict(item))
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
        _require(set(weights) == seen_groups, "sampling weights do not cover groups")
        for group_id, weight in weights.items():
            _float(weight, f"weight {group_id}")
        names = {Path(shard.path).name for shard in shards.values()}
        _require(len(names) == len(shards), "duplicate shard file name")
        return cls(root, manifest_sha, manifest, table, source_by_id, shards,
                   block_pages, document_pages, groups, weights,
                   len(block_pages))

    # -- verified file access -------------------------------------------------
    def _verify_shard(self, path):
        shard = self.shards.get(path)
        _require(shard is not None, "shard is not registered")
        if path in self._verified_shards:
            return shard
        file = self.root / _safe_rel(path)
        _require(not file.is_symlink() and file.is_file(), "shard is not a regular file")
        _require(file.stat().st_size == shard.bytes, "shard byte count changed")
        _require(sha256_file(file) == shard.sha256, "shard hash changed")
        self._verified_shards.add(path)
        return shard

    def verify_all_shards(self):
        for path in self.shards:
            self._verify_shard(path)

    def _read_page(self, page, cache):
        if page.path in cache:
            return cache[page.path]
        data = _read_regular(self.root / _safe_rel(page.path), page.path,
                             8 * 1024 * 1024)
        _require(len(data) == page.bytes and sha256_bytes(data) == page.sha256,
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
        cache[page.path] = (data, rows)
        return cache[page.path]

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
        _, rows = self._read_page(page, self._block_page_cache)
        offset = block_id - page.first
        _require(0 <= offset < len(rows), "block page offset is invalid")
        block = rows[offset]
        _require(block.get("block_id") == block_id, "block ID mismatch")
        _require(set(block) == {"block_id", "split", "source_id", "group_id",
                                "domain", "language", "documents",
                                "content_tokens", "valid_tokens", "ntp_labels"},
                 "block schema is invalid")
        _require(block["split"] == page.split and block["split"] != "test",
                 "block split mismatch")
        _require(isinstance(block["documents"], list) and block["documents"],
                 "block has no documents")
        return block

    def _segment_tokens(self, ref):
        _require(set(ref) == {"segment_id", "ordinal", "shard", "offset",
                              "count", "content_sha256", "text_bytes"},
                 "segment reference schema is invalid")
        shard = self._verify_shard(ref["shard"])
        _require(type(ref["offset"]) is int and type(ref["count"]) is int
                 and ref["count"] > 0
                 and ref["offset"] >= 0
                 and ref["offset"] + ref["count"] <= shard.tokens,
                 "segment reference is out of bounds")
        file = self.root / _safe_rel(shard.path)
        with file.open("rb") as handle:
            handle.seek(ref["offset"] * 2)
            raw = handle.read(ref["count"] * 2)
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
            byte_lengths.extend([0] + [len(self.table[token]) for token in content_ids] + [0])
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
            _, rows = self._read_page(page, self._block_page_cache)
            for row in rows:
                yield self._materialize_block(row)

    def iter_segments(self, split):
        _require(split in ("train", "validation"), "test segments are not exposed")
        for page in self.document_pages:
            if page.split != split:
                continue
            _, rows = self._read_page(page, self._document_page_cache)
            for row in rows:
                yield row

    def group(self, group_id):
        for item in self.groups:
            if item["group_id"] == group_id:
                return item
        raise StreamError("unknown group")

    def integrity(self):
        files = {}
        for name in ("manifest.json", "token-bytes.json", "sources.json"):
            path = self.root / name
            files[name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        for page in list(self.block_pages) + list(self.document_pages):
            path = self.root / page.path
            files[page.path] = {"sha256": sha256_file(path),
                                "bytes": path.stat().st_size}
        for shard in self.shards.values():
            path = self.root / shard.path
            files[shard.path] = {"sha256": sha256_file(path),
                                 "bytes": path.stat().st_size}
        aggregate = sha256_bytes(canonical(files))
        return {"manifest_sha256": self.manifest_sha256,
                "files": files, "aggregate_sha256": aggregate,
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
                "token_shard_bytes_max": max((shard.bytes for shard in self.shards.values()),
                                             default=0),
                "batch_sequence_elements": batch_size * SEQUENCE_LENGTH,
                "full_corpus_materialized": False}

    def schedule(self, split, batch_size, seed):
        return Schedule(self, split, batch_size, seed)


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
        _require(block["content_tokens"] == sum(item["count"] for item in ref["documents"]),
                 "block content count mismatch")
        _require(block["valid_tokens"] == valid_n, "block valid count mismatch")
        _require(block["ntp_labels"] == sum(
            item["count"] + 1 for item in ref["documents"]),
            "block NTP label count mismatch")


class Schedule:
    """Deterministic weighted without-replacement schedule.

    Groups are interleaved by weighted deficit. Within each group the block
    order is an epoch-specific affine permutation over its contiguous block
    range, so no full-corpus order list is materialized. Every block appears
    exactly once per epoch; repeat index is the epoch number.
    """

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
        wanted = self.batch_size
        result = []
        for position, item in enumerate(self.epoch_order(epoch)):
            if position < start:
                continue
            result.append(item)
            if len(result) == wanted:
                break
        _require(len(result) == wanted, "batch is incomplete at the end of an epoch")
        return result

    def batch(self, step):
        meta = self.batch_with_meta(step)
        blocks = [self.dataset.read_block(item["block_id"]) for item in meta]
        return [item["block_id"] for item in meta], blocks, meta

    def state(self, step, order_sha256=None):
        epoch, index = divmod(step, self.batches_per_epoch)
        return {"schema": "splot-pretraining-schedule-v1",
                "version": SCHEDULE_VERSION, "split": self.split,
                "seed": self.seed, "batch_size": self.batch_size,
                "step": step, "epoch": epoch, "batch_index": index,
                "batch_count": self.batches_per_epoch,
                "block_count": self.total_blocks,
                "weights_sha256": self.weights_sha256,
                "order_sha256": order_sha256}

    def validate_resume(self, state, step):
        _require(isinstance(state, dict), "resume state is invalid")
        expected = self.state(step, state.get("order_sha256") if isinstance(state, dict) else None)
        for key in ("schema", "version", "split", "seed", "batch_size",
                    "block_count", "batch_count", "weights_sha256"):
            _require(state.get(key) == expected[key], f"resume identity mismatch: {key}")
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
                        precision, order_sha256, step):
    _require(phase in ("train", "validation", "qualification"), "phase is invalid")
    _require(backend in ("cpu", "cuda"), "backend is invalid")
    _require(isinstance(dispatch, bool), "dispatch flag is invalid")
    _require(precision == "fp32", "only fp32 checkpoint identity is supported")
    _hex64(order_sha256, "order SHA")
    identity = {
        "schema": "splot-pretraining-checkpoint-v2", "version": 1,
        "manifest_sha256": dataset.manifest_sha256,
        "tokenizer_artifact_sha256": dataset.manifest["tokenizer_artifact_sha256"],
        "token_bytes_sha256": dataset.manifest["token_bytes_sha256"],
        "sources_sha256": dataset.manifest["sources_sha256"],
        "corpus_id": dataset.manifest["corpus_id"],
        "seed": schedule.seed, "batch_size": schedule.batch_size,
        "split": schedule.split, "phase": phase, "backend": backend,
        "dispatch": dispatch, "precision": precision,
        "schedule_version": SCHEDULE_VERSION,
        "weights_sha256": schedule.weights_sha256,
        "block_count": schedule.total_blocks,
        "batches_per_epoch": schedule.batches_per_epoch,
        "step": _int(step, "step", 0),
        "order_sha256": order_sha256,
    }
    identity["identity_sha256"] = sha256_bytes(canonical(identity))
    return identity
