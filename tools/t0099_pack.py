#!/usr/bin/env python3
"""T0099 actual-tokenizer corpus, lossless sliding-window packer and schedule.

The packer removes the T0097 8,192-token document cap.  Every source token is
covered by exactly one target position per stage traversal; a window carries at
most two read-only lookahead tokens so the last NTP/A2 labels of a non-final
window are exact without duplicating a target in the next window.  Positions
restart at 0 in each window (declared ``sliding_local_positions_v1``) and the
true source offset is recorded in the window manifest for accounting and
evaluation; document identity never crosses a window.

The schedule is frozen before training: stage lengths, targets, seeds, document
order digests, actual window counts and actual content-token counts are all
recorded and hashed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0099_tokenizer as tk  # noqa: E402

PAD = 0
BOS = 1
EOS = 2
IGNORE = -100
BUCKETS = (512, 1024, 2048, 4096)
POSITION_POLICY = "sliding_local_positions_v1"
LABEL_POLICY = "document_contiguous_exact_v1"
TOKEN_INDEX_SCHEMA = "splot-T0099-token-index-v1"
SCHEDULE_SCHEMA = "splot-T0099-schedule-v1"
STAGE_SCHEMA = "splot-T0099-stage-v1"


class PackError(RuntimeError):
    pass


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Tokenization of the frozen corpus


def tokenize_corpus(corpus_root: Path, artifact_path: Path, out_root: Path,
                    *, progress=None) -> dict:
    corpus_root, out_root = Path(corpus_root), Path(out_root)
    artifact, artifact_sha = tk.load_artifact(artifact_path)
    tokenizer = tk.ByteBPE(artifact)
    records = [json.loads(line) for line in
               (corpus_root / "documents-final.jsonl").read_text(
                   encoding="utf-8").splitlines() if line.strip()]
    records.sort(key=lambda record: record["doc_id"])
    manifest = read_json(corpus_root / "manifest.json")
    out_root.mkdir(parents=True, exist_ok=True)
    tokens_path = out_root / "tokens.u16"
    bytes_path = out_root / "bytes.u8"
    entries = []
    token_hasher = hashlib.sha256()
    byte_hasher = hashlib.sha256()
    offset = 0
    total_bytes = 0
    started = time.time()
    with tokens_path.open("wb") as tokens_handle, \
            bytes_path.open("wb") as bytes_handle:
        for index, record in enumerate(records):
            text = (corpus_root / record["path"]).read_text(encoding="utf-8")
            ids, lengths = tokenizer.encode_with_lengths(text)
            tokens = np.asarray(ids, dtype=np.uint16)
            byte_lengths = np.asarray(lengths, dtype=np.uint8)
            if len(tokens) != len(byte_lengths):
                raise PackError("token/byte length count mismatch")
            if int(byte_lengths.sum()) != record["bytes_utf8"]:
                raise PackError("byte total mismatch")
            token_bytes = tokens.tobytes()
            byte_bytes = byte_lengths.tobytes()
            tokens_handle.write(token_bytes)
            bytes_handle.write(byte_bytes)
            token_hasher.update(token_bytes)
            byte_hasher.update(byte_bytes)
            entries.append({
                "doc_id": record["doc_id"],
                "offset": offset,
                "tokens": len(tokens),
                "bytes": int(byte_lengths.sum()),
                "language": record["language"],
                "domain": record["domain"],
                "source": record["source"],
                "split": record["split"],
                "family": record["family"],
                "split_family": record.get("split_family", record["family"]),
                "sha256": hashlib.sha256(token_bytes).hexdigest(),
            })
            offset += len(tokens)
            total_bytes += int(byte_lengths.sum())
            if progress is not None and (index % 100 == 0
                                         or index == len(records) - 1):
                progress({"documents": index + 1, "tokens": offset,
                          "elapsed_s": round(time.time() - started, 1)})
    index = {
        "schema": TOKEN_INDEX_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer_artifact_sha256": artifact_sha,
        "corpus_manifest_sha256": sha_file(corpus_root / "manifest.json"),
        "tokens_u16_sha256": token_hasher.hexdigest(),
        "bytes_u8_sha256": byte_hasher.hexdigest(),
        "documents": len(entries),
        "tokens": offset,
        "bytes": total_bytes,
        "bytes_per_token": total_bytes / offset if offset else None,
        "entries": entries,
    }
    write_json(out_root / "token-index.json", index)
    return index


class TokenStore:
    """Read-only memmapped token/byte store with document lookup."""

    def __init__(self, root: Path):
        root = Path(root)
        self.index = read_json(root / "token-index.json")
        self.tokens = np.memmap(root / "tokens.u16", dtype=np.uint16,
                                mode="r")
        self.bytes = np.memmap(root / "bytes.u8", dtype=np.uint8, mode="r")
        self.entries = {entry["doc_id"]: entry
                        for entry in self.index["entries"]}
        if int(self.tokens.shape[0]) != self.index["tokens"]:
            raise PackError("token store length mismatch")
        if int(self.bytes.shape[0]) != self.index["tokens"]:
            raise PackError("byte store length mismatch")

    def doc_tokens(self, doc_id):
        entry = self.entries[doc_id]
        return self.tokens[entry["offset"]:entry["offset"] + entry["tokens"]]

    def doc_bytes(self, doc_id):
        entry = self.entries[doc_id]
        return self.bytes[entry["offset"]:entry["offset"] + entry["tokens"]]


# ---------------------------------------------------------------------------
# Lossless sliding windows


@dataclass(frozen=True)
class Window:
    stage_index: int
    window_index: int
    doc_id: str
    source_offset: int
    source_length: int
    target_tokens: int
    input_length: int
    final: bool
    first: bool
    content_tokens: int
    ntp_labels: int
    a2_labels: int
    content_bytes: int
    input_ids: np.ndarray
    position_ids: np.ndarray
    document_ids: np.ndarray
    labels1: np.ndarray
    labels2: np.ndarray
    token_byte_lengths: np.ndarray

    def block(self, pad_to=None) -> dict:
        length = self.input_length if pad_to is None else max(
            self.input_length, int(pad_to))
        pad = length - self.input_length
        ids = np.concatenate([self.input_ids,
                              np.full(pad, PAD, dtype=np.int64)])
        positions = np.concatenate([self.position_ids,
                                    np.zeros(pad, dtype=np.int64)])
        docs = np.concatenate([self.document_ids,
                               np.full(pad, -1, dtype=np.int64)])
        valid = np.concatenate([np.ones(self.input_length, dtype=bool),
                                np.zeros(pad, dtype=bool)])
        labels1 = np.concatenate([self.labels1,
                                  np.full(pad, IGNORE, dtype=np.int64)])
        labels2 = np.concatenate([self.labels2,
                                  np.full(pad, IGNORE, dtype=np.int64)])
        return {"input_ids": ids, "position_ids": positions,
                "document_ids": docs, "valid": valid,
                "labels1": labels1, "labels2": labels2,
                "padding": pad}


def window_target_sizes(length: int, n: int):
    """Non-overlapping target spans, exactly ``length`` except the tail."""
    if n <= length:
        return [n]
    sizes = []
    start = 0
    while start < n:
        size = min(length, n - start)
        sizes.append(size)
        start += size
    return sizes


def build_window(tokens, byte_lengths, *, stage_index, window_index, doc_id,
                 source_offset, target_tokens, length, source_length=None,
                 first=None):
    tokens = np.asarray(tokens, dtype=np.uint16)
    byte_lengths = np.asarray(byte_lengths, dtype=np.uint8)
    n = len(tokens) if source_length is None else int(source_length)
    end = source_offset + target_tokens
    if not 0 <= source_offset < end <= n:
        raise PackError("invalid target span")
    if target_tokens > length:
        raise PackError("target exceeds stage length")
    final = end == n
    first = (source_offset == 0) if first is None else bool(first)
    look_end = min(n, end + 2)
    body = tokens[source_offset:look_end]
    tail = [EOS] if final else []
    input_ids = np.concatenate([np.asarray([BOS], dtype=np.int64),
                                body.astype(np.int64),
                                np.asarray(tail, dtype=np.int64)])
    input_length = len(input_ids)
    position_ids = np.arange(input_length, dtype=np.int64)
    document_ids = np.full(input_length, int(window_index), dtype=np.int64)
    labels1 = np.full(input_length, IGNORE, dtype=np.int64)
    labels2 = np.full(input_length, IGNORE, dtype=np.int64)
    if first:
        labels1[0] = int(tokens[source_offset])
        if n >= 2:
            labels2[0] = int(tokens[1])
        elif final:
            labels2[0] = EOS
    for local in range(target_tokens):
        source_index = source_offset + local
        input_index = 1 + local
        if source_index + 1 < n:
            labels1[input_index] = int(tokens[source_index + 1])
        elif final:
            labels1[input_index] = EOS
        else:
            raise PackError("non-final window lacks a next label")
        if source_index + 2 < n:
            labels2[input_index] = int(tokens[source_index + 2])
        elif source_index + 2 == n:
            # The document EOS is a valid A2 target even when this window is
            # not the final window: the last token lives in the next window,
            # but the position that predicts EOS is this one and is unique.
            labels2[input_index] = EOS
    content_bytes = int(byte_lengths[source_offset:end].sum())
    return Window(
        stage_index=stage_index, window_index=window_index, doc_id=doc_id,
        source_offset=source_offset, source_length=n,
        target_tokens=target_tokens, input_length=input_length, final=final,
        first=first, content_tokens=target_tokens,
        ntp_labels=int(np.count_nonzero(labels1 != IGNORE)),
        a2_labels=int(np.count_nonzero(labels2 != IGNORE)), content_bytes=content_bytes,
        input_ids=input_ids, position_ids=position_ids,
        document_ids=document_ids, labels1=labels1, labels2=labels2,
        token_byte_lengths=np.concatenate([
            np.zeros(1, dtype=np.uint8),
            byte_lengths[source_offset:look_end].astype(np.uint8),
            np.zeros(len(tail), dtype=np.uint8)]))


def batch_tensors(windows, *, pad_to=None):
    import torch
    if not windows:
        raise PackError("empty batch")
    length = max(window.input_length for window in windows)
    if pad_to is not None:
        length = max(length, int(pad_to))
    blocks = [window.block(length) for window in windows]
    ids = np.stack([block["input_ids"] for block in blocks])
    positions = np.stack([block["position_ids"] for block in blocks])
    docs = np.stack([block["document_ids"] for block in blocks])
    valid = np.stack([block["valid"] for block in blocks])
    labels1 = np.stack([block["labels1"] for block in blocks])
    labels2 = np.stack([block["labels2"] for block in blocks])
    return {
        "inputs": (torch.from_numpy(ids.astype(np.int64)),
                   torch.from_numpy(docs.astype(np.int64)),
                   torch.from_numpy(positions.astype(np.int64)),
                   torch.from_numpy(valid.astype(bool))),
        "labels": {1: torch.from_numpy(labels1.astype(np.int64)),
                   2: torch.from_numpy(labels2.astype(np.int64))},
        "length": length,
        "windows": windows,
    }


# ---------------------------------------------------------------------------
# Independent scalar oracle


def oracle_window(tokens, byte_lengths, *, source_offset, target_tokens):
    """Independent scalar recomputation; no Window or numpy planner calls."""
    n = len(tokens)
    end = source_offset + target_tokens
    final = end == n
    first = source_offset == 0
    look_end = min(n, end + 2)
    sequence = [BOS] + [int(value) for value in tokens[source_offset:look_end]]
    if final:
        sequence.append(EOS)
    labels1, labels2 = [], []
    for position in range(len(sequence)):
        one = two = IGNORE
        if position == 0 and first:
            one = int(tokens[source_offset])
            if n >= 2:
                two = int(tokens[1])
            elif final:
                two = EOS
        elif position >= 1:
            source_index = source_offset + position - 1
            if source_index < end:
                if source_index + 1 < n:
                    one = int(tokens[source_index + 1])
                elif final:
                    one = EOS
                if source_index + 2 < n:
                    two = int(tokens[source_index + 2])
                elif source_index + 2 == n:
                    two = EOS
        labels1.append(one)
        labels2.append(two)
    return {
        "input_ids": sequence,
        "labels1": labels1,
        "labels2": labels2,
        "positions": list(range(len(sequence))),
        "ntp_labels": sum(value != IGNORE for value in labels1),
        "a2_labels": sum(value != IGNORE for value in labels2),
        "content_tokens": target_tokens,
        "content_bytes": int(sum(int(value)
                                 for value in byte_lengths[source_offset:end])),
        "final": final,
        "first": first,
    }


def compare_window(window: Window, tokens, byte_lengths) -> dict:
    oracle = oracle_window(tokens, byte_lengths,
                           source_offset=window.source_offset,
                           target_tokens=window.target_tokens)
    checks = {
        "input_ids": list(window.input_ids) == oracle["input_ids"],
        "labels1": list(window.labels1) == oracle["labels1"],
        "labels2": list(window.labels2) == oracle["labels2"],
        "positions": list(window.position_ids) == oracle["positions"],
        "ntp_labels": window.ntp_labels == oracle["ntp_labels"],
        "a2_labels": window.a2_labels == oracle["a2_labels"],
        "content_tokens": window.content_tokens == oracle["content_tokens"],
        "content_bytes": window.content_bytes == oracle["content_bytes"],
        "bounds": (window.source_offset >= 0
                   and window.source_offset + window.target_tokens
                   <= window.source_length),
        "lookahead": window.input_length <= window.target_tokens + 4,
        "document_boundary": bool((window.document_ids == window.window_index)
                                  .all()),
    }
    return {"checks": checks, "passed": all(checks.values()),
            "oracle": {key: oracle[key] for key in
                       ("ntp_labels", "a2_labels", "content_tokens",
                        "content_bytes", "final", "first")}}


# ---------------------------------------------------------------------------
# Deterministic document order and stage traversal


def document_order(index: dict, stage_seed: int, split="corpus"):
    entries = [entry for entry in index["entries"]
               if split is None or entry["split"] == split]
    return sorted(entries, key=lambda entry: hashlib.sha256(
        f"{stage_seed}:{entry['doc_id']}".encode()).hexdigest())


def iter_stage(store: TokenStore, index: dict, *, stage_index: int,
               length: int, seed: int, target_tokens: int,
               start_cursor=None, include_dev=False, progress=None):
    """Yield windows until the stage target is reached.

    ``start_cursor`` is ``{"doc_position", "offset", "window_index",
    "consumed_content_tokens"}``.  The traversal is deterministic; resuming
    skips whole windows and validates cumulative counts.
    """
    if length not in BUCKETS:
        raise PackError("unsupported stage length")
    entries = document_order(index, seed,
                             split=None if include_dev else "corpus")
    doc_position = int(start_cursor["doc_position"]) if start_cursor else 0
    offset = int(start_cursor["offset"]) if start_cursor else 0
    consumed = int(start_cursor["consumed_content_tokens"]) \
        if start_cursor else 0
    window_index = int(start_cursor["window_index"]) if start_cursor else 0
    started = time.time()
    while doc_position < len(entries) and consumed < target_tokens:
        entry = entries[doc_position]
        tokens = store.doc_tokens(entry["doc_id"])
        byte_lengths = store.doc_bytes(entry["doc_id"])
        if offset >= len(tokens):
            doc_position += 1
            offset = 0
            continue
        target = min(length, len(tokens) - offset,
                     target_tokens - consumed)
        window = build_window(
            tokens, byte_lengths, stage_index=stage_index,
            window_index=window_index, doc_id=entry["doc_id"],
            source_offset=offset, target_tokens=target, length=length,
            source_length=len(tokens))
        yield window
        consumed += target
        window_index += 1
        offset += target
        if offset >= len(tokens):
            doc_position += 1
            offset = 0
        if progress is not None and window_index % 50000 == 0:
            progress({"stage": stage_index, "window_index": window_index,
                      "consumed_content_tokens": consumed,
                      "elapsed_s": round(time.time() - started, 1)})


def stage_counts(store: TokenStore, index: dict, *, stage_index: int,
                 length: int, seed: int, target_tokens: int) -> dict:
    windows = 0
    consumed = 0
    ntp = 0
    a2 = 0
    content_bytes = 0
    docs = set()
    by_language = {}
    by_domain = {}
    partial = 0
    for window in iter_stage(store, index, stage_index=stage_index,
                             length=length, seed=seed,
                             target_tokens=target_tokens):
        windows += 1
        consumed += window.content_tokens
        ntp += window.ntp_labels
        a2 += window.a2_labels
        content_bytes += window.content_bytes
        docs.add(window.doc_id)
        entry = store.entries[window.doc_id]
        by_language[entry["language"]] = by_language.get(
            entry["language"], 0) + window.content_tokens
        by_domain[entry["domain"]] = by_domain.get(
            entry["domain"], 0) + window.content_tokens
        if window.target_tokens < length:
            partial += 1
    return {
        "stage_index": stage_index,
        "length": length,
        "seed": seed,
        "target_content_tokens": target_tokens,
        "content_tokens": consumed,
        "overshoot": consumed - target_tokens,
        "windows": windows,
        "documents_touched": len(docs),
        "ntp_labels": ntp,
        "a2_labels": a2,
        "content_bytes": content_bytes,
        "partial_windows": partial,
        "by_language": by_language,
        "by_domain": by_domain,
    }


def validate_cursor(store: TokenStore, index: dict, *, stage_index: int,
                    length: int, seed: int, target_tokens: int,
                    cursor: dict) -> dict:
    consumed = 0
    window_index = 0
    doc_position = 0
    offset = 0
    for window in iter_stage(store, index, stage_index=stage_index,
                             length=length, seed=seed,
                             target_tokens=target_tokens):
        if window_index == cursor["window_index"]:
            break
        consumed += window.content_tokens
        window_index += 1
        entry = store.entries[window.doc_id]
        offset = window.source_offset + window.target_tokens
        if offset >= entry["tokens"]:
            doc_position += 1
            offset = 0
    observed = {
        "window_index": window_index,
        "consumed_content_tokens": consumed,
        "doc_position": doc_position,
        "offset": offset,
    }
    checks = {key: observed[key] == cursor[key] for key in observed}
    checks["plan"] = (cursor.get("plan_sha256") is not None)
    expected = dict(observed)
    expected["plan_sha256"] = cursor.get("plan_sha256")
    expected["stage_index"] = stage_index
    checks["cursor_sha256"] = (
        cursor.get("cursor_sha256") == digest(expected))
    return {"checks": checks, "passed": all(checks.values()),
            "observed": observed, "cursor": cursor}


# ---------------------------------------------------------------------------
# Frozen schedule


DEFAULT_STAGES = (
    (512, 250_000_000, 1512),
    (1024, 250_000_000, 2512),
    (2048, 250_000_000, 3512),
    (4096, 250_000_000, 4512),
)


def freeze_schedule(token_root: Path, out_path: Path, *, stages=DEFAULT_STAGES,
                    include_dev=False, progress=None) -> dict:
    store = TokenStore(token_root)
    index = store.index
    rows = []
    started = time.time()
    for stage_index, (length, target, seed) in enumerate(stages):
        row = stage_counts(store, index, stage_index=stage_index,
                           length=length, seed=seed,
                           target_tokens=target)
        rows.append(row)
        if progress is not None:
            progress({"frozen_stage": stage_index, "length": length,
                      "content_tokens": row["content_tokens"],
                      "windows": row["windows"],
                      "elapsed_s": round(time.time() - started, 1)})
    identity = {
        "schema": SCHEDULE_SCHEMA,
        "position_policy": POSITION_POLICY,
        "label_policy": LABEL_POLICY,
        "tokenizer_artifact_sha256": index["tokenizer_artifact_sha256"],
        "corpus_manifest_sha256": index["corpus_manifest_sha256"],
        "tokens_u16_sha256": index["tokens_u16_sha256"],
        "bytes_u8_sha256": index["bytes_u8_sha256"],
        "include_dev": bool(include_dev),
        "stages": [{"stage_index": row["stage_index"],
                    "length": row["length"], "seed": row["seed"],
                    "target_content_tokens": row["target_content_tokens"],
                    "content_tokens": row["content_tokens"],
                    "windows": row["windows"],
                    "documents_touched": row["documents_touched"],
                    "ntp_labels": row["ntp_labels"],
                    "a2_labels": row["a2_labels"],
                    "content_bytes": row["content_bytes"]}
                   for row in rows],
    }
    schedule = dict(identity)
    schedule["identity"] = identity
    schedule["stages"] = rows
    schedule["plan_sha256"] = digest(identity)
    schedule["total_content_tokens"] = sum(row["content_tokens"]
                                           for row in rows)
    schedule["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime())
    write_json(out_path, schedule)
    return schedule


# ---------------------------------------------------------------------------
# Verification


def verify_packing(token_root: Path, schedule_path: Path, *,
                   samples_per_stage=32, progress=None) -> dict:
    store = TokenStore(token_root)
    index = store.index
    schedule = read_json(schedule_path)
    if "identity" not in schedule \
            or schedule["plan_sha256"] != digest(schedule["identity"]):
        raise PackError("schedule plan identity does not recompute")
    identity_rows = {int(row["stage_index"]): row
                     for row in schedule["identity"]["stages"]}
    for row in schedule["stages"]:
        identity_row = identity_rows.get(int(row["stage_index"]))
        if identity_row is None:
            raise PackError("schedule stage missing from identity")
        for key in ("length", "seed", "target_content_tokens",
                    "content_tokens", "windows", "documents_touched",
                    "ntp_labels", "a2_labels", "content_bytes"):
            if row[key] != identity_row[key]:
                raise PackError(f"schedule stage {key} differs from identity")
    if schedule["tokenizer_artifact_sha256"] \
            != index["tokenizer_artifact_sha256"]:
        raise PackError("schedule tokenizer does not match the token store")
    if schedule["corpus_manifest_sha256"] != index["corpus_manifest_sha256"]:
        raise PackError("schedule corpus does not match the token store")
    rows = []
    all_passed = True
    for stage in schedule["stages"]:
        stage_index = stage["stage_index"]
        length = stage["length"]
        seed = stage["seed"]
        target = stage["content_tokens"]
        # Sample windows spread over the stage traversal.
        wanted = set()
        if stage["windows"]:
            step = max(1, stage["windows"] // samples_per_stage)
            wanted = set(range(0, stage["windows"], step))
        checked = 0
        intervals = {}
        counts = {"content": 0, "ntp": 0, "a2": 0, "bytes": 0}
        for window_index, window in enumerate(iter_stage(
                store, index, stage_index=stage_index, length=length,
                seed=seed, target_tokens=target)):
            entry = store.entries[window.doc_id]
            tokens = store.doc_tokens(window.doc_id)
            byte_lengths = store.doc_bytes(window.doc_id)
            if window_index in wanted or checked < 2:
                detail = compare_window(window, tokens, byte_lengths)
                if not detail["passed"]:
                    all_passed = False
                    rows.append({"stage": stage_index,
                                 "window": window_index,
                                 "passed": False,
                                 "checks": detail["checks"]})
                checked += 1
            intervals.setdefault(window.doc_id, []).append(
                (window.source_offset,
                 window.source_offset + window.target_tokens))
            counts["content"] += window.content_tokens
            counts["ntp"] += window.ntp_labels
            counts["a2"] += window.a2_labels
            counts["bytes"] += window.content_bytes
        # No target overlap and contiguous coverage per document.
        overlap = False
        for doc_id, spans in intervals.items():
            spans.sort()
            cursor = 0
            for start, end in spans:
                if start != cursor:
                    overlap = True
                    break
                cursor = end
            if overlap:
                break
        exact = (counts["content"] == stage["content_tokens"]
                 and counts["ntp"] == stage["ntp_labels"]
                 and counts["a2"] == stage["a2_labels"]
                 and counts["bytes"] == stage["content_bytes"])
        all_passed = all_passed and not overlap and exact
        rows.append({"stage": stage_index, "length": length,
                     "windows_checked": checked, "oracles_passed": not overlap,
                     "counts_exact": exact, "no_target_overlap": not overlap,
                     "recount": counts})
    # Long-document no-truncation check: every document > 8192 tokens must
    # produce a complete non-overlapping cover at T512.
    long_docs = [entry for entry in index["entries"]
                 if entry["tokens"] > 8192 and entry["split"] == "corpus"]
    long_checks = 0
    for entry in long_docs[:10]:
        tokens = store.doc_tokens(entry["doc_id"])
        byte_lengths = store.doc_bytes(entry["doc_id"])
        start = 0
        for size in window_target_sizes(512, len(tokens)):
            if size > 512:
                break
            window = build_window(
                tokens, byte_lengths, stage_index=0, window_index=0,
                doc_id=entry["doc_id"], source_offset=start,
                target_tokens=size, length=512,
                source_length=len(tokens))
            detail = compare_window(window, tokens, byte_lengths)
            if not detail["passed"]:
                all_passed = False
                rows.append({"long_document": entry["doc_id"],
                             "offset": start, "passed": False})
            start += size
            long_checks += 1
        if start != len(tokens):
            all_passed = False
    report = {
        "schema": "splot-T0099-pack-verify-v1",
        "schedule_plan_sha256": schedule["plan_sha256"],
        "stages": rows,
        "long_documents_checked": long_checks,
        "all_passed": all_passed,
        "position_policy": POSITION_POLICY,
        "label_policy": LABEL_POLICY,
    }
    return report


def describe_tokens(token_root: Path, out_path: Path) -> dict:
    store = TokenStore(token_root)
    index = store.index
    by_split = {}
    by_language = {}
    by_domain = {}
    by_source = {}
    coverage = {"positions_beyond_512": 0, "positions_beyond_1024": 0,
                "positions_beyond_2048": 0, "positions_beyond_4096": 0,
                "documents_ge_8k": 0, "documents_ge_16k": 0}
    for entry in index["entries"]:
        for mapping, key in ((by_split, entry["split"]),
                             (by_language, entry["language"]),
                             (by_domain, entry["domain"]),
                             (by_source, entry["source"])):
            cell = mapping.setdefault(key, {"documents": 0, "tokens": 0,
                                            "bytes": 0})
            cell["documents"] += 1
            cell["tokens"] += entry["tokens"]
            cell["bytes"] += entry["bytes"]
        coverage["positions_beyond_512"] += max(0, entry["tokens"] - 512)
        coverage["positions_beyond_1024"] += max(0, entry["tokens"] - 1024)
        coverage["positions_beyond_2048"] += max(0, entry["tokens"] - 2048)
        coverage["positions_beyond_4096"] += max(0, entry["tokens"] - 4096)
        coverage["documents_ge_8k"] += 1 if entry["tokens"] >= 8192 else 0
        coverage["documents_ge_16k"] += 1 if entry["tokens"] >= 16384 else 0
    report = {
        "schema": "splot-T0099-token-description-v1",
        "tokenizer_artifact_sha256": index["tokenizer_artifact_sha256"],
        "corpus_manifest_sha256": index["corpus_manifest_sha256"],
        "documents": index["documents"],
        "tokens": index["tokens"],
        "bytes": index["bytes"],
        "bytes_per_token": index["bytes_per_token"],
        "by_split": by_split,
        "by_language": by_language,
        "by_domain": by_domain,
        "by_source": by_source,
        "coverage": coverage,
    }
    write_json(out_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tokenize = sub.add_parser("tokenize")
    tokenize.add_argument("--corpus", required=True)
    tokenize.add_argument("--artifact", required=True)
    tokenize.add_argument("--out", required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--tokens", required=True)
    freeze.add_argument("--out", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--tokens", required=True)
    verify.add_argument("--schedule", required=True)
    verify.add_argument("--out", required=True)
    describe = sub.add_parser("describe")
    describe.add_argument("--tokens", required=True)
    describe.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "tokenize":
        report = tokenize_corpus(
            Path(args.corpus), Path(args.artifact), Path(args.out),
            progress=lambda row: print(json.dumps(row), flush=True))
        print(json.dumps({key: report[key] for key in
                          ("documents", "tokens", "bytes",
                           "bytes_per_token", "tokenizer_artifact_sha256")},
                         indent=1))
    elif args.command == "freeze":
        report = freeze_schedule(
            Path(args.tokens), Path(args.out),
            progress=lambda row: print(json.dumps(row), flush=True))
        print(json.dumps({"plan_sha256": report["plan_sha256"],
                          "total_content_tokens":
                          report["total_content_tokens"],
                          "stages": report["stages"]}, indent=1))
    elif args.command == "verify":
        report = verify_packing(Path(args.tokens), Path(args.schedule))
        write_json(args.out, report)
        print(json.dumps({"all_passed": report["all_passed"],
                          "long_documents_checked":
                          report["long_documents_checked"]}, indent=1))
    else:
        report = describe_tokens(Path(args.tokens), Path(args.out))
        print(json.dumps({key: report[key] for key in
                          ("documents", "tokens", "bytes", "by_split",
                           "coverage")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
