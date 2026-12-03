"""T0087 attempt-003 independent original-to-segment lineage primitives.

The packed stream is reconstructed from raw shards; these helpers rebuild the
expected 510-token segment sequence from an original acquisition document with
the pinned tokenizer and byte table, and match a packed segment back to exactly
one original document, record and segment index.  Any zero, duplicate,
orphan, wrong-parent or split mismatch fails closed.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct

SEGMENT_TOKENS = 510
REVISION_RE = re.compile(
    r"^(sha256:[0-9a-f]{64}|archive-sha256:[0-9a-f]{64}|git:[0-9a-f]{40}|"
    r"tag:[0-9a-f]{40}|arxiv:[0-9]{4}\.[0-9]{4,5}v[0-9]+|doi:10\.[^\s]+)$")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def chunk_text(text, tokenizer, table, limit=SEGMENT_TOKENS):
    """Return (all_ids, chunks) with the same byte-lossless boundary rule."""
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids:
        return ids, []
    raw_all = b"".join(table[token] for token in ids)
    if raw_all != text.encode("utf-8"):
        raise ValueError("tokenization is not lossless against the byte table")
    chunks = []
    start = 0
    index = 0
    while start < len(ids):
        end = min(len(ids), start + limit)
        while True:
            chunk = ids[start:end]
            raw = b"".join(table[token] for token in chunk)
            try:
                decoded = raw.decode("utf-8")
                break
            except UnicodeDecodeError:
                if end - 1 <= start:
                    raise ValueError("single token is not valid UTF-8")
                end -= 1
        chunks.append({
            "segment_index": index,
            "token_start": start,
            "token_end": end,
            "token_ids": chunk,
            "text": decoded,
            "raw": raw,
            "content_sha256": sha(raw),
            "text_bytes": len(raw),
        })
        start = end
        index += 1
    return ids, chunks


def expected_segment_rows(doc, tokenizer, table, limit=SEGMENT_TOKENS):
    """Build the full expected row set for one original document."""
    ids, chunks = chunk_text(doc["text"], tokenizer, table, limit=limit)
    original_record_id = doc["provenance"]["record_id"]
    revision = doc["revision"]
    if not REVISION_RE.match(revision):
        revision = "sha256:" + sha(revision.encode("utf-8"))
    rows = []
    for chunk in chunks:
        record_id = f"{original_record_id}:s{chunk['segment_index']:05d}"
        identity = {
            "source_id": doc["source_id"],
            "source_revision": revision,
            "record_id": record_id,
            "parent_record_id": original_record_id,
            "derivation": doc["provenance"]["derivation"],
        }
        segment_doc_id = sha(json.dumps(
            identity, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        rows.append({
            "content_sha256": chunk["content_sha256"],
            "source_id": doc["source_id"],
            "split": doc["split"],
            "doc_id": doc["doc_id"],
            "segment_doc_id": segment_doc_id,
            "record_id": record_id,
            "segment_index": chunk["segment_index"],
            "token_start": chunk["token_start"],
            "token_end": chunk["token_end"],
            "token_ids": struct.pack(
                "<" + "H" * len(chunk["token_ids"]), *chunk["token_ids"]),
            "text_bytes": chunk["text_bytes"],
        })
    return ids, rows


def match_lineage(expected_rows, packed):
    """Match one packed segment to exactly one expected row.

    packed keys: content_sha256, record_id, source_id, split, doc_id,
    segment_index, text_bytes, token_ids (bytes, optional).
    Returns (row, None) or (None, reason).
    """
    by_content = [row for row in expected_rows
                  if row["content_sha256"] == packed["content_sha256"]]
    if not by_content:
        return None, "zero_match"
    exact = [row for row in by_content
             if row["record_id"] == packed.get("record_id")]
    if not exact:
        return None, "record_mismatch"
    if len(exact) > 1:
        return None, "duplicate_mapping"
    row = exact[0]
    if row["source_id"] != packed.get("source_id"):
        return None, "source_mismatch"
    if row["split"] != packed.get("split"):
        return None, "split_mismatch"
    if row["segment_doc_id"] != packed.get("doc_id"):
        return None, "wrong_parent"
    if row["segment_index"] != packed.get("segment_index"):
        return None, "segment_index_mismatch"
    if row["text_bytes"] != packed.get("text_bytes"):
        return None, "text_bytes_mismatch"
    # Token-ID sequences are not required to be identical: the bridge may
    # re-tokenize the same decoded text into a different valid sequence.  The
    # content SHA-256 (over the concatenated token bytes) is the content
    # identity, and it is checked before this match.
    return row, None
