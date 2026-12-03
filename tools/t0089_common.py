"""T0089 attempt-002 common contracts: independent stream, units and bootstrap.

This module is task-owned and deliberately independent of the attempt-001
evidence.  It reads the frozen v4 corpus directly from the manifest, block
pages, shards and token-byte table, reconstructs labels/masks/bytes from raw
tokens, and never opens sealed test text.  The only public numeric units are
nats/byte and bits/byte with the explicit conversion bits = nats / ln(2).
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import random
import statistics
import struct
from pathlib import Path

SEQUENCE_LENGTH = 512
PAD, BOS, EOS, UNK = 0, 1, 2, 3
IGNORE = -100
LN2 = math.log(2.0)
FORMAT = "splot-pretraining-stream-v4"
VERSION = 1
LABEL_SEMANTICS = (
    "offset1 and offset2 targets stay inside one document; "
    "BOS predicts first content token, final content predicts EOS, "
    "boundary/padding targets are -100; no cross-document labels")
REQUIRED_MANIFEST = {
    "format", "version", "corpus_id", "sequence_length", "vocab_size",
    "token_dtype", "tokenizer_artifact_sha256", "tokenizer_sha256",
    "token_bytes_sha256", "token_bytes_bytes", "registry_sha256",
    "registry_bytes", "sources_sha256", "shards", "block_pages",
    "document_pages", "groups", "sampling_weights", "counts", "admission",
    "test_seal", "test_blocks_exposed", "test_targets_exposed",
    "label_semantics", "schedule_version",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def nats_to_bits(nats: float) -> float:
    return float(nats) / LN2


def nats_per_byte(nats: float, byte_count: int):
    return None if not byte_count else float(nats) / byte_count


def bits_per_byte(nats: float, byte_count: int):
    return None if not byte_count else nats_to_bits(nats) / byte_count


def unit_record(nll_sum: float, byte_count: int) -> dict:
    """Return explicit nats/byte and bits/byte for one aggregate."""
    return {
        "nll_sum_nats": float(nll_sum),
        "bytes": int(byte_count),
        "nats_per_byte": nats_per_byte(nll_sum, byte_count),
        "bits_per_byte": bits_per_byte(nll_sum, byte_count),
        "count": None,
    }


def group_sums(rows, block_to_group, fields=("content", "eos",
                                             "offset2_depth1",
                                             "offset2_depth2")):
    """Aggregate per-block sums into deterministic group components."""
    groups = {}
    for row in rows:
        key = block_to_group[row["block_id"]]
        entry = groups.setdefault(key, {field: {"nll_sum": 0.0, "bytes": 0,
                                                "count": 0, "correct": 0}
                                        for field in fields})
        for field in fields:
            source = row[field]
            target = entry[field]
            target["nll_sum"] += float(source["nll_sum"])
            target["bytes"] += int(source.get("bytes", 0))
            target["count"] += int(source.get("count", 0))
            target["correct"] += int(source.get("correct", 0))
    return [groups[key] for key in sorted(groups)]


def bootstrap_paired(left, right, *, seed=42, draws=10000, field="content"):
    """Paired group-component bootstrap of pooled-byte nats/byte difference."""
    if len(left) != len(right):
        raise ValueError("group sets differ")
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        indices = [rng.randrange(len(left)) for _ in range(len(left))]
        l_nll = sum(left[index][field]["nll_sum"] for index in indices)
        l_bytes = sum(left[index][field]["bytes"] for index in indices)
        r_nll = sum(right[index][field]["nll_sum"] for index in indices)
        r_bytes = sum(right[index][field]["bytes"] for index in indices)
        if not l_bytes or not r_bytes:
            continue
        values.append(l_nll / l_bytes - r_nll / r_bytes)
    values.sort()
    if not values:
        raise ValueError("bootstrap produced no values")
    return {
        "draws": draws,
        "seed": seed,
        "unit": "nats_per_byte",
        "mean": statistics.mean(values),
        "p2_5": values[int(0.025 * len(values))],
        "p97_5": values[int(0.975 * len(values)) - 1],
        "fraction_positive": sum(value > 0 for value in values) / len(values),
    }


def bootstrap_summary_from_groups(groups, *, field="content"):
    """Pooled bytes and both units for one group list."""
    nll = sum(group[field]["nll_sum"] for group in groups)
    byte_count = sum(group[field]["bytes"] for group in groups)
    count = sum(group[field]["count"] for group in groups)
    return {
        "nll_sum_nats": nll,
        "bytes": byte_count,
        "count": count,
        "nats_per_byte": nats_per_byte(nll, byte_count),
        "bits_per_byte": bits_per_byte(nll, byte_count),
    }


class StreamError(ValueError):
    """Invalid frozen stream state."""


def _require(condition, message):
    if not condition:
        raise StreamError(message)


def _safe_rel(name):
    _require(isinstance(name, str) and name and not name.startswith("/"),
             "unsafe relative path")
    _require(all(part not in ("", ".", "..") for part in name.split("/")),
             "unsafe relative path")
    _require("\\" not in name and "\x00" not in name, "unsafe relative path")
    return name


class IndependentStream:
    """Read-only v4 stream reader with an independent label/byte oracle."""

    def __init__(self, root, manifest_sha, manifest, table, registry,
                 shards, block_pages, document_pages, groups, weights):
        self.root = Path(root)
        self.manifest_sha256 = manifest_sha
        self.manifest = manifest
        self.table = table
        self.registry = registry
        self.shards = shards
        self.block_pages = block_pages
        self.document_pages = document_pages
        self.groups = groups
        self.weights = weights
        self._block_cache = {}
        self._block_cache_order = []
        self._shard_cache = {}
        self._page_starts = [page["first"] for page in block_pages]

    @classmethod
    def open(cls, root, manifest_sha):
        root = Path(root)
        _require(root.is_dir() and not root.is_symlink(), "dataset root invalid")
        raw = (root / "manifest.json").read_bytes()
        _require(sha256_bytes(raw) == manifest_sha, "manifest SHA mismatch")
        manifest = json.loads(raw.decode("utf-8"))
        _require(canonical(manifest) == raw, "manifest is not canonical")
        _require(set(manifest) == REQUIRED_MANIFEST, "manifest fields invalid")
        _require(manifest["format"] == FORMAT
                 and manifest["version"] == VERSION, "format/version mismatch")
        _require(manifest["sequence_length"] == SEQUENCE_LENGTH
                 and manifest["token_dtype"] == "uint16",
                 "sequence/dtype mismatch")
        _require(manifest["label_semantics"] == LABEL_SEMANTICS,
                 "label semantics mismatch")
        _require(manifest["test_blocks_exposed"] is False
                 and manifest["test_targets_exposed"] is False,
                 "test exposure flags invalid")
        vocab = manifest["vocab_size"]
        table_raw = (root / "token-bytes.json").read_bytes()
        _require(len(table_raw) == manifest["token_bytes_bytes"]
                 and sha256_bytes(table_raw) == manifest["token_bytes_sha256"],
                 "token table identity mismatch")
        table_value = json.loads(table_raw.decode("utf-8"))
        _require(canonical(table_value) == table_raw, "token table not canonical")
        _require(table_value.get("vocab_size") == vocab,
                 "token table vocabulary mismatch")
        table = tuple(bytes.fromhex(value) for value in table_value["token_bytes"])
        _require(len(table) == vocab, "token table length mismatch")
        registry_raw = (root / "registry.json").read_bytes()
        _require(len(registry_raw) == manifest["registry_bytes"]
                 and sha256_bytes(registry_raw) == manifest["registry_sha256"],
                 "registry identity mismatch")
        registry_value = json.loads(registry_raw.decode("utf-8"))
        _require(canonical(registry_value) == registry_raw,
                 "registry not canonical")
        registry = {row["source_id"]: row for row in registry_value["sources"]}
        shards = {}
        for item in manifest["shards"]:
            _safe_rel(item["path"])
            _require(item["split"] in ("train", "validation"),
                     "shard split invalid")
            _require(item["bytes"] == item["tokens"] * 2,
                     "shard byte/token mismatch")
            shards[item["path"]] = dict(item)
        block_pages = []
        for item in manifest["block_pages"]:
            _safe_rel(item["path"])
            _require(item["split"] in ("train", "validation"),
                     "block page split invalid")
            _require(item["count"] > 0
                     and item["last"] == item["first"] + item["count"] - 1,
                     "block page range invalid")
            block_pages.append(dict(item))
        block_pages.sort(key=lambda page: page["first"])
        for previous, current in zip(block_pages, block_pages[1:]):
            _require(previous["last"] < current["first"],
                     "block pages overlap")
        document_pages = []
        for item in manifest["document_pages"]:
            _safe_rel(item["path"])
            _require(item["split"] in ("train", "validation"),
                     "document page split invalid")
            document_pages.append(dict(item))
        groups = [dict(item) for item in manifest["groups"]]
        _require(len({g["group_id"] for g in groups}) == len(groups),
                 "duplicate group ID")
        weights = manifest["sampling_weights"]
        _require(set(weights) == {g["group_id"] for g in groups},
                 "weights do not cover groups")
        seal = manifest["test_seal"]
        seal_raw = (root / seal["path"]).read_bytes()
        _require(len(seal_raw) == seal["bytes"]
                 and sha256_bytes(seal_raw) == seal["sha256"],
                 "test seal identity mismatch")
        return cls(root, manifest_sha, manifest, table, registry, shards,
                   block_pages, document_pages, groups, weights)

    def block_count(self, split):
        _require(split in ("train", "validation"), "test split is not exposed")
        return int(self.manifest["counts"]["by_split"][split]["blocks"])

    def block_ids(self, split):
        pages = [page for page in self.block_pages if page["split"] == split]
        _require(pages, "split has no block pages")
        first = min(page["first"] for page in pages)
        last = max(page["last"] for page in pages)
        _require(last - first + 1 == self.block_count(split),
                 "split block range/count mismatch")
        return list(range(first, last + 1))

    def test_audit(self):
        seal = self.manifest["test_seal"]
        return {
            "test_blocks_audited": seal["blocks"],
            "test_content_tokens": seal["content_tokens"],
            "test_valid_tokens": seal["valid_tokens"],
            "test_ntp_labels": seal["ntp_labels"],
            "test_blocks_exposed": False,
            "test_targets_exposed": False,
            "seal_sha256": seal["sha256"],
        }

    def _page(self, page):
        cached = self._block_cache.get(page["path"])
        if cached is not None:
            return cached
        data = (self.root / page["path"]).read_bytes()
        _require(len(data) == page["bytes"]
                 and sha256_bytes(data) == page["sha256"],
                 "page identity mismatch")
        rows = []
        for line in data.splitlines():
            _require(line, "blank page line")
            value = json.loads(line.decode("utf-8"))
            _require(canonical(value) == line, "page line not canonical")
            rows.append(value)
        _require(len(rows) == page["count"], "page row count mismatch")
        self._block_cache[page["path"]] = rows
        self._block_cache_order.append(page["path"])
        if len(self._block_cache_order) > 4:
            old = self._block_cache_order.pop(0)
            self._block_cache.pop(old, None)
        return rows

    def _block_record(self, block_id):
        index = bisect.bisect_right(self._page_starts, block_id) - 1
        _require(index >= 0, "block ID below index")
        page = self.block_pages[index]
        _require(page["first"] <= block_id <= page["last"],
                 "block ID not in page")
        _require(page["split"] != "test", "test blocks are not exposed")
        rows = self._page(page)
        block = rows[block_id - page["first"]]
        _require(block.get("block_id") == block_id, "block ID mismatch")
        _require(block.get("split") == page["split"], "block split mismatch")
        return block

    def _segment_tokens(self, ref):
        _require(set(ref) == {"segment_id", "ordinal", "shard", "offset",
                              "count", "content_sha256", "text_bytes",
                              "native_id", "domain", "language"},
                 "segment schema invalid")
        shard = self.shards.get(ref["shard"])
        _require(shard is not None, "segment shard not registered")
        if ref["shard"] not in self._shard_cache:
            data = (self.root / ref["shard"]).read_bytes()
            _require(len(data) == shard["bytes"]
                     and sha256_bytes(data) == shard["sha256"],
                     "shard identity mismatch")
            self._shard_cache[ref["shard"]] = data
        raw = self._shard_cache[ref["shard"]]
        start = ref["offset"] * 2
        end = start + ref["count"] * 2
        _require(end <= len(raw), "segment read is truncated")
        ids = list(struct.unpack("<" + "H" * ref["count"], raw[start:end]))
        _require(all(8 <= token < self.manifest["vocab_size"] for token in ids),
                 "segment token outside vocabulary")
        content = b"".join(self.table[token] for token in ids)
        _require(sha256_bytes(content) == ref["content_sha256"],
                 "segment content hash mismatch")
        _require(len(content) == ref["text_bytes"], "segment byte count mismatch")
        return ids

    @staticmethod
    def _labels(tokens):
        one = [IGNORE] * len(tokens)
        two = [IGNORE] * len(tokens)
        for index in range(len(tokens)):
            if index + 1 < len(tokens):
                one[index] = tokens[index + 1]
            if index + 2 < len(tokens):
                two[index] = tokens[index + 2]
        return one, two

    def read_block(self, block_id):
        block = self._block_record(block_id)
        input_ids, document_ids, positions, valid = [], [], [], []
        control, byte_lengths = [], []
        labels1, labels2 = [], []
        content_tokens = 0
        for ref in block["documents"]:
            ids = self._segment_tokens(ref)
            content_tokens += len(ids)
            tokens = [BOS] + ids + [EOS]
            input_ids.extend(tokens)
            document_ids.extend([ref["ordinal"]] * len(tokens))
            positions.extend(range(len(tokens)))
            valid.extend([True] * len(tokens))
            control.extend([True] + [False] * len(ids) + [True])
            lengths = [0] + [len(self.table[token]) for token in ids] + [0]
            byte_lengths.extend(lengths)
            one, two = self._labels(tokens)
            labels1.extend(one)
            labels2.extend(two)
        _require(len(input_ids) <= SEQUENCE_LENGTH, "block exceeds sequence length")
        pad = SEQUENCE_LENGTH - len(input_ids)
        input_ids.extend([PAD] * pad)
        document_ids.extend([-1] * pad)
        positions.extend([0] * pad)
        valid.extend([False] * pad)
        control.extend([True] * pad)
        byte_lengths.extend([0] * pad)
        labels1.extend([IGNORE] * pad)
        labels2.extend([IGNORE] * pad)
        _require(content_tokens == block["content_tokens"],
                 "block content-token count mismatch")
        _require(sum(valid) == block["valid_tokens"],
                 "block valid-token count mismatch")
        _require(sum(value != IGNORE for value in labels1) == block["ntp_labels"],
                 "block NTP-label count mismatch")
        target1 = [byte_lengths[i + 1] if i + 1 < SEQUENCE_LENGTH else 0
                   for i in range(SEQUENCE_LENGTH)]
        target2 = [byte_lengths[i + 2] if i + 2 < SEQUENCE_LENGTH else 0
                   for i in range(SEQUENCE_LENGTH)]
        content1 = [label != IGNORE and label != EOS for label in labels1]
        content2 = [label != IGNORE and label != EOS for label in labels2]
        eos1 = [label == EOS for label in labels1]
        eos2 = [label == EOS for label in labels2]
        return {
            "block_id": block_id,
            "documents": len(block["documents"]),
            "input_ids": input_ids,
            "document_ids": document_ids,
            "position_ids": positions,
            "valid": valid,
            "control_mask": control,
            "labels": {1: labels1, 2: labels2},
            "token_byte_lengths": byte_lengths,
            "target_bytes": {1: target1, 2: target2},
            "content_mask": {1: content1, 2: content2},
            "eos_mask": {1: eos1, 2: eos2},
            "meta": {
                "block_id": block_id,
                "group_id": block["group_id"],
                "split": block["split"],
                "domain": block["domain"],
                "language": block["language"],
                "source_id": block["source_id"],
                "content_tokens": block["content_tokens"],
                "ntp_labels": block["ntp_labels"],
                "valid_tokens": block["valid_tokens"],
                "documents": len(block["documents"]),
            },
        }

    def verify_shard_hashes(self):
        result = {}
        for path, shard in self.shards.items():
            data = (self.root / path).read_bytes()
            result[path] = {
                "bytes": len(data),
                "sha256": sha256_bytes(data),
                "match": len(data) == shard["bytes"]
                and sha256_bytes(data) == shard["sha256"],
            }
        return result
