"""Executable ordered 100M schedule adapter for the native SPLOT trainer.

The adapter consumes the immutable attempt-004 plan and v4 stream, reconstructs
only selected segment prefixes from the raw uint16 shards, and emits sequences
with explicit content, NTP, A2 and EOS masks.  A selected segment is a separate
causal document: BOS is always present, EOS only when the full segment is the
genuine final segment of its original document, and a truncated suffix is never
scored or used as a future target.  Padding is explicit and never contributes a
loss.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(TOOLS))

import t0089_common as streamlib

BOS, PAD, EOS, IGNORE = 1, 0, 2, -100
SEQUENCE_LENGTH = 512


class ScheduleError(ValueError):
    pass


def load(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


class Shards:
    def __init__(self, root, shards):
        self.root = Path(root)
        self.shards = shards
        self.cache = {}

    def tokens(self, ref):
        name = ref["shard"]
        if name not in self.cache:
            data = (self.root / name).read_bytes()
            expected = self.shards[name]
            if len(data) != expected["bytes"]:
                raise ScheduleError("shard byte length mismatch")
            if sha_bytes(data) != expected["sha256"]:
                raise ScheduleError("shard SHA-256 mismatch")
            self.cache[name] = data
        data = self.cache[name]
        count = ref.get("count", ref.get("source_tokens"))
        start = ref["offset"] * 2
        end = start + count * 2
        raw = data[start:end]
        if len(raw) != count * 2:
            raise ScheduleError("segment read is truncated")
        return struct.unpack("<" + "H" * count, raw)


def _parent_index(record_id, segment_index):
    match = re.search(r":s([0-9]{5,})$", str(record_id))
    if match:
        return str(record_id)[:match.start()], int(match.group(1))
    return str(record_id), int(segment_index)


def _empty_block():
    return {
        "block_id": -1, "plan_index": -1, "padding": True,
        "input_ids": [PAD] * SEQUENCE_LENGTH,
        "document_ids": [-1] * SEQUENCE_LENGTH,
        "position_ids": [0] * SEQUENCE_LENGTH,
        "valid": [False] * SEQUENCE_LENGTH,
        "control_mask": [True] * SEQUENCE_LENGTH,
        "content_mask": [False] * SEQUENCE_LENGTH,
        "eos_mask": [False] * SEQUENCE_LENGTH,
        "ntp_mask": [False] * SEQUENCE_LENGTH,
        "a2_mask": [False] * SEQUENCE_LENGTH,
        "labels": {1: [IGNORE] * SEQUENCE_LENGTH,
                   2: [IGNORE] * SEQUENCE_LENGTH},
        "token_byte_lengths": [0] * SEQUENCE_LENGTH,
        "token_byte_offsets": [-1] * SEQUENCE_LENGTH,
        "content_tokens": 0, "ntp_labels": 0, "a2_labels": 0,
        "content_bytes": 0, "segments": [], "has_eos": False,
    }


@dataclass(frozen=True)
class OrderedBatch:
    blocks: tuple
    actual_blocks: tuple
    block_ids: tuple
    plan_indices: tuple
    content_tokens: int
    ntp_labels: int
    a2_labels: int
    content_bytes: int
    padded_blocks: int
    cursor: dict


@dataclass(frozen=True)
class OrderedAccumulation:
    batches: tuple
    actual_batches: tuple
    update_index: int
    padding_batches: int
    cursor: dict


class OrderedSchedule:
    def __init__(self, root, manifest_sha256, plan_path, *, batch_blocks=8,
                 accum_steps=4, max_blocks=None):
        self.stream = streamlib.IndependentStream.open(root, manifest_sha256)
        self.root = Path(root)
        self.manifest_sha256 = manifest_sha256
        self.plan = load(plan_path)
        if self.plan.get("schema") != "splot-t0087-plan-v2":
            raise ScheduleError("unexpected plan schema")
        expected = sha({key: value for key, value in self.plan.items()
                        if key != "plan_sha256"})
        if expected != self.plan.get("plan_sha256"):
            raise ScheduleError("plan hash mismatch")
        self.plan_sha256 = self.plan["plan_sha256"]
        self.plan_blocks = self.plan["blocks"]
        if max_blocks is not None:
            self.plan_blocks = self.plan_blocks[:max_blocks]
        if not self.plan_blocks:
            raise ScheduleError("empty plan")
        if batch_blocks < 1 or accum_steps < 1:
            raise ScheduleError("invalid batch/accumulation size")
        self.batch_blocks = int(batch_blocks)
        self.accum_steps = int(accum_steps)
        self.identity = {
            "kind": "ordered",
            "manifest_sha256": manifest_sha256,
            "plan_sha256": self.plan_sha256,
            "ordered_block_sha256": self.plan.get("ordered_block_sha256"),
            "batch_blocks": self.batch_blocks,
            "accum_steps": self.accum_steps,
        }
        self.shards = Shards(self.root, self.stream.shards)
        self.segment_meta = {}
        self.parent_max = {}
        for page in self.stream.document_pages:
            if page["split"] != "train":
                continue
            raw = (self.root / page["path"]).read_bytes()
            if sha_bytes(raw) != page["sha256"]:
                raise ScheduleError("document page hash mismatch")
            for line in raw.splitlines():
                row = json.loads(line)
                self.segment_meta[row["segment_id"]] = row
                parent, index = _parent_index(row["record_id"],
                                              row.get("segment_index", 0))
                self.parent_max[parent] = max(self.parent_max.get(parent, -1),
                                              index)
        self.prefix_content = [0]
        self.prefix_ntp = [0]
        self.prefix_a2 = [0]
        self.prefix_bytes = [0]
        # Compact per-block counts let cursor/prefix checks avoid retaining
        # full 512-position blocks for a 199k-block schedule.
        self._counts = {}
        self._prefix_ready = False

    def _segment(self, item, block_id):
        meta = self.segment_meta.get(item["segment_id"])
        if meta is None:
            raise ScheduleError("segment metadata missing")
        if item["block_id"] != block_id:
            raise ScheduleError("segment block mismatch")
        if item["language"] != meta["language"] or item["domain"] != meta["domain"]:
            raise ScheduleError("segment language/domain mismatch")
        tokens = self.shards.tokens(item)
        take = item["take_tokens"]
        if type(take) is not int or not 1 <= take <= item["source_tokens"]:
            raise ScheduleError("invalid take_tokens")
        raw = b"".join(self.stream.table[token] for token in tokens[:take])
        if sha_bytes(raw) != item["content_sha256"]:
            raise ScheduleError("selected prefix content hash mismatch")
        if len(raw) != item["text_bytes"]:
            raise ScheduleError("selected prefix byte count mismatch")
        parent, index = _parent_index(meta["record_id"],
                                      meta.get("segment_index", 0))
        final = index == self.parent_max.get(parent, -1)
        truncated = bool(item["truncated"])
        has_eos = (not truncated) and final
        sequence = [BOS] + list(tokens[:take]) + ([EOS] if has_eos else [])
        one = [IGNORE] * len(sequence)
        two = [IGNORE] * len(sequence)
        for position in range(len(sequence)):
            if position + 1 < len(sequence):
                one[position] = sequence[position + 1]
            if position + 2 < len(sequence):
                two[position] = sequence[position + 2]
        content = [False] * len(sequence)
        eos = [False] * len(sequence)
        for position in range(1, 1 + take):
            content[position] = True
        if has_eos:
            eos[-1] = True
        ntp = [value != IGNORE for value in one]
        a2 = [value != IGNORE for value in two]
        byte_lengths = [0] * len(sequence)
        byte_offsets = [0] * len(sequence)
        offset = 0
        for position in range(1, 1 + take):
            byte_lengths[position] = len(self.stream.table[sequence[position]])
            byte_offsets[position] = offset
            offset += byte_lengths[position]
        if has_eos:
            byte_offsets[-1] = offset
        return {
            "tokens": sequence, "labels1": one, "labels2": two,
            "content": content, "eos": eos, "ntp": ntp, "a2": a2,
            "byte_lengths": byte_lengths, "byte_offsets": byte_offsets,
            "content_tokens": take, "ntp_labels": sum(ntp),
            "a2_labels": sum(a2), "content_bytes": len(raw),
            "has_eos": has_eos, "truncated": truncated,
            "final": final, "segment_id": item["segment_id"],
            "source_id": meta["source_id"], "domain": meta["domain"],
            "language": meta["language"], "group_id": meta["group_id"],
            "record_id": meta["record_id"],
        }

    def materialize(self, plan_index):
        plan_block = self.plan_blocks[plan_index]
        block_id = plan_block["block_id"]
        record = self.stream._block_record(block_id)
        if record["split"] != "train":
            raise ScheduleError("plan block is not train")
        refs = {row["segment_id"]: row for row in record["documents"]}
        parts = []
        content_total = 0
        for item in plan_block["segments"]:
            if item["segment_id"] not in refs:
                raise ScheduleError("selected segment not in block")
            part = self._segment(item, block_id)
            parts.append(part)
            content_total += part["content_tokens"]
        if content_total != plan_block["tokens"]:
            raise ScheduleError("plan block token count mismatch")
        input_ids = []
        document_ids = []
        positions = []
        valid = []
        control = []
        content = []
        eos = []
        ntp = []
        a2 = []
        labels1 = []
        labels2 = []
        byte_lengths = []
        byte_offsets = []
        segments = []
        for ordinal, part in enumerate(parts):
            length = len(part["tokens"])
            input_ids.extend(part["tokens"])
            document_ids.extend([plan_index * 16 + ordinal] * length)
            positions.extend(range(length))
            valid.extend([True] * length)
            control.extend([True] + [False] * (length - 2) + [True]
                           if length > 1 else [True])
            content.extend(part["content"])
            eos.extend(part["eos"])
            ntp.extend(part["ntp"])
            a2.extend(part["a2"])
            labels1.extend(part["labels1"])
            labels2.extend(part["labels2"])
            byte_lengths.extend(part["byte_lengths"])
            byte_offsets.extend(part["byte_offsets"])
            segments.append({key: part[key] for key in (
                "segment_id", "source_id", "domain", "language", "group_id",
                "record_id", "content_tokens", "ntp_labels", "a2_labels",
                "content_bytes", "has_eos", "truncated", "final")})
        if len(input_ids) > SEQUENCE_LENGTH:
            raise ScheduleError("selected block exceeds sequence length")
        pad = SEQUENCE_LENGTH - len(input_ids)
        input_ids.extend([PAD] * pad)
        document_ids.extend([-1] * pad)
        positions.extend([0] * pad)
        valid.extend([False] * pad)
        control.extend([True] * pad)
        content.extend([False] * pad)
        eos.extend([False] * pad)
        ntp.extend([False] * pad)
        a2.extend([False] * pad)
        labels1.extend([IGNORE] * pad)
        labels2.extend([IGNORE] * pad)
        byte_lengths.extend([0] * pad)
        byte_offsets.extend([-1] * pad)
        result = {
            "block_id": block_id, "plan_index": plan_index, "padding": False,
            "input_ids": input_ids, "document_ids": document_ids,
            "position_ids": positions, "valid": valid,
            "control_mask": control, "content_mask": content,
            "eos_mask": eos, "ntp_mask": ntp, "a2_mask": a2,
            "labels": {1: labels1, 2: labels2},
            "token_byte_lengths": byte_lengths,
            "token_byte_offsets": byte_offsets,
            "content_tokens": content_total,
            "ntp_labels": sum(ntp), "a2_labels": sum(a2),
            "content_bytes": sum(part["content_bytes"] for part in parts),
            "segments": segments,
            "has_eos": any(part["has_eos"] for part in parts),
        }
        self._counts[plan_index] = (
            result["content_tokens"], result["ntp_labels"],
            result["a2_labels"], result["content_bytes"])
        return result

    def _ensure_prefix(self, end):
        while len(self.prefix_content) - 1 < end:
            index = len(self.prefix_content) - 1
            if index not in self._counts:
                self.materialize(index)
            content, ntp, a2, byte_count = self._counts[index]
            self.prefix_content.append(self.prefix_content[-1] + content)
            self.prefix_ntp.append(self.prefix_ntp[-1] + ntp)
            self.prefix_a2.append(self.prefix_a2[-1] + a2)
            self.prefix_bytes.append(self.prefix_bytes[-1] + byte_count)

    def _build_prefixes(self):
        self._ensure_prefix(len(self.plan_blocks))
        self._prefix_ready = True

    def cursor_state(self, next_plan_index=0):
        self._ensure_prefix(next_plan_index)
        state = {
            "manifest_sha256": self.manifest_sha256,
            "plan_sha256": self.plan_sha256,
            "ordered_block_sha256": self.plan.get("ordered_block_sha256"),
            "batch_blocks": self.batch_blocks,
            "accum_steps": self.accum_steps,
            "next_plan_index": next_plan_index,
            "consumed_content_tokens": self.prefix_content[next_plan_index],
            "consumed_ntp_labels": self.prefix_ntp[next_plan_index],
            "consumed_a2_labels": self.prefix_a2[next_plan_index],
            "consumed_content_bytes": self.prefix_bytes[next_plan_index],
        }
        state["cursor_sha256"] = sha(state)
        return state

    def validate_cursor(self, state):
        expected = self.cursor_state(state["next_plan_index"])
        for key in ("manifest_sha256", "plan_sha256", "ordered_block_sha256",
                    "batch_blocks", "accum_steps", "consumed_content_tokens",
                    "consumed_ntp_labels", "consumed_a2_labels",
                    "consumed_content_bytes", "cursor_sha256"):
            if state.get(key) != expected.get(key):
                raise ScheduleError(f"cursor {key} mismatch")
        return expected

    def iter_batches(self, start_plan_index=0):
        index = start_plan_index
        while index < len(self.plan_blocks):
            actual = []
            plan_indices = []
            for offset in range(self.batch_blocks):
                if index >= len(self.plan_blocks):
                    break
                actual.append(self.materialize(index))
                plan_indices.append(index)
                index += 1
            blocks = list(actual)
            padded = self.batch_blocks - len(actual)
            blocks.extend(_empty_block() for _ in range(padded))
            cursor = self.cursor_state(index)
            yield OrderedBatch(
                blocks=tuple(blocks), actual_blocks=tuple(actual),
                block_ids=tuple(block["block_id"] for block in actual),
                plan_indices=tuple(plan_indices),
                content_tokens=sum(block["content_tokens"] for block in actual),
                ntp_labels=sum(block["ntp_labels"] for block in actual),
                a2_labels=sum(block["a2_labels"] for block in actual),
                content_bytes=sum(block["content_bytes"] for block in actual),
                padded_blocks=padded, cursor=cursor)

    def iter_accumulation(self, start_plan_index=0):
        batches = list(self.iter_batches(start_plan_index))
        for offset in range(0, len(batches), self.accum_steps):
            group = batches[offset:offset + self.accum_steps]
            actual = list(group)
            padded = self.accum_steps - len(actual)
            group.extend(OrderedBatch(
                blocks=tuple(_empty_block() for _ in range(self.batch_blocks)),
                actual_blocks=(), block_ids=(), plan_indices=(),
                content_tokens=0, ntp_labels=0, a2_labels=0,
                content_bytes=0, padded_blocks=self.batch_blocks,
                cursor=actual[-1].cursor if actual else self.cursor_state(
                    start_plan_index)) for _ in range(padded))
            cursor = actual[-1].cursor if actual else self.cursor_state(
                start_plan_index)
            yield OrderedAccumulation(
                batches=tuple(group), actual_batches=tuple(actual),
                update_index=offset // self.accum_steps,
                padding_batches=padded, cursor=cursor)

    def summary(self):
        self._build_prefixes()
        return {
            "plan_sha256": self.plan_sha256,
            "ordered_block_sha256": self.plan.get("ordered_block_sha256"),
            "manifest_sha256": self.manifest_sha256,
            "blocks": len(self.plan_blocks),
            "content_tokens": self.prefix_content[-1],
            "ntp_labels": self.prefix_ntp[-1],
            "a2_labels": self.prefix_a2[-1],
            "content_bytes": self.prefix_bytes[-1],
            "batch_blocks": self.batch_blocks,
            "accum_steps": self.accum_steps,
            "updates": (len(self.plan_blocks) + self.batch_blocks *
                        self.accum_steps - 1) // (self.batch_blocks *
                                                  self.accum_steps),
            "cursor_0": self.cursor_state(0),
            "cursor_25m": (self.cursor_at_content(25_000_000)
                           if self.prefix_content[-1] >= 25_000_000 else None),
            "cursor_50m": (self.cursor_at_content(50_000_000)
                           if self.prefix_content[-1] >= 50_000_000 else None),
            "cursor_100m": (self.cursor_at_content(100_000_000)
                            if self.prefix_content[-1] >= 100_000_000 else None),
        }

    def cursor_at_content(self, target):
        self._build_prefixes()
        if target < 0 or target > self.prefix_content[-1]:
            raise ScheduleError("content target outside schedule")
        # First block boundary at or above the requested content count.
        low, high = 0, len(self.plan_blocks)
        while low < high:
            middle = (low + high) // 2
            if self.prefix_content[middle] < target:
                low = middle + 1
            else:
                high = middle
        return self.cursor_state(low)


class SyntheticSchedule:
    """Authored synthetic fixture with the same accumulation/cursor contract."""

    def __init__(self, blocks, *, batch_blocks=2, accum_steps=2):
        self.blocks = list(blocks)
        self.batch_blocks = int(batch_blocks)
        self.accum_steps = int(accum_steps)
        self.identity = {"kind": "synthetic", "blocks": len(self.blocks)}

    def cursor_state(self, next_block=0):
        state = {"kind": "synthetic", "next_block": next_block,
                 "batch_blocks": self.batch_blocks,
                 "accum_steps": self.accum_steps}
        state["cursor_sha256"] = sha(state)
        return state

    def iter_accumulation(self, start_block=0):
        batches = []
        index = start_block
        while index < len(self.blocks):
            actual = self.blocks[index:index + self.batch_blocks]
            index += len(actual)
            padded = self.batch_blocks - len(actual)
            batch = OrderedBatch(
                blocks=tuple(actual) + tuple(_empty_block() for _ in range(padded)),
                actual_blocks=tuple(actual),
                block_ids=tuple(block["block_id"] for block in actual),
                plan_indices=tuple(range(index - len(actual), index)),
                content_tokens=sum(block["content_tokens"] for block in actual),
                ntp_labels=sum(block["ntp_labels"] for block in actual),
                a2_labels=sum(block["a2_labels"] for block in actual),
                content_bytes=sum(block["content_bytes"] for block in actual),
                padded_blocks=padded, cursor=self.cursor_state(index))
            batches.append(batch)
        for offset in range(0, len(batches), self.accum_steps):
            group = batches[offset:offset + self.accum_steps]
            actual = list(group)
            padded = self.accum_steps - len(actual)
            group.extend(OrderedBatch(
                blocks=tuple(_empty_block() for _ in range(self.batch_blocks)),
                actual_blocks=(), block_ids=(), plan_indices=(),
                content_tokens=0, ntp_labels=0, a2_labels=0,
                content_bytes=0, padded_blocks=self.batch_blocks,
                cursor=actual[-1].cursor if actual else self.cursor_state(
                    start_block)) for _ in range(padded))
            yield OrderedAccumulation(
                batches=tuple(group), actual_batches=tuple(actual),
                update_index=offset // self.accum_steps,
                padding_batches=padded,
                cursor=actual[-1].cursor if actual else self.cursor_state(
                    start_block))


def synthetic_block(block_id, segments):
    """Build a small authored block with the same masks as the real adapter.

    ``segments`` is a list of ``(token_ids, content, has_eos)`` triples.  The
    content list marks which token positions are selected content; ``has_eos``
    marks a genuine synthetic document end.
    """
    input_ids = []
    document_ids = []
    positions = []
    valid = []
    control = []
    content = []
    eos = []
    ntp = []
    a2 = []
    labels1 = []
    labels2 = []
    byte_lengths = []
    byte_offsets = []
    content_tokens = 0
    content_bytes = 0
    for ordinal, (tokens, selected, has_eos) in enumerate(segments):
        sequence = [BOS] + list(tokens) + ([EOS] if has_eos else [])
        one = [IGNORE] * len(sequence)
        two = [IGNORE] * len(sequence)
        for position in range(len(sequence)):
            if position + 1 < len(sequence):
                one[position] = sequence[position + 1]
            if position + 2 < len(sequence):
                two[position] = sequence[position + 2]
        input_ids.extend(sequence)
        document_ids.extend([block_id * 16 + ordinal] * len(sequence))
        positions.extend(range(len(sequence)))
        valid.extend([True] * len(sequence))
        control.extend([True] + [False] * (len(sequence) - 2) + [True]
                       if len(sequence) > 1 else [True])
        for position in range(1, 1 + len(tokens)):
            content.append(bool(selected[position - 1]))
        eos.extend([False] * (len(sequence) - 1) + [bool(has_eos)])
        ntp.extend([value != IGNORE for value in one])
        a2.extend([value != IGNORE for value in two])
        labels1.extend(one)
        labels2.extend(two)
        segment_lengths = [0] + [1] * len(tokens) + ([0] if has_eos else [])
        byte_lengths.extend(segment_lengths)
        segment_offsets = [0] * len(sequence)
        offset = 0
        for position in range(1, 1 + len(tokens)):
            segment_offsets[position] = offset
            offset += 1
        if has_eos:
            segment_offsets[-1] = offset
        byte_offsets.extend(segment_offsets)
        content_tokens += sum(1 for value in selected if value)
        content_bytes += sum(1 for value in selected if value)
    if len(input_ids) > SEQUENCE_LENGTH:
        raise ScheduleError("synthetic block exceeds sequence length")
    pad = SEQUENCE_LENGTH - len(input_ids)
    input_ids.extend([PAD] * pad)
    document_ids.extend([-1] * pad)
    positions.extend([0] * pad)
    valid.extend([False] * pad)
    control.extend([True] * pad)
    content.extend([False] * pad)
    eos.extend([False] * pad)
    ntp.extend([False] * pad)
    a2.extend([False] * pad)
    labels1.extend([IGNORE] * pad)
    labels2.extend([IGNORE] * pad)
    byte_lengths.extend([0] * pad)
    byte_offsets.extend([-1] * pad)
    return {
        "block_id": block_id, "plan_index": block_id, "padding": False,
        "input_ids": input_ids, "document_ids": document_ids,
        "position_ids": positions, "valid": valid, "control_mask": control,
        "content_mask": content, "eos_mask": eos, "ntp_mask": ntp,
        "a2_mask": a2, "labels": {1: labels1, 2: labels2},
        "token_byte_lengths": byte_lengths,
        "token_byte_offsets": byte_offsets,
        "content_tokens": content_tokens, "ntp_labels": sum(ntp),
        "a2_labels": sum(a2), "content_bytes": content_bytes,
        "segments": [], "has_eos": any(item[2] for item in segments),
    }
