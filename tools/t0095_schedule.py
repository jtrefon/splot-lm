"""T0095 compact multi-stream schedule and block materialization.

The plan is stored as NumPy arrays (global block id, per-slot content/NTP/A2/byte
counts and prefix sums) rather than a multi-gigabyte JSON list.  A slot selects
one packed block from the existing T0087/T0092 stream or the T0095 extension;
the final slot may truncate a block to hit the 2B content target exactly.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0087_schedule5 as base

BOS, PAD, EOS, IGNORE = 1, 0, 2, -100
SEQUENCE_LENGTH = 512
BATCH_BLOCKS = 8
ACCUM_STEPS = 4
PLAN_SCHEMA = "splot-t0095-plan-v1"
INDEX_SCHEMA = "splot-t0095-block-index-v1"


class ScheduleError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.replace(path)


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


class StreamView:
    def __init__(self, root, manifest_sha, *, suffix_final):
        self.root = Path(root)
        self.dataset = bridge.V4Dataset.open(self.root, manifest_sha)
        self.shards = base.Shards(self.root, {
            path: {"bytes": shard.bytes, "sha256": shard.sha256}
            for path, shard in self.dataset.shards.items()})
        self.suffix_final = suffix_final
        self.parent_max = {}
        self.segment_index = {}
        if not suffix_final:
            for page in self.dataset.document_pages:
                if page.split != "train":
                    continue
                raw = (self.root / page.path).read_bytes()
                if sha_bytes(raw) != page.sha256:
                    raise ScheduleError("document page hash mismatch")
                for line in raw.splitlines():
                    row = json.loads(line)
                    parent, index = base._parent_index(
                        row["record_id"], row.get("segment_index", 0))
                    self.parent_max[parent] = max(self.parent_max.get(parent, -1),
                                                  index)
                    self.segment_index[row["segment_id"]] = (parent, index)
        self.block_pages = self.dataset.block_pages
        self.blocks = sum(page.count for page in self.block_pages
                           if page.split == "train")

    def block_record(self, block_id):
        return self.dataset._block_record(block_id)

    def is_final(self, ref):
        if self.suffix_final:
            return str(ref["native_id"]).endswith(":end")
        parent, index = self.segment_index.get(ref["segment_id"], (None, None))
        if parent is None:
            raise ScheduleError("old segment index missing")
        return index == self.parent_max[parent]


class MultiStream:
    """Two immutable streams addressed by a global block id."""

    def __init__(self, specs):
        self.views = []
        for spec in specs:
            self.views.append(StreamView(
                spec["root"], spec["manifest_sha256"],
                suffix_final=spec.get("suffix_final", False)))
        self.offsets = []
        total = 0
        for view in self.views:
            self.offsets.append((total, total + view.blocks))
            total += view.blocks
        self.blocks = total

    def view_for(self, block_id):
        for index, (start, end) in enumerate(self.offsets):
            if start <= block_id < end:
                return index, block_id - start
        raise ScheduleError("global block id outside stream range")

    def block_record(self, block_id):
        view_index, local = self.view_for(block_id)
        record = self.views[view_index].block_record(local)
        if record["split"] != "train":
            raise ScheduleError("plan selected a non-train block")
        return self.views[view_index], record


def segment_part(view, ref, take, *, plan_index, ordinal, token_table):
    count = int(ref["count"])
    if take < 1 or take > count:
        raise ScheduleError("invalid segment take")
    truncated = take < count
    final = view.is_final(ref)
    has_eos = final and not truncated
    tokens = list(view.shards.tokens(ref)[:take])
    sequence = [BOS] + tokens + ([EOS] if has_eos else [])
    length = len(sequence)
    one = [IGNORE] * length
    two = [IGNORE] * length
    for position in range(length):
        if position + 1 < length:
            one[position] = sequence[position + 1]
        if position + 2 < length:
            two[position] = sequence[position + 2]
    content = [False] * length
    eos = [False] * length
    for position in range(1, 1 + take):
        content[position] = True
    if has_eos:
        eos[-1] = True
    ntp = [value != IGNORE for value in one]
    a2 = [value != IGNORE for value in two]
    byte_lengths = [0] * length
    byte_offsets = [0] * length
    offset = 0
    for position in range(1, 1 + take):
        size = len(token_table[sequence[position]])
        byte_lengths[position] = size
        byte_offsets[position] = offset
        offset += size
    if has_eos:
        byte_offsets[-1] = offset
    return {
        "tokens": sequence, "labels1": one, "labels2": two,
        "content": content, "eos": eos, "ntp": ntp, "a2": a2,
        "byte_lengths": byte_lengths, "byte_offsets": byte_offsets,
        "content_tokens": take, "ntp_labels": sum(ntp), "a2_labels": sum(a2),
        "content_bytes": offset, "has_eos": has_eos, "truncated": truncated,
        "final": final, "segment_id": ref["segment_id"],
        "source_id": ref.get("source_id"), "domain": ref.get("domain"),
        "language": ref.get("language"), "group_id": ref.get("group_id"),
        "record_id": ref.get("native_id"),
    }


def materialize(multistream, block_global_id, plan_index, take_limit, token_table):
    view, record = multistream.block_record(block_global_id)
    parts = []
    remaining = take_limit
    for ref in record["documents"]:
        count = int(ref["count"])
        take = count if remaining is None else min(count, remaining)
        if take <= 0:
            break
        parts.append(segment_part(
            view, ref, take, plan_index=plan_index,
            ordinal=len(parts), token_table=token_table))
        if remaining is not None:
            remaining -= take
            if remaining <= 0:
                break
    if remaining is not None and remaining > 0:
        raise ScheduleError("partial block take exceeds block content")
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
        if length > 1:
            control.extend([True] + [False] * (length - 2) + [True])
        else:
            control.extend([True])
        content.extend(part["content"])
        eos.extend(part["eos"])
        ntp.extend(part["ntp"])
        a2.extend(part["a2"])
        labels1.extend(part["labels1"])
        labels2.extend(part["labels2"])
        byte_lengths.extend(part["byte_lengths"])
        byte_offsets.extend(part["byte_offsets"])
        segments.append({key: part[key] for key in (
            "segment_id", "domain", "language", "content_tokens",
            "ntp_labels", "a2_labels", "content_bytes", "has_eos",
            "truncated", "final")})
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
    return {
        "block_id": block_global_id, "plan_index": plan_index,
        "padding": False, "input_ids": input_ids,
        "document_ids": document_ids, "position_ids": positions,
        "valid": valid, "control_mask": control, "content_mask": content,
        "eos_mask": eos, "ntp_mask": ntp, "a2_mask": a2,
        "labels": {1: labels1, 2: labels2},
        "token_byte_lengths": byte_lengths,
        "token_byte_offsets": byte_offsets,
        "content_tokens": sum(part["content_tokens"] for part in parts),
        "ntp_labels": sum(part["ntp_labels"] for part in parts),
        "a2_labels": sum(part["a2_labels"] for part in parts),
        "content_bytes": sum(part["content_bytes"] for part in parts),
        "segments": segments,
        "has_eos": any(part["has_eos"] for part in parts),
    }


@dataclass(frozen=True)
class Batch:
    actual_blocks: tuple
    content_tokens: int
    ntp_labels: int
    a2_labels: int
    content_bytes: int
    cursor: dict
    plan_indices: tuple


@dataclass(frozen=True)
class Window:
    actual_batches: tuple
    padding_batches: int
    update_index: int
    cursor: dict


class T0095Schedule:
    def __init__(self, plan_dir):
        self.plan_dir = Path(plan_dir)
        meta = load(self.plan_dir / "plan.json")
        if meta.get("schema") != PLAN_SCHEMA:
            raise ScheduleError("unexpected plan schema")
        expected = sha({key: value for key, value in meta.items()
                        if key != "plan_sha256"})
        if expected != meta.get("plan_sha256"):
            raise ScheduleError("plan hash mismatch")
        self.meta = meta
        self.plan_sha256 = meta["plan_sha256"]
        self.order = np.load(self.plan_dir / "order.npy")
        self.content = np.load(self.plan_dir / "content.npy")
        self.ntp = np.load(self.plan_dir / "ntp.npy")
        self.a2 = np.load(self.plan_dir / "a2.npy")
        self.byte_count = np.load(self.plan_dir / "bytes.npy")
        self.prefix_content = np.load(self.plan_dir / "prefix-content.npy")
        self.prefix_ntp = np.load(self.plan_dir / "prefix-ntp.npy")
        self.prefix_a2 = np.load(self.plan_dir / "prefix-a2.npy")
        self.prefix_bytes = np.load(self.plan_dir / "prefix-bytes.npy")
        self.final_take = meta.get("final_take")
        self.batch_blocks = int(meta.get("batch_blocks", BATCH_BLOCKS))
        self.accum_steps = int(meta.get("accum_steps", ACCUM_STEPS))
        if self.batch_blocks != BATCH_BLOCKS or self.accum_steps != ACCUM_STEPS:
            raise ScheduleError("plan batch geometry mismatch")
        if len(self.prefix_content) != len(self.order) + 1:
            raise ScheduleError("prefix length mismatch")
        self.multistream = MultiStream(meta["streams"])
        table, _ = bridge.load_token_table(meta["token_table"], 16384)
        self.token_table = table
        self._cache = {}
        self.identity = {
            "kind": "t0095-compact",
            "plan_sha256": self.plan_sha256,
            "streams": meta["streams"],
            "batch_blocks": self.batch_blocks,
            "accum_steps": self.accum_steps,
        }

    def __len__(self):
        return len(self.order)

    def materialize(self, index):
        if not 0 <= index < len(self.order):
            raise ScheduleError("plan index outside schedule")
        if index in self._cache:
            return self._cache[index]
        take = self.final_take if index == len(self.order) - 1 else None
        block = materialize(self.multistream, int(self.order[index]), index,
                            take, self.token_table)
        if block["content_tokens"] != int(self.content[index]):
            raise ScheduleError("plan content count mismatch")
        self._cache[index] = block
        if len(self._cache) > 64:
            self._cache.pop(next(iter(self._cache)))
        return block

    def cursor_state(self, next_plan_index=0):
        if not 0 <= next_plan_index <= len(self.order):
            raise ScheduleError("cursor outside plan")
        state = {
            "plan_sha256": self.plan_sha256,
            "next_plan_index": int(next_plan_index),
            "consumed_content_tokens": int(self.prefix_content[next_plan_index]),
            "consumed_ntp_labels": int(self.prefix_ntp[next_plan_index]),
            "consumed_a2_labels": int(self.prefix_a2[next_plan_index]),
            "consumed_content_bytes": int(self.prefix_bytes[next_plan_index]),
            "batch_blocks": self.batch_blocks,
            "accum_steps": self.accum_steps,
        }
        state["cursor_sha256"] = sha(state)
        return state

    def validate_cursor(self, state):
        expected = self.cursor_state(state["next_plan_index"])
        for key in ("plan_sha256", "batch_blocks", "accum_steps",
                    "consumed_content_tokens", "consumed_ntp_labels",
                    "consumed_a2_labels", "consumed_content_bytes",
                    "cursor_sha256"):
            if state.get(key) != expected.get(key):
                raise ScheduleError(f"cursor {key} mismatch")
        return expected

    def batch_at(self, start):
        index = start
        actual = []
        plan_indices = []
        for _ in range(self.batch_blocks):
            if index >= len(self.order):
                break
            actual.append(self.materialize(index))
            plan_indices.append(index)
            index += 1
        cursor = self.cursor_state(index)
        return Batch(
            actual_blocks=tuple(actual),
            content_tokens=sum(item["content_tokens"] for item in actual),
            ntp_labels=sum(item["ntp_labels"] for item in actual),
            a2_labels=sum(item["a2_labels"] for item in actual),
            content_bytes=sum(item["content_bytes"] for item in actual),
            cursor=cursor, plan_indices=tuple(plan_indices))

    def iter_batches(self, start=0):
        index = start
        while index < len(self.order):
            batch = self.batch_at(index)
            yield batch
            index = batch.cursor["next_plan_index"]

    def iter_updates(self, start=0):
        index = start
        update_index = start // (self.batch_blocks * self.accum_steps)
        while index < len(self.order):
            actual = []
            for _ in range(self.accum_steps):
                if index >= len(self.order):
                    break
                batch = self.batch_at(index)
                actual.append(batch)
                index = batch.cursor["next_plan_index"]
            if not actual:
                break
            cursor = actual[-1].cursor
            yield Window(actual_batches=tuple(actual),
                         padding_batches=self.accum_steps - len(actual),
                         update_index=update_index, cursor=cursor)
            update_index += 1

    def summary(self):
        return {
            "plan_sha256": self.plan_sha256,
            "blocks": len(self.order),
            "content_tokens": int(self.prefix_content[-1]),
            "ntp_labels": int(self.prefix_ntp[-1]),
            "a2_labels": int(self.prefix_a2[-1]),
            "content_bytes": int(self.prefix_bytes[-1]),
            "updates": ((len(self.order) + self.batch_blocks * self.accum_steps - 1)
                        // (self.batch_blocks * self.accum_steps)),
            "batch_blocks": self.batch_blocks,
            "accum_steps": self.accum_steps,
            "streams": self.meta["streams"],
            "final_take": self.final_take,
            "cursor_0": self.cursor_state(0),
        }

    def cursor_at_content(self, target):
        if target < 0 or target > int(self.prefix_content[-1]):
            raise ScheduleError("content target outside schedule")
        low, high = 0, len(self.prefix_content) - 1
        while low < high:
            middle = (low + high) // 2
            if int(self.prefix_content[middle]) < target:
                low = middle + 1
            else:
                high = middle
        return self.cursor_state(low)
