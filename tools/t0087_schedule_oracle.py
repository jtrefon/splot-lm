"""Independent raw-shard oracle for the executable 100M ordered schedule.

Reconstructs every selected segment prefix and its actual content/NTP/A2/EOS
masks directly from the immutable plan and uint16 shards.  It imports neither
the adapter nor the planner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import t0089_common as streamlib

BOS, PAD, EOS, IGNORE = 1, 0, 2, -100
LENGTH = 512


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
                raise ValueError("shard byte length mismatch")
            if sha_bytes(data) != expected["sha256"]:
                raise ValueError("shard hash mismatch")
            self.cache[name] = data
        data = self.cache[name]
        start = ref["offset"] * 2
        end = start + ref["count"] * 2
        raw = data[start:end]
        if len(raw) != ref["count"] * 2:
            raise ValueError("truncated shard read")
        return struct.unpack("<" + "H" * ref["count"], raw)


def parent_index(record_id, segment_index):
    match = re.search(r":s([0-9]{5,})$", str(record_id))
    if match:
        return str(record_id)[:match.start()], int(match.group(1))
    return str(record_id), int(segment_index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-blocks", type=int, default=None)
    args = parser.parse_args()
    stream = streamlib.IndependentStream.open(args.stream,
                                              args.manifest_sha256)
    plan = load(args.plan)
    expected_plan = sha({key: value for key, value in plan.items()
                         if key != "plan_sha256"})
    if expected_plan != plan.get("plan_sha256"):
        raise SystemExit("plan hash mismatch")
    blocks = plan["blocks"][:args.max_blocks]
    shards = Shards(args.stream, stream.shards)
    meta = {}
    parent_max = {}
    for page in stream.document_pages:
        if page["split"] != "train":
            continue
        raw = (args.stream / page["path"]).read_bytes()
        if sha_bytes(raw) != page["sha256"]:
            raise SystemExit("document page hash mismatch")
        for line in raw.splitlines():
            row = json.loads(line)
            meta[row["segment_id"]] = row
            parent, index = parent_index(row["record_id"],
                                         row.get("segment_index", 0))
            parent_max[parent] = max(parent_max.get(parent, -1), index)
    content_tokens = ntp_labels = a2_labels = content_bytes = 0
    eos_segments = full_segments = partial_segments = 0
    mask_hash = hashlib.sha256()
    ordinal = 0
    failures = []
    for plan_index, block in enumerate(blocks):
        record = stream._block_record(block["block_id"])
        if record["split"] != "train":
            failures.append(f"non-train block {block['block_id']}")
            continue
        refs = {row["segment_id"]: row for row in record["documents"]}
        block_content = block_ntp = block_a2 = block_bytes = 0
        for segment in block["segments"]:
            ref = refs.get(segment["segment_id"])
            row = meta.get(segment["segment_id"])
            if ref is None or row is None:
                failures.append(f"missing segment {segment['segment_id']}")
                continue
            tokens = shards.tokens(ref)
            take = segment["take_tokens"]
            raw = b"".join(stream.table[token] for token in tokens[:take])
            if sha_bytes(raw) != segment["content_sha256"]:
                failures.append(f"content hash {segment['segment_id']}")
            if len(raw) != segment["text_bytes"]:
                failures.append(f"byte count {segment['segment_id']}")
            parent, index = parent_index(row["record_id"],
                                         row.get("segment_index", 0))
            final = index == parent_max.get(parent, -1)
            truncated = bool(segment["truncated"])
            has_eos = (not truncated) and final
            sequence = [BOS] + list(tokens[:take]) + (
                [EOS] if has_eos else [])
            one = [IGNORE] * len(sequence)
            two = [IGNORE] * len(sequence)
            for position in range(len(sequence)):
                if position + 1 < len(sequence):
                    one[position] = sequence[position + 1]
                if position + 2 < len(sequence):
                    two[position] = sequence[position + 2]
            content_mask = [False] * len(sequence)
            eos_mask = [False] * len(sequence)
            for position in range(1, 1 + take):
                content_mask[position] = True
            if has_eos:
                eos_mask[-1] = True
            ntp_mask = [value != IGNORE for value in one]
            a2_mask = [value != IGNORE for value in two]
            block_content += take
            block_ntp += sum(ntp_mask)
            block_a2 += sum(a2_mask)
            block_bytes += len(raw)
            content_tokens += take
            ntp_labels += sum(ntp_mask)
            a2_labels += sum(a2_mask)
            content_bytes += len(raw)
            eos_segments += int(has_eos)
            full_segments += int(not truncated)
            partial_segments += int(truncated)
            mask_hash.update(canonical({
                "ordinal": ordinal,
                "segment_id": segment["segment_id"],
                "tokens": sequence,
                "content_mask": content_mask,
                "ntp_mask": ntp_mask,
                "a2_mask": a2_mask,
                "eos_mask": eos_mask,
            }).encode())
            ordinal += 1
            for key, labels in (("ntp", one), ("a2", two)):
                for position in range(len(labels)):
                    if labels[position] != IGNORE:
                        if position >= len(sequence):
                            failures.append(f"{key} label beyond sequence")
                        if labels[position] == PAD:
                            failures.append(f"{key} label references padding")
        if block_content != block["tokens"]:
            failures.append(f"block content count {block['block_id']}")
    summary = plan.get("summary", {})
    checks = {
        "block_count": len(blocks) == len(plan["blocks"]) if args.max_blocks is None else True,
        "content_tokens_plan": (args.max_blocks is not None
                                or content_tokens == summary.get("content_tokens")),
        "content_bytes_plan": (args.max_blocks is not None
                               or content_bytes == summary.get("content_bytes")),
        "ordered_block_hash": plan.get("ordered_block_sha256") == sha([
            {"block_id": block["block_id"],
             "segments": [{key: item[key] for key in (
                 "segment_id", "take_tokens", "language", "domain",
                 "content_sha256")} for item in block["segments"]]}
            for block in plan["blocks"]]),
    }
    passed = not failures and all(checks.values())
    result = {
        "schema": "splot-t0087-schedule-oracle-v1",
        "passed": passed,
        "failures": failures[:100],
        "checks": checks,
        "plan_sha256": plan.get("plan_sha256"),
        "ordered_block_sha256": plan.get("ordered_block_sha256"),
        "blocks": len(blocks),
        "segments": ordinal,
        "content_tokens": content_tokens,
        "ntp_labels": ntp_labels,
        "a2_labels": a2_labels,
        "content_bytes": content_bytes,
        "full_segments": full_segments,
        "partial_segments": partial_segments,
        "eos_segments": eos_segments,
        "mask_sha256": mask_hash.hexdigest(),
        "test_text_read": False,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True,
                                         allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in (
        "passed", "failures", "blocks", "segments", "content_tokens",
        "ntp_labels", "a2_labels", "content_bytes", "partial_segments",
        "eos_segments", "mask_sha256")}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
