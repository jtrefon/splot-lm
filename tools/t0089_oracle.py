"""Independent packed-stream, label and loss-mask oracle for T0089.

The producer is the accepted v4 bridge.  This oracle re-reads raw block pages,
token shards and the token-byte table without calling the bridge materializer
for its expected values.  It then compares its independently reconstructed
input/label/mask/byte-offset tensors with the bridge reader for every packed
block.  It also checks train-only counts, family isolation and uniqueness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import struct
import sys
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge

IGNORE = -100
SEQUENCE_LENGTH = 512
PAD, BOS, EOS = 0, 1, 2


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def read_pages(root, pages):
    for page in pages:
        path = root / page["path"]
        data = path.read_bytes()
        if sha256_bytes(data) != page["sha256"]:
            raise RuntimeError(f"page hash mismatch: {page['path']}")
        for line in data.splitlines():
            yield json.loads(line)


class Shards:
    def __init__(self, root, manifest):
        self.root = Path(root)
        self.files = {}
        self.maps = {}
        for shard in manifest["shards"]:
            path = self.root / shard["path"]
            data = path.read_bytes()
            if len(data) != shard["bytes"]:
                raise RuntimeError(f"shard byte mismatch: {shard['path']}")
            if sha256_bytes(data) != shard["sha256"]:
                raise RuntimeError(f"shard hash mismatch: {shard['path']}")
            self.files[shard["path"]] = shard
            self.maps[shard["path"]] = memoryview(data)

    def tokens(self, path, offset, count):
        shard = self.files.get(path)
        if shard is None:
            raise RuntimeError(f"unknown shard: {path}")
        if offset < 0 or count < 0 or (offset + count) * 2 > shard["bytes"]:
            raise RuntimeError(f"shard slice out of range: {path}")
        raw = self.maps[path][offset * 2:(offset + count) * 2]
        return list(struct.unpack("<" + "H" * count, raw))


def labels_for(tokens):
    one = [IGNORE] * len(tokens)
    two = [IGNORE] * len(tokens)
    for index in range(len(tokens)):
        if index + 1 < len(tokens):
            one[index] = tokens[index + 1]
        if index + 2 < len(tokens):
            two[index] = tokens[index + 2]
    return one, two


def materialize(block, shards, table):
    input_ids, document_ids, positions, valid = [], [], [], []
    control, byte_lengths, byte_offsets = [], [], []
    labels1, labels2 = [], []
    for ref in block["documents"]:
        ids = shards.tokens(ref["shard"], ref["offset"], ref["count"])
        content = b"".join(table[token] for token in ids)
        if sha256_bytes(content) != ref["content_sha256"]:
            raise RuntimeError(f"segment content hash mismatch: {ref['segment_id']}")
        if len(content) != ref["text_bytes"]:
            raise RuntimeError(f"segment byte mismatch: {ref['segment_id']}")
        tokens = [BOS] + ids + [EOS]
        input_ids.extend(tokens)
        document_ids.extend([ref["ordinal"]] * len(tokens))
        positions.extend(range(len(tokens)))
        valid.extend([True] * len(tokens))
        control.extend([True] + [False] * len(ids) + [True])
        byte_lengths.extend([0] + [len(table[token]) for token in ids] + [0])
        offset = 0
        offsets = [0]
        for token in ids:
            offset += len(table[token])
            offsets.append(offset)
        byte_offsets.extend([0] + offsets[:-1] + [offset])
        one, two = labels_for(tokens)
        labels1.extend(one)
        labels2.extend(two)
    if len(input_ids) > SEQUENCE_LENGTH:
        raise RuntimeError("block exceeds sequence length")
    pad = SEQUENCE_LENGTH - len(input_ids)
    input_ids.extend([PAD] * pad)
    document_ids.extend([-1] * pad)
    positions.extend([0] * pad)
    valid.extend([False] * pad)
    control.extend([True] * pad)
    byte_lengths.extend([0] * pad)
    byte_offsets.extend([-1] * pad)
    labels1.extend([IGNORE] * pad)
    labels2.extend([IGNORE] * pad)
    return {
        "input_ids": input_ids,
        "document_ids": document_ids,
        "position_ids": positions,
        "valid": valid,
        "control_mask": control,
        "token_byte_lengths": byte_lengths,
        "token_byte_offsets": byte_offsets,
        "labels": {1: labels1, 2: labels2},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()
    heartbeat = None
    if args.liveness:
        from t0066_mtp_common import Heartbeat
        heartbeat = Heartbeat(args.liveness)
        heartbeat.start()

    def stage(phase, **extra):
        if args.stage is not None:
            value = {"updated_monotonic": __import__("time").monotonic(),
                     "phase": phase}
            value.update(extra)
            write(args.stage, value)

    stage("load")
    root = Path(args.dataset_root)
    manifest_path = root / "manifest.json"
    if sha256_bytes(manifest_path.read_bytes()) != args.manifest_sha256:
        raise RuntimeError("manifest hash mismatch")
    manifest = load(manifest_path)
    token_table = load(root / "token-bytes.json")
    if token_table.get("vocab_size") != manifest["vocab_size"]:
        raise RuntimeError("token table vocabulary mismatch")
    table = [bytes.fromhex(value) for value in token_table["token_bytes"]]
    shards = Shards(root, manifest)
    dataset = bridge.V4Dataset.open(root, args.manifest_sha256)

    failures = []
    segment_meta = {}
    split_keys = {"train": set(), "validation": set()}
    split_docs = {"train": set(), "validation": set()}
    counts = {split: Counter() for split in ("train", "validation")}
    language_bytes = {split: Counter() for split in ("train", "validation")}
    domain_tokens = {split: Counter() for split in ("train", "validation")}
    source_tokens = {split: Counter() for split in ("train", "validation")}
    segment_hashes = Counter()
    block_hashes = Counter()

    for page in manifest["document_pages"]:
        if page["split"] not in split_keys:
            continue
        for row in read_pages(root, [page]):
            segment_meta[row["segment_id"]] = row
            split_docs[row["split"]].add(row["doc_id"])
            split_keys[row["split"]].add(row["group_id"])
            split_keys[row["split"]].add(row["component_id"])
            for key in row.get("family_keys") or []:
                split_keys[row["split"]].add(key)
            counts[row["split"]]["segments"] += 1
            counts[row["split"]]["tokens"] += row["token_count"]
            counts[row["split"]]["bytes"] += row["text_bytes"]
            language_bytes[row["split"]][row["language"]] += row["text_bytes"]
            domain_tokens[row["split"]][row["domain"]] += row["token_count"]
            source_tokens[row["split"]][row["source_id"]] += row["token_count"]
            segment_hashes[(row["split"], row["content_sha256"])] += 1

    stage("documents", segments=len(segment_meta),
          train_documents=len(split_docs["train"]),
          validation_documents=len(split_docs["validation"]))
    if split_keys["train"] & split_keys["validation"]:
        failures.append("train/validation family keys overlap")
    if split_docs["train"] & split_docs["validation"]:
        failures.append("train/validation document IDs overlap")
    duplicate_segments = sum(value - 1 for (split, _), value in segment_hashes.items()
                             if split == "train" and value > 1)

    block_counts = {split: Counter() for split in ("train", "validation")}
    for page in manifest["block_pages"]:
        split = page["split"]
        if split not in block_counts:
            continue
        stage("blocks", split=split, first=page["first"], last=page["last"],
              checked=block_counts[split]["blocks"])
        for block in read_pages(root, [page]):
            expected = materialize(block, shards, table)
            actual = dataset.read_block(block["block_id"])
            for key in ("input_ids", "document_ids", "position_ids", "valid",
                        "control_mask", "token_byte_lengths", "token_byte_offsets"):
                if expected[key] != actual[key]:
                    failures.append(f"{split} block {block['block_id']} {key} mismatch")
                    break
            for offset in (1, 2):
                if expected["labels"][offset] != actual["labels"][offset]:
                    failures.append(
                        f"{split} block {block['block_id']} label{offset} mismatch")
                    break
            content_tokens = sum(ref["count"] for ref in block["documents"])
            valid_tokens = sum(ref["count"] + 2 for ref in block["documents"])
            ntp_labels = sum(ref["count"] + 1 for ref in block["documents"])
            if block["content_tokens"] != content_tokens:
                failures.append(f"{split} block {block['block_id']} content count")
            if block["valid_tokens"] != valid_tokens:
                failures.append(f"{split} block {block['block_id']} valid count")
            if block["ntp_labels"] != ntp_labels:
                failures.append(f"{split} block {block['block_id']} label count")
            block_counts[split]["blocks"] += 1
            block_counts[split]["content_tokens"] += content_tokens
            block_counts[split]["valid_tokens"] += valid_tokens
            block_counts[split]["ntp_labels"] += ntp_labels
            block_hashes[(split, sha256_bytes(json.dumps(
                block, sort_keys=True, separators=(",", ":")).encode()))] += 1
            if len(failures) > 20:
                break
        if len(failures) > 20:
            break

    duplicate_blocks = sum(value - 1 for (split, _), value in block_hashes.items()
                           if split == "train" and value > 1)
    for split in ("train", "validation"):
        expected = manifest["counts"][split]
        for key in ("blocks", "content_tokens", "valid_tokens", "ntp_labels"):
            if block_counts[split][key] != expected[key]:
                failures.append(f"{split} manifest {key} mismatch")
        if counts[split]["tokens"] != expected["content_tokens"]:
            failures.append(f"{split} segment token total mismatch")
        if counts[split]["bytes"] != expected["content_target_bytes"]:
            failures.append(f"{split} segment byte total mismatch")

    train_tokens = counts["train"]["tokens"]
    social_tokens = domain_tokens["train"]["social_science"]
    ppc_tokens = source_tokens["train"]["ppc"]
    social_bytes = sum(
        row["text_bytes"] for row in segment_meta.values()
        if row["split"] == "train" and row["domain"] == "social_science")
    train_bytes = counts["train"]["bytes"]
    natural_pl = sum(
        row["text_bytes"] for row in segment_meta.values()
        if row["split"] == "train" and row["language"] == "pl"
        and row["source_id"] != "tldr")
    natural_en = sum(
        row["text_bytes"] for row in segment_meta.values()
        if row["split"] == "train" and row["language"] == "en"
        and row["source_id"] != "tldr")
    pl_share = natural_pl / max(1, natural_pl + natural_en)
    held_pl = language_bytes["validation"]["pl"]
    held_en = language_bytes["validation"]["en"]
    train_domains = set(domain_tokens["train"])
    val_domains = set(domain_tokens["validation"])
    shared_domains = len(train_domains & val_domains)

    checks = {
        "token_table": True,
        "shards": True,
        "segment_content_hashes": True,
        "labels_offset1": not any("label1" in value for value in failures),
        "labels_offset2": not any("label2" in value for value in failures),
        "loss_masks": not any("valid" in value or "control" in value
                              or "document_ids" in value or "position_ids" in value
                              for value in failures),
        "byte_offsets": not any("token_byte" in value for value in failures),
        "manifest_counts": not any("manifest" in value for value in failures),
        "family_isolation": not any("family" in value or "document IDs" in value
                                    for value in failures),
        "held_bytes_100k": held_pl >= 100_000 and held_en >= 100_000,
        "shared_domains_8": shared_domains >= 8,
        "pl_35_65": 0.35 <= pl_share <= 0.65,
        "social_50": social_tokens / max(1, train_tokens) <= 0.50
        and social_bytes / max(1, train_bytes) <= 0.50,
        "ppc_25": ppc_tokens / max(1, train_tokens) <= 0.25,
        "target_27m": train_tokens >= 27_000_000,
        "unique_train_segments": duplicate_segments == 0,
    }
    status = "passed" if all(checks.values()) and not failures else "failed"
    result = {
        "schema": "splot-t0089-oracle-v1",
        "status": status,
        "manifest_sha256": args.manifest_sha256,
        "dataset_root": str(root),
        "checks": checks,
        "failures": failures,
        "counts": {
            "train": dict(counts["train"]),
            "validation": dict(counts["validation"]),
            "train_blocks": dict(block_counts["train"]),
            "validation_blocks": dict(block_counts["validation"]),
            "train_documents": len(split_docs["train"]),
            "validation_documents": len(split_docs["validation"]),
            "train_domains": sorted(train_domains),
            "validation_domains": sorted(val_domains),
            "shared_domains": shared_domains,
            "train_tokens_by_source": dict(source_tokens["train"]),
            "train_tokens_by_domain": dict(domain_tokens["train"]),
            "validation_bytes_by_language": dict(language_bytes["validation"]),
            "duplicate_train_segments": duplicate_segments,
            "duplicate_train_blocks": duplicate_blocks,
        },
        "shares": {
            "pl_natural_bytes": pl_share,
            "social_tokens": social_tokens / max(1, train_tokens),
            "social_bytes": social_bytes / max(1, train_bytes),
            "ppc_tokens": ppc_tokens / max(1, train_tokens),
            "held_pl_bytes": held_pl,
            "held_en_bytes": held_en,
        },
        "test_blocks_read": False,
    }
    if heartbeat is not None:
        heartbeat.stop()
    stage("done", status=status)
    write(args.out, result)
    print(json.dumps({"status": status, "checks": checks,
                      "failures": failures[:5],
                      "train_tokens": train_tokens,
                      "duplicate_train_segments": duplicate_segments},
                     indent=2))
    return 0 if status == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
