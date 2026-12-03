"""T0087 attempt-002 independent packed inventory, family and duplicate oracle.

Reconstructs every packed block from raw uint16 shards, independently derives
labels/masks/UTF-8 target bytes, checks segment uniqueness and manifest counts,
and independently recomputes the acquisition exact/normalized/near duplicate
and transitive family graph.  It never opens sealed test text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0089_common as streamlib


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def iter_docs(root):
    for path in sorted((root / "documents").glob("*.jsonl")):
        with path.open() as handle:
            for line in handle:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    stream = streamlib.IndependentStream.open(args.stream, args.manifest_sha256)
    inventory = {}
    segment_hashes = set()
    duplicate_segments = 0
    duplicate_segment_tokens = 0
    duplicate_segment_sources = Counter()
    by_domain = defaultdict(Counter)
    by_language = defaultdict(Counter)
    by_source = defaultdict(Counter)
    by_domain_split = defaultdict(lambda: defaultdict(Counter))
    by_language_split = defaultdict(lambda: defaultdict(Counter))
    by_source_split = defaultdict(lambda: defaultdict(Counter))
    for split in ("train", "validation"):
        counts = Counter()
        for block_id in stream.block_ids(split):
            block = stream.read_block(block_id)
            meta = block["meta"]
            refs = stream._block_record(block_id)["documents"]
            for ref in refs:
                if ref["content_sha256"] in segment_hashes:
                    duplicate_segments += 1
                    duplicate_segment_tokens += ref["count"]
                    duplicate_segment_sources[meta["source_id"]] += 1
                segment_hashes.add(ref["content_sha256"])
            content_bytes = sum(
                block["target_bytes"][1][index]
                for index, selected in enumerate(block["content_mask"][1])
                if selected)
            counts["blocks"] += 1
            counts["documents"] += block["documents"]
            counts["content_tokens"] += meta["content_tokens"]
            counts["ntp_labels"] += meta["ntp_labels"]
            counts["valid_tokens"] += meta["valid_tokens"]
            counts["content_bytes"] += content_bytes
            counts["content_target_bytes"] = counts["content_bytes"]
            counts["content_labels"] += sum(block["content_mask"][1])
            counts["eos_labels"] += sum(block["eos_mask"][1])
            for table, split_table, key in (
                    (by_domain, by_domain_split, meta["domain"]),
                    (by_language, by_language_split, meta["language"]),
                    (by_source, by_source_split, meta["source_id"])):
                entry = table[key]
                entry["content_tokens"] += meta["content_tokens"]
                entry["content_bytes"] += content_bytes
                entry["blocks"] += 1
                split_entry = split_table[split][key]
                split_entry["content_tokens"] += meta["content_tokens"]
                split_entry["content_bytes"] += content_bytes
                split_entry["blocks"] += 1
        inventory[split] = dict(counts)
    manifest_counts = stream.manifest["counts"]
    consistency = {}
    for split in ("train", "validation"):
        expected = manifest_counts["by_split"][split]
        consistency[split] = {
            key: {"actual": inventory[split].get(key),
                  "manifest": expected.get(key),
                  "match": inventory[split].get(key) == expected.get(key)}
            for key in ("blocks", "content_tokens", "ntp_labels",
                        "valid_tokens", "content_target_bytes")
        }
    dataset = bridge.V4Dataset.open(args.stream, args.manifest_sha256)
    admitted = set()
    for split in ("train", "validation"):
        for doc in dataset.iter_documents(split):
            admitted.add(doc["doc_id"])
    # Independent acquisition duplicate/family graph on admitted documents.
    exact = {"train": set(), "validation": set()}
    normalized = {"train": set(), "validation": set()}
    bands = defaultdict(list)
    near = Counter()
    family = defaultdict(set)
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

    docs = 0
    admitted_docs = 0
    for doc in iter_docs(args.acquisition):
        split = doc["split"]
        if split not in ("train", "validation"):
            continue
        if not bridge.REVISION_RE.match(doc["revision"]):
            doc["revision"] = "sha256:" + hashlib.sha256(
                doc["revision"].encode("utf-8")).hexdigest()
            doc["provenance"]["source_revision"] = doc["revision"]
        identity = {
            "source_id": doc["source_id"],
            "source_revision": doc["revision"],
            "record_id": doc["provenance"]["record_id"],
            "parent_record_id": doc["provenance"]["parent_record_id"],
            "derivation": doc["provenance"]["derivation"],
        }
        doc_id = hashlib.sha256(json.dumps(
            identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if doc_id not in admitted:
            continue
        docs += 1
        admitted_docs += 1
        raw = doc["text"].encode("utf-8")
        exact_hash = hashlib.sha256(raw).hexdigest()
        norm_hash = hashlib.sha256(
            __import__("re").sub(r"\W+", "", doc["text"].casefold()).encode()).hexdigest()
        sim = bridge._simhash64(doc["text"])
        duplicate = False
        if exact_hash in exact["validation"] or exact_hash in exact["train"]:
            duplicate = True
        elif norm_hash in normalized["validation"] or norm_hash in normalized["train"]:
            duplicate = True
        else:
            for band in range(8):
                bucket = (sim >> (band * 8)) & 0xFF
                for previous in bands[(band, bucket)]:
                    if (sim ^ previous).bit_count() <= 3:
                        duplicate = True
                        break
                if duplicate:
                    break
        if duplicate:
            near[split] += 1
            continue
        exact[split].add(exact_hash)
        normalized[split].add(norm_hash)
        for band in range(8):
            bands[(band, (sim >> (band * 8)) & 0xFF)].append(sim)
        keys = set(doc["provenance"]["family_keys"])
        keys.add(doc["component_id"])
        keys.add(doc["group_id"])
        for key in keys:
            family[key].add(split)
        first = sorted(keys)[0]
        for key in keys:
            union(first, key)
    components = defaultdict(set)
    for key, splits in family.items():
        components[find(key)].update(splits)
    cross = [root for root, splits in components.items() if len(splits) > 1]
    train = inventory["train"]
    val = inventory["validation"]
    unique_train_tokens = train["content_tokens"] - duplicate_segment_tokens
    train_bytes = train["content_bytes"]
    social_bytes = by_domain_split["train"]["social_science"]["content_bytes"]
    ppc_bytes = by_source_split["train"]["ppc"]["content_bytes"]
    pl_bytes = by_language_split["train"]["pl"]["content_bytes"]
    shared_domains = set(by_domain_split["train"]) & set(by_domain_split["validation"])
    gate = {
        "train_content_tokens": train["content_tokens"],
        "unique_train_content_tokens": unique_train_tokens,
        "train_content_bytes": train_bytes,
        "target_110m": unique_train_tokens >= 110_000_000,
        "shared_domains": len(shared_domains),
        "pl_share": pl_bytes / train_bytes if train_bytes else 0,
        "social_share": social_bytes / train_bytes if train_bytes else 0,
        "ppc_share": ppc_bytes / train_bytes if train_bytes else 0,
        "validation_pl_bytes": by_language_split["validation"]["pl"]["content_bytes"],
        "validation_en_bytes": by_language_split["validation"]["en"]["content_bytes"],
    }
    gate["pl_35_65"] = .35 <= gate["pl_share"] <= .65
    gate["social_50"] = gate["social_share"] <= .50
    gate["ppc_25"] = gate["ppc_share"] <= .25
    gate["pl_en_val_100k"] = (gate["validation_pl_bytes"] >= 100000
                              and gate["validation_en_bytes"] >= 100000)
    result = {
        "schema": "splot-t0087-oracle-v1",
        "manifest_sha256": stream.manifest_sha256,
        "manifest_consistency": consistency,
        "inventory": inventory,
        "by_domain": {key: dict(value) for key, value in sorted(by_domain.items())},
        "by_language": {key: dict(value) for key, value in sorted(by_language.items())},
        "by_source": {key: dict(value) for key, value in sorted(by_source.items())},
        "duplicate_segments": duplicate_segments,
        "duplicate_segment_tokens": duplicate_segment_tokens,
        "duplicate_segment_sources": dict(duplicate_segment_sources),
        "acquisition_documents": admitted_docs,
        "duplicate_documents": dict(near),
        "cross_split_family_components": len(cross),
        "gate": gate,
        "passed": (
            all(all(item["match"] for item in consistency[split].values())
                for split in ("train", "validation"))
            and duplicate_segments == 0
            and not cross
            and all(gate[key] for key in
                    ("target_110m", "pl_35_65", "social_50", "ppc_25",
                     "pl_en_val_100k"))
        ),
        "test_blocks_read": False,
    }
    write(args.out, result)
    print(json.dumps({
        "train_content_tokens": train["content_tokens"],
        "duplicate_segments": duplicate_segments,
        "cross_split_family_components": len(cross),
        "gate": gate,
        "passed": result["passed"],
    }, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
