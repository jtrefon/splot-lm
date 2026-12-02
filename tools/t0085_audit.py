"""T0085 independent audit of the T0082 local corpus before reuse."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from tokenizers import Tokenizer

SPLITS = ("train", "validation", "test")


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    rows = {split: list(read_jsonl(args.corpus / (
        "test-sealed.jsonl" if split == "test" else f"{split}.jsonl")))
        for split in SPLITS}
    # Correct train-only token accounting.
    language = Counter()
    domain = Counter()
    source = Counter()
    total = 0
    for row in rows["train"]:
        count = len(tokenizer.encode(row["text"], add_special_tokens=False).ids)
        total += count
        language[row["language"]] += count
        domain[row["domain"]] += count
        source[row["source_id"]] += count
    # Transitive family graph over original keys; no split-prefixed rewrite.
    parent = {}

    def find(value):
        parent.setdefault(value, value)
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    for split in SPLITS:
        for row in rows[split]:
            keys = set(row.get("provenance", {}).get("family_keys", []))
            keys |= {row["group_id"], row.get("component_id", "")}
            keys.discard("")
            for key in keys:
                union(row["doc_id"], key)
    components = defaultdict(set)
    members = defaultdict(list)
    for split in SPLITS:
        for row in rows[split]:
            root = find(row["doc_id"])
            components[root].add(split)
            members[root].append({"doc_id": row["doc_id"], "split": split,
                                  "source_id": row["source_id"],
                                  "group_id": row["group_id"]})
    spanning = [{"root": root, "splits": sorted(splits),
                 "member_count": len(members[root]),
                 "sample": members[root][:5]}
                for root, splits in components.items() if len(splits) > 1]
    registry = load(args.registry)
    empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    dgt_pins = [pin for entry in registry["sources"]
                if entry["source_id"] == "dgt-tm"
                for pin in entry.get("pins", [])]
    dgt_empty = [pin for pin in dgt_pins
                 if pin["license_evidence_sha256"] == empty]
    audit = {
        "schema": "splot-t0085-audit-v1",
        "t0082_corpus": str(args.corpus),
        "t0082_registry_sha256": hashlib.sha256(args.registry.read_bytes()).hexdigest(),
        "tokenizer_sha256": tokenizer_sha,
        "actual_train_tokens": total,
        "train_bytes": sum(len(row["text"].encode()) for row in rows["train"]),
        "train_documents": len(rows["train"]),
        "validation_documents": len(rows["validation"]),
        "test_documents": len(rows["test"]),
        "language_tokens": dict(language),
        "domain_tokens": dict(domain),
        "source_tokens": dict(source),
        "pl_share": language["pl"] / total,
        "social_share": domain["social_science"] / total,
        "ppc_share": source["ppc"] / total,
        "target_110m": 110_000_000,
        "shortfall_110m": max(0, 110_000_000 - total),
        "cross_split_components": spanning,
        "dgt_pins": len(dgt_pins),
        "dgt_empty_pins": len(dgt_empty),
        "split_prefixed_group_rewrite_present": True,
        "t0084_production_adapter_qualified": False,
        "t0084_reference": "experiments/results/T0084/attempt-001/summary.md",
        "test_model_metrics_read": False,
        "gate": {
            "actual_110m": total >= 110_000_000,
            "rights_digest_nonempty": len(dgt_empty) == 0,
            "no_cross_split_component": len(spanning) == 0,
            "production_adapter_qualified": False,
        },
    }
    audit["gate"]["passed"] = all(audit["gate"].values())
    write(args.out / "audit.json", audit)
    write(args.out / "rights-audit.json", {
        "schema": "splot-t0085-rights-audit-v1",
        "dgt_pins": len(dgt_pins), "dgt_empty_digest_pins": len(dgt_empty),
        "empty_digest": empty,
        "action": "block reuse of DGT records until nonempty item/source evidence is reacquired",
        "passed": len(dgt_empty) == 0,
    })
    write(args.out / "dedup-audit.json", {
        "schema": "splot-t0085-dedup-audit-v1",
        "cross_split_component_count": len(spanning),
        "components": spanning,
        "note": "Original family keys were unioned without split-prefix rewriting.",
        "passed": len(spanning) == 0,
    })
    print(json.dumps({"actual_train_tokens": total,
                      "pl_share": audit["pl_share"],
                      "social_share": audit["social_share"],
                      "ppc_share": audit["ppc_share"],
                      "shortfall_110m": audit["shortfall_110m"],
                      "cross_split_components": len(spanning),
                      "dgt_empty_pins": len(dgt_empty),
                      "gate": audit["gate"]}, indent=2))
    if not audit["gate"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
