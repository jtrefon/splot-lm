"""T0087 attempt-003 independent global family graph and split isolation.

Builds a union-find over original unsplit family keys from every T0082 and
T0087 input record, including dedup intermediaries, excluded candidates and
the pre-existing sealed test *metadata* (never sealed text).  Canonical
cross-source DOI/PMCID aliases and repository work/author/edition keys are
added before any admission filtering.  Any component connected to test, or to
both train and validation, is quarantined as a whole.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def norm(value):
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def ppc_sitting(record_id):
    match = re.fullmatch(r"(.+)-([0-9]{2,4})", str(record_id))
    return match.group(1) if match else str(record_id)


def keys_for(record, origin, aliases):
    """Return the original and canonical family keys for one input record."""
    provenance = record.get("provenance") or {}
    keys = set()
    for value in provenance.get("family_keys") or []:
        if isinstance(value, str) and value.strip():
            keys.add(value)
    for value in (record.get("group_id"), provenance.get("group_id"),
                  record.get("component_id"), provenance.get("component_id")):
        if isinstance(value, str) and value.strip():
            keys.add(value)
    source = record.get("source_id") or provenance.get("source_id") or ""
    record_id = str(provenance.get("record_id") or record.get("record_id") or "")
    if source.startswith("pmc-oa"):
        match = re.search(r"PMC[0-9]+", record_id)
        if match:
            pmcid = match.group(0)
            keys.add(f"pmcid:{pmcid}")
            keys.add(f"pmc-work:{pmcid}")
            version = re.search(r"PMC[0-9]+\.([0-9]+)", record_id)
            if version:
                keys.add(f"pmc-version:{pmcid}.{version.group(1)}")
    if source == "plos":
        doi = record_id[5:] if record_id.startswith("plos:") else record_id
        doi = doi.split(":chunk", 1)[0].strip().lower()
        if doi.startswith("10."):
            keys.add(f"doi:{doi}")
            keys.add(f"plos:{doi}")
    if source == "ppc":
        keys.add(f"ppc-sitting:{ppc_sitting(record_id)}")
    if source == "wolne-lektury":
        slug = record_id[3:] if record_id.startswith("wl:") else record_id
        if slug:
            keys.add(f"wl-slug:{slug.casefold()}")
    if source == "dgt-tm":
        keys.add(f"dgt-record:{record_id.casefold()}")
    title = provenance.get("edition") or ""
    author = provenance.get("author") or record.get("attribution") or ""
    if source in ("openstax-us", "openstax-pl") and title:
        keys.add(f"openstax-edition:{norm(title)}")
    if source == "arxiv-cc":
        match = re.search(r"([0-9]{4}\.[0-9]{4,5})", record_id)
        if match:
            keys.add(f"arxiv-work:{match.group(1)}")
    # Exact content identity only.  T0082 item_sha256 is a shared source/
    # archive hash for tldr/DGT, not a per-document identity, so it must not
    # be used as a family key.
    value = record.get("content_sha256")
    if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
        keys.add(f"content-sha:{value}")
    for alias in aliases.get(record.get("doc_id"), []):
        keys.add(alias)
    keys.discard("")
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t0082-corpus", required=True, type=Path)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--aliases", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    aliases = load(args.aliases) if args.aliases and args.aliases.exists() else {}

    records = []
    seen = set()

    def add(origin, record, split=None, byte_length=None):
        doc_id = record.get("doc_id")
        split = split or record.get("split")
        if not doc_id or split not in ("train", "validation", "test"):
            return
        identity = (origin, split, doc_id)
        if identity in seen:
            return
        seen.add(identity)
        source = record.get("source_id") or "unknown"
        if byte_length is None:
            text = record.get("text")
            byte_length = (len(text.encode("utf-8")) if isinstance(text, str)
                           else int(record.get("bytes") or 0))
        records.append({
            "origin": origin,
            "source_id": source,
            "split": split,
            "doc_id": doc_id,
            "bytes": int(byte_length),
            "content_sha256": record.get("content_sha256"),
            "keys": keys_for(record, origin, aliases),
        })

    manifest = args.t0082_corpus / "manifest.jsonl"
    for record in read_jsonl(manifest):
        add("t0082-manifest", record, record.get("split"),
            int(record.get("bytes") or 0))
    for record in read_jsonl(args.t0082_corpus / "test-metadata.jsonl"):
        add("t0082-sealed-metadata", record, "test",
            int(record.get("bytes") or 0))
    for record in read_jsonl(args.t0082_corpus / "new-items.jsonl"):
        add("t0082-excluded-candidate", record, record.get("split"))
    for path in sorted((args.acquisition / "documents").glob("*.jsonl")):
        for record in read_jsonl(path):
            add("t0087-acquisition", record, record.get("split"))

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

    no_keys = 0
    for record in records:
        keys = sorted(record["keys"])
        if not keys:
            no_keys += 1
            continue
        first = keys[0]
        for key in keys[1:]:
            union(first, key)
    # Recompute roots only after every union, otherwise a later union can
    # invalidate a previously stored root and split a component.
    for record in records:
        keys = sorted(record["keys"])
        record["root"] = find(keys[0]) if keys else None

    components = defaultdict(lambda: {
        "splits": Counter(), "sources": Counter(), "records": [],
        "bytes": Counter(), "origins": Counter(),
    })
    for record in records:
        root = record["root"]
        if root is None:
            continue
        entry = components[root]
        entry["splits"][record["split"]] += 1
        entry["sources"][record["source_id"]] += 1
        entry["bytes"][record["split"]] += record["bytes"]
        entry["origins"][record["origin"]] += 1
        entry["records"].append(record)

    cross_types = Counter()
    quarantined = []
    component_rows = []
    for root, entry in components.items():
        splits = set(entry["splits"])
        if "test" in splits and splits & {"train", "validation"}:
            kind = "test_bridge"
        elif {"train", "validation"} <= splits:
            kind = "train_validation_bridge"
        else:
            kind = "clean"
        if kind != "clean":
            cross_types[kind] += 1
            for record in entry["records"]:
                if record["split"] in ("train", "validation"):
                    quarantined.append({
                        "doc_id": record["doc_id"],
                        "source_id": record["source_id"],
                        "split": record["split"],
                        "origin": record["origin"],
                        "reason": kind,
                        "component_id": "fcomp:" + hashlib.sha256(
                            root.encode("utf-8")).hexdigest()[:20],
                    })
            component_rows.append({
                "component_id": "fcomp:" + hashlib.sha256(
                    root.encode("utf-8")).hexdigest()[:20],
                "kind": kind,
                "splits": dict(sorted(entry["splits"].items())),
                "sources": dict(sorted(entry["sources"].items())),
                "origins": dict(sorted(entry["origins"].items())),
                "bytes": dict(sorted(entry["bytes"].items())),
                "records": sum(entry["splits"].values()),
            })
    by_source = Counter()
    by_split = Counter()
    by_reason = Counter()
    by_source_split = Counter()
    bytes_by_source = Counter()
    seen_quarantine = set()
    unique_quarantine = []
    for row in quarantined:
        identity = (row["origin"], row["doc_id"], row["split"])
        if identity in seen_quarantine:
            continue
        seen_quarantine.add(identity)
        unique_quarantine.append(row)
        by_source[row["source_id"]] += 1
        by_split[row["split"]] += 1
        by_reason[row["reason"]] += 1
        by_source_split[f"{row['source_id']}:{row['split']}"] += 1
        match = next((record for record in records
                      if record["doc_id"] == row["doc_id"]
                      and record["split"] == row["split"]
                      and record["origin"] == row["origin"]), None)
        if match:
            bytes_by_source[row["source_id"]] += match["bytes"]
    sealed_hashes = {record["content_sha256"] for record in records
                     if record["split"] == "test"
                     and isinstance(record.get("content_sha256"), str)}
    trainval_hashes = {record["content_sha256"] for record in records
                       if record["split"] in ("train", "validation")
                       and isinstance(record.get("content_sha256"), str)}
    report = {
        "schema": "splot-t0087-family-v1",
        "sealed_exact_content_hashes": len(sealed_hashes),
        "sealed_exact_matches_in_train_validation": len(
            sealed_hashes & trainval_hashes),
        "sealed_normalized_near_status": (
            "not computable from non-text seal metadata; family-connected "
            "components are quarantined and exact content hashes are compared"),
        "records": len(records),
        "records_by_origin": dict(sorted(Counter(
            record["origin"] for record in records).items())),
        "unique_doc_ids": len({record["doc_id"] for record in records}),
        "records_without_keys": no_keys,
        "keys": len(parent),
        "components": len(components),
        "cross_split_components": dict(sorted(cross_types.items())),
        "quarantined_documents": len(unique_quarantine),
        "quarantined_by_source": dict(sorted(by_source.items())),
        "quarantined_by_split": dict(sorted(by_split.items())),
        "quarantined_by_source_split": dict(sorted(by_source_split.items())),
        "quarantined_bytes_by_source": dict(sorted(bytes_by_source.items())),
        "quarantined_by_reason": dict(sorted(by_reason.items())),
        "quarantine": sorted(unique_quarantine,
                             key=lambda row: (row["source_id"], row["split"],
                                              row["doc_id"])),
        "components_detail": sorted(component_rows,
                                    key=lambda row: row["component_id"]),
        "test_text_read": False,
        "note": ("The graph is built before admission filtering and includes "
                 "T0082 excluded candidates plus sealed test metadata only. "
                 "Whole cross-split components are quarantined."),
    }
    write(out / "family-report.json", report)
    print(json.dumps({
        "records": report["records"],
        "components": report["components"],
        "cross_split_components": report["cross_split_components"],
        "quarantined_documents": report["quarantined_documents"],
        "quarantined_by_source": report["quarantined_by_source"],
        "test_text_read": False,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
