"""T0089 corrected corpus producer for the fresh QAT pilot.

This is a task-owned wrapper around the accepted v4 bridge.  It repairs the
T0087 producer defects:

* no undefined ``dropped`` name and no all-split aggregate counters;
* train/validation are streamed, sealed test is read as metadata fingerprints
  only (text is discarded immediately and never retained or materialized);
* explicit source exclusions and a nonempty, independently verified DGT rights
  evidence digest;
* original group/family/component keys are preserved and held families win;
* deterministic prospective PPC and social token-share trimming;
* exact/normalised/near dedup before the bridge and train-only accounting.

The output is a frozen v4 stream plus a held validation panel.  No model is
trained here and no sealed test text is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge

TOKENIZER_SHA256 = "4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc"
EXCLUDED_SOURCES = {
    "cpython-docs": "508-document original repo family spans train/validation/test",
    "nasa-ntrs": "unresolved contractor/third-party rights",
}
DGT_SOURCE = "dgt-tm"
DGT_EVIDENCE_URL = (
    "https://joint-research-centre.ec.europa.eu/language-technology-resources/"
    "dgt-translation-memory_en"
)
SOCIAL_SOURCES = {"ppc", DGT_SOURCE}
NATURAL_LANGUAGES = {"pl", "en"}


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def family_keys(record):
    keys = set(record["provenance"].get("family_keys", []))
    keys.add(record["group_id"])
    keys.add(record["component_id"])
    return keys


def read_split(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def read_sealed_metadata(path):
    """Yield sealed metadata with text discarded immediately."""
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            record.pop("text", None)
            yield record


def normalised_hash(text):
    return sha256_bytes(re.sub(r"\W+", "", text.casefold()).encode("utf-8"))


def near_duplicate(bands, simhash, threshold=3):
    for band in range(8):
        bucket = (simhash >> (band * 8)) & 0xFF
        for previous in bands[(band, bucket)]:
            if (simhash ^ previous).bit_count() <= threshold:
                return True
    return False


def add_near(bands, simhash):
    for band in range(8):
        bands[(band, (simhash >> (band * 8)) & 0xFF)].append(simhash)


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def cap_keep(rows, counts, cap, non_cap_tokens):
    """Keep lowest-doc-id rows while cumulative cap share stays within bound.

    ``cap`` is the maximum allowed share of the post-trim total.  For a cap of
    ``c`` the cap group may hold at most ``floor(c * other / (1 - c))`` tokens.
    """
    if not 0 < cap < 1:
        raise ValueError("cap must be between zero and one")
    limit = int(cap * non_cap_tokens / (1.0 - cap))
    kept = []
    cumulative = 0
    for row in sorted(rows, key=lambda value: value["doc_id"]):
        amount = counts[row["doc_id"]]
        if cumulative + amount > limit:
            continue
        kept.append(row)
        cumulative += amount
    return kept, cumulative, limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-corpus", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--token-table", required=True, type=Path)
    parser.add_argument("--dgt-evidence", required=True, type=Path)
    parser.add_argument("--dgt-evidence-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--target-min", type=int, default=27_000_000)
    parser.add_argument("--ppc-cap", type=float, default=0.25)
    parser.add_argument("--social-cap", type=float, default=0.50)
    parser.add_argument("--pl-min", type=float, default=0.35)
    parser.add_argument("--pl-max", type=float, default=0.65)
    parser.add_argument("--panel-blocks", type=int, default=160)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError("stream output must not exist")
    heartbeat = None
    if args.liveness:
        from t0066_mtp_common import Heartbeat
        heartbeat = Heartbeat(args.liveness)
        heartbeat.start()

    def stage(phase, **extra):
        if args.stage is not None:
            value = {"updated_monotonic": time.monotonic(), "phase": phase}
            value.update(extra)
            write(args.stage, value)

    stage("load")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = sha256_bytes(args.tokenizer.read_bytes())
    if tokenizer_sha != TOKENIZER_SHA256:
        raise RuntimeError("tokenizer hash mismatch")
    token_table_sha = sha256_bytes(args.token_table.read_bytes())
    token_table = load(args.token_table)
    table = [bytes.fromhex(value) for value in token_table["token_bytes"]]
    evidence_sha = sha256_bytes(Path(args.dgt_evidence).read_bytes())
    if evidence_sha != args.dgt_evidence_sha256:
        raise RuntimeError("DGT evidence hash mismatch")
    if evidence_sha == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855":
        raise RuntimeError("DGT evidence is empty")

    sealed_path = args.source_corpus / "test-sealed.jsonl"
    test_keys, test_hashes, test_sources = set(), set(), Counter()
    sealed_count = 0
    for record in read_sealed_metadata(sealed_path):
        sealed_count += 1
        test_keys |= family_keys(record)
        test_hashes.add(record["content_sha256"])
        test_sources[record["source_id"]] += 1
    stage("sealed-metadata", documents=sealed_count)

    excluded = Counter()
    kept = {"validation": [], "train": []}
    validation_keys, validation_hashes = set(), set()
    for split in ("validation", "train"):
        path = args.source_corpus / f"{split}.jsonl"
        for record in read_split(path):
            source_id = record["source_id"]
            if source_id in EXCLUDED_SOURCES:
                excluded[f"{source_id}:{split}"] += 1
                continue
            if source_id == DGT_SOURCE:
                record["license_evidence_sha256"] = evidence_sha
                provenance = record["provenance"]
                provenance["license_evidence_sha256"] = evidence_sha
                provenance["license_url"] = DGT_EVIDENCE_URL
                provenance["license_basis"] = (
                    "JRC DGT-TM conditions page cedes non-exclusive reuse "
                    "worldwide free of charge under Commission Decision "
                    "2011/833/EU; attribution and source statement required.")
            keys = family_keys(record)
            if keys & test_keys or record["content_sha256"] in test_hashes:
                excluded[f"sealed-family:{split}"] += 1
                continue
            if split == "train" and (keys & validation_keys
                                     or record["content_sha256"] in validation_hashes):
                excluded[f"validation-family:{split}"] += 1
                continue
            kept[split].append(record)
            if split == "validation":
                validation_keys |= keys
                validation_hashes.add(record["content_sha256"])
    stage("family", train=len(kept["train"]), validation=len(kept["validation"]))

    # Exact/normalised/near dedup with held validation first.
    seen_exact, seen_norm = {}, {}
    bands = defaultdict(list)
    dedup = Counter()
    deduped = {"validation": [], "train": []}
    for split in ("validation", "train"):
        for record in sorted(kept[split], key=lambda value: value["doc_id"]):
            raw = record["text"].encode("utf-8")
            exact = sha256_bytes(raw)
            if exact != record["content_sha256"]:
                raise RuntimeError(f"content hash mismatch: {record['doc_id']}")
            norm = normalised_hash(record["text"])
            simhash = bridge._simhash64(record["text"])
            if (exact in seen_exact or norm in seen_norm
                    or near_duplicate(bands, simhash)):
                dedup[f"{split}_duplicate"] += 1
                continue
            seen_exact[exact] = record["doc_id"]
            seen_norm[norm] = record["doc_id"]
            add_near(bands, simhash)
            deduped[split].append(record)
    stage("dedup", train=len(deduped["train"]),
          validation=len(deduped["validation"]))

    # Segment-level uniqueness: a packed target segment must occur once.  Keep
    # held validation first, then train in doc-id order, and drop a document if
    # any of its segments was already seen or repeats inside the document.
    counts = {}
    segment_hashes = {}
    for split in ("validation", "train"):
        for record in deduped[split]:
            ids = tokenizer.encode(record["text"], add_special_tokens=False).ids
            counts[record["doc_id"]] = len(ids)
            hashes = []
            for start in range(0, len(ids), bridge.MAX_SEGMENT_TOKENS):
                content = b"".join(table[token]
                                   for token in ids[start:start + bridge.MAX_SEGMENT_TOKENS])
                hashes.append(sha256_bytes(content))
            segment_hashes[record["doc_id"]] = hashes
    seen_segments = set()
    dropped = {}
    unique = {"validation": [], "train": []}
    segment_duplicate_docs = 0
    segment_duplicate_tokens = 0
    for split in ("validation", "train"):
        for record in sorted(deduped[split], key=lambda value: value["doc_id"]):
            hashes = segment_hashes[record["doc_id"]]
            if len(set(hashes)) != len(hashes) or any(
                    value in seen_segments for value in hashes):
                segment_duplicate_docs += 1
                segment_duplicate_tokens += counts[record["doc_id"]]
                continue
            seen_segments.update(hashes)
            unique[split].append(record)
    deduped = unique
    dropped["segment_duplicate_docs"] = segment_duplicate_docs
    dropped["segment_duplicate_tokens"] = segment_duplicate_tokens
    kept_doc_ids = {record["doc_id"] for split in ("validation", "train")
                    for record in deduped[split]}
    counts = {doc_id: value for doc_id, value in counts.items()
              if doc_id in kept_doc_ids}
    train = deduped["train"]
    non_ppc_tokens = sum(counts[r["doc_id"]] for r in train
                         if r["source_id"] != "ppc")
    ppc_rows = [r for r in train if r["source_id"] == "ppc"]
    ppc_kept, ppc_tokens, ppc_limit = cap_keep(
        ppc_rows, counts, args.ppc_cap, non_ppc_tokens)
    kept_ids = {r["doc_id"] for r in train if r["source_id"] != "ppc"}
    kept_ids |= {r["doc_id"] for r in ppc_kept}
    train = [r for r in train if r["doc_id"] in kept_ids]
    dropped.update({
        "ppc_cap": len(ppc_rows) - len(ppc_kept),
        "ppc_cap_tokens": sum(counts[r["doc_id"]] for r in ppc_rows) - ppc_tokens,
    })

    # Social <= 50% of train content on both tokens and bytes.  The historical
    # byte gate is stricter here, so trim deterministically from PPC (PL) first,
    # then DGT, then other social-science sources; doc IDs break ties.
    social_rows = [r for r in train if r["domain"] == "social_science"]
    non_social_rows = [r for r in train if r["domain"] != "social_science"]
    non_social_tokens = sum(counts[r["doc_id"]] for r in non_social_rows)
    non_social_bytes = sum(len(r["text"].encode("utf-8")) for r in non_social_rows)
    social_tokens = sum(counts[r["doc_id"]] for r in social_rows)
    social_bytes = sum(len(r["text"].encode("utf-8")) for r in social_rows)
    by_doc = {}
    source_of = {}
    for row in social_rows:
        entry = by_doc.setdefault(row["doc_id"], [0, 0])
        entry[0] += len(row["text"].encode("utf-8"))
        entry[1] += counts[row["doc_id"]]
        source_of[row["doc_id"]] = row["source_id"]
    priority = {"ppc": 0, DGT_SOURCE: 1}
    ordered = sorted(by_doc.items(),
                     key=lambda item: (priority.get(source_of[item[0]], 2), item[0]))
    dropped_social = []
    while ordered and (social_tokens > non_social_tokens
                       or social_bytes > non_social_bytes):
        doc_id, (byte_count, tokens_here) = ordered.pop(0)
        dropped_social.append(doc_id)
        social_bytes -= byte_count
        social_tokens -= tokens_here
    dropped["social_cap"] = len(dropped_social)
    dropped["social_cap_tokens"] = sum(by_doc[doc_id][1] for doc_id in dropped_social)
    dropped["social_cap_bytes"] = sum(by_doc[doc_id][0] for doc_id in dropped_social)
    dropped_ids = set(dropped_social)
    train = [r for r in train if r["doc_id"] not in dropped_ids]
    stage("caps", train=len(train), tokens=sum(counts[r["doc_id"]] for r in train))

    # Canonical records; original family keys and group IDs are preserved.
    records_path = out.parent / "records.jsonl"
    with records_path.open("w", encoding="utf-8") as handle:
        for split in ("validation", "train"):
            for record in sorted(deduped[split], key=lambda value: value["doc_id"]):
                if split == "train" and record["doc_id"] not in {r["doc_id"] for r in train}:
                    continue
                clean = {key: value for key, value in record.items() if key != "bytes"}
                provenance = dict(clean["provenance"])
                provenance["attribution"] = clean["attribution"]
                provenance["component_id"] = clean["component_id"]
                clean["provenance"] = provenance
                clean["group_id"] = record["group_id"]
                handle.write(canonical(clean) + "\n")

    # Registry from admitted records; DGT carries the verified evidence hash.
    source_data = {}
    for split in ("validation", "train"):
        for record in (deduped[split] if split == "validation" else train):
            sid = record["source_id"]
            provenance = record["provenance"]
            entry = source_data.setdefault(sid, {
                "source_id": sid,
                "source_family": provenance["source_family"],
                "source_url": record["source_url"],
                "allowed_domains": set(),
                "allowed_languages": set(),
                "pins": {},
            })
            entry["allowed_domains"].add(record["domain"])
            entry["allowed_languages"].add(record["language"])
            pin_key = (record["revision"], record["license_id"],
                       provenance["license_version"], provenance["license_url"],
                       record["license_evidence_sha256"], record["attribution"],
                       provenance["derivation"])
            entry["pins"][pin_key] = {
                "revision": record["revision"],
                "license_id": record["license_id"],
                "license_version": provenance["license_version"],
                "license_url": provenance["license_url"],
                "license_evidence_sha256": record["license_evidence_sha256"],
                "attribution": record["attribution"],
                "item_url_prefix": "https://",
                "allowed_derivations": [provenance["derivation"]],
            }
    sources = []
    for sid in sorted(source_data):
        entry = source_data[sid]
        sources.append({
            "source_id": sid,
            "source_family": entry["source_family"],
            "source_url": entry["source_url"],
            "allowed_domains": sorted(entry["allowed_domains"]),
            "allowed_languages": sorted(entry["allowed_languages"]),
            "pins": sorted(entry["pins"].values(),
                           key=lambda pin: (pin["revision"], pin["license_id"],
                                            pin["license_evidence_sha256"])),
        })
    registry = {"schema": "splot-bridge-registry-v1", "version": 1,
                "sources": sources}
    registry_path = out.parent / "registry.json"
    registry_path.write_bytes(canonical(registry).encode("utf-8"))
    stage("registry")

    result = bridge.build_bridge(
        records_path, registry_path, args.token_table, tokenizer, out,
        corpus_id="t0089-qat-pilot-v1", vocab_size=16384,
        tokenizer_artifact_sha256=tokenizer_sha, tokenizer_sha256=tokenizer_sha,
        allow_adapter=True)
    dataset = result["dataset"]
    manifest = result["manifest"]
    stage("bridge", manifest=dataset.manifest_sha256)

    # Held validation panel, stratified by domain; never reads sealed test.
    segments = {row["segment_id"]: row for row in dataset.iter_segments("validation")}
    block_domains = {}
    validation_ids = [block["block_id"] for block in dataset.iter_blocks("validation")]
    for block_id in validation_ids:
        block = dataset.read_block(block_id)
        domains = Counter()
        for ref in block["documents"]:
            info = segments.get(ref["segment_id"])
            if info is None:
                raise RuntimeError("panel segment metadata missing")
            domains[info["domain"]] += 1
        block_domains[block_id] = domains
    by_domain = defaultdict(list)
    for block_id, domains in block_domains.items():
        by_domain[domains.most_common(1)[0][0]].append(block_id)
    selected = []
    for domain in sorted(by_domain):
        selected.extend(by_domain[domain][:max(1, args.panel_blocks // len(by_domain))])
    selected = sorted(set(selected))[:args.panel_blocks]
    if len(selected) < args.panel_blocks:
        leftovers = [block_id for block_id in sorted(block_domains)
                     if block_id not in set(selected)]
        selected.extend(leftovers[:args.panel_blocks - len(selected)])
    panel = {
        "schema": "splot-t0089-panel-v1",
        "dataset_root": str(out),
        "manifest_sha256": dataset.manifest_sha256,
        "selected_blocks": len(selected),
        "block_ids": selected,
        "blocks": [{"block_id": block_id,
                    "domains": sorted({segments[ref["segment_id"]]["domain"]
                                       for ref in dataset.read_block(block_id)["documents"]}),
                    "languages": sorted({segments[ref["segment_id"]]["language"]
                                         for ref in dataset.read_block(block_id)["documents"]}),
                    "sources": sorted({segments[ref["segment_id"]]["source_id"]
                                       for ref in dataset.read_block(block_id)["documents"]})}
                   for block_id in selected],
        "domains": sorted({row["domain"] for row in segments.values()}),
        "groups": len({row["group_id"] for row in segments.values()}),
        "sources": sorted({row["source_id"] for row in segments.values()}),
        "test_blocks_read": False,
    }
    panel_path = out.parent / "panel.json"
    write(panel_path, panel)
    stage("panel")

    train_counts = manifest["counts"]["train"]
    train_segments = list(dataset.iter_segments("train"))
    train_segment_docs = len({row["doc_id"] for row in train_segments})
    val_segments = list(segments.values())
    val_segment_docs = len({row["doc_id"] for row in val_segments})
    val_pl = sum(row["text_bytes"] for row in val_segments if row["language"] == "pl")
    val_en = sum(row["text_bytes"] for row in val_segments if row["language"] == "en")
    train_domains = {row["domain"] for row in train_segments}
    val_domains = {row["domain"] for row in val_segments}
    shared = train_domains & val_domains
    # Train-only segment accounting.  The bridge's by_source/by_domain tables
    # aggregate all splits, so they must never be used as train shares.
    train_tokens = sum(row["token_count"] for row in train_segments)
    train_bytes = sum(row["text_bytes"] for row in train_segments)
    natural_pl = sum(row["text_bytes"] for row in train_segments
                     if row["language"] == "pl" and row["source_id"] != "tldr")
    natural_en = sum(row["text_bytes"] for row in train_segments
                     if row["language"] == "en" and row["source_id"] != "tldr")
    natural_bytes = max(1, natural_pl + natural_en)
    pl_share = natural_pl / natural_bytes
    social_segments = [row for row in train_segments
                       if row["domain"] == "social_science"]
    social_tokens = sum(row["token_count"] for row in social_segments)
    social_bytes = sum(row["text_bytes"] for row in social_segments)
    ppc_tokens = sum(row["token_count"] for row in train_segments
                     if row["source_id"] == "ppc")
    gate = {
        "train_content_tokens": train_tokens,
        "train_content_bytes": train_bytes,
        "train_documents": train_segment_docs,
        "validation_documents": val_segment_docs,
        "validation_blocks": manifest["counts"]["validation"]["blocks"],
        "validation_pl_bytes": val_pl,
        "validation_en_bytes": val_en,
        "train_domains": sorted(train_domains),
        "validation_domains": sorted(val_domains),
        "shared_domains": len(shared),
        "panel_blocks": len(selected),
        "panel_domains": panel["domains"],
        "pl_share": pl_share,
        "social_share": social_tokens / max(1, train_tokens),
        "social_byte_share": social_bytes / max(1, train_bytes),
        "ppc_share": ppc_tokens / max(1, train_tokens),
        "target_min": args.target_min,
        "target_27m": train_tokens >= args.target_min,
        "domains_8": len(shared) >= 8,
        "pl_35_65": args.pl_min <= pl_share <= args.pl_max,
        "pl_en_val_100k": val_pl >= 100_000 and val_en >= 100_000,
        "social_50": (social_tokens / max(1, train_tokens) <= args.social_cap
                      and social_bytes / max(1, train_bytes) <= args.social_cap),
        "ppc_25": ppc_tokens / max(1, train_tokens) <= args.ppc_cap,
        "dropped": dict(dropped),
        "excluded": dict(excluded),
        "dedup": dict(dedup),
        "sealed_metadata_documents": sealed_count,
        "sealed_text_retained": False,
        "test_blocks_read": False,
    }
    gate["passed"] = all(gate[key] for key in
                         ("target_27m", "domains_8", "pl_35_65",
                          "pl_en_val_100k", "social_50", "ppc_25"))
    write(out.parent / "corpus-gate.json", gate)
    write(out.parent / "stream-report.json", {
        "schema": "splot-t0089-stream-v1",
        "manifest_sha256": dataset.manifest_sha256,
        "registry_sha256": manifest["registry_sha256"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "token_table_sha256": token_table_sha,
        "panel_sha256": sha256_bytes(panel_path.read_bytes()),
        "manifest_counts": manifest["counts"],
        "gate": gate,
        "test_blocks_read": False,
    })
    write(out.parent / "source-rights.json", {
        "schema": "splot-t0089-source-rights-v1",
        "dgt_tm": {
            "source_id": DGT_SOURCE,
            "license_id": "EU-REUSE-2011-833",
            "license_url": DGT_EVIDENCE_URL,
            "evidence_sha256": evidence_sha,
            "evidence_bytes": Path(args.dgt_evidence).stat().st_size,
            "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "finding": ("JRC DGT-TM conditions page cedes non-exclusive rights "
                        "worldwide free of charge for all compliant reuse under "
                        "Commission Decision 2011/833/EU; attribution required."),
            "eligible": True,
        },
        "excluded": EXCLUDED_SOURCES,
        "sealed_text_retained": False,
        "test_blocks_read": False,
    })
    if heartbeat is not None:
        heartbeat.stop()
    stage("done")
    print(json.dumps({"manifest_sha256": dataset.manifest_sha256,
                      "gate": gate}, indent=2))


if __name__ == "__main__":
    main()
