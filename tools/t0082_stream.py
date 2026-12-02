"""T0082 freeze the admitted corpus into a v4 stream and held validation panel."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0082_common as common
from tokenizers import Tokenizer

SPLITS = ("train", "validation", "test")
REQUIRED_SHARED_VAL_DOMAINS = 8
MIN_VAL_BYTES_PER_LANGUAGE = 100_000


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


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--token-table", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError("stream output must not exist")
    heartbeat = __import__("t0066_mtp_common", fromlist=["Heartbeat"]).Heartbeat(
        args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()

    def stage(phase, **extra):
        if args.stage is not None:
            value = {"updated_monotonic": time.monotonic(), "phase": phase}
            value.update(extra)
            write(args.stage, value)

    stage("load")
    rows = {split: list(read_jsonl(args.corpus / (
        "test-sealed.jsonl" if split == "test" else f"{split}.jsonl")))
        for split in SPLITS}
    excluded = Counter()
    for split in SPLITS:
        filtered = []
        for row in rows[split]:
            if row.get("source_id") == "nasa-ntrs":
                excluded["nasa_unresolved"] += 1
                continue
            filtered.append(row)
        rows[split] = filtered
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer_sha = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    if tokenizer_sha != common.TOKENIZER:
        raise RuntimeError("tokenizer hash mismatch")
    token_table_sha = hashlib.sha256(args.token_table.read_bytes()).hexdigest()
    # Enforce social <=50% and PPC <=25% on train bytes by dropping
    # deterministic records, never by repetition.
    train = sorted(rows["train"], key=lambda row: row["doc_id"])
    total = sum(len(row["text"].encode()) for row in train)
    social = sum(len(row["text"].encode()) for row in train
                 if row["domain"] == "social_science")
    ppc = sum(len(row["text"].encode()) for row in train
              if row["source_id"] == "ppc")
    # Conservative trim: PPC and social shares are checked again from the
    # built manifest content bytes. Dropping 16 MiB PPC and 5 MiB non-PPC
    # social keeps 30M+ tokens while leaving margin under both caps.
    ppc_candidates = [row for row in train if row["source_id"] == "ppc"]
    social_candidates = [row for row in train
                         if row["domain"] == "social_science" and row["source_id"] != "ppc"]
    dropped = Counter()
    y_drop = 16 << 20
    x_drop = 5 << 20
    ppc_drop_set = set()
    ppc_bytes = 0
    for row in ppc_candidates:
        if ppc_bytes >= y_drop:
            break
        ppc_drop_set.add(row["doc_id"])
        ppc_bytes += len(row["text"].encode())
    social_drop_set = set()
    social_bytes = 0
    for row in social_candidates:
        if social_bytes >= x_drop:
            break
        social_drop_set.add(row["doc_id"])
        social_bytes += len(row["text"].encode())
    kept = [row for row in train if row["doc_id"] not in ppc_drop_set
            and row["doc_id"] not in social_drop_set]
    removed = len(train) - len(kept)
    dropped["ppc_cap"] = len(ppc_drop_set)
    dropped["social_cap"] = len(social_drop_set)
    rows["train"] = kept
    stage("dedup")
    # Deterministic exact/normalized/simhash near-dedup before the bridge.
    # Held validation/test records win; only train collisions are dropped.
    seen_exact = {}
    seen_norm = {}
    bands = defaultdict(list)
    dedup = Counter()
    for split in ("validation", "test", "train"):
        kept_split = []
        for row in sorted(rows[split], key=lambda value: value["doc_id"]):
            raw = row["text"].encode()
            exact = hashlib.sha256(raw).hexdigest()
            norm = hashlib.sha256(__import__("re").sub(
                r"\W+", "", row["text"].casefold()).encode()).hexdigest()
            sim = bridge._simhash64(row["text"])
            near = False
            for band in range(8):
                bucket = (sim >> (band * 8)) & 0xFF
                for previous in bands[(band, bucket)]:
                    if (sim ^ previous).bit_count() <= 3:
                        near = True
                        break
                if near:
                    break
            if exact in seen_exact or norm in seen_norm or near:
                if split == "train":
                    dedup["train_collision"] += 1
                    continue
                raise RuntimeError(f"held-split duplicate: {row['doc_id']}")
            seen_exact[exact] = row["doc_id"]
            seen_norm[norm] = row["doc_id"]
            for band in range(8):
                bands[(band, (sim >> (band * 8)) & 0xFF)].append(sim)
            kept_split.append(row)
        rows[split] = kept_split
    train_bytes = sum(len(row["text"].encode()) for row in rows["train"])
    token_counts = {split: sum(len(tokenizer.encode(row["text"],
                                                    add_special_tokens=False).ids)
                               for row in rows[split])
                    for split in SPLITS}
    if token_counts["train"] < common.MIN_ADMITTED:
        write(out.parent / "blocked.json", {
            "schema": "splot-t0082-blocked-v1",
            "reason": "admitted train content targets below 30M after dedup",
            "train_tokens": token_counts["train"],
            "train_bytes": train_bytes, "dropped": dict(dropped),
            "excluded": dict(excluded), "dedup": dict(dedup),
            "test_blocks_read": False})
        raise SystemExit(2)
    stage("registry")
    # Build a canonical pinned registry from the actual admitted records.
    source_data = {}
    for split in SPLITS:
        for row in rows[split]:
            sid = row["source_id"]
            prov = row["provenance"]
            entry = source_data.setdefault(sid, {
                "source_id": sid, "source_family": prov["source_family"],
                "source_url": row["source_url"],
                "allowed_domains": set(), "allowed_languages": set(),
                "pins": {}})
            entry["allowed_domains"].add(row["domain"])
            entry["allowed_languages"].add(row["language"])
            pin_key = (row["revision"], row["license_id"],
                       prov["license_version"], prov["license_url"],
                       row["license_evidence_sha256"], row["attribution"],
                       prov["derivation"])
            entry["pins"][pin_key] = {
                "revision": row["revision"], "license_id": row["license_id"],
                "license_version": prov["license_version"],
                "license_url": prov["license_url"],
                "license_evidence_sha256": row["license_evidence_sha256"],
                "attribution": row["attribution"],
                "item_url_prefix": "https://",
                "allowed_derivations": [prov["derivation"]],
            }
    sources = []
    for sid in sorted(source_data):
        entry = source_data[sid]
        sources.append({
            "source_id": sid, "source_family": entry["source_family"],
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
    # Canonical document JSONL; build_bridge performs exact, normalized and
    # near dedup plus the transitive family split graph.
    input_path = out.parent / "records.jsonl"
    with input_path.open("w", encoding="utf-8") as handle:
        for split in SPLITS:
            for row in sorted(rows[split], key=lambda value: value["doc_id"]):
                clean = {key: value for key, value in row.items() if key != "bytes"}
                provenance = dict(clean["provenance"])
                provenance["attribution"] = clean["attribution"]
                provenance["component_id"] = clean["component_id"]
                clean["group_id"] = f"{split}|{row['source_id']}|{row['group_id']}"
                provenance["family_keys"] = list(
                    dict.fromkeys(list(provenance.get("family_keys", []))
                                  + [clean["group_id"]]))
                clean["provenance"] = provenance
                handle.write(canonical(clean) + "\n")
    stage("bridge")
    result = bridge.build_bridge(
        input_path, registry_path, args.token_table, tokenizer, out,
        corpus_id="t0082-scale-validity-v1", vocab_size=16384,
        tokenizer_artifact_sha256=tokenizer_sha, tokenizer_sha256=tokenizer_sha,
        allow_adapter=True)
    dataset = result["dataset"]
    manifest = result["manifest"]
    # New held panel: 160 validation blocks stratified by domain, no test.
    stage("panel")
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
        selected.extend(by_domain[domain][:max(1, 160 // len(by_domain))])
    selected = sorted(set(selected))[:160]
    if len(selected) < 160:
        leftovers = [block_id for block_id in sorted(block_domains)
                     if block_id not in set(selected)]
        selected.extend(leftovers[:160 - len(selected)])
    panel_blocks = [dataset.read_block(block_id) for block_id in selected]
    panel = {
        "schema": "splot-t0082-panel-v1",
        "dataset_root": str(out),
        "manifest_sha256": dataset.manifest_sha256,
        "selected_blocks": len(selected), "block_ids": selected,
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
    # Coverage and gates.
    train_counts = manifest["counts"]["train"]
    val_segments = list(segments.values())
    val_pl = sum(row["text_bytes"] for row in val_segments if row["language"] == "pl")
    val_en = sum(row["text_bytes"] for row in val_segments if row["language"] == "en")
    train_domains = {row["domain"] for row in rows["train"]}
    val_domains = {row["domain"] for row in val_segments}
    shared = train_domains & val_domains
    train_bytes = train_counts["content_target_bytes"]
    social_bytes = manifest["counts"]["by_domain"]["social_science"]["content_target_bytes"]
    ppc_bytes = manifest["counts"]["by_source"]["ppc"]["content_target_bytes"]
    pl_bytes = manifest["counts"]["by_language"]["pl"]["content_target_bytes"]
    gate = {
        "train_content_tokens": train_counts["content_tokens"],
        "train_content_bytes": train_bytes,
        "train_documents": manifest["counts"]["documents"],
        "validation_documents": manifest["counts"]["validation"]["documents"],
        "validation_blocks": manifest["counts"]["validation"]["blocks"],
        "validation_pl_bytes": val_pl, "validation_en_bytes": val_en,
        "train_domains": sorted(train_domains),
        "validation_domains": sorted(val_domains),
        "shared_domains": len(shared),
        "panel_blocks": len(selected),
        "panel_domains": panel["domains"],
        "train_tokens": token_counts["train"],
        "dropped": dict(dropped),
        "excluded": dict(excluded),
        "dedup": dict(dedup),
        "pl_share": pl_bytes / train_bytes,
        "social_share": social_bytes / train_bytes,
        "ppc_share": ppc_bytes / train_bytes,
        "reservoir_target": common.TARGET_RESERVOIR,
        "reservoir_shortfall": max(0, common.TARGET_RESERVOIR - train_counts["content_tokens"]),
        "admitted_30m": train_counts["content_tokens"] >= common.MIN_ADMITTED,
        "domains_8": len(shared) >= REQUIRED_SHARED_VAL_DOMAINS,
        "pl_35_65": .35 <= pl_bytes / train_bytes <= .65,
        "pl_en_val_100k": val_pl >= MIN_VAL_BYTES_PER_LANGUAGE and val_en >= MIN_VAL_BYTES_PER_LANGUAGE,
        "social_50": social_bytes / train_bytes <= .50,
        "ppc_25": ppc_bytes / train_bytes <= .25,
    }
    gate["passed"] = all(gate[key] for key in
                         ("admitted_30m", "domains_8", "pl_35_65",
                          "pl_en_val_100k", "social_50", "ppc_25"))
    write(out.parent / "corpus-gate.json", gate)
    write(out.parent / "stream-report.json", {
        "schema": "splot-t0082-stream-v1",
        "manifest_sha256": dataset.manifest_sha256,
        "registry_sha256": manifest["registry_sha256"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "token_table_sha256": token_table_sha,
        "panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        "manifest_counts": manifest["counts"],
        "gate": gate, "test_blocks_read": False})
    if heartbeat is not None:
        heartbeat.stop()
    stage("done")
    print(json.dumps({"manifest_sha256": dataset.manifest_sha256,
                      "gate": gate}, indent=2))
    if not gate["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
