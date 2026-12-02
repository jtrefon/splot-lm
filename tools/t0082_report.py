"""T0082 report gate and held panel for an already frozen v4 stream."""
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
import t0082_common as common


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dataset = bridge.V4Dataset.open(args.stream, args.manifest_sha256)
    manifest = load(args.stream / "manifest.json")
    segments = {row["segment_id"]: row for row in dataset.iter_segments("validation")}
    train_segments = list(dataset.iter_segments("train"))
    validation_docs = len({row["doc_id"] for row in segments.values()})
    train_docs = len({row["doc_id"] for row in train_segments})
    val_pl = sum(row["text_bytes"] for row in segments.values()
                 if row["language"] == "pl")
    val_en = sum(row["text_bytes"] for row in segments.values()
                 if row["language"] == "en")
    validation_ids = [block["block_id"] for block in dataset.iter_blocks("validation")]
    block_domains = {}
    for block_id in validation_ids:
        block = dataset.read_block(block_id)
        domains = Counter()
        for ref in block["documents"]:
            info = segments.get(ref["segment_id"])
            if info is None:
                raise RuntimeError("panel metadata missing")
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
    panel = {
        "schema": "splot-t0082-panel-v1",
        "dataset_root": str(args.stream),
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
    panel_path = out / "panel.json"
    write(panel_path, panel)
    counts = manifest["counts"]
    train_tokens = counts["train"]["content_tokens"]
    train_bytes = counts["train"]["content_target_bytes"]
    social = counts["by_domain"].get("social_science", {}).get("content_target_bytes", 0)
    ppc = counts["by_source"].get("ppc", {}).get("content_target_bytes", 0)
    pl = counts["by_language"].get("pl", {}).get("content_target_bytes", 0)
    train_domains = sorted(counts["by_domain"])
    val_domains = sorted({row["domain"] for row in segments.values()})
    shared = sorted(set(train_domains) & set(val_domains))
    gate = {
        "schema": "splot-t0082-corpus-gate-v1",
        "train_content_tokens": train_tokens,
        "train_content_bytes": train_bytes,
        "train_documents": train_docs,
        "validation_documents": validation_docs,
        "validation_blocks": counts["validation"]["blocks"],
        "validation_pl_bytes": val_pl, "validation_en_bytes": val_en,
        "train_domains": train_domains, "validation_domains": val_domains,
        "shared_domains": len(shared), "shared_domain_names": shared,
        "panel_blocks": len(selected), "panel_domains": panel["domains"],
        "pl_share": pl / train_bytes, "social_share": social / train_bytes,
        "ppc_share": ppc / train_bytes,
        "reservoir_target": common.TARGET_RESERVOIR,
        "reservoir_shortfall": max(0, common.TARGET_RESERVOIR - train_tokens),
        "admitted_30m": train_tokens >= common.MIN_ADMITTED,
        "domains_8": len(shared) >= 8,
        "pl_35_65": .35 <= pl / train_bytes <= .65,
        "pl_en_val_100k": val_pl >= 100_000 and val_en >= 100_000,
        "social_50": social / train_bytes <= .50,
        "ppc_25": ppc / train_bytes <= .25,
    }
    gate["passed"] = all(gate[key] for key in
                         ("admitted_30m", "domains_8", "pl_35_65",
                          "pl_en_val_100k", "social_50", "ppc_25"))
    write(out / "corpus-gate.json", gate)
    write(out / "stream-report.json", {
        "schema": "splot-t0082-stream-v1",
        "manifest_sha256": dataset.manifest_sha256,
        "registry_sha256": manifest["registry_sha256"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        "manifest_counts": counts, "gate": gate, "test_blocks_read": False})
    print(json.dumps(gate, indent=2))
    if not gate["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
