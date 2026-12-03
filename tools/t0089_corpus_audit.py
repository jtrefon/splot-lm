"""T0089 attempt-002 independent corpus and frozen-held qualification.

Reads the frozen v4 stream, reconstructs every block's labels/masks/bytes from
raw uint16 shards, and checks family, duplicate and rights metadata against the
original T0082 item records and the separate non-text sealed metadata file.
It never opens ``test-sealed.jsonl`` and never prints corpus text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0089_common as common

DGT_URL = ("https://joint-research-centre.ec.europa.eu/"
           "language-technology-resources/dgt-translation-memory_en")
EMPTY_SHA = hashlib.sha256(b"").hexdigest()
PPC_ARCHIVED_SHA = (
    "f8ba3beb49e55bd874a029ba2f8ac49f43873f19faf54ab2dccf875513ca2e00")
LICENSE_OK = {
    "CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "PD", "PD-PROVIDER",
    "US-GOV-PD", "EU-REUSE-2011-833", "PSF-2.0",
}


def load_jsonl(path):
    with Path(path).open() as handle:
        for line in handle:
            yield json.loads(line)


def normalized_hash(text):
    return hashlib.sha256(
        re.sub(r"\W+", "", text.casefold()).encode("utf-8")).hexdigest()


def word_shingles(text, width):
    words = re.findall(r"\S+", text.lower())
    if not words:
        return []
    if len(words) < width:
        return [" ".join(words)]
    return [" ".join(words[index:index + width])
            for index in range(len(words) - width + 1)]


def shingle_bytes(text, width):
    return [hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
            for shingle in word_shingles(text, width)]


def simhash64(text, width=5):
    values = shingle_bytes(text, width)
    if not values:
        return 0, 0
    array = np.frombuffer(b"".join(values), dtype=">u8").astype(np.uint64)
    bits = np.unpackbits(array.view(np.uint8)).reshape(-1, 64)
    counts = bits.sum(axis=0).astype(np.int64) * 2 - len(values)
    result = 0
    for bit in range(64):
        if counts[bit] >= 0:
            result |= 1 << bit
    return result, len(values)


def hamming(left, right):
    return (left ^ right).bit_count()


def fetch_hash(url):
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        data = urllib.request.urlopen(request, timeout=30).read()
        return {"ok": True, "bytes": len(data),
                "sha256": common.sha256_bytes(data)}
    except Exception as exc:  # network is optional; record the exact failure
        return {"ok": False, "error": type(exc).__name__,
                "detail": str(exc)[:160]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--t0082-corpus-dir", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dgt-evidence", type=Path,
                        help="optional local copy of the JRC rights page")
    parser.add_argument("--ppc-evidence", type=Path,
                        help="optional local copy of the archived PPC rights page")
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args()

    stream = common.IndependentStream.open(args.dataset_root,
                                           args.manifest_sha256)
    tokenizer_sha = common.sha256_file(args.tokenizer)
    manifest = stream.manifest
    result = {
        "schema": "splot-t0089-corpus-qualification-v1",
        "manifest_sha256": stream.manifest_sha256,
        "manifest_bytes": (args.dataset_root / "manifest.json").stat().st_size,
        "corpus_id": manifest["corpus_id"],
        "tokenizer_sha256": tokenizer_sha,
        "tokenizer_matches_manifest": tokenizer_sha in {
            manifest["tokenizer_sha256"], manifest["tokenizer_artifact_sha256"]},
        "test_blocks_read": False,
        "sealed_text_opened": False,
        "sealed_text_not_opened_reason": (
            "Only the separate non-text test-metadata.jsonl artifact is read."),
        "shards": stream.verify_shard_hashes(),
    }

    # Independent block/label/byte inventory over both exposed splits.
    totals = {}
    by_source = defaultdict(Counter)
    by_domain = defaultdict(Counter)
    by_language = defaultdict(Counter)
    for split in ("train", "validation"):
        counts = Counter()
        for block_id in stream.block_ids(split):
            block = stream.read_block(block_id)
            meta = block["meta"]
            content_mask = block["content_mask"][1]
            content_bytes = sum(
                block["target_bytes"][1][index]
                for index, selected in enumerate(content_mask) if selected)
            counts["blocks"] += 1
            counts["documents"] += block["documents"]
            counts["content_tokens"] += meta["content_tokens"]
            counts["valid_tokens"] += meta["valid_tokens"]
            counts["ntp_labels"] += meta["ntp_labels"]
            counts["content_labels"] += sum(content_mask)
            counts["content_target_bytes"] += content_bytes
            counts["eos_labels"] += sum(block["eos_mask"][1])
            for table, key in ((by_source, meta["source_id"]),
                               (by_domain, meta["domain"]),
                               (by_language, meta["language"])):
                entry = table[key]
                entry["blocks"] += 1
                entry["content_tokens"] += meta["content_tokens"]
                entry["ntp_labels"] += meta["ntp_labels"]
                entry["content_target_bytes"] += content_bytes
        totals[split] = dict(counts)

    manifest_counts = manifest["counts"]
    consistency = {}
    for split in ("train", "validation"):
        actual = totals[split]
        expected = manifest_counts["by_split"][split]
        consistency[split] = {
            key: {"actual": actual.get(key), "manifest": expected.get(key),
                  "match": actual.get(key) == expected.get(key)}
            for key in ("blocks", "content_tokens", "ntp_labels",
                        "valid_tokens", "content_target_bytes")
        }
    result["inventory"] = {
        "totals": totals,
        "manifest_counts": manifest_counts,
        "consistency": consistency,
        "by_source": {key: dict(value) for key, value in sorted(by_source.items())},
        "by_domain": {key: dict(value) for key, value in sorted(by_domain.items())},
        "by_language": {key: dict(value) for key, value in sorted(by_language.items())},
    }

    # Original T0082 item metadata: family keys, component/group identity,
    # duplicate fingerprints and item rights.
    manifest_path = args.t0082_corpus_dir / "manifest.jsonl"
    test_meta_path = args.t0082_corpus_dir / "test-metadata.jsonl"
    metadata = {}
    for path in (manifest_path, test_meta_path):
        for row in load_jsonl(path):
            metadata[row["doc_id"]] = row
    test_rows = list(load_jsonl(test_meta_path))
    test_doc_ids = {row["doc_id"] for row in test_rows}
    result["sealed_metadata"] = {
        "artifact": "T0082 test-metadata.jsonl (non-text metadata only)",
        "documents": len(test_doc_ids),
        "text_fields_present": any("text" in row for row in test_rows),
        "test_sealed_jsonl_opened": False,
    }

    qat_docs = {}
    for path in sorted((args.dataset_root / "documents").glob("*.jsonl")):
        for row in load_jsonl(path):
            qat_docs[row["doc_id"]] = row
    qat_ids = set(qat_docs)
    segments_by_doc = Counter(row["doc_id"] for row in qat_docs.values())
    result["documents"] = {
        "segment_rows": len(qat_docs),
        "unique_doc_ids": len(qat_ids),
        "missing_original_metadata": len(qat_ids - set(metadata)),
        "sealed_doc_id_overlap": len(qat_ids & test_doc_ids),
    }

    family_splits = defaultdict(set)
    component_splits = defaultdict(set)
    group_splits = defaultdict(set)
    item_splits = defaultdict(set)
    for doc_id in qat_ids:
        row = metadata[doc_id]
        split = row["split"]
        for key in row.get("family_keys", []):
            family_splits[key].add(split)
        component_splits[row["component_id"]].add(split)
        group_splits[row["group_id"]].add(split)
        item_splits[row["item_sha256"]].add(split)

    def cross(table):
        return {key: sorted(value) for key, value in table.items()
                if len(value) > 1}

    result["family"] = {
        "family_keys": len(family_splits),
        "family_keys_cross_split": cross(family_splits),
        "components": len(component_splits),
        "components_cross_split": cross(component_splits),
        "groups": len(group_splits),
        "groups_cross_split": cross(group_splits),
        "items": len(item_splits),
        "items_cross_split": cross(item_splits),
        "transitive_family_disjoint": not cross(family_splits),
    }
    result["sealed_metadata"]["family_key_overlap"] = len(
        set(family_splits) & {key for row in test_rows
                              for key in row.get("family_keys", [])})
    result["sealed_metadata"]["component_overlap"] = len(
        set(component_splits) & {row["component_id"] for row in test_rows})
    result["sealed_metadata"]["item_overlap"] = len(
        set(item_splits) & {row["item_sha256"] for row in test_rows})

    # Exact, normalized and near-duplicate checks over original text.
    # Text is streamed and discarded; no text or token IDs are written.
    split_of = {doc_id: metadata[doc_id]["split"] for doc_id in qat_ids}
    exact = {"train": set(), "validation": set()}
    normalized = {"train": set(), "validation": set()}
    validation_13 = set()
    validation_simhash = []
    simhash_bands = defaultdict(list)
    provenance_by_doc = {}
    for split in ("train", "validation"):
        path = args.t0082_corpus_dir / f"{split}.jsonl"
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                doc_id = row["doc_id"]
                if doc_id not in qat_ids:
                    continue
                exact[split].add(row["content_sha256"])
                normalized[split].add(normalized_hash(row["text"]))
                provenance_by_doc[doc_id] = dict(row.get("provenance", {}))
                if row.get("attribution"):
                    provenance_by_doc[doc_id]["attribution"] = row["attribution"]
                if row.get("item_url"):
                    provenance_by_doc[doc_id]["item_url"] = row["item_url"]
                if split == "validation":
                    validation_13.update(shingle_bytes(row["text"], 13))
                    value, shingles = simhash64(row["text"], 5)
                    validation_simhash.append((doc_id, value, shingles))
                    for band in range(8):
                        simhash_bands[(band, (value >> (band * 8)) & 0xFF)].append(
                            (doc_id, value))
    near_hits = []
    min_hamming = 64
    for split in ("train",):
        path = args.t0082_corpus_dir / f"{split}.jsonl"
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                if row["doc_id"] not in qat_ids:
                    continue
                shingles = shingle_bytes(row["text"], 13)
                shared = len(set(shingles) & validation_13)
                value, count = simhash64(row["text"], 5)
                candidates = set()
                for band in range(8):
                    for doc_id, candidate in simhash_bands[
                            (band, (value >> (band * 8)) & 0xFF)]:
                        candidates.add((doc_id, candidate))
                best = min((hamming(value, candidate)
                            for _, candidate in candidates), default=64)
                min_hamming = min(min_hamming, best)
                if shared or best <= 3:
                    near_hits.append({"doc_id": row["doc_id"],
                                      "source_id": row["source_id"],
                                      "shared_13grams": shared,
                                      "min_simhash_hamming": best})
    result["duplicates"] = {
        "method": ("exact content SHA-256; casefolded non-word normalized "
                   "SHA-256; 13-word shingle overlap and 5-word 64-bit "
                   "simhash Hamming distance over original train/validation "
                   "text; text streamed and discarded"),
        "train_documents": len({row for row in qat_ids
                                if split_of[row] == "train"}),
        "validation_documents": len({row for row in qat_ids
                                     if split_of[row] == "validation"}),
        "exact_cross_split": len(exact["train"] & exact["validation"]),
        "normalized_cross_split": len(normalized["train"] & normalized["validation"]),
        "train_docs_with_any_shared_13gram": sum(
            1 for row in near_hits if row["shared_13grams"] > 0),
        "train_docs_with_ge10_shared_13grams": sum(
            1 for row in near_hits if row["shared_13grams"] >= 10),
        "train_docs_with_simhash_hamming_le3": sum(
            1 for row in near_hits if row["min_simhash_hamming"] <= 3),
        "min_simhash_hamming": min_hamming if min_hamming < 64 else None,
        "max_shared_13grams": max((row["shared_13grams"] for row in near_hits),
                                  default=0),
        "shared_13gram_by_source": {
            source: {
                "train_docs_with_any": sum(
                    1 for row in near_hits if row["source_id"] == source
                    and row["shared_13grams"] > 0),
                "train_docs_with_ge10": sum(
                    1 for row in near_hits if row["source_id"] == source
                    and row["shared_13grams"] >= 10),
            } for source in sorted({row["source_id"] for row in near_hits})
        },
        "note": ("13-gram overlap is boilerplate-sensitive; exact SHA and "
                 "5-word simhash Hamming <=3 are the near-duplicate gate."),
    }
    result["duplicates"]["cross_split_clean"] = (
        result["duplicates"]["exact_cross_split"] == 0
        and result["duplicates"]["normalized_cross_split"] == 0
        and result["duplicates"]["train_docs_with_simhash_hamming_le3"] == 0)

    # Item/edition rights from the original item-level provenance records.
    registry = stream.registry
    rights_by_source = defaultdict(Counter)
    evidence_mismatch = Counter()
    rights_issues = Counter()
    dgt_rows, ppc_rows = [], []
    for doc_id in sorted(qat_ids):
        row = metadata[doc_id]
        qat = qat_docs[doc_id]
        prov = provenance_by_doc.get(doc_id, {})
        source_id = row["source_id"]
        source = registry.get(source_id)
        entry = rights_by_source[source_id]
        entry["documents"] += 1
        entry["segments"] += segments_by_doc[doc_id]
        if source is None:
            rights_issues["source_not_registered"] += 1
            continue
        if row["license_id"] not in {pin["license_id"] for pin in source["pins"]}:
            rights_issues["license_not_in_source_pins"] += 1
        for field in ("license_id", "license_evidence_sha256", "item_sha256",
                      "record_id", "revision", "item_url", "attribution"):
            value = row.get(field) or prov.get(field) or qat.get(field)
            if not value:
                rights_issues[f"missing_{field}"] += 1
        evidence = qat.get("license_evidence_sha256") or row.get(
            "license_evidence_sha256")
        if not re.fullmatch(r"[0-9a-f]{64}", evidence or ""):
            rights_issues["invalid_evidence_sha"] += 1
        if row["license_id"] not in LICENSE_OK:
            rights_issues["license_not_allowlisted"] += 1
        if (qat["license_id"] != row["license_id"]
                or qat["license_evidence_sha256"]
                != row["license_evidence_sha256"]):
            evidence_mismatch[source_id] += 1
        if source_id == "dgt-tm":
            dgt_rows.append(qat)
        if source_id == "ppc":
            ppc_rows.append(qat)

    dgt_evidence = {}
    if dgt_rows:
        hashes = sorted({row["license_evidence_sha256"] for row in dgt_rows
                         if row.get("license_evidence_sha256")})
        original = [metadata[doc_id] for doc_id in sorted(qat_ids)
                    if metadata[doc_id]["source_id"] == "dgt-tm"]
        dgt_evidence["distinct_hashes"] = hashes
        dgt_evidence["original_empty_evidence_documents"] = sum(
            1 for row in original if row["license_evidence_sha256"] == EMPTY_SHA)
        dgt_evidence["qat_repair_evidence_documents"] = sum(
            1 for row in dgt_rows
            if row.get("license_evidence_sha256") not in (None, EMPTY_SHA))
        dgt_evidence["qat_original_mismatch_documents"] = len(dgt_rows)
        fetched = None if args.skip_network else fetch_hash(DGT_URL)
        if fetched is None:
            fetched = {"ok": False, "error": "network_skipped"}
        if args.dgt_evidence and args.dgt_evidence.exists():
            local = args.dgt_evidence.read_bytes()
            fetched = {"ok": True, "bytes": len(local),
                       "sha256": common.sha256_bytes(local),
                       "source": "local_archived_page"}
        dgt_evidence["independent_fetch"] = fetched
        dgt_evidence["independent_match"] = bool(
            fetched.get("ok") and fetched.get("sha256") in hashes)
        dgt_evidence["rights_basis"] = (
            "Commission Decision 2011/833/EU reuse; JRC DGT-TM conditions "
            "page independently fetched and hashed")
    ppc_evidence = {
        "documents": len(ppc_rows),
        "qat_evidence_sha256": sorted({row["license_evidence_sha256"]
                                       for row in ppc_rows}),
        "qat_placeholder_documents": sum(
            1 for row in ppc_rows
            if row["license_evidence_sha256"] ==
            "de29ccf775d6551ffd7919f55ece3b8f7ac070858a356ab5c9ef2e9bf87a83eb"),
        "archived_expected_sha256": PPC_ARCHIVED_SHA,
    }
    if args.ppc_evidence and args.ppc_evidence.exists():
        archived = args.ppc_evidence.read_bytes()
        ppc_evidence["archived_fetch"] = {
            "ok": True, "bytes": len(archived),
            "sha256": common.sha256_bytes(archived)}
        ppc_evidence["archived_match"] = (
            common.sha256_bytes(archived) == PPC_ARCHIVED_SHA)
    else:
        ppc_evidence["archived_match"] = False
    result["rights"] = {
        "documents": len(qat_ids),
        "segments": len(qat_docs),
        "by_source": {key: dict(value) for key, value in sorted(rights_by_source.items())},
        "issues": dict(rights_issues),
        "issue_count": sum(rights_issues.values()),
        "qat_original_evidence_mismatch": dict(evidence_mismatch),
        "dgt_tm": dgt_evidence,
        "ppc": ppc_evidence,
        "excluded_sources_absent": {
            "cpython-docs": not any(qat_docs[doc_id]["source_id"] == "cpython-docs"
                                    for doc_id in qat_ids),
            "nasa-ntrs": not any(qat_docs[doc_id]["source_id"] == "nasa-ntrs"
                                 for doc_id in qat_ids),
        },
    }

    technical_counts_ok = all(
        all(item["match"] for item in consistency[split].values())
        for split in ("train", "validation"))
    result["admission"] = {
        "technical_counts_from_raw_shards": technical_counts_ok,
        "family_transitive_disjoint": result["family"]["transitive_family_disjoint"],
        "duplicates_clean": result["duplicates"]["cross_split_clean"],
        "sealed_doc_overlap_zero": result["documents"]["sealed_doc_id_overlap"] == 0,
        "rights_metadata_complete": sum(rights_issues.values()) == 0,
        "rights_evidence_bytes_reverified": {
            "dgt-tm": bool(dgt_evidence.get("independent_match")),
            "ppc": bool(ppc_evidence.get("archived_match")),
            "other_sources": False,
        },
        "full_inventory_technically_admitted": bool(
            result["documents"]["missing_original_metadata"] == 0
            and result["documents"]["sealed_doc_id_overlap"] == 0
            and result["family"]["transitive_family_disjoint"]
            and result["duplicates"]["cross_split_clean"]
            and technical_counts_ok),
        "rights_byte_level_limitation": (
            "DGT-TM and PPC evidence bytes are locally recoverable and are "
            "re-verified; other source evidence hashes are recorded in "
            "item-level provenance but their original bytes were not retained."),
    }
    common.write_json(args.out, result)
    print(json.dumps({
        "manifest": stream.manifest_sha256,
        "validation": totals["validation"],
        "train": totals["train"],
        "family_cross_split": len(result["family"]["family_keys_cross_split"]),
        "exact_cross_split": result["duplicates"]["exact_cross_split"],
        "normalized_cross_split": result["duplicates"]["normalized_cross_split"],
        "simhash_le3": result["duplicates"]["train_docs_with_simhash_hamming_le3"],
        "ge10_13grams": result["duplicates"]["train_docs_with_ge10_shared_13grams"],
        "rights_issues": result["rights"]["issue_count"],
        "dgt_independent_match": dgt_evidence.get("independent_match"),
        "ppc_archived_match": ppc_evidence.get("archived_match"),
        "technically_admitted": result["admission"]["full_inventory_technically_admitted"],
    }, indent=2))


if __name__ == "__main__":
    main()
