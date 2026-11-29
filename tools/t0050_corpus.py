"""T0050 real multidomain corpus construction for pretraining-stream-v2.

This is an opt-in Linux builder. It consumes the exact existing PPC snapshot plus
pinned TLDR and CPython archives, keeps raw text private, and publishes only
hashes, counts and selection records. No Mac acquisition code is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import ppc_corpus
import pretraining_stream as stream

TLDR_REVISION = "d8cee11a273f011af408ce248170cb8e8132eb76"
CPYTHON_REVISION = "0423fc6ca4e689c82b038133bb8a3717306f140c"
TLDR_URL = f"https://github.com/tldr-pages/tldr/tree/{TLDR_REVISION}"
CPYTHON_URL = f"https://github.com/python/cpython/tree/{CPYTHON_REVISION}"
PPC_RIGHTS_SHA = "f8ba3beb49e55bd874a029ba2f8ac49f43873f19faf54ab2dccf875513ca2e00"
PPC_EXPECTED = {
    "train": {"content_tokens": 897910, "content_target_bytes": 4933698,
              "blocks": 2051},
    "validation": {"content_tokens": 33894, "content_target_bytes": 170205,
                   "blocks": 76},
    "test": {"content_tokens": 44589, "content_target_bytes": 233857,
             "blocks": 99},
}
MAX_TLDR_BYTES = 4 * 1024 * 1024
MAX_CPYTHON_BYTES = 4 * 1024 * 1024
MAX_TLDR_RECORD = 256 * 1024
MAX_CPYTHON_RECORD = 512 * 1024


class CorpusError(ValueError):
    pass


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _require(condition, message):
    if not condition:
        raise CorpusError(message)


def load_tokenizer(path):
    import tokenizers
    return tokenizers.Tokenizer.from_file(str(path))


def _simhash64(text):
    words = re.findall(r"\S+", text.lower())
    if not words:
        return 0
    width = min(13, len(words))
    values = []
    for index in range(max(1, len(words) - width + 1)):
        shingle = " ".join(words[index:index + width])
        value = int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"),
                                               digest_size=8).digest(), "big")
        values.append(value)
    counters = [0] * 64
    for value in values:
        for bit in range(64):
            counters[bit] += 1 if (value >> bit) & 1 else -1
    result = 0
    for bit in range(64):
        if counters[bit] >= 0:
            result |= 1 << bit
    return result


def _hamming(left, right):
    return (left ^ right).bit_count()


class Deduplicator:
    def __init__(self):
        self.exact = set()
        self.normalized = set()
        self.simhashes = []

    def accept(self, text, *, near=True):
        raw = text.encode("utf-8")
        exact = sha(raw)
        normalized = sha(re.sub(r"\s+", " ", text).strip().encode("utf-8"))
        if exact in self.exact or normalized in self.normalized:
            return False, "exact_or_normalized"
        if near:
            value = _simhash64(text)
            for previous in self.simhashes:
                if _hamming(value, previous) <= 3:
                    return False, "near_duplicate"
        self.exact.add(exact)
        self.normalized.add(normalized)
        if near:
            self.simhashes.append(value)
        return True, None


def _tokenize(text, tokenizer, table):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    ids = encoded.ids
    _require(all(type(token) is int and 8 <= token < stream.VOCAB_SIZE for token in ids),
             "tokenizer produced an invalid content token")
    raw = b"".join(table[token] for token in ids)
    _require(raw == text.encode("utf-8"), "tokenization is not lossless")
    return ids


def _split_bucket(name):
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big") % 10


def _record(source_id, group_id, family_id, split, domain, language, text,
            native_id, revision, content_sha=None):
    raw = text.encode("utf-8")
    return {
        "schema": "splot-doc-v1",
        "doc_id": sha(f"{source_id}|{revision}|{native_id}".encode("utf-8")),
        "source_id": source_id, "group_id": group_id,
        "family_id": family_id, "native_id": native_id,
        "split": split, "domain": domain, "language": language,
        "text": text, "content_sha256": content_sha or sha(raw),
        "text_bytes": len(raw),
    }


def select_ppc(ppc_root: Path, tokenizer, table):
    ppc_root = Path(ppc_root)
    documents = json.loads((ppc_root / "documents.json").read_text())
    texts = ppc_root / "texts"
    chunks = {}
    for row in documents:
        text = (texts / f"{row['doc_id']}.txt").read_text(encoding="utf-8")
        chunks[row["doc_id"]] = ppc_corpus.chunk_records(text, tokenizer, table)
    split_of = {row["doc_id"]: row["split"] for row in documents}
    train = {key: value for key, value in chunks.items() if split_of[key] == "train"}
    validation = {key: value for key, value in chunks.items()
                  if split_of[key] == "validation"}
    test = {key: value for key, value in chunks.items() if split_of[key] == "test"}
    selected_train = ppc_corpus.allocate(train, 900000)
    selected_validation = ppc_corpus.allocate(validation, 35000)
    selected_test, used, dropped = {}, 0, []
    for doc_id in sorted(test):
        tokens = sum(item["content_tokens"] for item in test[doc_id])
        if used + tokens > 45000:
            dropped.append({"doc_id": doc_id, "content_tokens": tokens})
            continue
        selected_test[doc_id] = test[doc_id]
        used += tokens
    selected = {"train": selected_train, "validation": selected_validation,
                "test": selected_test}
    records = []
    detail = {}
    for split in ("train", "validation", "test"):
        for doc_id in sorted(selected[split]):
            rows = selected[split][doc_id]
            segments = []
            content = bytearray()
            for index, item in enumerate(rows):
                raw = item["text"].encode("utf-8")
                content.extend(raw)
                segments.append({"segment_id": sha(f"ppc|{doc_id}|{index}".encode()),
                                 "token_ids": list(item["token_ids"]),
                                 "content_sha256": sha(raw),
                                 "text_bytes": len(raw)})
            family = split_of.get(doc_id)
            records.append({
                "schema": "splot-doc-v1",
                "doc_id": sha(f"ppc|{doc_id}".encode()),
                "source_id": "ppc", "group_id": f"ppc-{split}",
                "family_id": doc_id, "native_id": doc_id,
                "split": split, "domain": "social_science", "language": "pl",
                "segments": segments,
                "content_sha256": sha(bytes(content)),
                "text_bytes": len(content),
            })
            detail.setdefault(split, []).append({
                "doc_id": doc_id, "segments": len(segments),
                "content_tokens": sum(item["content_tokens"] for item in rows),
                "content_bytes": len(content)})
    return records, {
        "expected": PPC_EXPECTED,
        "selected": {split: {"documents": len(selected[split]),
                             "content_tokens": sum(item["content_tokens"]
                                                   for rows in selected[split].values()
                                                   for item in rows),
                             "content_bytes": sum(len(item["text"].encode("utf-8"))
                                                  for rows in selected[split].values()
                                                  for item in rows)}
                     for split in selected},
        "test_dropped_for_cap": dropped,
        "selection": detail,
    }


def _tldr_candidates(archive: ZipFile):
    names = [name for name in archive.namelist()
             if "/pages/common/" in name and name.endswith(".md")]
    names.sort(key=lambda name: hashlib.sha256(name.encode()).hexdigest())
    candidates, total = [], 0
    for name in names:
        info = archive.getinfo(name)
        if info.file_size < 32 or info.file_size > MAX_TLDR_RECORD:
            continue
        if total + info.file_size > MAX_TLDR_BYTES:
            continue
        text = archive.read(name).decode("utf-8", "strict")
        if not text.strip():
            continue
        candidates.append((name, text))
        total += info.file_size
    return candidates


def select_tldr(archive_path: Path, tokenizer, table):
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        candidates = _tldr_candidates(archive)
        license_name = next(name for name in archive.namelist()
                            if name.endswith("/LICENSE.md"))
        license_sha = sha(archive.read(license_name))
        revision = TLDR_REVISION
    dedup = Deduplicator()
    rows = []
    for name, text in candidates:
        stem = Path(name).stem
        group = f"tldr-{stem}"
        if _split_bucket(group) == 0:
            split = "validation"
        else:
            split = "train"
        accepted, reason = dedup.accept(text)
        if not accepted:
            rows.append({"native_id": name, "status": "excluded",
                         "reason": reason})
            continue
        ids = _tokenize(text, tokenizer, table)
        rows.append({"native_id": name, "status": "selected", "split": split,
                     "group_id": group, "content_tokens": len(ids),
                     "content_bytes": len(text.encode("utf-8")),
                     "text": text})
    selected = [row for row in rows if row["status"] == "selected"]
    val_tokens = sum(row["content_tokens"] for row in selected
                     if row["split"] == "validation")
    if val_tokens < 6000:
        movable = sorted([row for row in selected if row["split"] == "train"],
                         key=lambda row: hashlib.sha256(
                             row["group_id"].encode()).hexdigest())
        for row in movable:
            if val_tokens >= 6000:
                break
            row["split"] = "validation"
            val_tokens += row["content_tokens"]
    records = []
    for row in selected:
        records.append(_record("tldr", f"tldr-{row['split']}", row["group_id"],
                               row["split"], "systems", "en", row["text"],
                               row["native_id"], revision))
    report = {
        "archive": {"path_name": archive_path.name,
                    "bytes": archive_path.stat().st_size,
                    "sha256": stream.sha256_file(archive_path)},
        "license": {"name": license_name, "sha256": license_sha,
                    "license_id": "CC-BY-4.0", "url": TLDR_URL},
        "candidates": len(candidates),
        "selected": len(selected),
        "excluded": len(rows) - len(selected),
        "validation_tokens": val_tokens,
        "train_tokens": sum(row["content_tokens"] for row in selected
                            if row["split"] == "train"),
        "train_bytes": sum(row["content_bytes"] for row in selected
                           if row["split"] == "train"),
    }
    return records, report


def _cpython_candidates(archive: ZipFile):
    names = []
    for name in archive.namelist():
        if "/Lib/" not in name or not name.endswith(".py"):
            continue
        if "/test/" in name or "/tests/" in name or name.endswith("/test.py"):
            continue
        info = archive.getinfo(name)
        if info.file_size < 64 or info.file_size > MAX_CPYTHON_RECORD:
            continue
        names.append((name, info.file_size))
    names.sort(key=lambda item: hashlib.sha256(item[0].encode()).hexdigest())
    selected, total = [], 0
    for name, size in names:
        if total + size > MAX_CPYTHON_BYTES:
            continue
        selected.append(name)
        total += size
    return selected


def _cpython_group(native_id):
    parts = native_id.split("/Lib/", 1)[1].split("/")
    if len(parts) > 1:
        return f"cpython-{parts[0]}"
    return f"cpython-{Path(parts[0]).stem}"


def select_cpython(archive_path: Path, tokenizer, table):
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        names = _cpython_candidates(archive)
        license_name = next(name for name in archive.namelist()
                            if name.endswith("/LICENSE"))
        license_sha = sha(archive.read(license_name))
        revision = CPYTHON_REVISION
        rows, dedup = [], Deduplicator()
        for name in names:
            text = archive.read(name).decode("utf-8", "strict")
            group = _cpython_group(name)
            split = "validation" if _split_bucket(group) == 0 else "train"
            accepted, reason = dedup.accept(text)
            if not accepted:
                rows.append({"native_id": name, "status": "excluded",
                             "reason": reason})
                continue
            ids = _tokenize(text, tokenizer, table)
            rows.append({"native_id": name, "status": "selected", "split": split,
                         "group_id": group, "content_tokens": len(ids),
                         "content_bytes": len(text.encode("utf-8")),
                         "text": text})
    selected = [row for row in rows if row["status"] == "selected"]
    val_tokens = sum(row["content_tokens"] for row in selected
                     if row["split"] == "validation")
    if val_tokens < 6000:
        groups = {}
        for row in selected:
            if row["split"] == "train":
                groups.setdefault(row["group_id"], []).append(row)
        for group_id in sorted(groups, key=lambda key: hashlib.sha256(
                key.encode()).hexdigest()):
            if val_tokens >= 6000:
                break
            for row in groups[group_id]:
                row["split"] = "validation"
                val_tokens += row["content_tokens"]
    records = []
    for row in selected:
        records.append(_record("cpython", f"cpython-{row['split']}", row["group_id"],
                               row["split"], "programming", "code", row["text"],
                               row["native_id"], revision))
    report = {
        "archive": {"path_name": archive_path.name,
                    "bytes": archive_path.stat().st_size,
                    "sha256": stream.sha256_file(archive_path)},
        "license": {"name": license_name, "sha256": license_sha,
                    "license_id": "PSF-2.0", "url": CPYTHON_URL},
        "candidates": len(names),
        "selected": len(selected),
        "excluded": len(rows) - len(selected),
        "validation_tokens": val_tokens,
        "train_tokens": sum(row["content_tokens"] for row in selected
                            if row["split"] == "train"),
        "train_bytes": sum(row["content_bytes"] for row in selected
                           if row["split"] == "train"),
    }
    return records, report


def _source_records(tldr, cpython):
    return [
        {"source_id": "ppc", "family": "ppc", "domain": "social_science",
         "language": "pl", "source_url": "https://clip.ipipan.waw.pl/PPC",
         "revision": ("archive-sha256:"
                      "578892db577bd6f258b34a415b24b3ca05a1625df0d8ebcaf0873987525a800a"),
         "license_id": "public-domain-text+CC-BY-annotations",
         "license_evidence_sha256": PPC_RIGHTS_SHA,
         "attribution": "Polish Parliamentary Corpus (PPC), IPI PAN"},
        {"source_id": "tldr", "family": "tldr", "domain": "systems",
         "language": "en", "source_url": TLDR_URL,
         "revision": TLDR_REVISION, "license_id": "CC-BY-4.0",
         "license_evidence_sha256": tldr["license"]["sha256"],
         "attribution": "tldr-pages contributors"},
        {"source_id": "cpython", "family": "cpython", "domain": "programming",
         "language": "code", "source_url": CPYTHON_URL,
         "revision": CPYTHON_REVISION, "license_id": "PSF-2.0",
         "license_evidence_sha256": cpython["license"]["sha256"],
         "attribution": "Python Software Foundation"},
    ]


def _ppc_parity(dataset, expected=PPC_EXPECTED):
    observed = {}
    for split in ("train", "validation"):
        entity = {"content_tokens": 0, "content_target_bytes": 0, "blocks": 0}
        for block in dataset.iter_blocks(split):
            if block["source_id"] != "ppc":
                continue
            entity["content_tokens"] += block["content_tokens"]
            entity["content_target_bytes"] += sum(
                block["token_byte_lengths"][index + 1]
                for index in range(stream.SEQUENCE_LENGTH - 1)
                if block["labels"][1][index] != stream.IGNORE)
            entity["blocks"] += 1
        observed[split] = entity
    test = dataset.manifest["counts"]["by_split"]["test"]
    observed["test"] = {"content_tokens": test["content_tokens"],
                        "content_target_bytes": test["content_target_bytes"],
                        "blocks": test["blocks"]}
    checks = {}
    block_counts = {}
    for split in ("train", "validation", "test"):
        checks[split] = {
            "content_tokens": observed[split]["content_tokens"]
            == expected[split]["content_tokens"],
            "content_target_bytes": observed[split]["content_target_bytes"]
            == expected[split]["content_target_bytes"],
        }
        block_counts[split] = {
            "expected": expected[split]["blocks"],
            "observed": observed[split]["blocks"],
            "match": observed[split]["blocks"] == expected[split]["blocks"],
        }
    return {"expected": expected, "observed": observed, "checks": checks,
            "block_counts": block_counts,
            "block_boundary_only_difference": not all(
                item["match"] for item in block_counts.values()),
            "passed": all(all(item.values()) for item in checks.values())}


def _v1_segment_hashes(ppc_root, table):
    root = Path(ppc_root) / "build" / "dataset"
    observed = {}
    for split in ("train", "validation"):
        counts = {}
        for path in sorted(root.glob(f"{split}-*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                block = json.loads(line)
                valid = sum(block["valid"])
                start = 0
                while start < valid:
                    end = start + 1
                    while end < valid and block["document_ids"][end] == block["document_ids"][start]:
                        end += 1
                    content = block["input_ids"][start + 1:end - 1]
                    value = sha(b"".join(table[token] for token in content))
                    counts[value] = counts.get(value, 0) + 1
                    start = end
        observed[split] = counts
    return observed


def _v2_segment_hashes(dataset):
    observed = {}
    for split in ("train", "validation"):
        counts = {}
        for block in dataset.iter_blocks(split):
            if block["source_id"] != "ppc":
                continue
            for ref in block["documents"]:
                value = ref["content_sha256"]
                counts[value] = counts.get(value, 0) + 1
        observed[split] = counts
    return observed


def _accounting_oracle(dataset):
    total = {"train": {}, "validation": {}}
    for split in ("train", "validation"):
        entity = total[split]
        entity["blocks"] = 0
        entity["content_tokens"] = 0
        entity["valid_tokens"] = 0
        entity["ntp_labels"] = 0
        entity["content_target_bytes"] = 0
        for block in dataset.iter_blocks(split):
            entity["blocks"] += 1
            entity["content_tokens"] += block["content_tokens"]
            entity["valid_tokens"] += sum(block["valid"])
            entity["ntp_labels"] += sum(value != stream.IGNORE
                                        for value in block["labels"][1])
            entity["content_target_bytes"] += sum(
                block["token_byte_lengths"][index + 1]
                for index in range(stream.SEQUENCE_LENGTH - 1)
                if block["labels"][1][index] != stream.IGNORE)
    checks = {}
    for split in ("train", "validation"):
        manifest = dataset.manifest["counts"]["by_split"][split]
        checks[split] = {key: total[split][key] == manifest[key]
                         for key in ("blocks", "content_tokens", "valid_tokens",
                                     "ntp_labels", "content_target_bytes")}
    return {"observed": total, "checks": checks,
            "passed": all(all(item.values()) for item in checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppc-root", required=True, type=Path)
    parser.add_argument("--tldr-zip", required=True, type=Path)
    parser.add_argument("--cpython-zip", required=True, type=Path)
    parser.add_argument("--tokenizer-artifact", required=True, type=Path)
    parser.add_argument("--token-table", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--corpus-id", default="ppc-tldr-cpython-provisional-1")
    parser.add_argument("--tokenizers-path", type=Path, default=None)
    args = parser.parse_args()
    if args.tokenizers_path is not None:
        sys.path.insert(0, str(args.tokenizers_path))
    tokenizer = load_tokenizer(args.tokenizer_artifact)
    table, table_value = stream.token_table_from_artifact(args.token_table)
    ppc_records, ppc_report = select_ppc(args.ppc_root, tokenizer, table)
    tldr_records, tldr_report = select_tldr(args.tldr_zip, tokenizer, table)
    cpython_records, cpython_report = select_cpython(args.cpython_zip, tokenizer, table)
    records = ppc_records + tldr_records + cpython_records
    records.sort(key=lambda row: (stream.SPLIT_ORDER[row["split"]],
                                  row["group_id"], row["doc_id"]))
    sources = _source_records(tldr_report, cpython_report)
    # Provisional qualification mixture: weight each training group by unique
    # eligible content-token supply. Validation/test groups are present for
    # identity but are not sampled by the training schedule.
    train_tokens = {}
    for record in records:
        if record["split"] != "train":
            continue
        if "segments" in record:
            tokens = sum(len(item["token_ids"]) for item in record["segments"])
        else:
            tokens = len(_tokenize(record["text"], tokenizer, table))
        train_tokens[record["group_id"]] = train_tokens.get(record["group_id"], 0) + tokens
    weights = {}
    for record in records:
        group = record["group_id"]
        weights.setdefault(group, float(max(1, train_tokens.get(group, 1))))
    args.out.mkdir(parents=True, exist_ok=False)
    records_path = args.out / "records.jsonl"
    with records_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(canonical(record).decode("utf-8") + "\n")
    result = stream.build_stream(
        records, tokenizer, table, args.out / "dataset",
        corpus_id=args.corpus_id, sources=sources, sampling_weights=weights,
        tokenizer_artifact_sha256=stream.sha256_file(args.tokenizer_artifact),
        tokenizer_sha256=stream.sha256_file(args.tokenizer_artifact))
    dataset = result["dataset"]
    parity = _ppc_parity(dataset)
    v1_hashes = _v1_segment_hashes(args.ppc_root, table)
    v2_hashes = _v2_segment_hashes(dataset)
    parity["segment_hash_parity"] = {
        split: {"v1_segments": sum(v1_hashes[split].values()),
                "v2_segments": sum(v2_hashes[split].values()),
                "multiset_equal": v1_hashes[split] == v2_hashes[split]}
        for split in ("train", "validation")}
    parity["passed"] = parity["passed"] and all(
        item["multiset_equal"] for item in parity["segment_hash_parity"].values())
    accounting = _accounting_oracle(dataset)
    counts = dataset.manifest["counts"]
    natural = {"pl": counts["by_language"].get("pl", {}).get("content_tokens", 0),
               "en": counts["by_language"].get("en", {}).get("content_tokens", 0),
               "code": counts["by_language"].get("code", {}).get("content_tokens", 0)}
    natural_total = natural["pl"] + natural["en"]
    imbalance = {
        "pl_share": natural["pl"] / natural_total if natural_total else None,
        "en_share": natural["en"] / natural_total if natural_total else None,
        "target_band": [0.35, 0.65],
        "within_band": (0.35 <= natural["pl"] / natural_total <= 0.65
                        and 0.35 <= natural["en"] / natural_total <= 0.65)
        if natural_total else False,
        "note": "Natural-language PL/EN only; code is reported separately and is not forced into the language balance.",
    }
    train_content = counts["by_split"]["train"]["content_tokens"]
    report = {
        "schema": "splot-T0050-corpus-v1",
        "corpus_id": args.corpus_id,
        "manifest_sha256": result["manifest_sha256"],
        "records_sha256": stream.sha256_file(records_path),
        "records_bytes": records_path.stat().st_size,
        "sources": sources,
        "source_selection": {"ppc": ppc_report, "tldr": tldr_report,
                             "cpython": cpython_report},
        "counts": counts,
        "train_content_tokens": train_content,
        "train_unique_target_met": train_content >= 1_000_000,
        "shortfall_tokens": max(0, 1_000_000 - train_content),
        "natural_language": natural,
        "imbalance": imbalance,
        "ppc_parity": parity,
        "accounting_oracle": accounting,
        "sampling_weights": weights,
        "test_blocks_exposed": False,
        "raw_text_published": False,
    }
    (args.out / "corpus-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "manifest_sha256": result["manifest_sha256"],
        "counts": {"train": counts["by_split"]["train"],
                   "validation": counts["by_split"]["validation"],
                   "test": counts["by_split"]["test"]},
        "train_content_tokens": train_content,
        "target_met": report["train_unique_target_met"],
        "ppc_parity": parity["passed"],
        "accounting_oracle": accounting["passed"],
        "natural_language": natural,
    }, indent=2))


if __name__ == "__main__":
    main()
