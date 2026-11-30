"""Synthetic 10M-token stream-scale fixture for boundedness measurements.

This is an opt-in local benchmark, not a training run and not evidence for a
500M-token claim. It builds a deterministic v3 stream, reads every block, and
reports peak process RSS plus bounded page-cache statistics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import pretraining_stream_v3 as stream

WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
         "hotel", "india", "juliet", "kilo", "lima", "mike", "november",
         "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform",
         "victor", "whiskey", "xray", "yankee", "zulu")


def table():
    values = [b""] * stream.VOCAB_SIZE
    for index, name in stream.SPECIAL_IDS.items():
        values[index] = name.encode("ascii")
    for value in range(256):
        values[8 + value] = bytes([value])
    return values


def make_records(total_tokens, doc_tokens):
    counts = {"train": int(total_tokens * 0.90),
              "validation": int(total_tokens * 0.09)}
    counts["test"] = total_tokens - counts["train"] - counts["validation"]
    index = 0
    for split in stream.SPLITS:
        remaining = counts[split]
        group = f"{split}-synthetic"
        while remaining:
            length = min(doc_tokens, remaining)
            seed = hashlib.sha256(f"{split}:{index}".encode()).digest()
            words = []
            value = int.from_bytes(seed[:8], "big")
            while len(" ".join(words)) < length:
                value = (value * 6364136223846793005 + 1442695040888963407) \
                    & ((1 << 64) - 1)
                words.append(WORDS[(value >> 33) % len(WORDS)])
            text = (f"doc{index:08d} " + " ".join(words))[:length]
            raw = text.encode("utf-8")
            ids = [8 + value for value in raw]
            yield {"schema": stream.DOC_SCHEMA, "doc_id": f"{index:064x}",
                   "family_id": f"family-{index}", "source_id": "synthetic",
                   "group_id": group, "split": split,
                   "items": [{"segment_id": f"segment-{index}",
                              "native_id": f"native-{index}",
                              "domain": "general", "language": "en",
                              "token_ids": ids,
                              "content_sha256": hashlib.sha256(raw).hexdigest(),
                              "text_bytes": len(raw)}]}
            remaining -= length
            index += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=10_000_000)
    parser.add_argument("--doc-tokens", type=int, default=400)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit("output path already exists")
    sources = [{"source_id": "synthetic", "attribution": "synthetic fixture",
                "license_id": "test-only", "revision": "v1",
                "source_url": "https://example.invalid/synthetic",
                "license_evidence_sha256": "a" * 64,
                "allowed_domains": ["general"],
                "allowed_languages": ["en"]}]
    weights = {"train-synthetic": 1.0, "validation-synthetic": 1.0,
               "test-synthetic": 1.0}
    started = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = stream.build_stream(
        make_records(args.tokens, args.doc_tokens), args.out,
        corpus_id="synthetic-10m-boundedness", sources=sources,
        sampling_weights=weights, token_table=table(),
        tokenizer_artifact_sha256="b" * 64, block_page_size=2048,
        document_page_size=4096)
    build_seconds = time.perf_counter() - started
    build_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dataset = result["dataset"]
    started = time.perf_counter()
    totals = {"blocks": 0, "valid": 0, "labels": 0, "content": 0, "bytes": 0}
    max_cache = {"block": {}, "document": {}}
    for split in ("train", "validation"):
        for block in dataset.iter_blocks(split):
            totals["blocks"] += 1
            totals["valid"] += sum(block["valid"])
            totals["labels"] += sum(value != stream.IGNORE
                                    for value in block["labels"][1])
            totals["content"] += block["content_tokens"]
            totals["bytes"] += sum(
                block["token_byte_lengths"][index + 1]
                for index in range(stream.SEQUENCE_LENGTH - 1)
                if block["labels"][1][index] != stream.IGNORE)
            cache = dataset.memory_accounting(8)["page_cache"]
            for name in ("block", "document"):
                for key, value in cache[name].items():
                    max_cache[name][key] = max(max_cache[name].get(key, 0), value)
    read_seconds = time.perf_counter() - started
    report = {
        "schema": "splot-t0052-synthetic-stream-benchmark-v1",
        "requested_tokens": args.tokens, "doc_tokens": args.doc_tokens,
        "manifest_sha256": result["manifest_sha256"],
        "counts": result["counts"],
        "build_seconds": build_seconds, "read_seconds": read_seconds,
        "rss_before_kb": before, "build_rss_max_kb": build_rss,
        "read_rss_max_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "read_totals": totals,
        "max_page_cache": max_cache,
        "page_cache_caps": {"bytes": stream.PAGE_CACHE_BYTES,
                            "pages": stream.PAGE_CACHE_PAGES},
        "bounded": {"rss_under_1gib": resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss < 1024 * 1024,
            "cache_bytes_within_cap": max_cache["block"]["bytes"]
            <= stream.PAGE_CACHE_BYTES,
            "cache_pages_within_cap": max_cache["block"]["pages"]
            <= stream.PAGE_CACHE_PAGES},
        "five_hundred_million_claim": False,
    }
    (args.out.parent / "synthetic-benchmark.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    dataset.close()


if __name__ == "__main__":
    main()
