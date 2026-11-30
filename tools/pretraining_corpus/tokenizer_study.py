"""Train-only tokenizer comparison on a frozen stratified reservoir sample."""
import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from pilot_stream_corpus import SPECIAL_TOKENS, token_bytes_from_vocab

SPECIALS = list(SPECIAL_TOKENS)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def load(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        rows.append(json.loads(line))
    return rows


def stratified(rows, target_bytes):
    cells = defaultdict(list)
    total = 0
    for row in rows:
        size = len(row["text"].encode())
        cells[(row["language"], row["domain"])].append((hashlib.sha256(
            row["doc_id"].encode()).hexdigest(), row, size))
        total += size
    sample = []
    for key, items in cells.items():
        items.sort(key=lambda item: item[0])
        quota = target_bytes * sum(item[2] for item in items) // max(total, 1)
        used = 0
        for _, row, size in items:
            if used + size > quota:
                continue
            sample.append(row)
            used += size
    return sample


def train(name, kind, vocab_size, texts):
    if kind == "bpe":
        tokenizer = Tokenizer(models.BPE())
    else:
        tokenizer = Tokenizer(models.Unigram(byte_fallback=True))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False,
                                                       use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    if kind == "bpe":
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2,
                                      max_token_length=128,
                                      special_tokens=SPECIALS,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    else:
        trainer = trainers.UnigramTrainer(
            vocab_size=vocab_size, special_tokens=SPECIALS, unk_token="<unk>",
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    start = time.perf_counter()
    tokenizer.train_from_iterator(texts, trainer=trainer)
    seconds = time.perf_counter() - start
    return tokenizer, seconds


def evaluate(tokenizer, rows, table):
    total_bytes = total_tokens = unk = 0
    per_cell = defaultdict(lambda: [0, 0])
    fertility = []
    roundtrip_failures = 0
    vocab_used = set()
    start = time.perf_counter()
    for row in rows:
        encoded = tokenizer.encode(row["text"], add_special_tokens=False)
        ids = encoded.ids
        total_tokens += len(ids)
        size = len(row["text"].encode())
        total_bytes += size
        cell = f"{row['language']}:{row['domain']}"
        per_cell[cell][0] += size
        per_cell[cell][1] += len(ids)
        vocab_used.update(ids)
        unk += sum(1 for token in ids if token == tokenizer.token_to_id("<unk>"))
        words = len(row["text"].split())
        if words:
            fertility.append(len(ids) / words)
        if tokenizer.decode(ids) != row["text"]:
            roundtrip_failures += 1
    seconds = time.perf_counter() - start
    fertility.sort()

    def percentile(q):
        if not fertility:
            return None
        index = min(len(fertility) - 1, int(q * (len(fertility) - 1)))
        return fertility[index]

    return {
        "bytes": total_bytes, "tokens": total_tokens,
        "bytes_per_token": total_bytes / total_tokens if total_tokens else None,
        "train_provisional_tokens": total_tokens,
        "fertility_p50": percentile(0.5), "fertility_p95": percentile(0.95),
        "unk_tokens": unk, "roundtrip_failures": roundtrip_failures,
        "vocab_used": len(vocab_used), "vocab_usage": len(vocab_used) / tokenizer.get_vocab_size(),
        "throughput_bytes_per_second": total_bytes / seconds if seconds else None,
        "by_cell": {cell: {"bytes": b, "tokens": t,
                           "bytes_per_token": b / t if t else None}
                    for cell, (b, t) in sorted(per_cell.items())},
        "complete_byte_alphabet": len({v for v in table if len(v) == 1}) == 256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reservoir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sample-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--validation-bytes", type=int, default=16 * 1024 * 1024)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load(args.reservoir)
    train_rows = stratified([row for row in rows if row["split"] == "train"],
                            args.sample_bytes)
    validation = [row for row in rows if row["split"] == "validation"]
    validation_bytes = sum(len(row["text"].encode()) for row in validation)
    if validation_bytes > args.validation_bytes:
        validation = stratified(validation, args.validation_bytes)
        validation_bytes = sum(len(row["text"].encode()) for row in validation)
    texts = [row["text"] for row in train_rows]
    sample_bytes = sum(len(text.encode()) for text in texts)
    candidates = [("bpe8k", "bpe", 8192), ("bpe16k", "bpe", 16384),
                  ("bpe32k", "bpe", 32768), ("unigram16k", "unigram", 16384),
                  ("unigram32k", "unigram", 32768)]
    results = {"schema": "splot-T0049-tokenizer-study-v1",
               "sample_bytes": sample_bytes, "sample_documents": len(train_rows),
               "validation_bytes": validation_bytes,
               "validation_documents": len(validation), "candidates": {}}
    for name, kind, vocab in candidates:
        tokenizer, seconds = train(name, kind, vocab, texts)
        artifact = args.out / f"{name}.json"
        tokenizer.save(str(artifact))
        vocab_map = tokenizer.get_vocab()
        special_ids = {tokenizer.token_to_id(token) for token in SPECIALS}
        try:
            table = token_bytes_from_vocab(vocab_map, special_ids)
            table_error = None
        except Exception as exc:
            table, table_error = [], f"{type(exc).__name__}: {exc}"
        metrics = evaluate(tokenizer, validation, table)
        embedding = tokenizer.get_vocab_size() * 384
        results["candidates"][name] = {
            "kind": kind, "requested_vocab": vocab,
            "actual_vocab": tokenizer.get_vocab_size(),
            "artifact_sha256": sha(artifact.read_bytes()),
            "artifact_bytes": artifact.stat().st_size,
            "train_seconds": seconds,
            "embedding_params_tied": embedding,
            "output_head_params_tied": tokenizer.get_vocab_size() * 384,
            "mac_per_raw_byte": (embedding / metrics["bytes_per_token"]
                                 if metrics["bytes_per_token"] else None),
            "byte_table_error": table_error,
            **metrics,
            "gate": bool(table_error is None and metrics["complete_byte_alphabet"]
                         and metrics["unk_tokens"] == 0
                         and metrics["roundtrip_failures"] == 0),
        }
    args.out.joinpath("train-sample.sha256").write_text(
        sha("\n".join(texts).encode()) + "\n")
    # Provisional reservoir count with the 16K BPE candidate.
    tokenizer = Tokenizer.from_file(str(args.out / "bpe16k.json"))
    train_tokens = 0
    for row in rows:
        if row["split"] == "train":
            train_tokens += len(tokenizer.encode(row["text"], add_special_tokens=False).ids)
    results["reservoir_train_provisional_tokens_bpe16k"] = train_tokens
    results["total_reservoir_bytes"] = sum(len(row["text"].encode()) for row in rows)
    results["peak_rss_bytes"] = peak_rss_bytes()
    results["platform"] = platform.platform()
    passing = {name: value for name, value in results["candidates"].items() if value["gate"]}
    results["shortlist"] = sorted(
        ({"name": name, "bytes_per_token": value["bytes_per_token"],
          "embedding_params_tied": value["embedding_params_tied"],
          "mac_per_raw_byte": value["mac_per_raw_byte"]} for name, value in passing.items()),
        key=lambda item: (-item["bytes_per_token"], item["embedding_params_tied"]))
    args.out.joinpath("study.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"sample_bytes": sample_bytes,
                      "validation_bytes": validation_bytes,
                      "train_tokens_bpe16k": train_tokens,
                      "candidates": {name: {"vocab": value["actual_vocab"],
                                            "bytes_per_token": value["bytes_per_token"],
                                            "gate": value["gate"],
                                            "roundtrip_failures": value["roundtrip_failures"],
                                            "unk": value["unk_tokens"]}
                                     for name, value in results["candidates"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
