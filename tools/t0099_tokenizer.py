#!/usr/bin/env python3
"""T0099 local byte-level BPE16k tokenizer: trainer, encoder and oracles.

The tokenizer is trained on train-split text only and frozen before model
training.  It is a *local* instrument: it is not the Linux production
tokenizer and no identity to it is claimed.  The byte alphabet is complete, so
encoding raw UTF-8 text never emits the unknown token, and decode(encode(x))
is exactly x for every accepted document.

Design
------
* 8 control IDs (pad/bos/eos/unk/res4..res7), 256 byte IDs and learned merges.
* Lossless Unicode pretokenization into letter, digit, punctuation, underscore
  and whitespace runs.  Long runs are cut into <=128-byte pieces so encoding
  stays bounded; the cut is deterministic and lossless.
* Deterministic merge selection: greatest weighted frequency, then the
  lexicographically smallest pair.
* The artifact binds the exact training chunk-frequency digest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

FORMAT = "splot-T0099-byte-bpe-v1"
VERSION = 1
VOCAB_SIZE = 16384
SPECIAL_TOKENS = {
    0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>",
    4: "<res4>", 5: "<res5>", 6: "<res6>", 7: "<res7>",
}
BYTE_OFFSET = 8
BYTE_COUNT = 256
BASE_VOCAB_SIZE = BYTE_OFFSET + BYTE_COUNT
MAX_MERGES = VOCAB_SIZE - BASE_VOCAB_SIZE
PRETOKENIZER = "unicode-runs-v1"
MAX_CHUNK_BYTES = 128
ARTIFACT_KEYS = frozenset({
    "format", "version", "vocab_size", "special_tokens", "byte_offset",
    "byte_count", "pretokenizer", "max_chunk_bytes", "merges",
    "training_digest", "merge_count",
})
SPLIT_RE = re.compile(r"[^\W\d_]+|\d+|[^\s\w]+|_+|\s+", re.UNICODE)


class TokenizerError(ValueError):
    pass


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def pretokenize(text: str) -> list[str]:
    """Lossless split; ``"".join(pretokenize(text)) == text``."""
    if not isinstance(text, str) or not text:
        return []
    pieces = SPLIT_RE.findall(text)
    if "".join(pieces) != text:
        raise TokenizerError("pretokenization is not lossless")
    return pieces


def iter_chunks(text: str):
    """Yield bounded byte chunks, preserving the concatenated bytes."""
    for piece in pretokenize(text):
        data = piece.encode("utf-8")
        for start in range(0, len(data), MAX_CHUNK_BYTES):
            yield data[start:start + MAX_CHUNK_BYTES]


def chunk_frequencies(texts) -> Counter:
    counts = Counter()
    for text in texts:
        counts.update(iter_chunks(text))
    return counts


def training_digest(counts: Counter) -> str:
    hasher = hashlib.sha256()
    for chunk in sorted(counts):
        hasher.update(str(len(chunk)).encode())
        hasher.update(b":")
        hasher.update(chunk)
        hasher.update(b"=")
        hasher.update(str(int(counts[chunk])).encode())
        hasher.update(b"\n")
    return hasher.hexdigest()


def train_bpe(texts, *, vocab_size: int = VOCAB_SIZE,
              max_merges: int | None = None, progress=None) -> dict:
    """Train a deterministic byte BPE artifact on train-only text."""
    if type(vocab_size) is not int or vocab_size != VOCAB_SIZE:
        raise TokenizerError("this instrument trains exactly V16k")
    limit = MAX_MERGES if max_merges is None else int(max_merges)
    if not 0 <= limit <= MAX_MERGES:
        raise TokenizerError("max_merges outside [0, 16120]")
    counts = chunk_frequencies(texts)
    if not counts:
        raise TokenizerError("no training chunks")
    train_digest = training_digest(counts)
    chunks = sorted(counts)
    freqs = [int(counts[chunk]) for chunk in chunks]
    words = [tuple(value + BYTE_OFFSET for value in chunk) for chunk in chunks]
    pair_counts: dict[tuple[int, int], int] = {}
    pair_words: dict[tuple[int, int], set[int]] = {}
    for wid, (word, freq) in enumerate(zip(words, freqs)):
        for left, right in zip(word, word[1:]):
            pair = (left, right)
            pair_counts[pair] = pair_counts.get(pair, 0) + freq
            pair_words.setdefault(pair, set()).add(wid)
    import heapq
    heap = [(-count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)
    merges: list[list[int]] = []
    next_id = BASE_VOCAB_SIZE
    started = time.perf_counter()
    for step in range(limit):
        while heap:
            negative, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) == -negative:
                break
        else:
            break
        count = pair_counts.get(pair, 0)
        if count <= 1:
            break
        affected = pair_words.pop(pair, set())
        new_id = next_id
        next_id += 1
        touched: set[tuple[int, int]] = set()
        for wid in affected:
            word = words[wid]
            out = []
            index = 0
            while index < len(word):
                if (index + 1 < len(word) and word[index] == pair[0]
                        and word[index + 1] == pair[1]):
                    out.append(new_id)
                    index += 2
                else:
                    out.append(word[index])
                    index += 1
            freq = freqs[wid]
            for left, right in zip(word, word[1:]):
                old = (left, right)
                remaining = pair_counts[old] - freq
                if remaining:
                    pair_counts[old] = remaining
                    touched.add(old)
                else:
                    pair_counts.pop(old, None)
                holders = pair_words.get(old)
                if holders is not None:
                    holders.discard(wid)
                    if not holders:
                        pair_words.pop(old, None)
            words[wid] = out
            for left, right in zip(out, out[1:]):
                fresh = (left, right)
                pair_counts[fresh] = pair_counts.get(fresh, 0) + freq
                pair_words.setdefault(fresh, set()).add(wid)
                touched.add(fresh)
        for item in touched:
            value = pair_counts.get(item, 0)
            if value:
                heapq.heappush(heap, (-value, item))
        merges.append([pair[0], pair[1]])
        if progress is not None and (step % 1000 == 0 or step == limit - 1):
            progress({"merge": step, "pair": list(pair), "count": count,
                      "affected": len(affected), "elapsed_seconds":
                      round(time.perf_counter() - started, 2)})
    artifact = {
        "format": FORMAT,
        "version": VERSION,
        "vocab_size": VOCAB_SIZE,
        "special_tokens": {str(key): value
                           for key, value in SPECIAL_TOKENS.items()},
        "byte_offset": BYTE_OFFSET,
        "byte_count": BYTE_COUNT,
        "pretokenizer": PRETOKENIZER,
        "max_chunk_bytes": MAX_CHUNK_BYTES,
        "merges": merges,
        "training_digest": train_digest,
        "merge_count": len(merges),
        "training_chunks": len(counts),
        "training_occurrences": int(sum(freqs)),
    }
    validate_artifact(artifact)
    return artifact


def validate_artifact(artifact) -> None:
    if not isinstance(artifact, dict):
        raise TokenizerError("artifact must be an object")
    if set(artifact) != ARTIFACT_KEYS | {"training_chunks",
                                         "training_occurrences"}:
        raise TokenizerError("artifact keys are invalid")
    if artifact["format"] != FORMAT or artifact["version"] != VERSION:
        raise TokenizerError("artifact format/version is unsupported")
    if artifact["vocab_size"] != VOCAB_SIZE:
        raise TokenizerError("artifact vocabulary is not V16k")
    if artifact["special_tokens"] != {str(k): v
                                      for k, v in SPECIAL_TOKENS.items()}:
        raise TokenizerError("artifact special tokens are invalid")
    if artifact["byte_offset"] != BYTE_OFFSET \
            or artifact["byte_count"] != BYTE_COUNT:
        raise TokenizerError("artifact byte alphabet is invalid")
    if artifact["pretokenizer"] != PRETOKENIZER \
            or artifact["max_chunk_bytes"] != MAX_CHUNK_BYTES:
        raise TokenizerError("artifact pretokenizer is invalid")
    merges = artifact["merges"]
    if not isinstance(merges, list) or len(merges) != artifact["merge_count"]:
        raise TokenizerError("artifact merge list is invalid")
    if len(merges) > MAX_MERGES:
        raise TokenizerError("artifact has too many merges")
    if not isinstance(artifact["training_digest"], str) \
            or len(artifact["training_digest"]) != 64:
        raise TokenizerError("artifact training digest is invalid")
    seen = set()
    expansion = {BYTE_OFFSET + value: 1 for value in range(BYTE_COUNT)}
    for index, merge in enumerate(merges):
        if not isinstance(merge, (list, tuple)) or len(merge) != 2:
            raise TokenizerError("merge must have two elements")
        left, right = merge
        if type(left) is not int or type(right) is not int:
            raise TokenizerError("merge ids must be integers")
        if left < BYTE_OFFSET or right < BYTE_OFFSET:
            raise TokenizerError("merge references a control id")
        if left >= BASE_VOCAB_SIZE + index \
                or right >= BASE_VOCAB_SIZE + index:
            raise TokenizerError("merge references a future id")
        pair = (left, right)
        if pair in seen:
            raise TokenizerError("duplicate merge pair")
        seen.add(pair)
        expansion[BASE_VOCAB_SIZE + index] = \
            expansion[left] + expansion[right]
    if len(expansion) != BYTE_COUNT + len(merges):
        raise TokenizerError("artifact expansion table is inconsistent")


class ByteBPE:
    """Frozen encoder/decoder for one validated artifact."""

    def __init__(self, artifact: dict):
        validate_artifact(artifact)
        self.artifact = artifact
        self.merges = [tuple(item) for item in artifact["merges"]]
        self.rank = {pair: index for index, pair in enumerate(self.merges)}
        self.merge_count = len(self.merges)
        lengths = {BYTE_OFFSET + value: 1 for value in range(BYTE_COUNT)}
        byte_tokens = {BYTE_OFFSET + value: bytes([value])
                       for value in range(BYTE_COUNT)}
        for index, (left, right) in enumerate(self.merges):
            token = BASE_VOCAB_SIZE + index
            lengths[token] = lengths[left] + lengths[right]
            byte_tokens[token] = byte_tokens[left] + byte_tokens[right]
        self.token_bytes = byte_tokens
        self.token_lengths = lengths
        self._cache: dict[bytes, tuple[int, ...]] = {}

    def encode_chunk(self, data: bytes) -> list[int]:
        cached = self._cache.get(data)
        if cached is not None:
            return list(cached)
        tokens = [value + BYTE_OFFSET for value in data]
        while len(tokens) > 1:
            best_rank = None
            best_index = -1
            for index in range(len(tokens) - 1):
                rank = self.rank.get((tokens[index], tokens[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = index
            if best_rank is None:
                break
            tokens[best_index:best_index + 2] = [BASE_VOCAB_SIZE + best_rank]
        result = tuple(tokens)
        self._cache[data] = result
        return list(result)

    def encode(self, text: str) -> list[int]:
        output: list[int] = []
        for chunk in iter_chunks(text):
            output.extend(self.encode_chunk(chunk))
        return output

    def encode_with_lengths(self, text: str):
        ids: list[int] = []
        lengths: list[int] = []
        for chunk in iter_chunks(text):
            tokens = self.encode_chunk(chunk)
            ids.extend(tokens)
            lengths.extend(self.token_lengths[token] for token in tokens)
        if sum(lengths) != len(text.encode("utf-8")):
            raise TokenizerError("byte-length accounting mismatch")
        return ids, lengths

    def decode(self, ids) -> str:
        parts = []
        for token in ids:
            token = int(token)
            if token < BYTE_OFFSET or token >= BASE_VOCAB_SIZE + self.merge_count:
                raise TokenizerError(f"non-content token id: {token}")
            parts.append(self.token_bytes[token])
        data = b"".join(parts)
        return data.decode("utf-8", errors="strict")

    def cache_size(self) -> int:
        return len(self._cache)


def save_artifact(path, artifact: dict) -> str:
    validate_artifact(artifact)
    data = canonical(artifact) + b"\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)
    return sha_bytes(data)


def load_artifact(path) -> tuple[dict, str]:
    data = Path(path).read_bytes()
    artifact = json.loads(data.decode("utf-8"))
    validate_artifact(artifact)
    return artifact, sha_bytes(data)


def qualify(artifact: dict, texts, *, require_train_digest=None) -> dict:
    """Roundtrip, byte, unknown/control and determinism oracles."""
    tokenizer = ByteBPE(artifact)
    checked = 0
    bytes_total = 0
    tokens_total = 0
    for text in texts:
        ids, lengths = tokenizer.encode_with_lengths(text)
        if any(token in SPECIAL_TOKENS for token in ids):
            raise TokenizerError("encoder emitted a control token")
        if any(token < BYTE_OFFSET for token in ids):
            raise TokenizerError("encoder emitted a reserved token")
        decoded = tokenizer.decode(ids)
        if decoded != text:
            raise TokenizerError("roundtrip mismatch")
        if sum(lengths) != len(text.encode("utf-8")):
            raise TokenizerError("byte total mismatch")
        again = tokenizer.encode(text)
        if again != ids:
            raise TokenizerError("non-deterministic encoding")
        checked += 1
        bytes_total += len(text.encode("utf-8"))
        tokens_total += len(ids)
    return {
        "documents": checked,
        "bytes": bytes_total,
        "tokens": tokens_total,
        "bytes_per_token": (bytes_total / tokens_total) if tokens_total else None,
        "roundtrip": True,
        "no_control_tokens": True,
        "deterministic": True,
        "training_digest": artifact["training_digest"],
        "training_digest_matches": (
            require_train_digest is None
            or artifact["training_digest"] == require_train_digest),
    }


def _load_texts(root, *, split="corpus", limit_bytes=None):
    root = Path(root)
    texts = []
    total = 0
    for line in (root / "documents-final.jsonl").read_text(
            encoding="utf-8").splitlines():
        record = json.loads(line)
        if split and record["split"] != split:
            continue
        text = (root / record["path"]).read_text(encoding="utf-8")
        texts.append((record["doc_id"], text))
        total += len(text.encode("utf-8"))
        if limit_bytes is not None and total >= limit_bytes:
            break
    return texts


def training_sample(root, *, target_bytes=700_000_000,
                    per_doc_bytes=1_000_000, split="corpus"):
    """Deterministic train-only stratified sample for tokenizer fitting.

    Documents are grouped by (source, language, domain) and consumed
    round-robin, taking at most ``per_doc_bytes`` of each document.  The sample
    is recorded so the tokenizer's training identity is reproducible without
    claiming that the full corpus was used to fit the vocabulary.
    """
    root = Path(root)
    groups = {}
    for line in (root / "documents-final.jsonl").read_text(
            encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["split"] != split:
            continue
        key = (record["source"], record["language"], record["domain"])
        groups.setdefault(key, []).append(record)
    for values in groups.values():
        values.sort(key=lambda record: record["doc_id"])
    queues = {key: list(values) for key, values in groups.items()}
    keys = sorted(queues)
    sample = []
    total = 0
    while total < target_bytes:
        active = False
        for key in keys:
            if not queues[key]:
                continue
            active = True
            record = queues[key].pop(0)
            text = (root / record["path"]).read_text(encoding="utf-8")
            # Character slice bounded by the requested byte budget; UTF-8
            # boundaries are preserved because the text is a Python string.
            if len(text) > per_doc_bytes:
                text = text[:per_doc_bytes]
            data = text.encode("utf-8")
            if not data:
                continue
            sample.append((record["doc_id"], record["normalized_sha256"],
                           text))
            total += len(data)
            if total >= target_bytes:
                break
        if not active:
            break
    if not sample:
        raise TokenizerError("empty tokenizer training sample")
    return sample, total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--corpus", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--max-merges", type=int, default=None)
    train.add_argument("--sample-bytes", type=int, default=700_000_000)
    train.add_argument("--per-doc-bytes", type=int, default=1_000_000)
    verify = sub.add_parser("verify")
    verify.add_argument("--corpus", required=True)
    verify.add_argument("--artifact", required=True)
    verify.add_argument("--split", default="corpus")
    stats = sub.add_parser("stats")
    stats.add_argument("--corpus", required=True)
    stats.add_argument("--artifact", required=True)
    args = parser.parse_args(argv)
    if args.command == "train":
        sample, sample_bytes = training_sample(
            args.corpus, target_bytes=args.sample_bytes,
            per_doc_bytes=args.per_doc_bytes, split="corpus")
        artifact = train_bpe(
            (text for _, _, text in sample), max_merges=args.max_merges,
            progress=lambda row: print(json.dumps(row), flush=True))
        sha = save_artifact(args.out, artifact)
        training = {
            "schema": "splot-T0099-tokenizer-training-v1",
            "split": "corpus",
            "sampling": "deterministic round-robin over "
                        "(source, language, domain), per-document byte cap",
            "target_bytes": args.sample_bytes,
            "per_doc_bytes": args.per_doc_bytes,
            "sample_bytes": sample_bytes,
            "sample_documents": len(sample),
            "documents": [[doc_id, digest_value] for doc_id, digest_value, _
                          in sample],
            "artifact_sha256": sha,
            "training_digest": artifact["training_digest"],
            "merge_count": artifact["merge_count"],
            "training_chunks": artifact["training_chunks"],
            "training_occurrences": artifact["training_occurrences"],
        }
        write_json(Path(args.out).with_suffix(".training.json"), training)
        print(json.dumps({"artifact_sha256": sha,
                          "merges": artifact["merge_count"],
                          "training_chunks": artifact["training_chunks"],
                          "training_digest": artifact["training_digest"],
                          "sample_bytes": sample_bytes,
                          "sample_documents": len(sample)},
                         indent=1))
    elif args.command == "verify":
        artifact, sha = load_artifact(args.artifact)
        texts = [text for _, text in _load_texts(args.corpus,
                                                 split=args.split)]
        report = qualify(artifact, texts)
        report["artifact_sha256"] = sha
        print(json.dumps(report, indent=1))
    else:
        artifact, sha = load_artifact(args.artifact)
        tokenizer = ByteBPE(artifact)
        total_bytes = total_tokens = 0
        for _, text in _load_texts(args.corpus, split=None):
            ids, lengths = tokenizer.encode_with_lengths(text)
            total_bytes += sum(lengths)
            total_tokens += len(ids)
        print(json.dumps({"artifact_sha256": sha, "bytes": total_bytes,
                          "tokens": total_tokens,
                          "bytes_per_token": total_bytes / total_tokens},
                         indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
