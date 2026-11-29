"""Standalone bounded stream-v1 training adapter.

This module is intentionally not wired into the training CLI. It exposes
deterministic, bounded block batches and target/BPB checks for a verified
splot-pilot-stream-v1 dataset. Test shards are integrity-checked by the stream
verifier but are never indexed, returned or scored here.

The block/batch shape is compatible with the existing experiment.py collate
expectations (input_ids, document_ids, position_ids, valid, labels 1/2), but no
model training or CLI integration is performed.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pilot_stream as stream
import pilot_stream_corpus as corpus

FORMAT = "splot-pilot-stream-training-v1"
BLOCK_KEYS = ("input_ids", "document_ids", "position_ids", "valid",
              "control_mask", "token_byte_lengths", "token_byte_offsets",
              "labels")
TARGET_FIELDS = ("manifest_sha256", "target_token_id", "byte_length", "kind",
                 "block_index", "position", "family_id", "language", "split")
TARGET_NLL_FIELDS = TARGET_FIELDS + ("nll",)
TRAIN_SPLITS = ("train", "validation")
MAX_ARTIFACT_BYTES = 4 * 1024 * 1024
MAX_BATCH_SIZE = 64


class AdapterError(ValueError):
    """Invalid adapter state, split, block, target or tokenizer binding."""


@dataclass(frozen=True)
class BlockRef:
    shard: str
    offset: int
    length: int
    sha256: str


@dataclass(frozen=True)
class TokenizerBinding:
    artifact_sha256: str
    artifact_bytes: int
    vocab_size: int
    table_sha256: str
    dataset_table_sha256: str
    matches_dataset: bool


@dataclass(frozen=True)
class AdapterIdentity:
    format: str
    dataset_manifest_sha256: str
    sequence_length: int
    vocab_size: int
    tokenizer_sha256: str
    source_registry_sha256: str
    document_metadata_sha256: str
    logical_sha256: str
    counts_json: str
    train_blocks: int
    validation_blocks: int
    test_blocks: int
    tokenizer_binding: TokenizerBinding | None

    @property
    def counts(self) -> dict:
        return json.loads(self.counts_json)


@dataclass(frozen=True)
class ResumeState:
    dataset_manifest_sha256: str
    split: str
    seed: int
    batch_size: int
    step: int
    block_count: int

    def as_dict(self) -> dict:
        return {
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "split": self.split,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "step": self.step,
            "block_count": self.block_count,
            "schema": "splot-pilot-stream-resume-v1",
        }


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _table_sha(table) -> str:
    return _sha(b"".join(value.hex().encode() + b"\n" for value in table))


def _int(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum:
        raise AdapterError(f"{name} must be an integer >= {minimum}")
    if maximum is not None and value > maximum:
        raise AdapterError(f"{name} exceeds {maximum}")
    return value


def _artifact_vocab(path: Path, *, max_bytes: int = MAX_ARTIFACT_BYTES,
                    require_bytelevel: bool = False) -> tuple[dict[int, str], bytes, str]:
    if path.is_symlink() or not path.is_file():
        raise AdapterError("tokenizer artifact must be a regular file")
    if path.stat().st_size > max_bytes:
        raise AdapterError("tokenizer artifact exceeds byte bound")
    data = path.read_bytes()
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AdapterError("tokenizer artifact is invalid JSON") from exc
    model = value.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("vocab"), dict):
        raise AdapterError("tokenizer artifact lacks model.vocab")
    if model.get("type") != "BPE":
        raise AdapterError("tokenizer artifact model is not BPE")
    if require_bytelevel:
        pre = value.get("pre_tokenizer")
        decoder = value.get("decoder")
        if not isinstance(pre, dict) or pre.get("type") != "ByteLevel" \
                or not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
            raise AdapterError("tokenizer artifact is not ByteLevel")
    by_id = {}
    for token, token_id in model["vocab"].items():
        if not isinstance(token, str) or type(token_id) is not int:
            raise AdapterError("tokenizer artifact vocabulary is invalid")
        if token_id in by_id and by_id[token_id] != token:
            raise AdapterError("tokenizer artifact has duplicate IDs")
        by_id[token_id] = token
    added = value.get("added_tokens", [])
    if not isinstance(added, list):
        raise AdapterError("tokenizer artifact added_tokens is invalid")
    for item in added:
        if not isinstance(item, dict) or type(item.get("id")) is not int \
                or not isinstance(item.get("content"), str):
            raise AdapterError("tokenizer artifact added token is invalid")
        token_id = item["id"]
        if token_id in by_id and by_id[token_id] != item["content"]:
            raise AdapterError("tokenizer artifact added token conflicts")
        by_id[token_id] = item["content"]
    if set(by_id) != set(range(len(by_id))):
        raise AdapterError("tokenizer artifact IDs are not contiguous")
    expected_specials = {index: name for index, name in enumerate(corpus.SPECIAL_TOKENS)}
    return by_id, data, _sha(data)


def bind_tokenizer_artifact(artifact_path, dataset_root, manifest: dict, *,
                            expected_artifact_sha256=None,
                            require_expected_hash: bool = False,
                            require_bytelevel: bool = True,
                            max_artifact_bytes: int = MAX_ARTIFACT_BYTES) -> TokenizerBinding:
    """Bind an actual tokenizer artifact to the dataset token-bytes table."""
    by_id, data, artifact_sha = _artifact_vocab(
        Path(artifact_path), max_bytes=max_artifact_bytes,
        require_bytelevel=require_bytelevel)
    if require_expected_hash and expected_artifact_sha256 is None:
        raise AdapterError("expected tokenizer artifact hash is required")
    if expected_artifact_sha256 is not None:
        if not isinstance(expected_artifact_sha256, str) \
                or len(expected_artifact_sha256) != 64 \
                or any(character not in "0123456789abcdef"
                       for character in expected_artifact_sha256):
            raise AdapterError("expected tokenizer artifact hash is invalid")
        if artifact_sha != expected_artifact_sha256:
            raise AdapterError("tokenizer artifact hash mismatch")
    expected_specials = {index: name for index, name in enumerate(corpus.SPECIAL_TOKENS)}
    actual_specials = {token_id: by_id.get(token_id) for token_id in range(8)}
    if actual_specials != expected_specials:
        raise AdapterError("tokenizer artifact special ID mapping is not exact")
    special_ids = set(range(8))
    vocab = {token: token_id for token_id, token in by_id.items()}
    table = corpus.token_bytes_from_vocab(vocab, special_ids)
    if len(table) != manifest["vocab_size"]:
        raise AdapterError("tokenizer artifact vocabulary does not match manifest")
    tokenizer_path = Path(dataset_root) / "tokenizer-bytes.json"
    if tokenizer_path.is_symlink() or not tokenizer_path.is_file():
        raise AdapterError("dataset tokenizer table is missing")
    raw = tokenizer_path.read_bytes()
    if _sha(raw) != manifest["tokenizer_sha256"]:
        raise AdapterError("dataset tokenizer table hash mismatch")
    dataset_table = [bytes.fromhex(value) if value else b""
                     for value in json.loads(raw.decode("utf-8"))["token_bytes"]]
    if tuple(dataset_table) != table:
        raise AdapterError("tokenizer artifact table does not match dataset")
    dataset_sha = _table_sha(dataset_table)
    artifact_table_sha = _table_sha(table)
    return TokenizerBinding(
        artifact_sha256=artifact_sha, artifact_bytes=len(data),
        vocab_size=len(table), table_sha256=artifact_table_sha,
        dataset_table_sha256=dataset_sha, matches_dataset=True)


def _index_blocks(root: Path, shards: list[dict], split: str) -> tuple[BlockRef, ...]:
    refs = []
    for shard in shards:
        if shard["split"] != split:
            continue
        path = root / shard["path"]
        if path.is_symlink() or not path.is_file():
            raise AdapterError("shard is not a regular file")
        offset = 0
        shard_hasher = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                line = handle.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    raise AdapterError("shard line lacks LF")
                shard_hasher.update(line)
                refs.append(BlockRef(shard=shard["path"], offset=offset,
                                     length=len(line), sha256=_sha(line)))
                offset += len(line)
        if offset != shard["bytes"]:
            raise AdapterError("shard byte count changed during indexing")
        if shard_hasher.hexdigest() != shard["sha256"]:
            raise AdapterError("shard hash changed during indexing")
    if not refs:
        raise AdapterError(f"split {split} has no blocks")
    return tuple(refs)


def _read_block(root: Path, ref: BlockRef, sequence: int, vocab: int) -> dict:
    path = root / ref.shard
    with path.open("rb") as handle:
        handle.seek(ref.offset)
        line = handle.read(ref.length)
    if len(line) != ref.length or not line.endswith(b"\n"):
        raise AdapterError("block read is truncated")
    if _sha(line) != ref.sha256:
        raise AdapterError("block bytes changed after indexing")
    payload = line[:-1]
    try:
        block = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AdapterError("block JSON is invalid") from exc
    if stream._canonical(block) != payload:
        raise AdapterError("block is not canonical")
    validate_block(block, sequence, vocab)
    block["labels"] = {int(key): list(value) for key, value in block["labels"].items()}
    return block


def validate_block(block: dict, sequence: int, vocab: int) -> None:
    """Validate labels/masks/document isolation without document metadata."""
    if not isinstance(block, dict) or set(block) != set(BLOCK_KEYS):
        raise AdapterError("block schema is invalid")
    arrays = {}
    for key in BLOCK_KEYS[:-1]:
        value = block[key]
        if not isinstance(value, list) or len(value) != sequence:
            raise AdapterError(f"block {key} length is invalid")
        arrays[key] = value
    for value in arrays["valid"] + arrays["control_mask"]:
        if type(value) is not bool:
            raise AdapterError("block masks must be bool")
    for key in ("input_ids", "document_ids", "position_ids",
                "token_byte_lengths", "token_byte_offsets"):
        if any(type(value) is not int for value in arrays[key]):
            raise AdapterError(f"block {key} must be integers")
    valid = arrays["valid"]
    valid_n = sum(valid)
    if valid_n < 3 or valid != [True] * valid_n + [False] * (sequence - valid_n):
        raise AdapterError("block valid mask is not a true prefix")
    for index in range(valid_n, sequence):
        if (arrays["input_ids"][index] != stream.PAD
                or arrays["document_ids"][index] != -1
                or arrays["position_ids"][index] != 0
                or valid[index] is not False
                or arrays["control_mask"][index] is not True
                or arrays["token_byte_lengths"][index] != 0
                or arrays["token_byte_offsets"][index] != -1):
            raise AdapterError("block padding is inconsistent")
    labels = block["labels"]
    if isinstance(labels, dict) and set(labels) == {1, 2}:
        labels = {"1": labels[1], "2": labels[2]}
    if not isinstance(labels, dict) or set(labels) != {"1", "2"}:
        raise AdapterError("block labels schema is invalid")
    for key in ("1", "2"):
        if not isinstance(labels[key], list) or len(labels[key]) != sequence \
                or any(type(value) is not int for value in labels[key]):
            raise AdapterError("block labels are invalid")
    start = 0
    while start < valid_n:
        end = start + 1
        while end < valid_n and arrays["document_ids"][end] == arrays["document_ids"][start]:
            end += 1
        if end - start < 3:
            raise AdapterError("document run is too short")
        if arrays["input_ids"][start] != stream.BOS \
                or arrays["input_ids"][end - 1] != stream.EOS:
            raise AdapterError("document run lacks BOS/EOS")
        if arrays["control_mask"][start] is not True \
                or arrays["control_mask"][end - 1] is not True:
            raise AdapterError("BOS/EOS control mask is invalid")
        if arrays["position_ids"][start:end] != list(range(end - start)):
            raise AdapterError("document positions are not contiguous")
        for index in range(start + 1, end - 1):
            if not stream.CONTENT_MIN <= arrays["input_ids"][index] < vocab:
                raise AdapterError("content token ID is invalid")
            if arrays["control_mask"][index] is not False:
                raise AdapterError("content token is marked control")
        for key, offset in (("1", 1), ("2", 2)):
            for index in range(start, end):
                expected = (arrays["input_ids"][index + offset]
                            if index + offset < end else stream.IGNORE)
                if labels[key][index] != expected:
                    raise AdapterError("label crosses a document or padding boundary")
        start = end
    for key in ("1", "2"):
        if any(value != stream.IGNORE for value in labels[key][valid_n:]):
            raise AdapterError("padding labels must be IGNORE")


class StreamTrainingAdapter:
    """Read-only bounded adapter for one verified stream-v1 dataset."""

    def __init__(self, root, manifest_sha256, loaded, refs, binding,
                 max_batch_size: int = MAX_BATCH_SIZE):
        self.root = Path(root)
        self.max_batch_size = _int(max_batch_size, "max_batch_size", 1,
                                   MAX_BATCH_SIZE)
        self.manifest_sha256 = manifest_sha256
        self.loaded = loaded
        self.manifest = {
            "vocab_size": loaded["vocab_size"],
            "sequence_length": loaded["sequence_length"],
            "tokenizer_sha256": loaded["tokenizer_sha256"],
        }
        self.refs = refs
        self.binding = binding
        self._documents = loaded["documents"]
        self._counts = loaded["counts"]
        self._splits = loaded["splits"]
        self.identity = AdapterIdentity(
            format=FORMAT, dataset_manifest_sha256=manifest_sha256,
            sequence_length=loaded["sequence_length"],
            vocab_size=loaded["vocab_size"],
            tokenizer_sha256=loaded["tokenizer_sha256"],
            source_registry_sha256=loaded["source_registry_sha256"],
            document_metadata_sha256=loaded["document_metadata_sha256"],
            logical_sha256=loaded["logical_sha256"],
            counts_json=stream._canonical(loaded["counts"]).decode("utf-8"),
            train_blocks=loaded["splits"]["train"]["blocks"],
            validation_blocks=loaded["splits"]["validation"]["blocks"],
            test_blocks=loaded["splits"]["test"]["blocks"],
            tokenizer_binding=binding)

    @classmethod
    def open(cls, root, manifest_sha256: str, *, tokenizer_artifact=None,
             expected_vocab=None, expected_artifact_sha256=None,
             require_artifact_hash: bool = False,
             require_bytelevel: bool = True,
             max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
             max_batch_size: int = MAX_BATCH_SIZE) -> "StreamTrainingAdapter":
        if require_artifact_hash and tokenizer_artifact is None:
            raise AdapterError("tokenizer artifact is required when a hash is required")
        loaded = stream.load_stream_dataset(root, manifest_sha256)
        if expected_vocab is not None and loaded["vocab_size"] != expected_vocab:
            raise AdapterError("dataset vocabulary does not match expected model vocabulary")
        _int(max_batch_size, "max_batch_size", 1, MAX_BATCH_SIZE)
        binding = None
        if tokenizer_artifact is not None:
            binding = bind_tokenizer_artifact(
                tokenizer_artifact, root,
                {"vocab_size": loaded["vocab_size"],
                 "tokenizer_sha256": loaded["tokenizer_sha256"]},
                expected_artifact_sha256=expected_artifact_sha256,
                require_expected_hash=require_artifact_hash,
                require_bytelevel=require_bytelevel,
                max_artifact_bytes=max_artifact_bytes)
        refs = {
            "train": _index_blocks(Path(root), loaded["shards"], "train"),
            "validation": _index_blocks(Path(root), loaded["shards"], "validation"),
        }
        return cls(root, manifest_sha256, loaded, refs, binding, max_batch_size)

    def _batch_size(self, batch_size) -> int:
        return _int(batch_size, "batch_size", 1, self.max_batch_size)

    def split_summary(self, split: str) -> dict:
        if split not in TRAIN_SPLITS:
            raise AdapterError("test split is not exposed")
        return json.loads(stream._canonical(self._splits[split]).decode("utf-8"))

    def block_count(self, split: str) -> int:
        if split not in TRAIN_SPLITS:
            raise AdapterError("test split is not exposed")
        return len(self.refs[split])

    def block_order(self, split: str, *, epoch: int = 0, seed: int = 0,
                    shuffle: bool = True) -> tuple[int, ...]:
        count = self.block_count(split)
        if type(epoch) is not int or epoch < 0:
            raise AdapterError("epoch must be a nonnegative integer")
        if type(seed) is not int:
            raise AdapterError("seed must be an integer")
        order = list(range(count))
        if shuffle:
            random.Random(seed + epoch).shuffle(order)
        return tuple(order)

    def iter_blocks(self, split: str, *, epoch: int = 0, seed: int = 0,
                    shuffle: bool = True) -> Iterator[tuple[int, dict]]:
        order = self.block_order(split, epoch=epoch, seed=seed, shuffle=shuffle)
        for index in order:
            ref = self.refs[split][index]
            yield index, _read_block(self.root, ref, self.manifest["sequence_length"],
                                     self.manifest["vocab_size"])

    def batch_indices(self, split: str, batch_size: int, step: int,
                      seed: int) -> list[int]:
        count = self.block_count(split)
        batch_size = self._batch_size(batch_size)
        if type(step) is not int or step < 0:
            raise AdapterError("step must be nonnegative")
        batches = math.ceil(count / batch_size)
        epoch, index = divmod(step, batches)
        order = self.block_order(split, epoch=epoch, seed=seed, shuffle=True)
        return list(order[index * batch_size:(index + 1) * batch_size])

    def iter_batches(self, split: str, batch_size: int, *,
                     epoch: int = 0, seed: int = 0,
                     shuffle: bool = True) -> Iterator[list[tuple[int, dict]]]:
        batch_size = self._batch_size(batch_size)
        order = self.block_order(split, epoch=epoch, seed=seed, shuffle=shuffle)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = []
            for index in indices:
                ref = self.refs[split][index]
                batch.append((index, _read_block(
                    self.root, ref, self.manifest["sequence_length"],
                    self.manifest["vocab_size"])))
            yield batch

    def resume_state(self, split: str, batch_size: int, step: int,
                     seed: int) -> ResumeState:
        if split not in TRAIN_SPLITS:
            raise AdapterError("test split is not exposed")
        batch_size = self._batch_size(batch_size)
        if type(step) is not int or step < 0:
            raise AdapterError("step must be nonnegative")
        if type(seed) is not int:
            raise AdapterError("seed must be an integer")
        count = self.block_count(split)
        return ResumeState(
            dataset_manifest_sha256=self.manifest_sha256, split=split,
            seed=seed, batch_size=batch_size, step=step, block_count=count)

    def validate_resume(self, state: ResumeState, split: str, batch_size: int,
                        seed: int) -> None:
        if not isinstance(state, ResumeState):
            raise AdapterError("resume state schema is invalid")
        if state.dataset_manifest_sha256 != self.manifest_sha256 \
                or state.split not in TRAIN_SPLITS \
                or state.split != split \
                or type(state.batch_size) is not int \
                or type(state.seed) is not int \
                or type(state.step) is not int \
                or type(state.block_count) is not int \
                or state.block_count != self.block_count(split):
            raise AdapterError("resume identity mismatch")
        expected = self.resume_state(split, batch_size, state.step, seed)
        if state != expected:
            raise AdapterError("resume identity mismatch")

    def iter_steps(self, split: str, batch_size: int, *,
                   start_step: int = 0, seed: int = 0) -> Iterator[list[tuple[int, dict]]]:
        count = self.block_count(split)
        batch_size = self._batch_size(batch_size)
        if type(seed) is not int:
            raise AdapterError("seed must be an integer")
        batches = math.ceil(count / batch_size)
        if type(start_step) is not int or not 0 <= start_step <= batches:
            raise AdapterError("start_step is outside the epoch")
        for step in range(start_step, batches):
            indices = self.batch_indices(split, batch_size, step, seed)
            batch = []
            for index in indices:
                ref = self.refs[split][index]
                batch.append((index, _read_block(
                    self.root, ref, self.manifest["sequence_length"],
                    self.manifest["vocab_size"])))
            yield batch

    def iter_targets(self, split: str) -> Iterator[dict]:
        if split not in TRAIN_SPLITS:
            raise AdapterError("test targets are not exposed")
        for block_index, block in self.iter_blocks(split, shuffle=False):
            for position, label in enumerate(block["labels"][1]):
                if label == stream.IGNORE:
                    continue
                target_index = position + 1
                target = block["input_ids"][target_index]
                kind = ("content" if block["control_mask"][target_index] is False
                        else "eos" if target == stream.EOS else "control")
                doc = self._documents[block["document_ids"][position]]
                yield {"manifest_sha256": self.manifest_sha256,
                       "target_token_id": target,
                       "byte_length": block["token_byte_lengths"][target_index],
                       "kind": kind, "block_index": block_index,
                       "position": position, "family_id": doc["family_id"],
                       "language": doc["language"], "split": split}

    def target_summary(self, split: str) -> dict:
        if split not in TRAIN_SPLITS:
            raise AdapterError("test targets are not exposed")
        summary = {}
        totals = {"content_labels": 0, "content_bytes": 0, "eos_labels": 0,
                  "control_labels": 0}
        for target in self.iter_targets(split):
            family = summary.setdefault(target["family_id"], {})
            entity = family.setdefault(target["language"],
                                       {"content_labels": 0,
                                        "content_bytes": 0,
                                        "eos_labels": 0,
                                        "control_labels": 0})
            if target["kind"] == "content":
                entity["content_labels"] += 1
                entity["content_bytes"] += target["byte_length"]
                totals["content_labels"] += 1
                totals["content_bytes"] += target["byte_length"]
            elif target["kind"] == "eos":
                entity["eos_labels"] += 1
                totals["eos_labels"] += 1
            else:
                entity["control_labels"] += 1
                totals["control_labels"] += 1
        summary["totals"] = totals
        return summary

    def _check_target(self, got, expected, fields) -> None:
        if not isinstance(got, dict) or set(got) != set(fields):
            raise AdapterError("target schema is invalid")
        if got["manifest_sha256"] != self.manifest_sha256:
            raise AdapterError("target manifest identity mismatch")
        if type(got["target_token_id"]) is not int \
                or not 0 <= got["target_token_id"] < self.manifest["vocab_size"]:
            raise AdapterError("target token ID is invalid")
        if type(got["byte_length"]) is not int or got["byte_length"] < 0:
            raise AdapterError("target byte length is invalid")
        if got["kind"] not in ("content", "eos", "control"):
            raise AdapterError("target kind is invalid")
        if type(got["block_index"]) is not int or got["block_index"] < 0:
            raise AdapterError("target block index is invalid")
        if type(got["position"]) is not int or got["position"] < 0:
            raise AdapterError("target position is invalid")
        if got["split"] != expected["split"]:
            raise AdapterError("target split mismatch")
        for key in fields:
            if key == "nll":
                continue
            if got[key] != expected[key]:
                raise AdapterError(f"target {key} mismatch")

    def verify_targets(self, split: str, targets) -> dict:
        if split not in TRAIN_SPLITS:
            raise AdapterError("test targets are not exposed")
        provided = iter(targets)
        sentinel = object()
        counts = {"content": 0, "eos": 0, "control": 0}
        verified = 0
        for expected in self.iter_targets(split):
            got = next(provided, sentinel)
            if got is sentinel:
                raise AdapterError("target list ended early")
            self._check_target(got, expected, TARGET_FIELDS)
            counts[got["kind"]] += 1
            verified += 1
        if next(provided, sentinel) is not sentinel:
            raise AdapterError("target list has extra records")
        return {"manifest_sha256": self.manifest_sha256,
                "verified_targets": verified, **counts}

    def aggregate_bpb(self, split: str, targets) -> dict:
        if split not in TRAIN_SPLITS:
            raise AdapterError("test targets are not exposed")
        provided = iter(targets)
        sentinel = object()
        content_labels = content_bytes = eos_labels = control_labels = 0
        content_nll = eos_nll = control_nll = ordinary = 0.0
        verified = 0
        for expected in self.iter_targets(split):
            got = next(provided, sentinel)
            if got is sentinel:
                raise AdapterError("target list ended early")
            self._check_target(got, expected, TARGET_NLL_FIELDS)
            nll = got["nll"]
            if type(nll) not in (int, float) or type(nll) is bool:
                raise AdapterError("NLL must be numeric")
            try:
                nll = float(nll)
            except (OverflowError, ValueError) as exc:
                raise AdapterError("NLL must be finite") from exc
            if not math.isfinite(nll) or nll < 0:
                raise AdapterError("NLL must be finite and nonnegative")
            if got["kind"] == "content":
                if got["byte_length"] <= 0:
                    raise AdapterError("content target has zero bytes")
                content_labels += 1
                content_bytes += got["byte_length"]
                content_nll += nll
            elif got["kind"] == "eos":
                if got["byte_length"]:
                    raise AdapterError("EOS target claims bytes")
                eos_labels += 1
                eos_nll += nll
            else:
                if got["byte_length"]:
                    raise AdapterError("control target claims bytes")
                control_labels += 1
                control_nll += nll
            ordinary += nll
            verified += 1
        if next(provided, sentinel) is not sentinel:
            raise AdapterError("target list has extra records")
        if not content_labels or not content_bytes:
            raise AdapterError("zero content denominator")
        if not all(math.isfinite(value) for value in
                   (content_nll, eos_nll, control_nll, ordinary)):
            raise AdapterError("aggregate NLL is not finite")
        return {"manifest_sha256": self.manifest_sha256,
                "verified_targets": verified,
                "content_labels": content_labels,
                "content_bytes": content_bytes,
                "content_nll_sum": content_nll,
                "content_bpb": content_nll / (math.log(2) * content_bytes),
                "eos_labels": eos_labels, "eos_nll_sum": eos_nll,
                "control_labels": control_labels,
                "control_nll_sum": control_nll,
                "ordinary_ntp_labels": content_labels + eos_labels + control_labels,
                "ordinary_ntp_nll_sum": ordinary}

    def test_audit(self) -> dict:
        return {"manifest_sha256": self.manifest_sha256,
                "test_blocks_audited": self._splits["test"]["blocks"],
                "test_valid_tokens": self._splits["test"]["valid_tokens"],
                "test_blocks_exposed": False,
                "test_targets_exposed": False}

    def memory_accounting(self, batch_size: int = 1) -> dict:
        batch_size = self._batch_size(batch_size)
        refs = self.refs["train"] + self.refs["validation"]
        index_bytes = sys.getsizeof(refs) + sum(sys.getsizeof(ref) for ref in refs)
        digest_bytes = sum(sys.getsizeof(ref.sha256) for ref in refs)
        max_line = max(ref.length for ref in refs)
        return {"index_entries": len(refs), "index_bytes": index_bytes,
                "digest_bytes": digest_bytes,
                "max_block_bytes": max_line, "resident_blocks": batch_size,
                "max_batch_size": self.max_batch_size,
                "estimated_resident_bytes": index_bytes + digest_bytes
                + max_line * batch_size,
                "full_block_materialization": False,
                "note": "Index offsets, per-block SHA-256 digest strings and at most one batch of blocks are resident."}
