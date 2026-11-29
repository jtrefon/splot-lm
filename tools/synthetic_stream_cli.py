"""Deterministic synthetic stream-v1 fixture and bounded CLI helpers.

The fixture is synthetic only. It exercises the accepted standalone adapter
without changing the Mac-owned adapter/pipeline modules and without acquiring or
reading any real corpus. Training/validation blocks are streamed one batch at a
time; no full split is materialized.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import pilot_stream_corpus as corpus
import pilot_stream_producer as producer
import pilot_stream_training as adapter_mod

T = 12
V = 264
TOKEN_BYTES = tuple([b""] * 8 + [bytes([value]) for value in range(256)])
TRAIN_SPLITS = ("train", "validation")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _source(source_id, family, split, language, content):
    return producer.SourceSpec(
        source_id=source_id, family_id=family, language=language, split=split,
        source_url=f"https://example.invalid/{source_id}",
        revision="synthetic-stream-cli-v1",
        rights_evidence_url="https://example.invalid/synthetic-rights",
        raw=b"RAW:" + content, content=content)


def _segment(doc_id, source_id, content):
    return producer.SegmentSpec(
        doc_id=doc_id, segment_id=f"seg-{doc_id:03d}", source_id=source_id,
        source_byte_start=0, source_byte_end=len(content),
        segment_byte_start=0, segment_byte_end=len(content),
        segment_index=0, segment_count=1,
        token_ids=tuple(8 + value for value in content))


def make_spec():
    """Four train blocks (two shards), two validation blocks, one test block."""
    train = (
        ("src-train-en-a", "fam-train-en-a", "en", b"abcdefgh"),
        ("src-train-en-b", "fam-train-en-b", "en", b"ijklmnop"),
        ("src-train-pl-a", "fam-train-pl-a", "pl", b"qrstuvwx"),
        ("src-train-pl-b", "fam-train-pl-b", "pl", b"yzABCDEF"),
    )
    validation = (
        ("src-val-en", "fam-val-en", "en", b"abcde"),
        ("src-val-pl", "fam-val-pl", "pl", b"fghij"),
    )
    test = (("src-test-en", "fam-test-en", "en", b"z"),)
    sources = []
    segments = []
    doc_id = 0
    for source_id, family, language, content in train + validation + test:
        split = "train" if source_id.startswith("src-train") else (
            "validation" if source_id.startswith("src-val") else "test")
        sources.append(_source(source_id, family, split, language, content))
        segments.append(_segment(doc_id, source_id, content))
        doc_id += 1
    return producer.StreamSpec(
        sequence_length=T, vocab_size=V, token_bytes=TOKEN_BYTES,
        sources=tuple(sources), segments=tuple(segments),
        shards_per_split={"train": 2, "validation": 1, "test": 1})


def build_tokenizer_artifact(dataset_root, path):
    """Write the actual tokenizer JSON artifact implied by the dataset table."""
    dataset_root = Path(dataset_root)
    table_value = json.loads((dataset_root / "tokenizer-bytes.json").read_text(
        encoding="utf-8"))
    table = tuple(bytes.fromhex(value) if value else b""
                  for value in table_value["token_bytes"])
    forward, _ = corpus.byte_level_mapping()
    vocab = {}
    added = []
    for token_id, name in enumerate(corpus.SPECIAL_TOKENS):
        added.append({"id": token_id, "content": name, "special": True})
    for token_id, raw in enumerate(table):
        if token_id < 8:
            continue
        token = "".join(forward[byte] for byte in raw)
        if token in vocab:
            raise ValueError("duplicate synthetic tokenizer token")
        vocab[token] = token_id
    value = {"model": {"type": "BPE", "vocab": vocab}, "added_tokens": added,
             "pre_tokenizer": {"type": "ByteLevel"},
             "decoder": {"type": "ByteLevel"}}
    raw = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path = Path(path)
    path.write_bytes(raw)
    return {"path": str(path), "sha256": _sha(raw), "bytes": len(raw),
            "vocab_size": len(table)}


def build_fixture(root):
    root = Path(root)
    dataset = root / "dataset"
    summary = producer.write_dataset(make_spec(), dataset)
    artifact = build_tokenizer_artifact(dataset, root / "tokenizer.json")
    return {"dataset": str(dataset), "manifest_sha256": summary["manifest_sha256"],
            "counts": summary["counts"], "artifact": artifact}


def open_adapter(dataset_root, manifest_sha256, tokenizer_artifact, expected_vocab):
    return adapter_mod.StreamTrainingAdapter.open(
        dataset_root, manifest_sha256, tokenizer_artifact=tokenizer_artifact,
        expected_vocab=expected_vocab)


def identity_dict(adapter):
    identity = adapter.identity
    binding = identity.tokenizer_binding
    return {
        "format": identity.format,
        "dataset_manifest_sha256": identity.dataset_manifest_sha256,
        "sequence_length": identity.sequence_length,
        "vocab_size": identity.vocab_size,
        "tokenizer_sha256": identity.tokenizer_sha256,
        "source_registry_sha256": identity.source_registry_sha256,
        "document_metadata_sha256": identity.document_metadata_sha256,
        "logical_sha256": identity.logical_sha256,
        "counts": identity.counts,
        "train_blocks": identity.train_blocks,
        "validation_blocks": identity.validation_blocks,
        "test_blocks": identity.test_blocks,
        "tokenizer_binding": None if binding is None else {
            "artifact_sha256": binding.artifact_sha256,
            "artifact_bytes": binding.artifact_bytes,
            "vocab_size": binding.vocab_size,
            "table_sha256": binding.table_sha256,
            "dataset_table_sha256": binding.dataset_table_sha256,
            "matches_dataset": binding.matches_dataset,
        },
    }


def _file_sha(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"stream file is not a regular file: {path.name}")
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            hasher.update(chunk)
    return {"sha256": hasher.hexdigest(), "bytes": size}


def stream_integrity(adapter, tokenizer_artifact):
    """Hash every dataset file and the actual artifact with bounded reads."""
    root = adapter.root
    names = ["manifest.json", "tokenizer-bytes.json", "sources.json",
             "documents.jsonl"]
    names.extend(shard["path"] for shard in adapter.loaded["shards"])
    for source in adapter.loaded["sources"]:
        names.extend((source["raw_path"], source["content_path"]))
    files = {name: _file_sha(root / name) for name in sorted(names)}
    artifact = _file_sha(Path(tokenizer_artifact))
    files["tokenizer-artifact.json"] = artifact
    aggregate = hashlib.sha256()
    for name in sorted(files):
        aggregate.update(name.encode("ascii") + b"\0" + bytes.fromhex(
            files[name]["sha256"]))
    return {"files": files, "aggregate_sha256": aggregate.hexdigest()}


class StreamBatchLoader:
    """Read exactly one global training batch per step, across epochs."""

    def __init__(self, adapter, split, batch_size, seed):
        if split not in TRAIN_SPLITS:
            raise adapter_mod.AdapterError("test split is not exposed")
        if type(batch_size) is not int or batch_size < 1:
            raise adapter_mod.AdapterError("batch_size must be positive")
        if type(seed) is not int:
            raise adapter_mod.AdapterError("seed must be an integer")
        self.adapter = adapter
        self.split = split
        self.batch_size = batch_size
        self.seed = seed
        self.block_count = adapter.block_count(split)
        self.batches_per_epoch = math.ceil(self.block_count / batch_size)

    def __call__(self, step):
        if type(step) is not int or step < 0:
            raise adapter_mod.AdapterError("step must be nonnegative")
        epoch, index = divmod(step, self.batches_per_epoch)
        expected = self.adapter.batch_indices(
            self.split, self.batch_size, step, self.seed)
        stream = self.adapter.iter_steps(
            self.split, self.batch_size, start_step=index, seed=self.seed + epoch)
        batch = next(stream)
        indices = [item[0] for item in batch]
        blocks = [item[1] for item in batch]
        if indices != expected:
            raise adapter_mod.AdapterError("batch order mismatch")
        return indices, blocks


def _collate(blocks, device):
    inputs = tuple(torch.tensor([row[key] for row in blocks], device=device)
                   for key in ("input_ids", "document_ids", "position_ids", "valid"))
    labels = {key: torch.tensor([row["labels"][key] for row in blocks], device=device)
              for key in (1, 2)}
    return inputs, labels


def _group(records, key):
    groups = {}
    for record in records:
        entity = groups.setdefault(record[key], {
            "content_labels": 0, "content_bytes": 0, "content_nll_sum": 0.0,
            "eos_labels": 0, "eos_nll_sum": 0.0,
            "control_labels": 0, "control_nll_sum": 0.0,
            "ordinary_ntp_labels": 0, "ordinary_ntp_nll_sum": 0.0,
        })
        nll = record["nll"]
        if record["kind"] == "content":
            entity["content_labels"] += 1
            entity["content_bytes"] += record["byte_length"]
            entity["content_nll_sum"] += nll
        elif record["kind"] == "eos":
            entity["eos_labels"] += 1
            entity["eos_nll_sum"] += nll
        else:
            entity["control_labels"] += 1
            entity["control_nll_sum"] += nll
        entity["ordinary_ntp_labels"] += 1
        entity["ordinary_ntp_nll_sum"] += nll
    for entity in groups.values():
        entity["content_bpb"] = (
            entity["content_nll_sum"] / (math.log(2) * entity["content_bytes"])
            if entity["content_bytes"] else None)
        entity["ordinary_ntp_mean_nll"] = (
            entity["ordinary_ntp_nll_sum"] / entity["ordinary_ntp_labels"]
            if entity["ordinary_ntp_labels"] else None)
    return groups


@torch.no_grad()
def evaluate_stream_targets(model, adapter, split, predict, *, batch_size, seed,
                           device, autocast_dtype=None):
    """Evaluate validation blocks in canonical order and bind per-target NLL."""
    if split not in TRAIN_SPLITS:
        raise adapter_mod.AdapterError("test targets are not exposed")
    model.eval()
    nlls = []
    context = (torch.autocast(device_type=torch.device(device).type,
                              dtype=autocast_dtype)
               if autocast_dtype is not None else contextlib.nullcontext())
    with context:
        for batch in adapter.iter_batches(split, batch_size, epoch=0, seed=seed,
                                          shuffle=False):
            blocks = [item[1] for item in batch]
            inputs, _ = _collate(blocks, device)
            logits = predict(model, inputs)
            if logits.ndim != 3 or logits.shape[:2] != (
                    len(blocks), adapter.identity.sequence_length):
                raise ValueError("stream evaluation logits shape mismatch")
            for row, block in enumerate(blocks):
                labels = torch.tensor(block["labels"][1], device=device)
                losses = F.cross_entropy(logits[row].float(), labels,
                                         ignore_index=-100, reduction="none")
                for position, label in enumerate(block["labels"][1]):
                    if label != -100:
                        value = float(losses[position])
                        if not math.isfinite(value) or value < 0:
                            raise ValueError("nonfinite stream target NLL")
                        nlls.append(value)
    expected = list(adapter.iter_targets(split))
    if len(expected) != len(nlls):
        raise ValueError("stream target count mismatch")
    records = []
    for target, nll in zip(expected, nlls):
        record = dict(target)
        record["nll"] = nll
        records.append(record)
    aggregate = adapter.aggregate_bpb(split, iter(records))
    aggregate["content_mean_nll"] = (
        aggregate["content_nll_sum"] / aggregate["content_labels"])
    aggregate["eos_mean_nll"] = (
        aggregate["eos_nll_sum"] / aggregate["eos_labels"]
        if aggregate["eos_labels"] else None)
    aggregate["ordinary_ntp_mean_nll"] = (
        aggregate["ordinary_ntp_nll_sum"] / aggregate["ordinary_ntp_labels"])
    identity_records = [{key: value for key, value in record.items() if key != "nll"}
                        for record in records]
    identity_ordered = json.dumps(identity_records, sort_keys=True,
                                  separators=(",", ":"), allow_nan=False).encode()
    nll_ordered = json.dumps(records, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()
    return {
        "split": split,
        "manifest_sha256": adapter.manifest_sha256,
        "target_count": len(records),
        "target_order_sha256": _sha(identity_ordered),
        "target_nll_sha256": _sha(nll_ordered),
        "aggregate": aggregate,
        "by_family": _group(records, "family_id"),
        "by_language": _group(records, "language"),
        "targets": records,
    }


def summary_from_evaluation(evaluation):
    aggregate = evaluation["aggregate"]
    mean = aggregate["ordinary_ntp_mean_nll"]
    return {
        "ntp_labels": aggregate["ordinary_ntp_labels"],
        "nll_sum": aggregate["ordinary_ntp_nll_sum"],
        "mean_nll": mean,
        "perplexity": math.exp(mean),
    }
