"""Explicit opt-in real-stream gate for splot-pilot-stream-v1.

The synthetic fixture stays guarded by exact source-registry identity. Real
corpora require an external provenance record whose corpus, archive, rights,
counts and tokenizer fields reconcile with the frozen manifest before any model
sees a batch. Validation accounting is incremental: no per-target NLL list is
retained, only running sums and a streamed order digest.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import pilot_stream as stream
import pilot_stream_training as adapter_mod

PROVENANCE_SCHEMA = "splot-T0044-provenance-v1"
PROVENANCE_SCHEMA_V2 = "splot-T0046-provenance-v1"
SUPPORTED_SCHEMAS = (PROVENANCE_SCHEMA, PROVENANCE_SCHEMA_V2)
TRUSTED_EVIDENCE_HOSTS = ("clip.ipipan.waw.pl", "kdp.ipipan.waw.pl")
TRAIN_SPLITS = ("train", "validation")
MAX_PROVENANCE_BYTES = 256 * 1024
ORACLE_TOLERANCE = 1e-5
ORACLE_CONTEXTS = 8


class RealStreamError(ValueError):
    """Raised when a real-stream provenance or accounting invariant fails."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _require(condition, message):
    if not condition:
        raise RealStreamError(message)


def _load_provenance(path):
    path = Path(path)
    _require(path.is_file() and not path.is_symlink(), "provenance must be a regular file")
    data = path.read_bytes()
    _require(0 < len(data) <= MAX_PROVENANCE_BYTES, "provenance size is invalid")
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RealStreamError("provenance is not canonical JSON") from exc
    _require(isinstance(value, dict), "provenance must be an object")
    return value, _sha(data), len(data)


def _host(url):
    from urllib.parse import urlparse
    return (urlparse(url).hostname or "").lower()


def verify_provenance(path, expected_sha256, loaded, binding):
    """Reconcile an external provenance record with the frozen stream manifest."""
    _require(isinstance(expected_sha256, str) and len(expected_sha256) == 64
             and all(c in "0123456789abcdef" for c in expected_sha256),
             "provenance SHA-256 must be 64 lowercase hex characters")
    record, sha, size = _load_provenance(path)
    _require(sha == expected_sha256, "provenance SHA-256 does not match the pinned value")
    schema = record.get("schema")
    _require(schema in SUPPORTED_SCHEMAS, "provenance schema is not supported")
    _require(record.get("manifest_sha256") == loaded["manifest_sha256"],
             "provenance manifest does not match the dataset manifest")

    corpus = record.get("corpus")
    _require(isinstance(corpus, dict), "provenance corpus block is missing")
    for key in ("corpus_id", "provider_url", "title"):
        _require(isinstance(corpus.get(key), str) and corpus[key], f"corpus.{key} is missing")
    _require(_host(corpus["provider_url"]) in TRUSTED_EVIDENCE_HOSTS,
             "corpus provider is not the reviewed official host")
    _require(corpus.get("language") == "pl", "corpus language must be pl")
    _require(corpus.get("domain") == "parliamentary", "corpus domain must be parliamentary")

    rights = record.get("rights")
    _require(isinstance(rights, dict), "provenance rights block is missing")
    _require(rights.get("text") == "public-domain", "parliamentary text must be public domain")
    annotation = rights.get("annotations")
    normalized = annotation.upper().replace(" ", "") if isinstance(annotation, str) else ""
    _require(normalized.startswith("CC-BY")
             and not any(token in normalized for token in ("NC", "ND", "SA")),
             "annotation licence must be CC BY without NC/ND/SA")
    for key in ("evidence_url", "attribution", "basis"):
        _require(isinstance(rights.get(key), str) and rights[key], f"rights.{key} is missing")
    _require(_host(rights["evidence_url"]) in TRUSTED_EVIDENCE_HOSTS,
             "rights evidence is not on the reviewed official host")
    _require(isinstance(rights.get("exclusions"), list), "rights exclusions must be a list")

    archive = record.get("archive")
    _require(isinstance(archive, dict), "provenance archive block is missing")
    import re as _re
    _require(isinstance(archive.get("sha256"), str)
             and _re.fullmatch(r"[0-9a-f]{64}", archive["sha256"]) is not None,
             "archive SHA-256 is invalid")
    _require(type(archive.get("bytes")) is int and archive["bytes"] > 0,
             "archive byte count is invalid")
    archive_cap = 2 * 1024 * 1024 * 1024 if schema == PROVENANCE_SCHEMA_V2 else 128 * 1024 * 1024
    _require(archive["bytes"] <= archive_cap, "archive exceeds the schema byte cap")
    archive_url = archive.get("url", "")
    _require(archive_url.startswith("https://")
             and _host(archive_url) in TRUSTED_EVIDENCE_HOSTS,
             "archive URL must be HTTPS on the reviewed official host")

    extraction = record.get("extraction")
    _require(isinstance(extraction, dict), "provenance extraction block is missing")
    _require(isinstance(extraction.get("version"), str) and extraction["version"],
             "extraction version is missing")
    _require(extraction.get("utterance_only") is True,
             "extraction must be marked utterance-only")
    _require(extraction.get("raw_text_included") is False,
             "provenance must state that raw text is excluded")

    tokenizer = record.get("tokenizer")
    _require(isinstance(tokenizer, dict), "provenance tokenizer block is missing")
    _require(binding is not None and binding["matches_dataset"],
             "tokenizer artifact is not bound to the dataset")
    _require(tokenizer.get("artifact_sha256") == binding["artifact_sha256"],
             "provenance tokenizer artifact SHA does not match")
    _require(tokenizer.get("table_sha256") == binding["table_sha256"],
             "provenance tokenizer table SHA does not match")
    _require(tokenizer.get("vocab_size") == loaded["vocab_size"],
             "provenance vocabulary does not match the dataset")

    counts = record.get("counts")
    _require(isinstance(counts, dict), "provenance counts block is missing")
    actual = loaded["counts"]["by_split"]
    for split in stream.SPLIT_ORDER:
        _require(isinstance(counts.get(split), dict), f"provenance counts.{split} is missing")
        for field in ("blocks", "content_tokens"):
            _require(counts[split].get(field) == actual[split][field],
                     f"provenance counts.{split}.{field} does not match the manifest")

    splits = record.get("splits")
    _require(isinstance(splits, dict), "provenance split assignment is missing")
    family_split = {}
    for source in loaded["sources"]:
        family = source["family_id"]
        _require(family_split.setdefault(family, source["split"]) == source["split"],
                 "a source family crosses splits")
        _require(splits.get(family) == source["split"],
                 "provenance split assignment does not match the manifest")
    evidence_sha = rights.get("evidence_sha256")
    evidence_bytes = rights.get("evidence_bytes")
    if schema == PROVENANCE_SCHEMA_V2:
        for source in loaded["sources"]:
            _require(source["revision"] == f"archive-sha256:{archive['sha256']}",
                     "source revision does not pin the provenance archive")
            _require(_host(source["source_url"]) in TRUSTED_EVIDENCE_HOSTS,
                     "source URL is not on the reviewed official host")
        _require(isinstance(evidence_sha, str)
                 and _re.fullmatch(r"[0-9a-f]{64}", evidence_sha) is not None,
                 "rights evidence SHA-256 is missing or invalid")
        _require(type(evidence_bytes) is int and 0 < evidence_bytes <= 1024 * 1024,
                 "rights evidence byte count is missing or invalid")
    _require(record.get("test_used_for_training") is False,
             "provenance must exclude the held-out test split from training")
    _require(record.get("corpus_id") == corpus["corpus_id"],
             "provenance corpus ID is inconsistent")

    return {
        "schema": schema,
        "sha256": sha,
        "bytes": size,
        "corpus_id": corpus["corpus_id"],
        "provider_url": corpus["provider_url"],
        "archive_sha256": archive["sha256"],
        "archive_bytes": archive["bytes"],
        "extraction_version": extraction["version"],
        "rights_text": rights["text"],
        "rights_annotations": annotation,
        "rights_evidence_url": rights["evidence_url"],
        "attribution": rights["attribution"],
        "exclusions": list(rights["exclusions"]),
        "families": len(family_split),
        "verified": True,
    }


def verify_fixture(loaded):
    """Prove that a synthetic dataset is exactly the canonical CLI fixture."""
    from synthetic_stream_cli import make_spec

    spec = make_spec()
    expected = {
        source.source_id: (
            source.family_id, source.split, source.language, source.source_url,
            source.revision, source.rights_evidence_url,
            _sha(source.raw), _sha(source.content))
        for source in spec.sources
    }
    got = {
        source["source_id"]: (
            source["family_id"], source["split"], source["language"],
            source["source_url"], source["revision"],
            source["rights_evidence_url"], source["raw_sha256"],
            source["content_sha256"])
        for source in loaded["sources"]
    }
    _require(got == expected, "dataset is not the canonical synthetic fixture")
    _require(loaded["sequence_length"] == spec.sequence_length,
             "fixture sequence length does not match")
    _require(loaded["vocab_size"] == spec.vocab_size,
             "fixture vocabulary does not match")
    return {
        "verified": True,
        "fixture_sources": len(got),
        "source_registry_sha256": loaded["source_registry_sha256"],
        "sequence_length": loaded["sequence_length"],
        "vocab_size": loaded["vocab_size"],
    }


class RealBatchLoader:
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
        batch = next(self.adapter.iter_steps(
            self.split, self.batch_size, start_step=index,
            seed=self.seed + epoch))
        indices = [item[0] for item in batch]
        blocks = [item[1] for item in batch]
        if indices != expected:
            raise adapter_mod.AdapterError("batch order mismatch")
        return indices, blocks


def _collate(blocks, device):
    inputs = tuple(torch.tensor([row[key] for row in blocks], device=device)
                   for key in ("input_ids", "document_ids", "position_ids", "valid"))
    labels = {key: torch.tensor([row["labels"][key] for row in blocks],
                                device=device) for key in (1, 2)}
    return inputs, labels


def _empty_group():
    return {"content_labels": 0, "content_bytes": 0, "content_nll_sum": 0.0,
            "eos_labels": 0, "eos_nll_sum": 0.0,
            "control_labels": 0, "control_nll_sum": 0.0,
            "ordinary_ntp_labels": 0, "ordinary_ntp_nll_sum": 0.0}


def _add(group, kind, nll, byte_length):
    if kind == "content":
        group["content_labels"] += 1
        group["content_bytes"] += byte_length
        group["content_nll_sum"] += nll
    elif kind == "eos":
        group["eos_labels"] += 1
        group["eos_nll_sum"] += nll
    else:
        group["control_labels"] += 1
        group["control_nll_sum"] += nll
    group["ordinary_ntp_labels"] += 1
    group["ordinary_ntp_nll_sum"] += nll


def _finish(groups):
    for entity in groups.values():
        entity["content_bpb"] = (
            entity["content_nll_sum"] / (math.log(2) * entity["content_bytes"])
            if entity["content_bytes"] else None)
        entity["ordinary_ntp_mean_nll"] = (
            entity["ordinary_ntp_nll_sum"] / entity["ordinary_ntp_labels"]
            if entity["ordinary_ntp_labels"] else None)
    return groups


@torch.no_grad()
def evaluate_bounded(model, adapter, split, predict, *, batch_size, seed,
                     device, autocast_dtype=None):
    """Canonical-order validation with bounded memory and an independent oracle."""
    if split not in TRAIN_SPLITS:
        raise adapter_mod.AdapterError("test targets are not exposed")
    model.eval()
    total = _empty_group()
    by_family, by_language = {}, {}
    order_hasher = hashlib.sha256()
    targets = 0
    oracle_checked = 0
    oracle_max = 0.0
    oracle_context = iter(adapter.iter_targets(split))
    block_cursor = 0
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
                block_index = block_cursor
                block_cursor += 1
                labels = torch.tensor(block["labels"][1], device=device)
                losses = F.cross_entropy(logits[row].float(), labels,
                                         ignore_index=-100, reduction="none")
                for position, label in enumerate(block["labels"][1]):
                    if label == -100:
                        continue
                    target = next(oracle_context, None)
                    if target is None:
                        raise ValueError("stream target stream ended early")
                    if (target["block_index"] != block_index
                            or target["position"] != position
                            or target["target_token_id"] != block["input_ids"][position + 1]):
                        raise ValueError("stream target order or token does not match batches")
                    value = float(losses[position])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("nonfinite stream target NLL")
                    kind = target["kind"]
                    _add(total, kind, value, target["byte_length"])
                    _add(by_family.setdefault(target["family_id"], _empty_group()),
                         kind, value, target["byte_length"])
                    _add(by_language.setdefault(target["language"], _empty_group()),
                         kind, value, target["byte_length"])
                    order_hasher.update(json.dumps(
                        {key: item for key, item in target.items() if key != "nll"},
                        sort_keys=True, separators=(",", ":"),
                        allow_nan=False).encode())
                    targets += 1
                    if oracle_checked < ORACLE_CONTEXTS and (targets - 1) % 1024 == 0:
                        reference = (logits[row, position].detach().float().cpu()
                                     .double().log_softmax(-1)[label])
                        manual = -float(reference)
                        error = abs(manual - value)
                        oracle_max = max(oracle_max, error)
                        oracle_checked += 1
    if next(oracle_context, None) is not None:
        raise ValueError("stream target stream has trailing records")
    _require(targets > 0, "validation produced no targets")
    _finish(by_family)
    _finish(by_language)
    _finish({"_": total})
    aggregate = {key: total[key] for key in (
        "content_labels", "content_bytes", "content_nll_sum", "content_bpb",
        "eos_labels", "eos_nll_sum", "control_labels", "control_nll_sum",
        "ordinary_ntp_labels", "ordinary_ntp_nll_sum",
        "ordinary_ntp_mean_nll")}
    return {
        "split": split,
        "manifest_sha256": adapter.manifest_sha256,
        "target_count": targets,
        "target_order_sha256": order_hasher.hexdigest(),
        "aggregate": aggregate,
        "by_family": by_family,
        "by_language": by_language,
        "per_target_nll_retained": False,
        "oracle": {"checked": oracle_checked, "max_abs_error": oracle_max,
                   "tolerance": ORACLE_TOLERANCE,
                   "passed": oracle_checked > 0 and oracle_max <= ORACLE_TOLERANCE},
    }


def summary_from_bounded(evaluation):
    aggregate = evaluation["aggregate"]
    mean = aggregate["ordinary_ntp_mean_nll"]
    return {
        "ntp_labels": aggregate["ordinary_ntp_labels"],
        "nll_sum": aggregate["ordinary_ntp_nll_sum"],
        "mean_nll": mean,
        "perplexity": math.exp(mean),
    }
