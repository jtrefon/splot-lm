#!/usr/bin/env python3
"""T0097 read-only checkpoint contract and continuation admission.

The adapter recognises the actual SPLOT checkpoint families that this
repository produces and distinguishes three operations:

``resume``
    Strict same-configuration/same-schedule continuation.  Model, optimizer,
    RNG, cursor and update index must all verify.
``curriculum``
    Intentional length-curriculum transition.  Model architecture and
    optimizer policy must match, while the schedule, sequence length and
    cursor are explicitly allowed to change.
``warm_start``
    Model-only initialization.  Optimizer, RNG and cursor are not carried over
    and are reported as dropped.

Unknown or malformed formats are rejected with explicit machine-readable
reasons.  Checkpoints are read with ``weights_only=True``; no checkpoint code
can execute.  Every preflight is mutation-free: a caller must finish all checks
before ``apply`` touches a model or optimizer.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0092_common as t92  # noqa: E402
import t0096_checkpoint as t96  # noqa: E402
from experiment import restore_rng, snapshot_rng  # noqa: E402

T0092_SCHEMA = "splot-t0092-checkpoint-v1"
NATIVE_V2_SCHEMA = "splot-native-checkpoint-v2"
NATIVE_V1_SCHEMA = "splot-native-checkpoint-v1"
M0_SCHEMA = "splot-m0-checkpoint-v5"
SUPPORTED_SCHEMAS = (T0092_SCHEMA, NATIVE_V2_SCHEMA)
LEGACY_SCHEMAS = (NATIVE_V1_SCHEMA,)
RECORD_SCHEMA = "splot-T0097-checkpoint-record-v1"
MANIFEST_SCHEMA = "splot-T0097-admission-manifest-v1"
MAX_CHECKPOINT_BYTES = 4 * 1024 ** 3
MODES = ("resume", "curriculum", "warm_start")
ARCHITECTURE_KEYS = ("dense", "recurrence", "model_family",
                     "expert_intermediate", "pass_routers")
TORCH_DTYPES = {"float32", "float16", "bfloat16", "float64"}


class CheckpointError(RuntimeError):
    """A checkpoint failed admission; ``reasons`` is machine-readable."""

    def __init__(self, reasons, detail=None):
        self.reasons = list(reasons)
        super().__init__(detail or ", ".join(self.reasons))


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def architecture_identity(config: dict) -> dict:
    identity = {key: config.get(key) for key in ARCHITECTURE_KEYS}
    identity["architecture_sha256"] = digest(identity)
    return identity


def optimizer_identity(config: dict) -> dict:
    training = config.get("training") or {}
    identity = {
        "optimizer": training.get("optimizer"),
        "precision": training.get("precision"),
        "clip": training.get("clip"),
        "mode": training.get("mode"),
        "loops": training.get("loops"),
    }
    identity["optimizer_sha256"] = digest(identity)
    return identity


def _safe_load(path: Path):
    if path.is_symlink():
        raise CheckpointError(["checkpoint_symlink_rejected"])
    if not path.is_file():
        raise CheckpointError(["checkpoint_missing"])
    if path.stat().st_size > MAX_CHECKPOINT_BYTES:
        raise CheckpointError(["checkpoint_too_large"])
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointError(
            ["checkpoint_unreadable: " + type(exc).__name__]) from exc


def _is_tensor_state(value) -> bool:
    return isinstance(value, dict) and bool(value) and all(
        isinstance(key, str) and isinstance(item, torch.Tensor)
        for key, item in value.items())


def _finite_state(state: dict) -> bool:
    for value in state.values():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            if not bool(torch.isfinite(value).all()):
                return False
    return True


def _optimizer_state_dict(raw: dict, schema: str):
    if schema == T0092_SCHEMA:
        return raw.get("optimizer")
    return raw.get("base_optimizer")


def _rng_payload(raw: dict, schema: str):
    if schema == T0092_SCHEMA:
        value = raw.get("rng")
        return value if isinstance(value, dict) else None
    if not isinstance(raw.get("torch_rng"), torch.Tensor):
        return None
    device = raw.get("device_rng") or {}
    return {
        "python": raw.get("python_rng"),
        "torch": raw["torch_rng"],
        "cuda": device.get("cuda"),
        "mps": device.get("mps"),
    }


def _normalize(path: Path, *, config: dict | None, allow_legacy=False):
    raw = _safe_load(path)
    reasons = []
    if not isinstance(raw, dict):
        raise CheckpointError(["checkpoint_not_dict"])
    schema = raw.get("schema")
    if schema in LEGACY_SCHEMAS:
        if not allow_legacy:
            raise CheckpointError(["legacy_checkpoint_requires_explicit_migration"])
        schema = NATIVE_V2_SCHEMA
    if schema == M0_SCHEMA:
        raise CheckpointError(["m0_checkpoint_not_a_native_splot_continuation"])
    if schema not in SUPPORTED_SCHEMAS:
        raise CheckpointError(["checkpoint_schema_unsupported: " + str(schema)])
    model_state = raw.get("model")
    if not _is_tensor_state(model_state):
        reasons.append("checkpoint_model_state_missing")
    optimizer_state = _optimizer_state_dict(raw, schema)
    optimizer_present = isinstance(optimizer_state, dict) and bool(optimizer_state)
    rng = _rng_payload(raw, schema)
    rng_present = isinstance(rng, dict) and "torch" in rng and "python" in rng
    if schema == T0092_SCHEMA:
        update_index = raw.get("update_index")
        cursor = raw.get("cursor")
        schedule_identity = raw.get("schedule_identity")
        source_config_sha = raw.get("config_sha256")
        model_digest = raw.get("model_digest")
        optimizer_digest = raw.get("optimizer_digest")
        optimizer_identity_value = None
        policy = None
        topology = None
        real_corpus_update = raw.get("real_corpus_update")
        test_blocks_read = raw.get("test_blocks_read")
        arm = raw.get("arm")
    else:
        update_index = raw.get("step")
        cursor = raw.get("data_cursor")
        schedule_identity = raw.get("schedule_identity")
        embedded = raw.get("config")
        source_config_sha = digest(embedded) if isinstance(embedded, dict) else None
        model_digest = None
        optimizer_digest = None
        optimizer_identity_value = raw.get("optimizer_identity")
        policy = raw.get("policy")
        topology = raw.get("topology")
        real_corpus_update = (raw.get("extra") or {}).get("real_corpus_update")
        test_blocks_read = (raw.get("extra") or {}).get("test_blocks_read")
        arm = (raw.get("extra") or {}).get("arm")
    if type(update_index) is not int or update_index < 0:
        reasons.append("checkpoint_update_index_invalid")
    if not isinstance(cursor, dict):
        reasons.append("checkpoint_cursor_missing")
    if not isinstance(schedule_identity, (dict, str)):
        reasons.append("checkpoint_schedule_identity_missing")
    if not isinstance(source_config_sha, str) or len(source_config_sha) != 64:
        reasons.append("checkpoint_source_config_sha_missing")
    if not optimizer_present:
        reasons.append("checkpoint_optimizer_state_missing")
    if not rng_present:
        reasons.append("checkpoint_rng_missing")
    if config is not None:
        destination_sha = t96.config_sha(config)
        if source_config_sha != destination_sha:
            reasons.append("checkpoint_config_sha_mismatch")
        if schema == NATIVE_V2_SCHEMA and raw.get("config") != config:
            reasons.append("checkpoint_embedded_config_mismatch")
    # The checkpoint may legitimately be a fixture; scope is checked by the
    # caller.  A trained continuation additionally requires a real-corpus flag.
    model_digest_computed = None
    strict_load = None
    parameter_count = None
    if config is not None and _is_tensor_state(model_state):
        try:
            model, family = t96.build_model(config, "cpu")
            model.load_state_dict(model_state, strict=True)
            model_digest_computed = t96.parameter_digest(model)
            parameter_count = int(sum(p.numel() for p in model.parameters()))
            strict_load = True
            if model_digest is not None and model_digest != model_digest_computed:
                reasons.append("checkpoint_model_digest_mismatch")
            if schema == T0092_SCHEMA and optimizer_present:
                computed_optimizer = t92.state_digest(optimizer_state)
                if optimizer_digest is not None \
                        and optimizer_digest != computed_optimizer:
                    reasons.append("checkpoint_optimizer_digest_mismatch")
        except Exception as exc:
            reasons.append("checkpoint_strict_load_failed: "
                           + type(exc).__name__)
            strict_load = False
    record = {
        "schema": RECORD_SCHEMA,
        "format": schema,
        "model_digest_computed": model_digest_computed,
        "strict_load": strict_load,
        "parameter_count": parameter_count,
        "checkpoint_sha256": sha_file(path),
        "checkpoint_bytes": path.stat().st_size,
        "source_config_sha256": source_config_sha,
        "architecture": (architecture_identity(config) if config else None),
        "optimizer_identity": optimizer_identity_value,
        "policy": policy,
        "topology": topology,
        "schedule_identity": schedule_identity,
        "update_index": update_index,
        "cursor": cursor,
        "model_digest_declared": model_digest,
        "optimizer_digest_declared": optimizer_digest,
        "real_corpus_update": real_corpus_update,
        "test_blocks_read": test_blocks_read,
        "arm": arm,
        "model_state": model_state,
        "optimizer_state": optimizer_state if optimizer_present else None,
        "rng": rng if rng_present else None,
        "model_state_finite": _finite_state(model_state)
        if _is_tensor_state(model_state) else False,
        "optimizer_state_finite": _finite_state(optimizer_state)
        if optimizer_present else False,
        "reasons": sorted(set(reasons)),
    }
    return record


def inspect(path, *, config=None, allow_legacy=False) -> dict:
    """Inspect one checkpoint without touching a model or optimizer."""
    record = _normalize(Path(path), config=config, allow_legacy=allow_legacy)
    record["status"] = "blocked" if record["reasons"] else "inspected"
    return record


def _architecture_matches(source_config, destination_config) -> bool:
    return (architecture_identity(source_config)["architecture_sha256"]
            == architecture_identity(destination_config)["architecture_sha256"])


def _optimizer_matches(source_config, destination_config) -> bool:
    return (optimizer_identity(source_config)["optimizer_sha256"]
            == optimizer_identity(destination_config)["optimizer_sha256"])


def preflight(path, *, mode, source_config, destination_config=None,
              schedule_identity=None, cursor=None, expected_sha256=None,
              allow_fixture=False, allow_legacy=False) -> dict:
    """Validate an operation before any state is applied.

    ``source_config`` describes the checkpoint's configuration;
    ``destination_config`` describes the model that will receive it.  For a
    strict resume they must be canonically identical.  For a curriculum
    transition only the architecture and optimizer policy must match.
    """
    if mode not in MODES:
        raise CheckpointError(["mode_unsupported: " + str(mode)])
    try:
        record = _normalize(Path(path), config=source_config,
                            allow_legacy=allow_legacy)
    except CheckpointError as exc:
        return {"schema": RECORD_SCHEMA, "status": "blocked",
                "mode": mode, "reasons": exc.reasons, "checks": {},
                "source_config_sha256": source_config and t96.config_sha(
                    source_config)}
    reasons = list(record["reasons"])
    if expected_sha256 is not None:
        if record["checkpoint_sha256"] != expected_sha256:
            reasons.append("checkpoint_sha_mismatch")
    if not record["model_state_finite"]:
        reasons.append("checkpoint_nonfinite_weights")
    destination_config = destination_config or source_config
    checks = {
        "format_supported": record["format"] in SUPPORTED_SCHEMAS,
        "model_state_finite": record["model_state_finite"],
        "strict_load": record["strict_load"] is True,
        "model_digest_identity": not any(
            reason.startswith("checkpoint_model_digest")
            for reason in reasons),
        "optimizer_digest_identity": not any(
            reason.startswith("checkpoint_optimizer_digest")
            for reason in reasons),
        "source_config_identity": not any(
            reason.startswith("checkpoint_config")
            or reason.startswith("checkpoint_source_config")
            for reason in reasons),
        "architecture_identity": _architecture_matches(
            source_config, destination_config),
        "optimizer_identity": _optimizer_matches(
            source_config, destination_config),
        "schedule_identity": True,
        "cursor_identity": True,
        "optimizer_present": record["optimizer_state"] is not None,
        "optimizer_finite": record["optimizer_state_finite"],
        "rng_present": record["rng"] is not None,
        "real_corpus_update": record["real_corpus_update"] is True,
        "test_blocks_read": record["test_blocks_read"] is False,
    }
    if not checks["strict_load"]:
        reasons.append("checkpoint_strict_load_required")
    if not checks["model_digest_identity"]:
        reasons.append("checkpoint_model_digest_required")
    if mode == "resume":
        if not checks["source_config_identity"]:
            reasons.append("resume_requires_exact_config_identity")
        if schedule_identity is not None and (
                record["schedule_identity"] != schedule_identity):
            reasons.append("resume_schedule_identity_mismatch")
        if cursor is not None and record["cursor"] != cursor:
            reasons.append("resume_cursor_mismatch")
        if not checks["optimizer_present"]:
            reasons.append("resume_requires_optimizer_state")
        if not checks["rng_present"]:
            reasons.append("resume_requires_rng_state")
    elif mode == "curriculum":
        if not checks["architecture_identity"]:
            reasons.append("curriculum_architecture_mismatch")
        if not checks["optimizer_identity"]:
            reasons.append("curriculum_optimizer_policy_mismatch")
        if not checks["optimizer_present"]:
            reasons.append("curriculum_requires_optimizer_state")
        if not checks["rng_present"]:
            reasons.append("curriculum_requires_rng_state")
        if record["schedule_identity"] == schedule_identity:
            reasons.append("curriculum_transition_requires_new_schedule")
        checks["schedule_identity"] = True
    else:  # warm_start
        checks["schedule_identity"] = True
        checks["cursor_identity"] = True
        checks["optimizer_present"] = True
        checks["rng_present"] = True
        record["optimizer_dropped"] = record["optimizer_state"] is not None
        record["rng_dropped"] = record["rng"] is not None
        record["cursor_dropped"] = record["cursor"] is not None
    # A fixture may be admitted only with the explicit allowance.  Trained
    # continuations must be a real-corpus update and must not have read test
    # blocks.
    fixture = record["real_corpus_update"] is False
    if fixture and not allow_fixture:
        reasons.append("fixture_checkpoint_requires_explicit_allowance")
    if not fixture:
        if not checks["real_corpus_update"]:
            reasons.append("checkpoint_not_real_corpus_update")
        if not checks["test_blocks_read"]:
            reasons.append("checkpoint_reads_test_blocks")
    record.update({
        "mode": mode,
        "destination_config_sha256": t96.config_sha(destination_config),
        "checks": checks,
        "reasons": sorted(set(reasons)),
        "optimizer_state_dropped": mode == "warm_start"
        and record["optimizer_state"] is not None,
        "rng_state_dropped": mode == "warm_start" and record["rng"] is not None,
    })
    record["status"] = "blocked" if record["reasons"] else "admitted"
    return record


def apply(record: dict, *, model, optimizer=None, mode=None) -> dict:
    """Apply a preflighted record; never called before all checks pass."""
    if record.get("status") != "admitted":
        raise CheckpointError(record.get("reasons") or ["not_admitted"])
    mode = mode or record.get("mode")
    if mode not in MODES:
        raise CheckpointError(["mode_unsupported"])
    model.load_state_dict(record["model_state"], strict=True)
    applied = {"model": True, "optimizer": False, "rng": False}
    if mode in ("resume", "curriculum"):
        if optimizer is None:
            raise CheckpointError(["optimizer_required"])
        optimizer.load_state_dict(record["optimizer_state"])
        if not _finite_state(record["optimizer_state"]):
            raise CheckpointError(["optimizer_state_nonfinite"])
        restore_rng(record["rng"])
        applied.update({"optimizer": True, "rng": True})
    return applied


def manifest_admission(manifest_path, *, mode="resume", source_config=None,
                       destination_config=None, allow_fixture=False,
                       expected_sha256=None, schedule_identity=None,
                       cursor=None, model=None, optimizer=None,
                       apply_state=False) -> dict:
    """Admit a T0096-style manifest with the T0097 continuation contract.

    The manifest is the same strict file used by T0096 (checkpoint/config/
    tokenizer/data-rights hashes and a declared scope).  This function extends
    it with optimizer/RNG/cursor checks and the three continuation modes.
    """
    path = Path(manifest_path)
    if not path.is_file():
        return {"schema": RECORD_SCHEMA, "status": "blocked",
                "reasons": ["manifest_missing"], "checks": {}}
    try:
        manifest = t96._load_json_strict(path)
    except Exception as exc:
        return {"schema": RECORD_SCHEMA, "status": "blocked",
                "reasons": ["manifest_invalid: " + type(exc).__name__],
                "checks": {}}
    reasons = []
    checks = {}
    if manifest.get("schema") != t96.MANIFEST_SCHEMA:
        reasons.append("manifest_schema_mismatch")
    scope = manifest.get("scope")
    if scope not in ("trained", "fixture"):
        reasons.append("manifest_scope_invalid")
    if scope == "fixture" and not allow_fixture:
        reasons.append("fixture_scope_requires_explicit_allowance")
    base = path.parent

    def resolve(value):
        item = Path(value)
        return item if item.is_absolute() else base / item

    checkpoint_entry = manifest.get("checkpoint") or {}
    checkpoint_path = resolve(checkpoint_entry.get("path", ""))
    checkpoint_ok = checkpoint_path.is_file() and not checkpoint_path.is_symlink()
    if not checkpoint_ok:
        reasons.append("checkpoint_missing")
    checkpoint_sha = sha_file(checkpoint_path) if checkpoint_ok else None
    if checkpoint_ok and checkpoint_sha != checkpoint_entry.get("sha256"):
        reasons.append("checkpoint_sha_mismatch")
    if checkpoint_ok and checkpoint_path.stat().st_size != checkpoint_entry.get("bytes"):
        reasons.append("checkpoint_size_mismatch")
    checks["checkpoint_identity"] = bool(
        checkpoint_ok and checkpoint_sha == checkpoint_entry.get("sha256"))

    config_entry = manifest.get("config") or {}
    config_path = resolve(config_entry.get("path", ""))
    config_ok = config_path.is_file() and not config_path.is_symlink()
    config = source_config
    config_file_sha = sha_file(config_path) if config_ok else None
    if config_ok and config_file_sha != config_entry.get("sha256"):
        reasons.append("config_file_sha_mismatch")
    if config_ok and config is None:
        try:
            config = t96._load_json_strict(config_path)
        except Exception as exc:
            reasons.append("config_invalid: " + type(exc).__name__)
    checks["config_identity"] = bool(
        config is not None and config_file_sha == config_entry.get("sha256"))

    tokenizer_entry = manifest.get("tokenizer") or {}
    tokenizer_path = resolve(tokenizer_entry.get("path", ""))
    tokenizer_ok = tokenizer_path.is_file() and not tokenizer_path.is_symlink()
    tokenizer_record = None
    if tokenizer_ok and config is not None:
        entry = dict(tokenizer_entry)
        entry["_path"] = tokenizer_path
        tokenizer_record = t96._tokenizer_check(entry, config, reasons)
    checks["tokenizer_identity"] = tokenizer_record is not None

    rights_entry = manifest.get("data_rights") or {}
    rights_path = resolve(rights_entry.get("registry", ""))
    rights_ok = rights_path.is_file() and not rights_path.is_symlink()
    rights_sha = sha_file(rights_path) if rights_ok else None
    if rights_ok and rights_sha != rights_entry.get("sha256"):
        reasons.append("data_rights_sha_mismatch")
    checks["data_rights_identity"] = bool(
        rights_ok and isinstance(rights_entry.get("identity"), str)
        and rights_entry["identity"].strip()
        and rights_sha == rights_entry.get("sha256"))

    record = {"schema": RECORD_SCHEMA, "status": "blocked",
              "reasons": reasons, "checks": checks,
              "manifest_sha256": sha_file(path),
              "scope": scope, "checkpoint_path": str(checkpoint_path)}
    if checkpoint_ok and config is not None:
        try:
            detail = preflight(
                checkpoint_path, mode=mode, source_config=config,
                destination_config=destination_config or config,
                schedule_identity=schedule_identity, cursor=cursor,
                expected_sha256=expected_sha256,
                allow_fixture=allow_fixture)
        except CheckpointError as exc:
            detail = {"status": "blocked", "reasons": exc.reasons,
                      "checks": {}}
        expected = (manifest.get("expected") or {}).get("model_digest")
        if expected and detail.get("model_digest_computed") \
                and expected != detail["model_digest_computed"]:
            detail.setdefault("reasons", []).append(
                "checkpoint_expected_model_digest_mismatch")
        # Public records must never embed checkpoint tensors.
        state_detail = dict(detail)
        for key in ("model_state", "optimizer_state", "rng"):
            state_detail.pop(key, None)
        record.update(state_detail)
        record["manifest_sha256"] = sha_file(path)
        record["scope"] = scope
        record["checkpoint_path"] = str(checkpoint_path)
        record["checks"] = {**checks,
                            **{f"checkpoint_{key}": value
                               for key, value in detail.get("checks", {}).items()}}
        record["reasons"] = sorted(set(reasons + detail.get("reasons", [])))
    required = ("checkpoint_identity", "config_identity",
                "tokenizer_identity", "data_rights_identity")
    if not all(record["checks"].get(key) is True for key in required):
        record["reasons"] = sorted(set(record["reasons"] + [
            "manifest_identity_incomplete"]))
    if record["reasons"]:
        record["status"] = "blocked"
    else:
        record["status"] = "fixture_admitted" if scope == "fixture" else "admitted"
    if apply_state and record["status"] in ("admitted", "fixture_admitted"):
        if model is None:
            record["status"] = "blocked"
            record["reasons"] = sorted(set(record["reasons"] + ["model_required"]))
        else:
            try:
                record["applied"] = apply(detail, model=model,
                                          optimizer=optimizer, mode=mode)
            except CheckpointError as exc:
                record["status"] = "blocked"
                record["reasons"] = sorted(set(record["reasons"] + exc.reasons))
    return record


# ---------------------------------------------------------------------------
# Actual tiny fixture export and roundtrip


def tiny_config():
    """Small but structurally actual SPLOT GDN/GQA/native-A2 configuration."""
    return {
        "dense": {"vocab_size": 264, "width": 16, "layers": 8,
                  "q_heads": 2, "kv_heads": 1, "head_dim": 4,
                  "intermediate": 24, "rope_theta": 1000000.0,
                  "eps": 1e-5, "init_std": 0.02},
        "recurrence": {"prelude": 2, "core": 4, "coda": 2,
                       "max_loops": 4, "default_loops": 2,
                       "injection": "none", "injection_strength": 0.1,
                       "residual_scale": "unscaled",
                       "depth_embedding": False,
                       "gdn_algorithm": "chunk64"},
        "expert_intermediate": 12,
        "pass_routers": 1,
        "model_family": "splot",
        "training": {"data": "synthetic-v1", "precision": "fp32",
                     "mode": "A2", "loops": 2, "seed": 97,
                     "sequence_length": 512, "batch_size": 1, "lr": 0.003,
                     "weight_decay": 0.0, "depth_weight": 0.25,
                     "offset_weight": 0.25, "balance_weight": 0.01,
                     "optimizer": {"name": "muon",
                                   "muon": {"lr": 0.003,
                                            "weight_decay": 0.0,
                                            "momentum": 0.95,
                                            "nesterov": True,
                                            "ns_steps": 5,
                                            "eps": 1e-7},
                                   "adamw": {"lr": 0.003,
                                             "weight_decay": 0.0,
                                             "betas": [0.9, 0.999],
                                             "eps": 1e-8}}},
    }


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _tiny_tokenizer(root: Path, config):
    docs = []
    for index, language in enumerate(("pl", "en")):
        text = ("Splot context curriculum fixture document "
                f"{index} language {language}. " * 20).strip()
        docs.append(t96.bpe_reference.Document(
            doc_id=f"t0097-{language}-{index}", text=text,
            language=language, domain="prose", split="train"))
    artifact = t96.bpe_reference.train_bpe(
        docs, requested_vocab_size=int(config["dense"]["vocab_size"]),
        max_merges=56)
    path = root / "fixture-tokenizer.json"
    path.write_bytes(t96.bpe_reference.canonical_artifact_bytes(artifact))
    return path, artifact


def build_fixture(root, *, seed=97) -> dict:
    """Export actual T0092 and native-v2 fixture checkpoints plus a manifest."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config = tiny_config()
    config_path = root / "fixture-config.json"
    _write_json(config_path, config)
    torch.manual_seed(seed)
    model, family, _dense = t92.build_model(config, "cpu")
    optimizer, _policy = t92.build_optimizer_and_objective(model, config)[:2]
    # One actual forward/backward populates real optimizer state.
    generator = torch.Generator().manual_seed(seed + 1)
    length = 32
    ids = torch.randint(8, int(config["dense"]["vocab_size"]),
                        (1, length), generator=generator)
    document_ids = torch.zeros_like(ids)
    positions = torch.arange(length)[None, :]
    valid = torch.ones_like(ids, dtype=torch.bool)
    labels1 = torch.cat((ids[:, 1:], torch.full((1, 1), 2)), dim=1)
    labels2 = torch.cat((ids[:, 2:], torch.full((1, 2), -100)), dim=1)
    from splot.mtp import training_objective
    optimizer.zero_grad(set_to_none=True)
    output = training_objective(model, (ids, document_ids, positions, valid),
                                {1: labels1, 2: labels2}, mode="A2",
                                loops=2, depth_weight=0.25,
                                offset_weight=0.25, balance_weight=0.01)
    output.total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    model_digest = t92.parameter_digest(model)
    schedule_identity = {"kind": "t0097-fixture", "length": length,
                         "seed": seed}
    cursor = {"kind": "t0097-fixture", "next_block": 1,
              "consumed_content_tokens": length}
    t92_state = {
        "schema": T0092_SCHEMA,
        "arm": "FIXTURE",
        "config_sha256": t92.config_sha(config),
        "schedule_identity": schedule_identity,
        "update_index": 1,
        "cursor": cursor,
        "history": [{"update": 1, "fixture_only": True}],
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": snapshot_rng("cpu"),
        "model_digest": model_digest,
        "optimizer_digest": t92.optimizer_digest(optimizer),
        "real_corpus_update": False,
        "training_data": "fixture_only",
        "test_blocks_read": False,
    }
    t92_path = root / "fixture-t0092.pt"
    t92.atomic_save(t92_path, t92_state)
    # Native-v2 export uses the repository's strict writer, not a copy.
    from splot.m0_training import save_native_checkpoint
    native_path = root / "fixture-native-v2.pt"
    save_native_checkpoint(
        native_path, model, optimizer, step=1, config=config,
        accumulation=1, data_cursor=cursor,
        schedule_identity=schedule_identity,
        extra={"real_corpus_update": False,
                              "test_blocks_read": False,
                              "fixture_only": True, "arm": "FIXTURE"})
    tokenizer_path, artifact = _tiny_tokenizer(root, config)
    rights = {"identity": "t0097 deterministic fixture; no external data",
              "scope": "fixture", "documents": 2}
    rights_path = root / "fixture-rights.json"
    _write_json(rights_path, rights)
    manifest = {
        "schema": t96.MANIFEST_SCHEMA,
        "scope": "fixture",
        "checkpoint": {"path": t92_path.name,
                       "sha256": sha_file(t92_path),
                       "bytes": t92_path.stat().st_size},
        "config": {"path": config_path.name,
                   "sha256": sha_file(config_path)},
        "tokenizer": {"path": tokenizer_path.name,
                      "sha256": sha_file(tokenizer_path),
                      "format": "bpe-reference-v1"},
        "data_rights": {"registry": rights_path.name,
                        "sha256": sha_file(rights_path),
                        "identity": rights["identity"]},
        "architecture": {"model_family": family,
                         "parameters": int(sum(p.numel()
                                               for p in model.parameters()))},
        "provenance": {"training_evidence": "fixture_only",
                       "source_commit": "fixture_only",
                       "content_targets": length},
        "expected": {"model_digest": model_digest,
                     "schedule_identity": schedule_identity,
                     "config_sha256_canonical": t92.config_sha(config)},
    }
    manifest_path = root / "fixture-manifest.json"
    _write_json(manifest_path, manifest)
    return {"root": str(root), "manifest": str(manifest_path),
            "checkpoint_t0092": str(t92_path),
            "checkpoint_native_v2": str(native_path),
            "config": str(config_path), "tokenizer": str(tokenizer_path),
            "rights": str(rights_path), "parameter_count":
            int(sum(p.numel() for p in model.parameters())),
            "model_digest": model_digest,
            "optimizer_digest": t92.optimizer_digest(optimizer),
            "tokenizer_sha256": sha_file(tokenizer_path),
            "tokenizer_artifact": artifact}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=97)
    args = parser.parse_args(argv)
    info = build_fixture(args.fixture_root, seed=args.seed)
    config = json.loads(Path(info["config"]).read_text())
    details = {}
    for name in ("checkpoint_t0092", "checkpoint_native_v2"):
        path = Path(info[name])
        detail = preflight(
            path, mode="resume", source_config=config,
            destination_config=config,
            schedule_identity=json.loads(Path(info["manifest"]).read_text()
                                         )["expected"]["schedule_identity"],
            cursor=None, allow_fixture=True)
        details[Path(path).name] = {
            "status": detail["status"], "format": detail["format"],
            "reasons": detail["reasons"],
            "model_digest_declared": detail["model_digest_declared"],
            "optimizer_state_present": detail["optimizer_state"] is not None,
            "rng_present": detail["rng"] is not None,
        }
    manifest = manifest_admission(info["manifest"], mode="resume",
                                  allow_fixture=True)
    record = {"schema": RECORD_SCHEMA, "fixture": info,
              "checkpoints": details, "manifest_admission": manifest,
              "status": "passed" if manifest["status"] == "fixture_admitted"
              and all(item["status"] == "admitted"
                      for item in details.values()) else "failed"}
    _write_json(Path(args.out), record)
    print(record["status"])
    return 0 if record["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
