#!/usr/bin/env python3
"""T0096 reusable trained-checkpoint admission harness.

The harness admits a local checkpoint only when its bytes, architecture,
config, tokenizer and declared data-rights identity all verify.  Malformed,
tampered or provenance-free checkpoints are rejected with an explicit reason;
nothing is silently substituted.  Checkpoints are read with
``torch.load(weights_only=True)`` so a checkpoint cannot execute code.

The same module builds a tiny deterministic fixture (fixture scope only) so the
admission and evaluation paths can be exercised without a trained model.  A
fixture admission is never a learned result and can never be accepted by the
learned evaluation gate.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import bpe_reference  # noqa: E402
from splot import DenseConfig, DenseLM, RecurrentConfig, SPLOTLM  # noqa: E402

MANIFEST_SCHEMA = "splot-T0096-admission-manifest-v1"
RECORD_SCHEMA = "splot-T0096-admission-record-v1"
CHECKPOINT_SCHEMA = "splot-t0092-checkpoint-v1"
FIXTURE_CONFIG = "configs/experiments/splot-smoke-synthetic-fp32-chunk64.json"
FIXTURE_SCHEDULE = "t0096-fixture-only"
TOKENIZER_FORMATS = ("bpe-reference-v1", "hf-tokenizers-json")
SCOPES = ("trained", "fixture")
MAX_CHECKPOINT_BYTES = 4 * 1024 ** 3
MAX_CONFIG_BYTES = 4 * 1024 ** 2
MAX_TOKENIZER_BYTES = 16 * 1024 ** 2
MAX_RIGHTS_BYTES = 4 * 1024 ** 2
TOKENIZER_PROBE = "SPLOT retention probe: Zażółć gęślą jaźń."


class AdmissionError(RuntimeError):
    """A checkpoint could not be admitted; ``reasons`` is machine-readable."""

    def __init__(self, reasons, detail=None):
        self.reasons = list(reasons)
        super().__init__(detail or ", ".join(self.reasons))


def sha_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def config_sha(config) -> str:
    return hashlib.sha256(canonical(config)).hexdigest()


def parameter_digest(model) -> str:
    """Exact T0092 parameter digest (named parameters, dtype and bytes)."""
    hasher = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        value = parameter.detach().cpu().contiguous()
        hasher.update(name.encode("utf-8"))
        hasher.update(str(tuple(value.shape)).encode("ascii"))
        hasher.update(str(value.dtype).encode("ascii"))
        hasher.update(value.numpy().tobytes())
    return hasher.hexdigest()


def build_model(config, device="cpu"):
    dense = DenseConfig(**config["dense"])
    family = config.get("model_family", "splot")
    if family == "dense-ntp":
        model = DenseLM(dense)
    elif family == "splot":
        recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
        model = SPLOTLM(recurrence,
                        expert_intermediate=config.get("expert_intermediate"),
                        pass_routers=config.get("pass_routers", 1))
    else:
        raise AdmissionError(["unsupported_model_family: " + str(family)])
    return model.to(device), family


def _record(status, reasons=(), checks=None, **extra):
    payload = {"schema": RECORD_SCHEMA, "status": status,
               "reasons": list(reasons), "checks": checks or {}}
    payload.update(extra)
    return payload


def _safe_file(path: Path, limit: int, label: str, reasons):
    if path.is_symlink():
        reasons.append(f"{label}_symlink_rejected")
        return False
    if not path.is_file():
        reasons.append(f"{label}_missing")
        return False
    size = path.stat().st_size
    if size > limit:
        reasons.append(f"{label}_too_large")
        return False
    return True


def _resolve(base: Path, value) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path)


def _load_json_strict(path: Path):
    def reject(value):
        raise ValueError("nonfinite_json_constant: " + value)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate_json_key: " + key)
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"),
                      parse_constant=reject, object_pairs_hook=unique)


def _tokenizer_check(entry, config, reasons):
    path = entry.get("_path")
    fmt = entry.get("format")
    expected_sha = entry.get("sha256")
    if fmt not in TOKENIZER_FORMATS:
        reasons.append("tokenizer_format_unsupported")
        return None
    actual_sha = sha_file(path)
    if actual_sha != expected_sha:
        reasons.append("tokenizer_sha_mismatch")
        return None
    raw = path.read_bytes()
    if fmt == "bpe-reference-v1":
        try:
            artifact = json.loads(raw.decode("utf-8"))
            bpe_reference.validate_artifact(artifact)
            ids = bpe_reference.encode(TOKENIZER_PROBE, artifact)
            decoded = bpe_reference.decode(ids, artifact)
        except Exception as exc:
            reasons.append("tokenizer_invalid: " + type(exc).__name__)
            return None
        if decoded != TOKENIZER_PROBE:
            reasons.append("tokenizer_roundtrip_failed")
            return None
        actual_vocab = artifact["actual_vocab_size"]
    else:
        try:
            import production_tokenizer  # noqa: E402
        except Exception as exc:
            reasons.append("tokenizer_backend_unavailable: " + type(exc).__name__)
            return None
        try:
            artifact = production_tokenizer.load_artifact(raw, expected_sha)
            session = production_tokenizer.TokenizerSession(artifact)
            ids = session.encode(TOKENIZER_PROBE)
            decoded = session._tokenizer.decode(ids, skip_special_tokens=False)
            actual_vocab = artifact["config"]["actual_vocab_size"]
        except Exception as exc:
            reasons.append("tokenizer_invalid: " + type(exc).__name__)
            return None
        if decoded != TOKENIZER_PROBE:
            reasons.append("tokenizer_roundtrip_failed")
            return None
    expected_vocab = int(config["dense"]["vocab_size"])
    if int(actual_vocab) != expected_vocab:
        reasons.append("tokenizer_vocab_mismatch")
        return None
    return {"format": fmt, "sha256": actual_sha,
            "actual_vocab_size": int(actual_vocab),
            "probe_tokens": len(ids), "roundtrip": True}


def admit(manifest_path, *, device="cpu", allow_fixture=False,
          load_weights=True) -> dict:
    """Audit and (optionally) load one local checkpoint.

    ``load_weights=False`` verifies every identity without materialising the
    model; the learned harness always uses the default strict load.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        return _record("blocked", ["manifest_missing"])
    try:
        manifest = _load_json_strict(manifest_path)
    except Exception as exc:
        return _record("blocked", ["manifest_invalid: " + type(exc).__name__])
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        return _record("blocked", ["manifest_schema_mismatch"])
    scope = manifest.get("scope")
    if scope not in SCOPES:
        return _record("blocked", ["manifest_scope_invalid"])
    if scope == "fixture" and not allow_fixture:
        return _record("blocked", ["fixture_scope_requires_explicit_allowance"])
    base = manifest_path.parent
    reasons = []
    checks = {}

    section = manifest.get("checkpoint") or {}
    checkpoint_path = _resolve(base, section.get("path", ""))
    checkpoint_ok = _safe_file(checkpoint_path, MAX_CHECKPOINT_BYTES,
                               "checkpoint", reasons)
    checkpoint_sha = None
    if checkpoint_ok:
        checkpoint_sha = sha_file(checkpoint_path)
        if checkpoint_sha != section.get("sha256"):
            reasons.append("checkpoint_sha_mismatch")
        if checkpoint_path.stat().st_size != section.get("bytes"):
            reasons.append("checkpoint_size_mismatch")
    checks["checkpoint_identity"] = checkpoint_ok and checkpoint_sha == \
        section.get("sha256")

    config_entry = manifest.get("config") or {}
    config_path = _resolve(base, config_entry.get("path", ""))
    config_ok = _safe_file(config_path, MAX_CONFIG_BYTES, "config", reasons)
    config = None
    config_file_sha = None
    canonical_sha = None
    if config_ok:
        config_file_sha = sha_file(config_path)
        if config_file_sha != config_entry.get("sha256"):
            reasons.append("config_file_sha_mismatch")
        try:
            config = _load_json_strict(config_path)
            canonical_sha = config_sha(config)
        except Exception as exc:
            reasons.append("config_invalid: " + type(exc).__name__)
    checks["config_identity"] = bool(
        config is not None and config_file_sha == config_entry.get("sha256"))

    tokenizer_entry = manifest.get("tokenizer") or {}
    tokenizer_path = _resolve(base, tokenizer_entry.get("path", ""))
    tokenizer_ok = _safe_file(tokenizer_path, MAX_TOKENIZER_BYTES,
                              "tokenizer", reasons)
    tokenizer_record = None
    if tokenizer_ok and config is not None:
        entry = dict(tokenizer_entry)
        entry["_path"] = tokenizer_path
        tokenizer_record = _tokenizer_check(entry, config, reasons)
    checks["tokenizer_identity"] = tokenizer_record is not None

    rights_entry = manifest.get("data_rights") or {}
    rights_path = _resolve(base, rights_entry.get("registry", ""))
    rights_ok = _safe_file(rights_path, MAX_RIGHTS_BYTES, "data_rights", reasons)
    rights_sha = None
    rights_identity = rights_entry.get("identity")
    if rights_ok:
        rights_sha = sha_file(rights_path)
        if rights_sha != rights_entry.get("sha256"):
            reasons.append("data_rights_sha_mismatch")
    if not isinstance(rights_identity, str) or not rights_identity.strip():
        reasons.append("data_rights_identity_missing")
    checks["data_rights_identity"] = rights_ok and isinstance(
        rights_identity, str) and bool(rights_identity.strip()) and \
        rights_sha == rights_entry.get("sha256")

    state = None
    if checkpoint_ok and not any(reason.startswith("checkpoint_") for reason in reasons):
        try:
            state = torch.load(checkpoint_path, map_location="cpu",
                               weights_only=True)
        except Exception as exc:
            reasons.append("checkpoint_unreadable: " + type(exc).__name__)

    model = None
    model_digest = None
    parameter_count = None
    inventory = None
    state_checks = {}
    if isinstance(state, dict):
        state_checks = {
            "schema": state.get("schema") == CHECKPOINT_SCHEMA,
            "arm": isinstance(state.get("arm"), str) and bool(state.get("arm")),
            "update_index": type(state.get("update_index")) is int
            and state["update_index"] >= 0,
            "model_present": isinstance(state.get("model"), dict),
            "model_digest_present": isinstance(state.get("model_digest"), str),
            "real_corpus_update": state.get("real_corpus_update") is True,
            "test_blocks_read": state.get("test_blocks_read") is False,
        }
        if not state_checks["schema"]:
            reasons.append("checkpoint_schema_mismatch")
        if not state_checks["arm"]:
            reasons.append("checkpoint_arm_missing")
        if not state_checks["update_index"]:
            reasons.append("checkpoint_update_index_invalid")
        if not state_checks["test_blocks_read"]:
            reasons.append("checkpoint_reads_test_blocks")
        if scope == "trained" and not state_checks["real_corpus_update"]:
            reasons.append("checkpoint_not_real_corpus_update")
        if scope == "fixture" and state_checks["real_corpus_update"]:
            reasons.append("fixture_claims_real_corpus_update")
        if scope == "fixture":
            state_checks["fixture_scope"] = \
                state.get("real_corpus_update") is False
        if config is not None and state.get("config_sha256") != canonical_sha:
            reasons.append("checkpoint_config_sha_mismatch")
        if model_ok := (state_checks["model_present"] and config is not None
                        and load_weights):
            try:
                model, family = build_model(config, device)
                model.load_state_dict(state["model"], strict=True)
                model.eval()
                model_digest = parameter_digest(model)
                parameter_count = int(sum(p.numel() for p in model.parameters()))
                values = list(model.parameters())
                finite = all(bool(torch.isfinite(value).all()) for value in values)
                state_checks["finite_weights"] = finite
                if not finite:
                    reasons.append("checkpoint_nonfinite_weights")
                if state.get("model_digest") != model_digest:
                    reasons.append("checkpoint_model_digest_mismatch")
                state_checks["parameter_count"] = parameter_count
                inventory = {"family": family,
                             "parameters": parameter_count,
                             "dtypes": sorted({str(value.dtype)
                                               for value in values})}
            except RuntimeError as exc:
                reasons.append("checkpoint_state_dict_strict_load_failed")
                state_checks["strict_load"] = False
            except Exception as exc:
                reasons.append("checkpoint_model_build_failed: "
                               + type(exc).__name__)
        checks.update(state_checks)
        if not load_weights:
            checks["strict_load"] = None

    architecture = manifest.get("architecture") or {}
    if parameter_count is not None and architecture.get("parameters") is not None:
        if int(architecture["parameters"]) != parameter_count:
            reasons.append("architecture_parameter_count_mismatch")
    provenance = manifest.get("provenance") or {}
    if scope == "trained":
        for field in ("training_evidence", "source_commit", "content_targets"):
            if provenance.get(field) in (None, "", 0):
                reasons.append("provenance_" + field + "_missing")
    expected = manifest.get("expected") or {}
    if expected.get("model_digest") and model_digest \
            and expected["model_digest"] != model_digest:
        reasons.append("expected_model_digest_mismatch")
    if expected.get("schedule_identity") and state is not None \
            and state.get("schedule_identity") != expected["schedule_identity"]:
        reasons.append("schedule_identity_mismatch")

    required = {"checkpoint_identity", "config_identity",
                "tokenizer_identity", "data_rights_identity"}
    if load_weights:
        required |= {"schema", "arm", "update_index", "model_present",
                     "model_digest_present", "finite_weights"}
        if scope == "trained":
            required.add("real_corpus_update")
        if scope == "fixture":
            required.add("fixture_scope")
    structural_ok = all(checks.get(key) is True for key in required)
    if reasons:
        status = "blocked"
    elif not structural_ok:
        status = "blocked"
        reasons.append("admission_checks_incomplete")
    elif scope == "fixture":
        status = "fixture_admitted"
    else:
        status = "admitted"
    return _record(
        status, sorted(set(reasons)), checks,
        scope=scope,
        checkpoint={"sha256": checkpoint_sha,
                    "bytes": checkpoint_path.stat().st_size
                    if checkpoint_ok else None,
                    "schema": state.get("schema") if isinstance(state, dict)
                    else None,
                    "arm": state.get("arm") if isinstance(state, dict) else None,
                    "update_index": state.get("update_index")
                    if isinstance(state, dict) else None},
        config={"sha256": config_file_sha, "canonical_sha256": canonical_sha,
                "model_family": config.get("model_family", "splot")
                if config else None,
                "vocab_size": int(config["dense"]["vocab_size"])
                if config else None},
        tokenizer=tokenizer_record,
        data_rights={"identity": rights_identity,
                     "registry_sha256": rights_sha},
        architecture=inventory or {},
        provenance={key: provenance.get(key) for key in
                    ("training_evidence", "source_commit", "content_targets",
                     "update_index", "arm")},
        model_digest=model_digest,
        manifest_sha256=sha_file(manifest_path),
    )


def _fixture_texts():
    documents = []
    for index, language in enumerate(("pl", "en")):
        text = ("Splot fixture retention document "
                f"{index} language {language}. " * 12).strip()
        documents.append(bpe_reference.Document(
            doc_id=f"fixture-{language}-{index}", text=text,
            language=language, domain="prose", split="train"))
    return documents


def build_fixture(root, *, seed=42) -> dict:
    """Create a tiny, clearly labelled fixture checkpoint and manifest."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config_source = ROOT / FIXTURE_CONFIG
    config = _load_json_strict(config_source)
    config_path = root / "fixture-config.json"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    torch.manual_seed(seed)
    model, family = build_model(config, "cpu")
    state = {
        "schema": CHECKPOINT_SCHEMA,
        "arm": "FIXTURE",
        "config_sha256": config_sha(config),
        "schedule_identity": FIXTURE_SCHEDULE,
        "update_index": 0,
        "cursor": {},
        "history": [],
        "model": model.state_dict(),
        "optimizer": {},
        "rng": {},
        "model_digest": parameter_digest(model),
        "real_corpus_update": False,
        "training_data": "fixture_only",
        "test_blocks_read": False,
    }
    checkpoint_path = root / "fixture-checkpoint.pt"
    torch.save(state, checkpoint_path)
    artifact = bpe_reference.train_bpe(
        _fixture_texts(), requested_vocab_size=int(config["dense"]["vocab_size"]),
        max_merges=56)
    tokenizer_path = root / "fixture-tokenizer.json"
    tokenizer_path.write_bytes(bpe_reference.canonical_artifact_bytes(artifact))
    rights = {"identity": "fixture deterministic text; no external data",
              "scope": "fixture", "documents": 2}
    rights_path = root / "fixture-rights.json"
    rights_path.write_text(json.dumps(rights, indent=2, sort_keys=True) + "\n")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "scope": "fixture",
        "checkpoint": {"path": checkpoint_path.name,
                       "sha256": sha_file(checkpoint_path),
                       "bytes": checkpoint_path.stat().st_size},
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
                       "content_targets": 1},
        "expected": {"model_digest": state["model_digest"],
                     "schedule_identity": FIXTURE_SCHEDULE,
                     "config_sha256_canonical": config_sha(config)},
    }
    manifest_path = root / "fixture-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True)
                             + "\n")
    return {"manifest": manifest_path, "checkpoint": checkpoint_path,
            "tokenizer": tokenizer_path, "rights": rights_path,
            "config": config_path}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-fixture", action="store_true")
    parser.add_argument("--no-load", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    record = admit(args.manifest, device=args.device,
                   allow_fixture=args.allow_fixture,
                   load_weights=not args.no_load)
    Path(args.out).write_text(json.dumps(record, indent=2, sort_keys=True,
                                         allow_nan=False) + "\n")
    print(record["status"], record["reasons"])
    return 0 if record["status"] in ("admitted", "fixture_admitted") else 1


if __name__ == "__main__":
    raise SystemExit(main())
