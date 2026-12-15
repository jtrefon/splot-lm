#!/usr/bin/env python3
"""T0108/001 explicit checkpoint manifest contract.

Reuses T0096 strict admission for checkpoint/config/tokenizer/rights identity
and strict safe weight loading.  Adds the T0108 trajectory/objective/panel/
source envelope.  No hardcoded paths, automatic discovery or missing-identity
fallback is permitted.  This task uses only tiny generated fixture weights;
no existing real checkpoint is loaded.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))

import t0096_checkpoint as t96  # noqa: E402
import t0108_protocol as p108  # noqa: E402

SCHEMA = p108.CHECKPOINT_MANIFEST_SCHEMA
VALIDATION_SCHEMA = "splot-T0108-checkpoint-validation-v1"
HEX40 = set("0123456789abcdef")
HEX64 = set("0123456789abcdef")
REQUIRED_ENVELOPE_FIELDS = (
    "schema", "scope", "checkpoint_id", "milestone_label",
    "milestone_exposures", "actual_content_targets",
    "unique_content_tokens", "exposure_semantics", "architecture",
    "objective", "admission_manifest", "checkpoint", "config", "tokenizer",
    "rights", "panel", "source", "sealed_split_used", "model_digest",
)


def utc():
    return p108.utc()


def _is_hex(value, length):
    return isinstance(value, str) and len(value) == length and \
        all(ch in "0123456789abcdef" for ch in value)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve(base: Path, value):
    if not isinstance(value, str) or not value.strip():
        return None
    if any(char in value for char in "*?[]"):
        return None
    path = Path(value)
    if path.is_absolute():
        return None  # manifests use explicit portable relative names in T0108
    candidate = (base / path).resolve()
    try:
        candidate.relative_to(base.resolve())
    except ValueError:
        return None
    return candidate


def _safe_file(path, label, reasons):
    if path is None:
        reasons.append(f"{label}_path_invalid")
        return False
    if path.is_symlink():
        reasons.append(f"{label}_symlink_rejected")
        return False
    if not path.is_file():
        reasons.append(f"{label}_missing")
        return False
    return True


def _canonical_config_sha(path):
    config = p108.read_json_strict(path)
    return p108.digest(config)


def validate_metadata(manifest, protocol, panel_validation):
    """Pure envelope/metadata validation (no checkpoint weight loading)."""
    errors = []
    if not isinstance(manifest, dict):
        return ["manifest_not_object"]
    for key in REQUIRED_ENVELOPE_FIELDS:
        if key not in manifest:
            errors.append("missing:" + key)
    if manifest.get("schema") != SCHEMA:
        errors.append("manifest_schema_mismatch")
    scope = manifest.get("scope")
    if scope not in ("fixture", "trained"):
        errors.append("scope_invalid")
    if not isinstance(manifest.get("checkpoint_id"), str) or not \
            manifest.get("checkpoint_id", "").strip():
        errors.append("checkpoint_id_missing")
    milestone_label = manifest.get("milestone_label")
    if not isinstance(milestone_label, str) or not milestone_label.strip():
        errors.append("milestone_label_missing")
    milestone = manifest.get("milestone_exposures")
    actual = manifest.get("actual_content_targets")
    unique = manifest.get("unique_content_tokens")
    for name, value in (("milestone_exposures", milestone),
                        ("actual_content_targets", actual),
                        ("unique_content_tokens", unique)):
        if not _is_int(value) or value < 0:
            errors.append(name + "_invalid")
    if _is_int(milestone) and _is_int(actual) and actual < milestone:
        errors.append("actual_content_targets_below_milestone")
    if _is_int(actual) and _is_int(unique) and unique > actual:
        errors.append("unique_content_tokens_exceed_actual_targets")
    if manifest.get("exposure_semantics") != (
            "committed_content_targets_not_unique_tokens_not_parameters"):
        errors.append("exposure_semantics_mismatch")
    architecture = manifest.get("architecture") or {}
    params = architecture.get("parameters")
    if not _is_int(params) or params <= 0:
        errors.append("architecture_parameters_invalid")
    if _is_int(params):
        if _is_int(actual) and actual == params:
            errors.append("target_count_parameter_confusion")
        if _is_int(milestone) and milestone == params:
            errors.append("milestone_parameter_confusion")
    for field, expected in (
            ("recurrent_passes", 2), ("recurrent_label", "R2"),
            ("native_mtp_objective", "A2"), ("mtp_offset", 2),
            ("loops", 2), ("readouts", [2]), ("offset2_depths", [2]),
            ("model_family", "splot")):
        if architecture.get(field) != expected:
            errors.append("architecture_identity_mismatch:" + field)
    if architecture.get("training_arm") != "I0":
        errors.append("architecture_training_arm_not_I0")
    objective = manifest.get("objective") or {}
    for field, expected in (
            ("ntp", True), ("native_a2", True),
            ("offset2_prediction", True), ("mtp_offset", 2),
            ("draft_source",
             "previous_committed_state_only_no_true_continuation")):
        if objective.get(field) != expected:
            errors.append("objective_identity_mismatch:" + field)
    if manifest.get("sealed_split_used") is not False:
        errors.append("sealed_split_used_rejected")
    if not _is_hex(manifest.get("model_digest"), 64):
        errors.append("model_digest_invalid")
    proposed = {label: exposures for label, exposures in
                p108.PROPOSED_MILESTONES}
    if scope == "trained":
        if milestone_label not in proposed:
            errors.append("milestone_label_not_proposed")
        elif _is_int(milestone) and proposed[milestone_label] != milestone:
            errors.append("milestone_exposures_mismatch_proposed")
        if architecture.get("parameters") != p108.PROPOSED_T0095_PARAMETERS:
            # A later reviewed medical/other mature checkpoint could differ,
            # but T0108 proposed set is the single T0095 trajectory.
            errors.append("trained_parameters_not_proposed_t0095")
    elif scope == "fixture":
        if not str(manifest.get("checkpoint_id", "")).startswith("fixture-"):
            errors.append("fixture_checkpoint_id_must_be_prefixed_fixture")
        if not str(milestone_label).startswith("fixture-"):
            errors.append("fixture_milestone_label_must_be_prefixed_fixture")
    source = manifest.get("source") or {}
    if not _is_hex(source.get("training_source_commit"), 40):
        errors.append("source_training_commit_invalid")
    expected_protocol = protocol.get("protocol_sha256") or \
        p108.protocol_digest(protocol)
    if source.get("evaluator_protocol_sha256") != expected_protocol:
        errors.append("source_protocol_digest_mismatch")
    if not _is_hex(source.get("workbench_source_sha256"), 64):
        errors.append("source_workbench_digest_invalid")
    panel = manifest.get("panel") or {}
    if not _is_hex(panel.get("sha256"), 64):
        errors.append("panel_sha256_invalid")
    if not _is_hex(panel.get("panel_sha256"), 64):
        errors.append("panel_identity_digest_invalid")
    if not (panel_validation or {}).get("pass"):
        errors.extend("panel:" + item for item in (
            panel_validation or {}).get("errors", ["invalid"]))
    elif panel.get("panel_sha256") != panel_validation.get("panel_sha256"):
        errors.append("panel_identity_digest_mismatch")
    tokenizer = manifest.get("tokenizer") or {}
    for field in ("sha256",):
        if not _is_hex(tokenizer.get(field), 64):
            errors.append(f"tokenizer_{field}_invalid")
    if tokenizer.get("format") not in t96.TOKENIZER_FORMATS:
        errors.append("tokenizer_format_invalid")
    if not _is_int(tokenizer.get("vocab_size")) or tokenizer[
            "vocab_size"] <= 0:
        errors.append("tokenizer_vocab_invalid")
    if not _is_int(tokenizer.get("eos_token_id")) or tokenizer[
            "eos_token_id"] < 0:
        errors.append("tokenizer_eos_invalid")
    rights = manifest.get("rights") or {}
    if not isinstance(rights.get("identity"), str) or not rights.get(
            "identity", "").strip():
        errors.append("rights_identity_missing")
    if not _is_hex(rights.get("registry_sha256"), 64):
        errors.append("rights_registry_sha_invalid")
    expected_scope = "fixture_only" if scope == "fixture" else \
        "private_research_no_release"
    if rights.get("scope") != expected_scope:
        errors.append("rights_scope_mismatch")
    return errors


def validate_manifest(manifest_path, *, protocol=None,
                      allow_fixture=False, load_weights=True, device="cpu"):
    """Validate one explicit T0108 checkpoint manifest fail-closed."""
    manifest_path = Path(manifest_path)
    record = {
        "schema": VALIDATION_SCHEMA, "manifest_path_name": manifest_path.name,
        "status": "blocked", "reasons": [], "checks": {},
        "scope": None, "checkpoint_id": None,
        "loaded_weights": False, "created_utc": utc(),
    }
    if not manifest_path.is_file():
        record["reasons"] = ["manifest_missing"]
        return record
    try:
        manifest = p108.read_json_strict(manifest_path)
    except Exception as exc:
        record["reasons"] = ["manifest_invalid:" + type(exc).__name__]
        return record
    if not isinstance(manifest, dict):
        record["reasons"] = ["manifest_not_object"]
        return record
    protocol = protocol or p108.frozen_protocol()
    record["scope"] = manifest.get("scope")
    record["checkpoint_id"] = manifest.get("checkpoint_id")
    reasons = []
    checks = {}
    scope = manifest.get("scope")
    if scope == "fixture" and not allow_fixture:
        reasons.append("fixture_scope_requires_explicit_allowance")
    if scope == "trained" and load_weights:
        # Executable preparation on Mac never loads an existing real checkpoint.
        reasons.append("trained_checkpoint_weight_load_forbidden_in_preparation")
    base = manifest_path.parent
    # Panel file identity and contract.
    panel_entry = manifest.get("panel") or {}
    panel_path = _resolve(base, panel_entry.get("path"))
    panel = None
    if _safe_file(panel_path, "panel", reasons):
        panel = p108.read_json_strict(panel_path)
        if t96.sha_file(panel_path) != panel_entry.get("sha256"):
            reasons.append("panel_file_sha256_mismatch")
        panel_validation = p108.validate_panel(panel, protocol)
    else:
        panel_validation = {"pass": False, "errors": ["panel_missing"]}
    checks["panel_file_identity"] = bool(
        panel is not None and panel_path is not None
        and t96.sha_file(panel_path) == panel_entry.get("sha256"))
    checks["panel_contract"] = bool(panel_validation.get("pass"))
    # Admission manifest identity and T0096 strict admission reuse.
    admission_entry = manifest.get("admission_manifest") or {}
    admission_path = _resolve(base, admission_entry.get("path"))
    admission_record = None
    if _safe_file(admission_path, "admission_manifest", reasons):
        if t96.sha_file(admission_path) != admission_entry.get("sha256"):
            reasons.append("admission_manifest_sha256_mismatch")
        else:
            admission_record = t96.admit(
                admission_path, device=device,
                allow_fixture=(scope == "fixture"),
                load_weights=load_weights)
            if admission_record.get("status") not in (
                    "admitted", "fixture_admitted"):
                reasons.append("t0096_admission_blocked")
                reasons.extend("t0096:" + item for item in
                               admission_record.get("reasons", []))
        checks["admission_manifest_identity"] = bool(
            admission_record is not None and t96.sha_file(admission_path)
            == admission_entry.get("sha256"))
    else:
        checks["admission_manifest_identity"] = False
    metadata_errors = validate_metadata(manifest, protocol, panel_validation)
    reasons.extend(metadata_errors)
    checks["metadata_contract"] = not metadata_errors
    # Cross-check duplicate envelope identity against T0096 record.
    if admission_record and admission_record.get("status") in (
            "admitted", "fixture_admitted"):
        cp = manifest.get("checkpoint") or {}
        rec_cp = admission_record.get("checkpoint") or {}
        for key in ("sha256", "bytes", "schema", "arm", "update_index"):
            if cp.get(key) != rec_cp.get(key):
                reasons.append("checkpoint_identity_mismatch:" + key)
        if cp.get("sha256") != (manifest.get("admission_manifest") or {}).get(
                "expected_checkpoint_sha256", cp.get("sha256")):
            reasons.append("unexpected_checkpoint_pin_mismatch")
        cfg = manifest.get("config") or {}
        rec_cfg = admission_record.get("config") or {}
        for key in ("sha256", "canonical_sha256", "model_family", "vocab_size"):
            if cfg.get(key) != rec_cfg.get(key):
                reasons.append("config_identity_mismatch:" + key)
        tok = manifest.get("tokenizer") or {}
        rec_tok = admission_record.get("tokenizer") or {}
        for key in ("sha256", "format"):
            if tok.get(key) != rec_tok.get(key):
                reasons.append("tokenizer_identity_mismatch:" + key)
        if tok.get("vocab_size") != rec_tok.get("actual_vocab_size"):
            reasons.append("tokenizer_vocab_mismatch")
        rights = manifest.get("rights") or {}
        rec_rights = admission_record.get("data_rights") or {}
        if rights.get("identity") != rec_rights.get("identity"):
            reasons.append("rights_identity_mismatch")
        if rights.get("registry_sha256") != rec_rights.get(
                "registry_sha256"):
            reasons.append("rights_registry_identity_mismatch")
        if manifest.get("model_digest") != admission_record.get(
                "model_digest"):
            reasons.append("model_digest_mismatch")
        arch = manifest.get("architecture") or {}
        rec_arch = admission_record.get("architecture") or {}
        if arch.get("parameters") != rec_arch.get("parameters"):
            reasons.append("architecture_parameter_count_mismatch")
        if arch.get("model_family") != rec_arch.get("family"):
            reasons.append("architecture_family_mismatch")
        if admission_record.get("scope") != scope:
            reasons.append("scope_admission_mismatch")
        if load_weights and scope == "fixture" and not reasons:
            record["loaded_weights"] = True
        checks.update(admission_record.get("checks") or {})
    else:
        checks["admission_manifest_identity"] = checks.get(
            "admission_manifest_identity", False)
    required_true = ("panel_file_identity", "panel_contract",
                     "admission_manifest_identity", "metadata_contract",
                     "checkpoint_identity", "config_identity",
                     "tokenizer_identity", "data_rights_identity",
                     "finite_weights", "model_present",
                     "model_digest_present")
    checked_keys = required_true if load_weights else (
        "panel_file_identity", "panel_contract",
        "admission_manifest_identity", "metadata_contract")
    for key in checked_keys:
        if checks.get(key) is not True:
            reasons.append("required_check_not_true:" + key)
    status = ("fixture_admitted" if scope == "fixture" and not reasons
              else "admitted" if scope == "trained" and not reasons
              and not load_weights else "blocked")
    record.update({
        "status": status, "reasons": sorted(set(reasons)),
        "checks": checks,
        "manifest_sha256": t96.sha_file(manifest_path),
        "checkpoint_sha256": (manifest.get("checkpoint") or {}).get("sha256"),
        "checkpoint_bytes": (manifest.get("checkpoint") or {}).get("bytes"),
        "config_sha256": (manifest.get("config") or {}).get("sha256"),
        "canonical_config_sha256": (manifest.get("config") or {}).get(
            "canonical_sha256"),
        "tokenizer_sha256": (manifest.get("tokenizer") or {}).get("sha256"),
        "rights_sha256": (manifest.get("rights") or {}).get(
            "registry_sha256"),
        "rights_identity": (manifest.get("rights") or {}).get("identity"),
        "panel_file_sha256": (manifest.get("panel") or {}).get("sha256"),
        "panel_sha256": (panel or {}).get("panel_sha256"),
        "admission_manifest_sha256": (manifest.get("admission_manifest") or
                                      {}).get("sha256"),
        "training_source_commit": (manifest.get("source") or {}).get(
            "training_source_commit"),
        "workbench_source_sha256": (manifest.get("source") or {}).get(
            "workbench_source_sha256"),
        "admission_status": (admission_record or {}).get("status"),
        "model_digest": (admission_record or {}).get("model_digest"),
        "architecture": (admission_record or {}).get("architecture"),
        "milestone_label": manifest.get("milestone_label"),
        "milestone_exposures": manifest.get("milestone_exposures"),
        "actual_content_targets": manifest.get("actual_content_targets"),
        "unique_content_tokens": manifest.get("unique_content_tokens"),
        "real_checkpoint_loaded": False,
    })
    return record


def build_fixture_manifests(root, *, seeds=(42, 43), protocol=None,
                            panel=None):
    """Create tiny T0096 fixtures plus explicit T0108 fixture manifests."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    protocol = protocol or p108.frozen_protocol()
    panel = panel or p108.build_fixture_panel()
    panel_path = root / "panel-fixture.json"
    p108.write_json_atomic(panel_path, panel)
    panel_sha_file = t96.sha_file(panel_path)
    panel_validation = p108.validate_panel(panel, protocol)
    if not panel_validation["pass"]:
        raise RuntimeError("fixture panel invalid: " +
                           ",".join(panel_validation["errors"]))
    output = []
    labels = ("fixture-a", "fixture-b")
    for index, seed in enumerate(seeds):
        ck_root = root / labels[index]
        info = t96.build_fixture(ck_root, seed=seed)
        local_panel_path = ck_root / "panel-fixture.json"
        p108.write_json_atomic(local_panel_path, panel)
        admission_path = info["manifest"]
        admission = t96.admit(admission_path, device="cpu",
                              allow_fixture=True)
        if admission["status"] != "fixture_admitted":
            raise RuntimeError("fixture admission failed")
        checkpoint_total = admission["checkpoint"]["bytes"]
        config_sha = admission["config"]["sha256"]
        canonical_config = admission["config"]["canonical_sha256"]
        tokenizer_sha = admission["tokenizer"]["sha256"]
        rights_sha = admission["data_rights"]["registry_sha256"]
        rights_identity = admission["data_rights"]["identity"]
        manifest = {
            "schema": SCHEMA,
            "scope": "fixture",
            "checkpoint_id": labels[index],
            "milestone_label": labels[index],
            "milestone_exposures": index,
            "actual_content_targets": index,
            "unique_content_tokens": index,
            "exposure_semantics":
                "committed_content_targets_not_unique_tokens_not_parameters",
            "architecture": {
                "parameters": admission["architecture"]["parameters"],
                "recurrent_passes": 2, "recurrent_label": "R2",
                "native_mtp_objective": "A2", "mtp_offset": 2,
                "training_arm": "I0", "loops": 2, "readouts": [2],
                "offset2_depths": [2], "model_family": "splot",
            },
            "objective": {
                "ntp": True, "native_a2": True, "offset2_prediction": True,
                "mtp_offset": 2,
                "draft_source":
                    "previous_committed_state_only_no_true_continuation",
            },
            "admission_manifest": {
                "path": admission_path.name,
                "sha256": t96.sha_file(admission_path),
            },
            "checkpoint": copy.deepcopy(admission["checkpoint"]),
            "config": {
                "sha256": config_sha,
                "canonical_sha256": canonical_config,
                "model_family": admission["config"]["model_family"],
                "vocab_size": admission["config"]["vocab_size"],
            },
            "tokenizer": {
                "sha256": tokenizer_sha,
                "format": admission["tokenizer"]["format"],
                "vocab_size": admission["tokenizer"]["actual_vocab_size"],
                "eos_token_id": p108.EOS_TOKEN_ID,
            },
            "rights": {
                "identity": rights_identity,
                "registry_sha256": rights_sha,
                "scope": "fixture_only",
            },
            "panel": {
                "path": local_panel_path.name,
                "sha256": panel_sha_file,
                "panel_sha256": panel["panel_sha256"],
            },
            "source": {
                "training_source_commit":
                    hashlib.sha1(f"fixture-source-{seed}".encode()).hexdigest(),
                "evaluator_protocol_sha256": protocol["protocol_sha256"],
                "workbench_source_sha256": hashlib.sha256(
                    b"T0108 fixture workbench source").hexdigest(),
            },
            "model_digest": admission["model_digest"],
            "sealed_split_used": False,
            "fixture_seed": int(seed),
            "fixture_only": True,
            "checkpoint_bytes_expected": checkpoint_total,
        }
        manifest_path = ck_root / "manifest-t0108.json"
        p108.write_json_atomic(manifest_path, manifest)
        output.append({
            "checkpoint_id": labels[index],
            "manifest_path": manifest_path,
            "admission_manifest_path": admission_path,
            "checkpoint_path": info["checkpoint"],
            "config_path": info["config"],
            "seed": int(seed),
        })
    return {
        "root": root,
        "panel_path": panel_path,
        "panel": panel,
        "entries": output,
        "protocol_sha256": protocol["protocol_sha256"],
    }


def load_admitted_fixture_model(manifest_path, *, protocol=None):
    """Strictly load a tiny fixture model through a validated T0108 manifest."""
    record = validate_manifest(manifest_path, protocol=protocol,
                               allow_fixture=True, load_weights=True)
    if record["status"] != "fixture_admitted":
        raise RuntimeError("fixture manifest rejected: " +
                           ",".join(record["reasons"]))
    manifest_path = Path(manifest_path)
    manifest = p108.read_json_strict(manifest_path)
    admission_path = _resolve(manifest_path.parent,
                              manifest["admission_manifest"]["path"])
    t96_manifest = p108.read_json_strict(admission_path)
    config_path = _resolve(admission_path.parent,
                           t96_manifest["config"]["path"])
    checkpoint_path = _resolve(admission_path.parent,
                               t96_manifest["checkpoint"]["path"])
    config = p108.read_json_strict(config_path)
    model, _family = t96.build_model(config, "cpu")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--allow-fixture", action="store_true")
    parser.add_argument("--no-load", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    record = validate_manifest(
        args.manifest, allow_fixture=args.allow_fixture,
        load_weights=not args.no_load)
    p108.write_json_atomic(args.out, record)
    print(json.dumps({"status": record["status"],
                      "reasons": record["reasons"]}, sort_keys=True))
    return 0 if record["status"] in ("fixture_admitted", "admitted") else 1


if __name__ == "__main__":
    raise SystemExit(main())
