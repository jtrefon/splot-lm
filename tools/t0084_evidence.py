"""T0084 hardened evidence-integrity auditor (standard library only).

This is the versioned successor to the T0083 v1 interchange.  It deliberately
keeps v1 files and report semantics untouched while making the following
contract explicit:

* a run's actual unique-target exposure is ``nominal_targets + overshoot`` and
  must equal the declared ``actual_targets``;
* every arm of a paired seed/checkpoint must share the same actual count,
  prefix digest and parent prefix digest;
* identities, validation-group membership, component metadata, support and
  covered bytes must be consistent across arms, checkpoints and seeds;
* an independently frozen group inventory is required to claim completeness;
* raw replayed bytes and external hash attestations are separate report fields;
* a descriptive metric-only report is valid without a preregistered BPB
  threshold or margin, but threshold/adoption decisions are then disabled.

The parser is bounded before allocation and while streaming, hashes exactly the
bytes it parses, rejects symlinks/non-regular files, duplicate keys/records,
deep JSON, integer overflow, trailing data, changed files and sealed test data.
No model, corpus, torch or network is used.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import re
import stat
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "splot-t0084-evidence-v2"
REPORT_SCHEMA = "splot-t0084-audit-report-v2"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
SAFE_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
IDENTITY_KEYS = (
    "initial_state_sha256",
    "optimizer_sha256",
    "schedule_sha256",
    "order_sha256",
    "target_ledger_sha256",
)
GROUP_METADATA_KEYS = (
    "component_id",
    "domain",
    "language",
    "source",
    "split",
    "support",
    "covered_bytes",
    "eos_count",
)
DEFAULT_BOOTSTRAP_SEED = 20261202
DEFAULT_BOOTSTRAP_REPLICATES = 1000
DEFAULT_MIN_GROUP_COVERAGE = 2
MAX_INT_BITS = 63


class EvidenceError(ValueError):
    """Fail-closed evidence error with a stable machine-readable code."""

    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class Caps:
    max_input_bytes: int = 64 * 1024 * 1024
    max_record_bytes: int = 64 * 1024
    max_records: int = 100_000
    max_groups: int = 20_000
    max_seeds: int = 3
    max_milestones: int = 5
    max_bootstrap_units: int = 2_000
    max_bootstrap_replicates: int = 1_000
    max_json_depth: int = 64
    max_integer_bits: int = MAX_INT_BITS


@dataclass
class Bundle:
    manifest: dict
    runs: dict[str, dict]
    groups: list[dict]
    groups_by_run: dict[str, list[dict]]
    input_files: list[dict]
    input_bytes: int
    record_count: int
    inventory_status: str
    expected_group_ids: frozenset[str] | None


def _fail(code: str, detail: str) -> None:
    raise EvidenceError(code, detail)


def _require(ok: bool, code: str, detail: str) -> None:
    if not ok:
        _fail(code, detail)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _req_obj(value: Any, where: str) -> dict:
    _require(isinstance(value, dict), "E_TYPE", f"{where} must be an object")
    return value


def _req_list(value: Any, where: str) -> list:
    _require(isinstance(value, list), "E_TYPE", f"{where} must be a list")
    return value


def _req_str(value: Any, where: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), "E_TYPE",
             f"{where} must be a non-empty string")
    return value


def _req_label(value: Any, where: str) -> str:
    text = _req_str(value, where)
    _require(bool(SAFE_LABEL.fullmatch(text)), "E_LABEL",
             f"{where} must match {SAFE_LABEL.pattern}")
    return text


def _req_int(value: Any, where: str) -> int:
    _require(_is_int(value), "E_TYPE", f"{where} must be an integer")
    return value


def _req_num(value: Any, where: str) -> float:
    _require(_is_number(value), "E_TYPE", f"{where} must be a finite number")
    return float(value)


def _req_bool(value: Any, where: str) -> bool:
    _require(type(value) is bool, "E_TYPE", f"{where} must be a boolean")
    return value


def _req_hash(value: Any, where: str) -> str:
    text = _req_str(value, where)
    _require(bool(HEX64.fullmatch(text)), "E_HASH",
             f"{where} must be a lowercase 64-character SHA-256")
    return text


def _req_keys(obj: Mapping, keys: Sequence[str], where: str) -> None:
    missing = [key for key in keys if key not in obj]
    _require(not missing, "E_MISSING", f"{where} missing keys: {missing}")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def canonical_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _check_finite_tree(value: Any, where: str) -> None:
    if type(value) is float:
        _require(math.isfinite(value), "E_NONFINITE",
                 f"{where} contains a non-finite number")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_finite_tree(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite_tree(item, f"{where}[{index}]")


def _check_depth(text: str, limit: int, where: str) -> None:
    """Reject extreme nesting before the recursive JSON decoder sees it."""
    depth = 0
    in_string = False
    escape = False
    for char in text:
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            _require(depth <= limit, "E_JSON_DEPTH",
                     f"{where} JSON nesting exceeds {limit}")
        elif char in "]}":
            depth -= 1
    _require(depth == 0, "E_JSON", f"{where} unbalanced JSON nesting")


def _json_loads(text: str, where: str, caps: Caps) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict:
        result: dict = {}
        for key, value in pairs:
            _require(key not in result, "E_DUPLICATE_KEY",
                     f"{where} duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        _fail("E_NONFINITE", f"{where} non-finite JSON constant: {value}")

    def parse_int(value: str) -> int:
        digits = value[1:] if value.startswith("-") else value
        _require(len(digits) <= 19, "E_INTEGER",
                 f"{where} integer exceeds {caps.max_integer_bits} bits")
        number = int(value)
        _require(-(2 ** caps.max_integer_bits) <= number
                 <= 2 ** caps.max_integer_bits - 1, "E_INTEGER",
                 f"{where} integer exceeds {caps.max_integer_bits} bits")
        return number

    def parse_float(value: str) -> float:
        number = float(value)
        _require(math.isfinite(number), "E_NONFINITE",
                 f"{where} non-finite JSON number: {value}")
        return number

    _require(isinstance(text, str), "E_JSON", f"{where} must be text")
    _check_depth(text, caps.max_json_depth, where)
    try:
        value = json.loads(text, object_pairs_hook=unique,
                           parse_constant=reject_constant,
                           parse_int=parse_int, parse_float=parse_float)
    except EvidenceError:
        raise
    except RecursionError as exc:
        _fail("E_JSON_DEPTH", f"{where} JSON nesting is too deep: {exc}")
    except (ValueError, TypeError) as exc:
        _fail("E_JSON", f"{where} invalid JSON: {exc}")
    _check_finite_tree(value, where)
    return value


def _open_regular(path: Path) -> tuple[int, os.stat_result]:
    """Open a regular non-symlink file without following links."""
    _require(not path.is_symlink(), "E_INPUT", f"symlink input rejected: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        _fail("E_INPUT", f"cannot open regular input {path}: {exc}")
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode):
        os.close(descriptor)
        _fail("E_INPUT", f"regular file required: {path}")
    return descriptor, info


def _read_regular(path: Path, remaining: int) -> tuple[bytes, str, dict]:
    """Read at most ``remaining`` bytes, hashing exactly the bytes returned."""
    descriptor, before = _open_regular(path)
    try:
        _require(before.st_size <= remaining, "E_INPUT_SIZE",
                 f"{path.name} exceeds remaining aggregate input budget")
        chunks: list[bytes] = []
        total = 0
        digest = hashlib.sha256()
        while True:
            block = os.read(descriptor, min(1024 * 1024, remaining - total + 1))
            if not block:
                break
            total += len(block)
            _require(total <= remaining, "E_INPUT_SIZE",
                     f"{path.name} exceeds remaining aggregate input budget")
            digest.update(block)
            chunks.append(block)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    _require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
             == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
             "E_INPUT_CHANGED", f"{path.name} changed while being read")
    data = b"".join(chunks)
    _require(len(data) == before.st_size, "E_INPUT_CHANGED",
             f"{path.name} size changed while being read")
    return data, digest.hexdigest(), {
        "name": path.name,
        "bytes": len(data),
        "sha256": digest.hexdigest(),
    }


def _collect_paths(inputs: Iterable[str | Path], caps: Caps) -> list[Path]:
    paths: list[Path] = []
    seen: set[str] = set()
    names: set[str] = set()
    total = 0
    for raw in inputs:
        path = Path(raw)
        _require(not path.is_symlink(), "E_INPUT", f"symlink input rejected: {path}")
        if path.is_dir():
            entries = sorted(path.iterdir(), key=lambda item: item.name)
            _require(bool(entries), "E_INPUT", f"empty input directory: {path}")
            candidates = []
            for item in entries:
                _require(not item.is_symlink(), "E_INPUT",
                         f"symlink input rejected: {item}")
                if item.suffix not in (".json", ".jsonl"):
                    continue
                _require(item.is_file(), "E_INPUT",
                         f"regular file required: {item}")
                candidates.append(item)
            _require(bool(candidates), "E_INPUT",
                     f"no JSON/JSONL files in {path}")
        else:
            _require(path.is_file() and not path.is_symlink(), "E_INPUT",
                     f"regular input not found: {path}")
            _require(path.suffix in (".json", ".jsonl"), "E_INPUT",
                     f"unsupported input suffix: {path.suffix}")
            candidates = [path]
        for item in candidates:
            info = item.stat()
            _require(stat.S_ISREG(info.st_mode), "E_INPUT",
                     f"regular file required: {item}")
            total += info.st_size
            _require(total <= caps.max_input_bytes, "E_INPUT_SIZE",
                     f"aggregate input exceeds {caps.max_input_bytes} bytes")
            key = str(item.resolve())
            if key in seen:
                continue
            seen.add(key)
            _require(item.name not in names, "E_INPUT",
                     f"duplicate input filename: {item.name}")
            names.add(item.name)
            paths.append(item)
    _require(bool(paths), "E_INPUT", "at least one evidence file required")
    return paths


def _iter_records(paths: Sequence[Path], caps: Caps,
                  expected_files: Mapping[str, str] | None) -> tuple[list[dict], list[dict], int]:
    records: list[dict] = []
    files: list[dict] = []
    remaining = caps.max_input_bytes
    for path in paths:
        data, digest, file_info = _read_regular(path, remaining)
        remaining -= len(data)
        if expected_files is not None:
            _require(path.name in expected_files, "E_INPUT_CHANGED",
                     f"unexpected input file: {path.name}")
            _require(expected_files[path.name] == digest, "E_INPUT_CHANGED",
                     f"{path.name} does not match the expected SHA-256")
        files.append(file_info)
        if path.suffix == ".jsonl":
            stream = io.BytesIO(data)
            line_number = 0
            while True:
                raw = stream.readline(caps.max_record_bytes + 2)
                if not raw:
                    break
                line_number += 1
                if raw.endswith(b"\n"):
                    raw = raw[:-1]
                if raw.endswith(b"\r"):
                    raw = raw[:-1]
                _require(bool(raw.strip()), "E_BLANK",
                         f"{path.name}:{line_number} blank record")
                _require(len(raw) <= caps.max_record_bytes, "E_RECORD_SIZE",
                         f"{path.name}:{line_number} record exceeds "
                         f"{caps.max_record_bytes} bytes")
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    _fail("E_UTF8",
                          f"{path.name}:{line_number} invalid UTF-8: {exc}")
                record = _json_loads(text, f"{path.name}:{line_number}", caps)
                _require(isinstance(record, dict), "E_RECORD_TYPE",
                         f"{path.name}:{line_number} record must be an object")
                records.append(record)
                _require(len(records) <= caps.max_records, "E_RECORD_LIMIT",
                         f"record count exceeds {caps.max_records}")
        else:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as exc:
                _fail("E_UTF8", f"{path.name} invalid UTF-8: {exc}")
            value = _json_loads(text, path.name, caps)
            if isinstance(value, list):
                batch = value
            elif isinstance(value, dict) and "records" in value:
                batch = _req_list(value["records"], f"{path.name}.records")
            elif isinstance(value, dict):
                batch = [value]
            else:
                _fail("E_RECORD_TYPE", f"{path.name} must be an object or array")
            for index, record in enumerate(batch):
                _require(isinstance(record, dict), "E_RECORD_TYPE",
                         f"{path.name}[{index}] record must be an object")
                _require(len(canonical_bytes(record)) <= caps.max_record_bytes,
                         "E_RECORD_SIZE",
                         f"{path.name}[{index}] record exceeds "
                         f"{caps.max_record_bytes} bytes")
                records.append(record)
                _require(len(records) <= caps.max_records, "E_RECORD_LIMIT",
                         f"record count exceeds {caps.max_records}")
    if expected_files is not None:
        _require(set(expected_files) == {item["name"] for item in files},
                 "E_INPUT_CHANGED", "input file set changed")
    return records, files, caps.max_input_bytes - remaining


def _same_json(left: Any, right: Any) -> bool:
    return canonical_json(left) == canonical_json(right)


def _validate_attestation(manifest: dict) -> list[dict]:
    attestation = _req_obj(manifest["attestation"], "manifest.attestation")
    _require(attestation, "E_ATTESTATION", "manifest.attestation is empty")
    rows = []
    for name, value in sorted(attestation.items()):
        _req_label(name, "manifest.attestation key")
        value = _req_obj(value, f"manifest.attestation.{name}")
        _req_keys(value, ("sha256", "replayed"),
                  f"manifest.attestation.{name}")
        digest = _req_hash(value["sha256"],
                           f"manifest.attestation.{name}.sha256")
        replayed = _req_bool(value["replayed"],
                             f"manifest.attestation.{name}.replayed")
        _require(not replayed, "E_ATTESTATION",
                 f"manifest.attestation.{name} claims replay but no replay "
                 "artifact is supplied to this auditor")
        rows.append({"name": name, "sha256": digest,
                     "status": "reported_not_independently_replayed"})
    return rows


def _validate_cost_boundary(value: Any, where: str) -> dict:
    value = _req_obj(value, where)
    _req_keys(value, ("kind", "includes"), where)
    kind = _req_str(value["kind"], f"{where}.kind")
    _require(kind in ("full_wall", "reconstructed"), "E_COST",
             f"{where}.kind must be full_wall or reconstructed")
    includes = _req_list(value["includes"], f"{where}.includes")
    _require(includes, "E_COST", f"{where}.includes must be non-empty")
    checked = []
    for index, item in enumerate(includes):
        checked.append(_req_label(item, f"{where}.includes[{index}]"))
    _require(len(checked) == len(set(checked)), "E_COST",
             f"{where}.includes contains duplicates")
    return {"kind": kind, "includes": checked}


def _validate_inventory(manifest: dict, caps: Caps) -> tuple[frozenset[str] | None, str]:
    if "group_inventory" not in manifest:
        return None, "not_provided"
    inventory = _req_obj(manifest["group_inventory"], "manifest.group_inventory")
    _req_keys(inventory, ("sha256", "groups"), "manifest.group_inventory")
    digest = _req_hash(inventory["sha256"], "manifest.group_inventory.sha256")
    groups = _req_list(inventory["groups"], "manifest.group_inventory.groups")
    _require(1 <= len(groups) <= caps.max_groups, "E_CAP_GROUPS",
             "group inventory size out of range")
    seen: set[str] = set()
    canonical_rows = []
    for index, group in enumerate(groups):
        where = f"manifest.group_inventory.groups[{index}]"
        group = _req_obj(group, where)
        _req_keys(group, ("group_id", *GROUP_METADATA_KEYS), where)
        group_id = _req_label(group["group_id"], f"{where}.group_id")
        _require(group_id not in seen, "E_DUPLICATE_RECORD",
                 f"duplicate inventory group: {group_id}")
        seen.add(group_id)
        row = {"group_id": group_id}
        for key in GROUP_METADATA_KEYS:
            if key in ("support", "covered_bytes", "eos_count"):
                row[key] = _req_int(group[key], f"{where}.{key}")
            else:
                row[key] = _req_label(group[key], f"{where}.{key}")
        _require(row["split"] in ("validation", "val"), "E_SPLIT",
                 f"{where}.split must be validation/val")
        _require(row["support"] > 0, "E_DENOMINATOR",
                 f"{where}.support must be positive")
        _require(row["covered_bytes"] > 0, "E_DENOMINATOR",
                 f"{where}.covered_bytes must be positive")
        _require(row["eos_count"] >= 0, "E_DENOMINATOR",
                 f"{where}.eos_count must be non-negative")
        canonical_rows.append(row)
    canonical_rows.sort(key=lambda item: item["group_id"])
    actual = sha256_bytes(canonical_bytes(canonical_rows))
    _require(actual == digest, "E_INVENTORY",
             "group inventory SHA-256 does not match its rows")
    return frozenset(seen), "frozen_inventory"


def _validate_manifest(manifest: dict, caps: Caps) -> tuple[frozenset[str] | None, str, list[dict]]:
    _req_keys(manifest, ("kind", "schema", "evidence_id", "source", "identity",
                         "checkpoints", "attestation", "cost_boundary"),
              "manifest")
    _require(manifest["kind"] == "manifest", "E_KIND", "manifest kind mismatch")
    _require(manifest["schema"] == SCHEMA, "E_SCHEMA",
             f"manifest schema must be {SCHEMA}")
    _req_label(manifest["evidence_id"], "manifest.evidence_id")
    for key in ("test_data", "test_split_used"):
        if manifest.get(key) is True:
            _fail("E_TEST_DATA", f"manifest.{key} must not use sealed test data")

    source = _req_obj(manifest["source"], "manifest.source")
    _req_keys(source, ("family_id", "source_id", "source_sha256",
                       "permitted_difference", "control"), "manifest.source")
    _req_label(source["family_id"], "manifest.source.family_id")
    _req_label(source["source_id"], "manifest.source.source_id")
    _req_hash(source["source_sha256"], "manifest.source.source_sha256")
    difference = _req_obj(source["permitted_difference"],
                          "manifest.source.permitted_difference")
    _req_keys(difference, ("field", "values"),
              "manifest.source.permitted_difference")
    _req_label(difference["field"], "manifest.source.permitted_difference.field")
    values = _req_obj(difference["values"],
                      "manifest.source.permitted_difference.values")
    _require(len(values) == 2, "E_TREATMENTS",
             "paired evidence requires exactly two treatment values")
    for name, value in values.items():
        _req_label(name, "manifest.source.permitted_difference.values key")
        _require(value is None or type(value) in (str, int, float, bool),
                 "E_TYPE", "treatment value must be a JSON scalar")
        if type(value) is float:
            _require(math.isfinite(value), "E_NONFINITE",
                     "treatment value must be finite")
    control = _req_label(source["control"], "manifest.source.control")
    _require(control in values, "E_CONTROL",
             "manifest.source.control must be a declared treatment")
    _require(len({canonical_json(value) for value in values.values()}) == 2,
             "E_TREATMENTS", "treatment values must be distinct")

    identity = _req_obj(manifest["identity"], "manifest.identity")
    _req_keys(identity, ("tokenizer_sha256", "manifest_sha256",
                         "validation_cohort_sha256", "precision",
                         "measurement_boundary"), "manifest.identity")
    for key in ("tokenizer_sha256", "manifest_sha256",
                "validation_cohort_sha256"):
        _req_hash(identity[key], f"manifest.identity.{key}")
    _req_str(identity["precision"], "manifest.identity.precision")
    _req_str(identity["measurement_boundary"],
             "manifest.identity.measurement_boundary")

    checkpoints = _req_list(manifest["checkpoints"], "manifest.checkpoints")
    _require(1 <= len(checkpoints) <= caps.max_milestones, "E_CAP_MILESTONES",
             f"checkpoint count must be 1..{caps.max_milestones}")
    labels: set[str] = set()
    nominal_targets: list[int] = []
    for index, item in enumerate(checkpoints):
        where = f"manifest.checkpoints[{index}]"
        item = _req_obj(item, where)
        _req_keys(item, ("label", "nominal_targets", "max_overshoot"), where)
        label = _req_label(item["label"], f"{where}.label")
        nominal = _req_int(item["nominal_targets"], f"{where}.nominal_targets")
        overshoot = _req_int(item["max_overshoot"], f"{where}.max_overshoot")
        _require(nominal > 0, "E_TYPE",
                 f"{where}.nominal_targets must be positive")
        _require(overshoot >= 0, "E_TYPE",
                 f"{where}.max_overshoot must be non-negative")
        _require(label not in labels, "E_DUPLICATE_RECORD",
                 f"duplicate checkpoint label: {label}")
        labels.add(label)
        nominal_targets.append(nominal)
    _require(all(left < right for left, right in
                 zip(nominal_targets, nominal_targets[1:])),
             "E_MONOTONIC", "checkpoint nominal targets must strictly increase")

    if "preregistered" in manifest:
        preregistered = _req_obj(manifest["preregistered"],
                                 "manifest.preregistered")
        allowed = {"bpb_threshold", "margin", "registered_before_outcomes"}
        _require(set(preregistered) <= allowed, "E_PREREG",
                 f"manifest.preregistered has unknown keys: "
                 f"{sorted(set(preregistered) - allowed)}")
        threshold = preregistered.get("bpb_threshold")
        margin = preregistered.get("margin")
        if threshold is not None:
            threshold = _req_num(threshold,
                                 "manifest.preregistered.bpb_threshold")
            _require(threshold > 0, "E_TYPE",
                     "preregistered BPB threshold must be positive")
        if margin is not None:
            margin = _req_num(margin, "manifest.preregistered.margin")
            _require(margin >= 0, "E_TYPE",
                     "preregistered margin must be non-negative")
        if threshold is not None or margin is not None:
            _require(_req_bool(preregistered.get("registered_before_outcomes",
                                                 False),
                               "manifest.preregistered.registered_before_outcomes"),
                     "E_PREREG",
                     "threshold/margin must be registered before outcomes")

    if "bootstrap" in manifest:
        boot = _req_obj(manifest["bootstrap"], "manifest.bootstrap")
        _req_keys(boot, ("seed", "replicates"), "manifest.bootstrap")
        seed = _req_int(boot["seed"], "manifest.bootstrap.seed")
        replicates = _req_int(boot["replicates"],
                              "manifest.bootstrap.replicates")
        _require(0 <= seed < 2 ** 32, "E_TYPE", "bootstrap seed out of range")
        _require(1 <= replicates <= caps.max_bootstrap_replicates,
                 "E_CAP_BOOTSTRAP", "bootstrap replicates out of range")

    if "minimum_group_coverage" in manifest:
        coverage = _req_int(manifest["minimum_group_coverage"],
                            "manifest.minimum_group_coverage")
        _require(1 <= coverage <= 10_000, "E_TYPE",
                 "minimum_group_coverage out of range")

    cost_boundary = _validate_cost_boundary(manifest["cost_boundary"],
                                            "manifest.cost_boundary")
    attestations = _validate_attestation(manifest)
    inventory, inventory_status = _validate_inventory(manifest, caps)
    return inventory, inventory_status, attestations


def _validate_runs(records: Sequence[dict], manifest: dict,
                   caps: Caps) -> dict[str, dict]:
    source = manifest["source"]
    difference = source["permitted_difference"]
    field = difference["field"]
    values = difference["values"]
    checkpoints = {item["label"]: item for item in manifest["checkpoints"]}
    cost_boundary = manifest["cost_boundary"]
    runs: dict[str, dict] = {}
    for index, run in enumerate(records):
        where = f"run[{index}]"
        _req_keys(run, ("kind", "run_id", "treatment", "seed", "checkpoint",
                        "nominal_targets", "target_overshoot", "actual_targets",
                        "wall_seconds", "device", "host", "status",
                        "cost_boundary"), where)
        _require(run["kind"] == "run", "E_KIND", f"{where} kind mismatch")
        run_id = _req_label(run["run_id"], f"{where}.run_id")
        _require(run_id not in runs, "E_DUPLICATE_RECORD",
                 f"duplicate run_id: {run_id}")
        treatment = _req_label(run["treatment"], f"{where}.treatment")
        _require(treatment in values, "E_TREATMENT",
                 f"{where}.treatment not declared: {treatment}")
        seed = _req_int(run["seed"], f"{where}.seed")
        _require(seed > 0, "E_TYPE", f"{where}.seed must be positive")
        checkpoint = _req_label(run["checkpoint"], f"{where}.checkpoint")
        _require(checkpoint in checkpoints, "E_CHECKPOINT",
                 f"{where}.checkpoint not declared: {checkpoint}")
        nominal = _req_int(run["nominal_targets"], f"{where}.nominal_targets")
        declared = checkpoints[checkpoint]
        _require(nominal == declared["nominal_targets"], "E_TARGETS",
                 f"{where}.nominal_targets does not match checkpoint "
                 f"{checkpoint}")
        overshoot = _req_int(run["target_overshoot"],
                             f"{where}.target_overshoot")
        _require(0 <= overshoot <= declared["max_overshoot"], "E_OVERSHOOT",
                 f"{where}.target_overshoot exceeds the preregistered "
                 f"maximum for {checkpoint}")
        actual = _req_int(run["actual_targets"], f"{where}.actual_targets")
        _require(actual == nominal + overshoot, "E_TARGETS",
                 f"{where}.actual_targets must equal nominal + overshoot")
        _req_str(run["device"], f"{where}.device")
        _req_str(run["host"], f"{where}.host")
        status = _req_str(run["status"], f"{where}.status")
        _require(status in ("measured", "missing"), "E_STATUS",
                 f"{where}.status must be measured or missing")
        _require(field in run, "E_TREATMENT",
                 f"{where} missing declared permitted-difference field {field}")
        _require(_same_json(run[field], values[treatment]), "E_TREATMENT",
                 f"{where}.{field} does not match declared value for "
                 f"{treatment}")
        run_cost = _validate_cost_boundary(run["cost_boundary"],
                                           f"{where}.cost_boundary")
        _require(run_cost == cost_boundary, "E_COST",
                 f"{where}.cost_boundary differs from the manifest")

        wall = run["wall_seconds"]
        if status == "missing":
            _req_str(run.get("missing_reason"), f"{where}.missing_reason")
            _require(wall is None or _is_number(wall), "E_TYPE",
                     f"{where}.wall_seconds must be null or finite")
            _require(wall is None or wall >= 0, "E_TYPE",
                     f"{where}.wall_seconds must be non-negative")
        else:
            wall = _req_num(wall, f"{where}.wall_seconds")
            _require(wall > 0, "E_TYPE",
                     f"{where}.wall_seconds must be positive")
            if cost_boundary["kind"] == "full_wall":
                _require("actual" not in run or run["actual"] is True,
                         "E_COST",
                         f"{where} full-wall cost must be actual, not a "
                         "reconstruction")
            identity = _req_obj(run.get("identity"), f"{where}.identity")
            _req_keys(identity, IDENTITY_KEYS, f"{where}.identity")
            for key in IDENTITY_KEYS:
                _req_hash(identity[key], f"{where}.identity.{key}")
            prefix = _req_obj(run.get("prefix"), f"{where}.prefix")
            _req_keys(prefix, ("length", "sha256"), f"{where}.prefix")
            length = _req_int(prefix["length"], f"{where}.prefix.length")
            _require(length == actual, "E_PREFIX",
                     f"{where}.prefix.length must equal actual_targets")
            _req_hash(prefix["sha256"], f"{where}.prefix.sha256")
            parent = run.get("parent_prefix_sha256")
            _require(parent is None or (isinstance(parent, str)
                                        and bool(HEX64.fullmatch(parent))),
                     "E_PREFIX",
                     f"{where}.parent_prefix_sha256 invalid")
        runs[run_id] = run

    _require(bool(runs), "E_MISSING", "at least one run record is required")
    seeds = sorted({run["seed"] for run in runs.values()})
    _require(len(seeds) <= caps.max_seeds, "E_CAP_SEEDS",
             f"seed count exceeds {caps.max_seeds}")
    treatments = set(values)
    for seed in seeds:
        for treatment in treatments:
            sequence = sorted((run for run in runs.values()
                               if run["seed"] == seed
                               and run["treatment"] == treatment),
                              key=lambda item: item["nominal_targets"])
            _require(bool(sequence), "E_UNMATCHED_ARM",
                     f"missing arm seed={seed} treatment={treatment}")
            labels = [run["checkpoint"] for run in sequence]
            _require(len(labels) == len(set(labels)), "E_DUPLICATE_RECORD",
                     f"duplicate checkpoint for seed={seed} "
                     f"treatment={treatment}")
            _require(set(labels) == set(checkpoints), "E_MISSING_CHECKPOINT",
                     f"seed={seed} treatment={treatment} missing checkpoints")
            actual_values = [run["actual_targets"] for run in sequence]
            _require(all(left < right for left, right in
                         zip(actual_values, actual_values[1:])),
                     "E_MONOTONIC",
                     f"actual exposure must strictly increase for seed={seed} "
                     f"treatment={treatment}")
            measured_walls = [run["wall_seconds"] for run in sequence
                              if run["status"] == "measured"]
            _require(all(left < right for left, right in
                         zip(measured_walls, measured_walls[1:])),
                     "E_MONOTONIC",
                     f"wall time must strictly increase for seed={seed} "
                     f"treatment={treatment}")
            prior = None
            for run in sequence:
                if run["status"] != "measured":
                    continue
                parent = run.get("parent_prefix_sha256")
                if prior is None:
                    _require(parent is None, "E_PREFIX",
                             f"{run['run_id']} first prefix must have null "
                             "parent")
                else:
                    _require(parent == prior, "E_PREFIX",
                             f"{run['run_id']} prefix parent chain mismatch")
                prior = run["prefix"]["sha256"]

    # Paired arms must share actual exposure and the complete prefix identity
    # at every matched seed/checkpoint, not merely within one arm.
    for seed in seeds:
        for label in checkpoints:
            matched = [run for run in runs.values()
                       if run["seed"] == seed and run["checkpoint"] == label]
            measured = [run for run in matched if run["status"] == "measured"]
            if len(measured) == 2:
                left, right = measured
                _require(left["actual_targets"] == right["actual_targets"],
                         "E_TARGETS",
                         f"seed={seed} checkpoint={label} actual targets "
                         "differ across arms")
                _require(left["prefix"]["sha256"]
                         == right["prefix"]["sha256"], "E_PREFIX",
                         f"seed={seed} checkpoint={label} paired prefix "
                         "digest differs across arms")
                _require(left.get("parent_prefix_sha256")
                         == right.get("parent_prefix_sha256"), "E_PREFIX",
                         f"seed={seed} checkpoint={label} paired parent "
                         "prefix differs across arms")

    # Within a seed, identities are matched across arms and checkpoints.
    for seed in seeds:
        measured = [run for run in runs.values()
                    if run["seed"] == seed and run["status"] == "measured"]
        for key in IDENTITY_KEYS:
            observed = {run["identity"][key] for run in measured}
            _require(len(observed) <= 1, "E_IDENTITY",
                     f"seed={seed} identity mismatch for {key}")
    optimizer = {run["identity"]["optimizer_sha256"]
                 for run in runs.values() if run["status"] == "measured"}
    schedule = {run["identity"]["schedule_sha256"]
                for run in runs.values() if run["status"] == "measured"}
    _require(len(optimizer) <= 1, "E_IDENTITY",
             "optimizer identity differs across seeds")
    _require(len(schedule) <= 1, "E_IDENTITY",
             "schedule identity differs across seeds")
    return runs


def _validate_groups(records: Sequence[dict], runs: Mapping[str, dict],
                     manifest: dict, caps: Caps,
                     expected_group_ids: frozenset[str] | None
                     ) -> dict[str, list[dict]]:
    groups_by_run: dict[str, list[dict]] = {}
    seen: set[tuple[str, str]] = set()
    metadata_by_group: dict[str, dict] = {}
    for index, group in enumerate(records):
        where = f"group[{index}]"
        _req_keys(group, ("kind", "run_id", "group_id", "component_id",
                          "domain", "language", "source", "split", "support",
                          "covered_bytes", "content_nll_nats", "eos_count",
                          "eos_correct", "eos_nll_nats"), where)
        _require(group["kind"] == "group", "E_KIND", f"{where} kind mismatch")
        run_id = _req_label(group["run_id"], f"{where}.run_id")
        _require(run_id in runs, "E_GROUP", f"{where} unknown run_id: {run_id}")
        _require(runs[run_id]["status"] == "measured", "E_GROUP",
                 f"{where} group attached to missing run: {run_id}")
        group_id = _req_label(group["group_id"], f"{where}.group_id")
        key = (run_id, group_id)
        _require(key not in seen, "E_DUPLICATE_RECORD",
                 f"duplicate group record: {run_id}/{group_id}")
        seen.add(key)
        _req_label(group["component_id"], f"{where}.component_id")
        _req_label(group["domain"], f"{where}.domain")
        _req_label(group["language"], f"{where}.language")
        _req_label(group["source"], f"{where}.source")
        split = _req_str(group["split"], f"{where}.split")
        if (split == "test" or group.get("is_test") is True
                or group.get("test") is True):
            _fail("E_TEST_DATA", f"{where} test data is not permitted")
        _require(split in ("validation", "val"), "E_SPLIT",
                 f"{where}.split must be validation/val; test is sealed")
        support = _req_int(group["support"], f"{where}.support")
        covered = _req_int(group["covered_bytes"], f"{where}.covered_bytes")
        nll = _req_num(group["content_nll_nats"],
                       f"{where}.content_nll_nats")
        eos_count = _req_int(group["eos_count"], f"{where}.eos_count")
        eos_correct = _req_int(group["eos_correct"], f"{where}.eos_correct")
        eos_nll = _req_num(group["eos_nll_nats"], f"{where}.eos_nll_nats")
        _require(support > 0, "E_DENOMINATOR",
                 f"{where}.support must be positive")
        _require(covered > 0, "E_DENOMINATOR",
                 f"{where}.covered_bytes must be positive")
        _require(nll >= 0, "E_DENOMINATOR",
                 f"{where}.content_nll_nats must be non-negative")
        _require(eos_count >= 0, "E_DENOMINATOR",
                 f"{where}.eos_count must be non-negative")
        _require(0 <= eos_correct <= eos_count, "E_DENOMINATOR",
                 f"{where}.eos_correct must be within 0..eos_count")
        _require(eos_nll >= 0, "E_DENOMINATOR",
                 f"{where}.eos_nll_nats must be non-negative")
        if eos_count == 0:
            _require(eos_correct == 0 and eos_nll == 0, "E_EOS_DENOMINATOR",
                     f"{where} zero EOS denominator requires zero EOS metrics")
        groups_by_run.setdefault(run_id, []).append(group)
        metadata = {"group_id": group_id}
        for name in GROUP_METADATA_KEYS:
            metadata[name] = group[name]
        if group_id in metadata_by_group:
            _require(_same_json(metadata_by_group[group_id], metadata),
                     "E_GROUP_DRIFT",
                     f"group {group_id} metadata differs across runs")
        else:
            metadata_by_group[group_id] = metadata

    _require(len(seen) <= caps.max_groups, "E_CAP_GROUPS",
             f"group count exceeds {caps.max_groups}")
    measured_runs = [run for run in runs.values() if run["status"] == "measured"]
    for run in measured_runs:
        _require(bool(groups_by_run.get(run["run_id"])), "E_MISSING_GROUPS",
                 f"measured run has no groups: {run['run_id']}")

    # All measured runs must describe exactly the same validation inventory,
    # including the same support/covered-byte/component metadata.
    expected = expected_group_ids
    for run in measured_runs:
        observed = {group["group_id"] for group in
                    groups_by_run.get(run["run_id"], [])}
        if expected is not None:
            missing = sorted(expected - observed)
            extra = sorted(observed - expected)
            _require(not missing, "E_MISSING_GROUPS",
                     f"{run['run_id']} missing frozen inventory groups: "
                     f"{missing[:5]}")
            _require(not extra, "E_EXTRA_GROUPS",
                     f"{run['run_id']} has groups outside the frozen "
                     f"inventory: {extra[:5]}")
        if measured_runs:
            reference = {group["group_id"] for group in
                         groups_by_run[measured_runs[0]["run_id"]]}
            _require(observed == reference, "E_UNMATCHED_GROUP",
                     f"{run['run_id']} validation membership differs from "
                     "the first measured run")
    return groups_by_run


def load_evidence(inputs: Iterable[str | Path], caps: Caps | None = None,
                  expected_files: Mapping[str, str] | None = None) -> Bundle:
    """Load and fully validate a bounded v2 evidence bundle."""
    caps = caps or Caps()
    paths = _collect_paths(inputs, caps)
    records, files, total_bytes = _iter_records(paths, caps, expected_files)
    manifests: list[dict] = []
    run_records: list[dict] = []
    group_records: list[dict] = []
    for record in records:
        kind = record.get("kind")
        if kind == "manifest":
            manifests.append(record)
        elif kind == "run":
            run_records.append(record)
        elif kind == "group":
            group_records.append(record)
        else:
            _fail("E_KIND", f"unknown evidence record kind: {kind!r}")
    _require(len(manifests) == 1, "E_MANIFEST",
             "exactly one manifest record is required")
    manifest = manifests[0]
    inventory, inventory_status, _ = _validate_manifest(manifest, caps)
    runs = _validate_runs(run_records, manifest, caps)
    groups_by_run = _validate_groups(group_records, runs, manifest, caps,
                                     inventory)
    return Bundle(manifest=manifest, runs=runs, groups=group_records,
                  groups_by_run=groups_by_run, input_files=files,
                  input_bytes=total_bytes, record_count=len(records),
                  inventory_status=inventory_status,
                  expected_group_ids=inventory)


def _manifest_bootstrap(manifest: dict) -> tuple[int, int]:
    config = manifest.get("bootstrap", {})
    return (int(config.get("seed", DEFAULT_BOOTSTRAP_SEED)),
            int(config.get("replicates", DEFAULT_BOOTSTRAP_REPLICATES)))


def _manifest_coverage(manifest: dict) -> int:
    return int(manifest.get("minimum_group_coverage",
                            DEFAULT_MIN_GROUP_COVERAGE))


def _run_metrics(run: dict, groups: Sequence[dict]) -> dict:
    nll = math.fsum(group["content_nll_nats"] for group in groups)
    covered = sum(group["covered_bytes"] for group in groups)
    bpb = nll / (math.log(2.0) * covered)
    group_bpbs = [group["content_nll_nats"]
                  / (math.log(2.0) * group["covered_bytes"])
                  for group in groups]
    eos_count = sum(group["eos_count"] for group in groups)
    eos_correct = sum(group["eos_correct"] for group in groups)
    eos_nll = math.fsum(group["eos_nll_nats"] for group in groups)
    return {
        "groups": len(groups),
        "content_nll_nats": nll,
        "covered_utf8_bytes": covered,
        "bpb": bpb,
        "mean_group_bpb_diagnostic": statistics.fmean(group_bpbs),
        "eos": {
            "count": eos_count,
            "correct": eos_correct,
            "accuracy": eos_correct / eos_count if eos_count else None,
            "nll_nats": eos_nll,
            "mean_nll_nats": eos_nll / eos_count if eos_count else None,
        },
        "wall_seconds": run["wall_seconds"],
        "nominal_targets": run["nominal_targets"],
        "target_overshoot": run["target_overshoot"],
        "actual_targets": run["actual_targets"],
        "device": run["device"],
        "host": run["host"],
    }


def _paired_rows(bundle: Bundle) -> list[dict]:
    manifest = bundle.manifest
    values = manifest["source"]["permitted_difference"]["values"]
    control = manifest["source"]["control"]
    treatment = next(name for name in values if name != control)
    rows: list[dict] = []
    for seed in sorted({run["seed"] for run in bundle.runs.values()}):
        for checkpoint in manifest["checkpoints"]:
            label = checkpoint["label"]
            control_run = next(
                (run for run in bundle.runs.values()
                 if run["seed"] == seed and run["treatment"] == control
                 and run["checkpoint"] == label
                 and run["status"] == "measured"), None)
            treatment_run = next(
                (run for run in bundle.runs.values()
                 if run["seed"] == seed and run["treatment"] == treatment
                 and run["checkpoint"] == label
                 and run["status"] == "measured"), None)
            if control_run is None or treatment_run is None:
                continue
            control_metrics = _run_metrics(
                control_run, bundle.groups_by_run[control_run["run_id"]])
            treatment_metrics = _run_metrics(
                treatment_run, bundle.groups_by_run[treatment_run["run_id"]])
            delta = treatment_metrics["bpb"] - control_metrics["bpb"]
            relative = ((control_metrics["bpb"] - treatment_metrics["bpb"])
                        / control_metrics["bpb"]
                        if control_metrics["bpb"] > 0 else None)
            rows.append({
                "seed": seed,
                "checkpoint": label,
                "nominal_targets": checkpoint["nominal_targets"],
                "actual_targets": control_run["actual_targets"],
                "control_run": control_run["run_id"],
                "treatment_run": treatment_run["run_id"],
                "control_bpb": control_metrics["bpb"],
                "treatment_bpb": treatment_metrics["bpb"],
                "delta_bpb": delta,
                "relative_reduction": relative,
                "relative_reduction_percent": relative * 100
                if relative is not None else None,
                "direction": ("treatment_lower" if delta < 0 else
                              "treatment_higher" if delta > 0 else "equal"),
                "control_metrics": control_metrics,
                "treatment_metrics": treatment_metrics,
            })
    return rows


def _cell_rows(bundle: Bundle, paired: Sequence[dict], dimension: str,
               minimum_coverage: int) -> list[dict]:
    rows: list[dict] = []
    for pair in paired:
        control_run = bundle.runs[pair["control_run"]]
        treatment_run = bundle.runs[pair["treatment_run"]]
        control_groups = bundle.groups_by_run[control_run["run_id"]]
        treatment_groups = bundle.groups_by_run[treatment_run["run_id"]]
        values = sorted({group[dimension] for group in control_groups})
        for value in values:
            left = [group for group in control_groups
                    if group[dimension] == value]
            right = [group for group in treatment_groups
                     if group[dimension] == value]
            available = len(left) == len(right) and len(left) >= minimum_coverage
            row = {
                "seed": pair["seed"],
                "checkpoint": pair["checkpoint"],
                "dimension": dimension,
                "value": value,
                "groups": len(left),
                "minimum_group_coverage": minimum_coverage,
                "available": available,
                "reason": None if available else (
                    "unmatched_group_count" if len(left) != len(right)
                    else "below_minimum_group_coverage"),
            }
            if available:
                left_metrics = _run_metrics(control_run, left)
                right_metrics = _run_metrics(treatment_run, right)
                delta = right_metrics["bpb"] - left_metrics["bpb"]
                relative = ((left_metrics["bpb"] - right_metrics["bpb"])
                            / left_metrics["bpb"]
                            if left_metrics["bpb"] > 0 else None)
                row.update({
                    "control_bpb": left_metrics["bpb"],
                    "treatment_bpb": right_metrics["bpb"],
                    "delta_bpb": delta,
                    "relative_reduction": relative,
                    "relative_reduction_percent": relative * 100
                    if relative is not None else None,
                    "control_nll_nats": left_metrics["content_nll_nats"],
                    "treatment_nll_nats": right_metrics["content_nll_nats"],
                    "covered_utf8_bytes": left_metrics["covered_utf8_bytes"],
                })
            rows.append(row)
    return rows


def _unit_sums(groups: Sequence[dict]) -> dict[str, tuple[float, int]]:
    sums: dict[str, tuple[float, int]] = {}
    for group in groups:
        unit = group["component_id"]
        nll, covered = sums.get(unit, (0.0, 0))
        sums[unit] = (nll + group["content_nll_nats"],
                      covered + group["covered_bytes"])
    return sums


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bootstrap(paired: Sequence[dict], bundle: Bundle, seed: int,
               replicates: int, caps: Caps) -> list[dict]:
    by_seed: dict[int, list[dict]] = {}
    for row in paired:
        by_seed.setdefault(row["seed"], []).append(row)
    results: list[dict] = []
    for seed_value in sorted(by_seed):
        rows = sorted(by_seed[seed_value],
                      key=lambda item: item["actual_targets"])
        checkpoints = [row["checkpoint"] for row in rows]
        unit_maps: dict[str, dict[str, dict[str, tuple[float, int]]]] = {}
        units: set[str] | None = None
        reason = None
        for row in rows:
            control = _unit_sums(bundle.groups_by_run[row["control_run"]])
            treatment = _unit_sums(bundle.groups_by_run[row["treatment_run"]])
            if set(control) != set(treatment):
                reason = "unmatched_component_sets"
                break
            current = set(control)
            if units is None:
                units = current
            elif current != units:
                reason = "component_sets_differ_across_milestones"
                break
            unit_maps[row["checkpoint"]] = {"control": control,
                                            "treatment": treatment}
        group_count = (max(len(bundle.groups_by_run[row["control_run"]])
                           for row in rows) if rows else 0)
        if reason is None and units is not None and len(units) > caps.max_bootstrap_units:
            reason = "component_count_exceeds_bootstrap_cap"
        if reason is None and group_count > caps.max_bootstrap_units:
            reason = "group_count_exceeds_bootstrap_cap"
        if reason is None and units is not None and not 1 <= replicates <= caps.max_bootstrap_replicates:
            reason = "bootstrap_replicates_out_of_range"
        if reason is not None or units is None:
            results.append({
                "seed": seed_value,
                "available": False,
                "reason": reason,
                "component_count": len(units) if units is not None else None,
                "group_count": group_count,
                "note": "No silent subsampling; interval unavailable.",
            })
            continue
        unit_list = sorted(units)
        rng = random.Random(seed)
        deltas: dict[str, list[float]] = {checkpoint: []
                                          for checkpoint in checkpoints}
        for _ in range(replicates):
            sample = [unit_list[rng.randrange(len(unit_list))]
                      for _ in range(len(unit_list))]
            for checkpoint in checkpoints:
                control_nll = control_bytes = 0.0
                treatment_nll = treatment_bytes = 0.0
                for unit in sample:
                    nll, covered = unit_maps[checkpoint]["control"][unit]
                    control_nll += nll
                    control_bytes += covered
                    nll, covered = unit_maps[checkpoint]["treatment"][unit]
                    treatment_nll += nll
                    treatment_bytes += covered
                control_bpb = control_nll / (math.log(2.0) * control_bytes)
                treatment_bpb = treatment_nll / (math.log(2.0) * treatment_bytes)
                deltas[checkpoint].append(treatment_bpb - control_bpb)
        intervals: dict[str, dict] = {}
        point_by_checkpoint = {row["checkpoint"]: row["delta_bpb"]
                               for row in rows}
        for checkpoint in checkpoints:
            values = deltas[checkpoint]
            intervals[checkpoint] = {
                "point_delta_bpb": point_by_checkpoint[checkpoint],
                "ci95_low": _percentile(values, 0.025),
                "ci95_high": _percentile(values, 0.975),
                "replicate_count": len(values),
            }
        results.append({
            "seed": seed_value,
            "available": True,
            "component_count": len(unit_list),
            "group_count": group_count,
            "unit": "component_id",
            "replicates": replicates,
            "bootstrap_seed": seed,
            "checkpoints": checkpoints,
            "intervals": intervals,
            "note": ("Fixed-seed conditional interval over matched components; "
                     "shared resample across milestones and arms. It is not "
                     "seed-level variability or a population/significance "
                     "claim."),
        })
    return results


def _seed_summary(paired: Sequence[dict]) -> list[dict]:
    by_checkpoint: dict[str, list[dict]] = {}
    for row in paired:
        by_checkpoint.setdefault(row["checkpoint"], []).append(row)
    summaries: list[dict] = []
    for checkpoint in sorted(by_checkpoint,
                             key=lambda label: by_checkpoint[label][0]
                             ["actual_targets"]):
        rows = by_checkpoint[checkpoint]
        reductions = [row["relative_reduction_percent"] for row in rows
                      if row["relative_reduction_percent"] is not None]
        summary = {
            "checkpoint": checkpoint,
            "actual_targets": rows[0]["actual_targets"],
            "seed_count": len(rows),
            "seeds": [row["seed"] for row in rows],
            "relative_reduction_percent_values": reductions,
            "available": len(reductions) >= 1,
            "inferential": False,
            "note": ("Descriptive paired seed values only; no population or "
                     "significance claim." if len(reductions) < 3 else
                     "Three or more seeds: descriptive mean/SD/range only; "
                     "not a population or significance claim."),
        }
        if reductions:
            summary["mean_relative_reduction_percent"] = statistics.fmean(
                reductions)
            summary["min_relative_reduction_percent"] = min(reductions)
            summary["max_relative_reduction_percent"] = max(reductions)
            summary["range_percent"] = max(reductions) - min(reductions)
            summary["sample_sd_percent"] = (statistics.stdev(reductions)
                                            if len(reductions) >= 3 else None)
        summaries.append(summary)
    return summaries


def _exposure_contrast(bundle: Bundle, paired: Sequence[dict]) -> dict:
    manifest = bundle.manifest
    configured = manifest.get("exposure_contrast")
    if configured:
        low, high = configured["low"], configured["high"]
    else:
        by_nominal = {item["nominal_targets"]: item["label"]
                      for item in manifest["checkpoints"]}
        low, high = by_nominal.get(6_000_000), by_nominal.get(24_000_000)
    if not low or not high:
        return {"available": False,
                "reason": "6M/24M checkpoints not present"}
    by_seed: dict[int, dict[str, dict]] = {}
    for row in paired:
        by_seed.setdefault(row["seed"], {})[row["checkpoint"]] = row
    results: list[dict] = []
    for seed in sorted(by_seed):
        rows = by_seed[seed]
        if low not in rows or high not in rows:
            results.append({"seed": seed, "available": False,
                            "reason": "missing_exposure_checkpoint"})
            continue
        low_row, high_row = rows[low], rows[high]
        low_groups_control = {group["group_id"]: group for group in
                              bundle.groups_by_run[low_row["control_run"]]}
        low_groups_treatment = {group["group_id"]: group for group in
                                bundle.groups_by_run[low_row["treatment_run"]]}
        high_groups_control = {group["group_id"]: group for group in
                               bundle.groups_by_run[high_row["control_run"]]}
        high_groups_treatment = {group["group_id"]: group for group in
                                 bundle.groups_by_run[high_row["treatment_run"]]}
        same = (set(low_groups_control) == set(high_groups_control)
                and set(low_groups_treatment) == set(high_groups_treatment))
        if same:
            for group_id in low_groups_control:
                for key in ("covered_bytes", "support", "eos_count"):
                    same = same and _same_json(
                        low_groups_control[group_id][key],
                        high_groups_control[group_id][key])
                    same = same and _same_json(
                        low_groups_treatment[group_id][key],
                        high_groups_treatment[group_id][key])
        if not same:
            results.append({
                "seed": seed,
                "available": False,
                "reason": "unmatched_groups_across_exposure_checkpoints",
            })
            continue
        contrast = high_row["delta_bpb"] - low_row["delta_bpb"]
        results.append({
            "seed": seed,
            "available": True,
            "low_checkpoint": low,
            "high_checkpoint": high,
            "low_delta_bpb": low_row["delta_bpb"],
            "high_delta_bpb": high_row["delta_bpb"],
            "delta_high_minus_low": contrast,
            "delta24M_minus_delta6M": contrast,
        })
    return {
        "available": bool(results) and all(row["available"] for row in results),
        "low_checkpoint": low,
        "high_checkpoint": high,
        "causal_claim": False,
        "note": ("Matched-checkpoint descriptive contrast only; historical "
                 "cross-cohort comparisons are not causal."),
        "seeds": results,
    }


def _time_to_quality(bundle: Bundle) -> dict:
    manifest = bundle.manifest
    preregistered = manifest.get("preregistered", {})
    threshold = preregistered.get("bpb_threshold")
    margin = preregistered.get("margin")
    if threshold is None:
        return {
            "available": False,
            "reason": "no preregistered BPB threshold",
            "threshold": None,
            "margin": margin,
            "arms": [],
            "decision": {"available": False,
                         "reason": "threshold/adoption disabled"},
        }
    results: list[dict] = []
    for seed in sorted({run["seed"] for run in bundle.runs.values()}):
        for treatment in manifest["source"]["permitted_difference"]["values"]:
            sequence = sorted((run for run in bundle.runs.values()
                               if run["seed"] == seed
                               and run["treatment"] == treatment),
                              key=lambda item: item["actual_targets"])
            if any(run["status"] != "measured" for run in sequence):
                results.append({"seed": seed, "treatment": treatment,
                                "available": False,
                                "reason": "missing measured checkpoint"})
                continue
            rows = []
            for run in sequence:
                metrics = _run_metrics(run,
                                       bundle.groups_by_run[run["run_id"]])
                rows.append((run, metrics["bpb"]))
            reached = None
            for index, (run, bpb) in enumerate(rows):
                if bpb <= threshold:
                    reached = (index, run, bpb)
                    break
            if reached is None:
                last_run, last_bpb = rows[-1]
                results.append({
                    "seed": seed,
                    "treatment": treatment,
                    "available": True,
                    "threshold": threshold,
                    "margin": margin,
                    "reached": False,
                    "right_censored": True,
                    "right_censored_at_wall_seconds":
                        last_run["wall_seconds"],
                    "right_censored_at_actual_targets":
                        last_run["actual_targets"],
                    "upper_bound_wall_seconds": None,
                    "last_observed_bpb": last_bpb,
                    "note": ("Unreached at the final measured checkpoint; "
                             "right-censored, no interpolation."),
                })
            else:
                index, run, bpb = reached
                previous = rows[index - 1][0] if index > 0 else None
                lower = previous["wall_seconds"] if previous is not None else 0.0
                results.append({
                    "seed": seed,
                    "treatment": treatment,
                    "available": True,
                    "threshold": threshold,
                    "margin": margin,
                    "reached": True,
                    "right_censored": False,
                    "checkpoint": run["checkpoint"],
                    "actual_targets": run["actual_targets"],
                    "observed_bpb": bpb,
                    "interval_lower_wall_seconds": lower,
                    "interval_upper_wall_seconds": run["wall_seconds"],
                    "note": ("Crossing interval-censored between measured "
                             "checkpoints; no observed interpolation."),
                })
    return {
        "available": True,
        "threshold": threshold,
        "margin": margin,
        "margin_note": ("Preregistered margin is reported separately from "
                        "measured outcomes; no acceptance decision is made."),
        "decision": {"available": False,
                     "reason": "descriptive threshold crossing only"},
        "arms": results,
    }


def _pareto(bundle: Bundle, paired: Sequence[dict]) -> dict:
    manifest = bundle.manifest
    if manifest["cost_boundary"]["kind"] != "full_wall":
        return {
            "available": False,
            "ranking_available": False,
            "reason": "cost boundary is reconstructed, not actual full wall",
            "comparisons": [],
        }
    comparisons: list[dict] = []
    for row in paired:
        control = row["control_metrics"]
        treatment = row["treatment_metrics"]
        control_bpb = control["bpb"]
        treatment_bpb = treatment["bpb"]
        control_wall = control["wall_seconds"]
        treatment_wall = treatment["wall_seconds"]
        quality = ("control" if control_bpb < treatment_bpb else
                   "treatment" if treatment_bpb < control_bpb else "tie")
        cost = ("control" if control_wall < treatment_wall else
                "treatment" if treatment_wall < control_wall else "tie")
        treatment_dominates = (treatment_bpb <= control_bpb
                               and treatment_wall <= control_wall
                               and (treatment_bpb < control_bpb
                                    or treatment_wall < control_wall))
        control_dominates = (control_bpb <= treatment_bpb
                             and control_wall <= treatment_wall
                             and (control_bpb < treatment_bpb
                                  or control_wall < treatment_wall))
        dominance = ("treatment" if treatment_dominates else
                     "control" if control_dominates else
                     "equal" if control_bpb == treatment_bpb
                     and control_wall == treatment_wall else "tradeoff")
        comparisons.append({
            "seed": row["seed"],
            "checkpoint": row["checkpoint"],
            "control_bpb": control_bpb,
            "treatment_bpb": treatment_bpb,
            "control_wall_seconds": control_wall,
            "treatment_wall_seconds": treatment_wall,
            "quality_winner": quality,
            "cost_winner": cost,
            "dominance": dominance,
            "available": True,
        })
    missing = any(run["status"] != "measured"
                  for run in bundle.runs.values())
    quality_values = sorted({row["quality_winner"] for row in comparisons})
    cost_values = sorted({row["cost_winner"] for row in comparisons})
    dominance_values = sorted({row["dominance"] for row in comparisons})
    return {
        "available": bool(comparisons) and not missing,
        "measurement_boundary":
            manifest["identity"]["measurement_boundary"],
        "comparisons": comparisons,
        "ranking_available": bool(comparisons) and not missing,
        "ranking_note": ("No ranking when any arm/checkpoint is missing or "
                         "measurement boundaries are incomplete." if missing
                         else "Ranking is descriptive and limited to this "
                         "boundary."),
        "quality_winner_values": quality_values,
        "cost_winner_values": cost_values,
        "dominance_values": dominance_values,
        "metric_dependent": bool(set(quality_values) != set(cost_values)),
        "ranking_reversal": len(quality_values) > 1 or len(cost_values) > 1,
        "unstable": len(dominance_values) > 1,
    }


def audit_bundle(bundle: Bundle, caps: Caps | None = None) -> dict:
    """Compute the independent v2 report for a validated bundle."""
    caps = caps or Caps()
    manifest = bundle.manifest
    values = manifest["source"]["permitted_difference"]["values"]
    control = manifest["source"]["control"]
    treatment = next(name for name in values if name != control)
    bootstrap_seed, bootstrap_replicates = _manifest_bootstrap(manifest)
    minimum_coverage = _manifest_coverage(manifest)
    paired = _paired_rows(bundle)

    runs = []
    for run in sorted(bundle.runs.values(),
                      key=lambda item: (item["seed"], item["treatment"],
                                        item["actual_targets"])):
        row = {
            "run_id": run["run_id"],
            "seed": run["seed"],
            "treatment": run["treatment"],
            "checkpoint": run["checkpoint"],
            "nominal_targets": run["nominal_targets"],
            "target_overshoot": run["target_overshoot"],
            "actual_targets": run["actual_targets"],
            "status": run["status"],
            "device": run["device"],
            "host": run["host"],
            "wall_seconds": run["wall_seconds"],
            "cost_boundary": run["cost_boundary"],
        }
        if run["status"] == "measured":
            row["metrics"] = _run_metrics(
                run, bundle.groups_by_run[run["run_id"]])
        else:
            row["missing_reason"] = run.get("missing_reason")
        runs.append(row)

    missing = [
        {"run_id": run["run_id"], "seed": run["seed"],
         "treatment": run["treatment"], "checkpoint": run["checkpoint"],
         "reason": run.get("missing_reason")}
        for run in bundle.runs.values() if run["status"] != "measured"
    ]
    status = "incomplete" if missing else "valid"
    preregistered = manifest.get("preregistered", {})
    threshold = preregistered.get("bpb_threshold")
    margin = preregistered.get("margin")
    limitations = [
        "Input bytes were hashed exactly as parsed; source, tokenizer, "
        "checkpoint and prefix hashes are reported attestations and were not "
        "independently replayed against external artifacts.",
        "The paired bootstrap is a fixed-seed conditional interval over "
        "matched components; it is not seed-level or population uncertainty.",
        "One or two seeds are descriptive only; three seeds permit descriptive "
        "mean/SD/range, not a significance or equivalence claim.",
        "Architecture-by-exposure contrasts compare exact matched checkpoints "
        "only and are not causal historical cohort comparisons.",
        "No test split is accepted; test data must remain sealed.",
        "No model was run; all metrics are derived from supplied evidence.",
        "Group completeness is claimed only when an independently frozen "
        "inventory is supplied and matched exactly.",
        "Threshold crossing and adoption decisions are disabled when no "
        "preregistered BPB threshold is supplied.",
    ]
    report = {
        "schema": REPORT_SCHEMA,
        "evidence_id": manifest["evidence_id"],
        "status": status,
        "verification": {
            "raw_replayed_evidence": {
                "input_files": bundle.input_files,
                "input_bytes": bundle.input_bytes,
                "record_count": bundle.record_count,
                "bytes_hashed_exactly_as_parsed": True,
                "expected_file_hashes_checked": True,
            },
            "attestations": _validate_attestation(manifest),
            "note": ("Raw input bytes and external hash attestations are "
                     "separate. Attestations are format/chain checked but are "
                     "not independently replayed."),
        },
        "caps": {
            "input_bytes": caps.max_input_bytes,
            "record_bytes": caps.max_record_bytes,
            "records": caps.max_records,
            "groups": caps.max_groups,
            "seeds": caps.max_seeds,
            "milestones": caps.max_milestones,
            "bootstrap_units": caps.max_bootstrap_units,
            "bootstrap_replicates": caps.max_bootstrap_replicates,
            "json_depth": caps.max_json_depth,
            "integer_bits": caps.max_integer_bits,
        },
        "manifest": {
            "source_family": manifest["source"]["family_id"],
            "source_id": manifest["source"]["source_id"],
            "source_sha256": manifest["source"]["source_sha256"],
            "control": control,
            "treatment": treatment,
            "permitted_difference": manifest["source"]["permitted_difference"],
            "identity": manifest["identity"],
            "checkpoints": manifest["checkpoints"],
            "preregistered": {
                "bpb_threshold": threshold,
                "margin": margin,
                "registered_before_outcomes":
                    preregistered.get("registered_before_outcomes"),
                "decision_available": False,
            },
            "cost_boundary": manifest["cost_boundary"],
            "group_inventory_status": bundle.inventory_status,
            "group_inventory_completeness_claim":
                bundle.inventory_status == "frozen_inventory",
            "bootstrap": {
                "seed": bootstrap_seed,
                "replicates": bootstrap_replicates,
            },
            "minimum_group_coverage": minimum_coverage,
        },
        "runs": runs,
        "paired": paired,
        "cells": {
            dimension: _cell_rows(bundle, paired, dimension, minimum_coverage)
            for dimension in ("domain", "language", "source")
        },
        "bootstrap": _bootstrap(paired, bundle, bootstrap_seed,
                                bootstrap_replicates, caps),
        "seed_summary": _seed_summary(paired),
        "architecture_by_exposure": _exposure_contrast(bundle, paired),
        "time_to_quality": _time_to_quality(bundle),
        "pareto": _pareto(bundle, paired),
        "decision": {
            "adoption": {
                "available": False,
                "reason": ("no reviewed adoption rule; descriptive evidence "
                           "only"),
            },
            "threshold": {
                "available": threshold is not None,
                "reason": (None if threshold is not None
                           else "no preregistered BPB threshold"),
            },
        },
        "missing": missing,
        "errors": [],
        "limitations": limitations,
    }
    return report


def audit_error(exc: EvidenceError, inputs: Iterable[str | Path]) -> dict:
    names = [Path(item).name for item in inputs]
    return {
        "schema": REPORT_SCHEMA,
        "status": "invalid",
        "verification": {
            "input_arguments": names,
            "raw_replayed_evidence": None,
            "attestations": [],
        },
        "errors": [{"code": exc.code, "detail": exc.detail}],
        "missing": [],
        "limitations": [
            "The bundle failed closed before metrics were computed.",
            "No model was run and no input bytes were interpreted as truth.",
        ],
    }


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report_markdown(report: dict) -> str:
    lines = [f"# T0084 evidence audit — {report.get('evidence_id', 'invalid input')}",
             "",
             f"- **Status:** `{report.get('status')}`",
             f"- **Schema:** `{report.get('schema')}`"]
    verification = report.get("verification", {})
    raw = verification.get("raw_replayed_evidence")
    if raw:
        lines += [f"- **Raw input bytes:** {raw.get('input_bytes')}",
                  f"- **Records:** {raw.get('record_count')}",
                  "- **Raw bytes hashed exactly as parsed:** "
                  f"`{raw.get('bytes_hashed_exactly_as_parsed')}`",
                  "- **Attestations:** reported, not independently replayed"]
    if report.get("errors"):
        lines += ["", "## Errors"]
        for error in report["errors"]:
            lines.append(f"- `{error['code']}` — {error['detail']}")
        lines += ["", "## Limitations"]
        lines += [f"- {item}" for item in report.get("limitations", [])]
        return "\n".join(lines) + "\n"

    manifest = report["manifest"]
    lines += ["", "## Manifest",
              f"- Control/treatment: `{manifest['control']}` / "
              f"`{manifest['treatment']}`",
              f"- Measurement boundary: "
              f"`{manifest['identity']['measurement_boundary']}`",
              f"- Precision: `{manifest['identity']['precision']}`",
              f"- Cost boundary: `{manifest['cost_boundary']['kind']}`",
              f"- Group inventory: `{manifest['group_inventory_status']}`",
              f"- Preregistered BPB threshold: "
              f"{_fmt(manifest['preregistered']['bpb_threshold'])}",
              f"- Preregistered margin: "
              f"{_fmt(manifest['preregistered']['margin'])}"]
    if report.get("paired"):
        lines += ["", "## Primary paired content BPB",
                  "| Seed | Checkpoint | Nominal | Actual | Control | "
                  "Treatment | Delta | Relative |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for row in report["paired"]:
            relative = (f"{row['relative_reduction_percent']:.3f}%"
                        if row["relative_reduction_percent"] is not None
                        else "unavailable")
            lines.append(
                f"| {row['seed']} | {row['checkpoint']} | "
                f"{row['nominal_targets']} | {row['actual_targets']} | "
                f"{row['control_bpb']:.6f} | {row['treatment_bpb']:.6f} | "
                f"{row['delta_bpb']:+.6f} | {relative} |")
    if report.get("bootstrap"):
        lines += ["", "## Fixed-seed paired bootstrap",
                  "| Seed | Available | Components | Replicates | Note |",
                  "|---:|---|---:|---:|---|"]
        for row in report["bootstrap"]:
            lines.append(f"| {row['seed']} | {row['available']} | "
                         f"{_fmt(row.get('component_count'))} | "
                         f"{_fmt(row.get('replicates'))} | "
                         f"{row.get('note', row.get('reason', ''))} |")
    if report.get("seed_summary"):
        lines += ["", "## Seed summary (descriptive)",
                  "| Checkpoint | Seeds | Mean relative | Sample SD | Range |",
                  "|---|---:|---:|---:|---:|"]
        for row in report["seed_summary"]:
            lines.append(f"| {row['checkpoint']} | {row['seed_count']} | "
                         f"{_fmt(row.get('mean_relative_reduction_percent'))} | "
                         f"{_fmt(row.get('sample_sd_percent'))} | "
                         f"{_fmt(row.get('range_percent'))} |")
    exposure = report.get("architecture_by_exposure", {})
    if exposure.get("available"):
        lines += ["", "## Architecture-by-exposure contrast",
                  f"`{exposure['high_checkpoint']}` delta − "
                  f"`{exposure['low_checkpoint']}` delta (not causal):"]
        for row in exposure.get("seeds", []):
            if row.get("available"):
                lines.append(f"- seed {row['seed']}: "
                             f"{row['delta24M_minus_delta6M']:+.6f} BPB")
    t2q = report.get("time_to_quality", {})
    if t2q:
        lines += ["", "## Time to preregistered BPB threshold",
                  f"Available: `{t2q.get('available')}`; threshold "
                  f"{_fmt(t2q.get('threshold'))}, margin "
                  f"{_fmt(t2q.get('margin'))}; crossings are "
                  "interval-censored."]
        for row in t2q.get("arms", []):
            if not row.get("available"):
                lines.append(f"- seed {row['seed']} `{row['treatment']}`: "
                             "unavailable")
            elif row["reached"]:
                lines.append(f"- seed {row['seed']} `{row['treatment']}`: "
                             f"{row['checkpoint']} in "
                             f"[{row['interval_lower_wall_seconds']:.2f}, "
                             f"{row['interval_upper_wall_seconds']:.2f}] s")
            else:
                lines.append(f"- seed {row['seed']} `{row['treatment']}`: "
                             "right-censored at "
                             f"{row['right_censored_at_wall_seconds']:.2f} s")
    pareto = report.get("pareto", {})
    lines += ["", "## Pareto/ranking sensitivity",
              f"- Ranking available: `{pareto.get('ranking_available')}`",
              f"- Metric-dependent: `{pareto.get('metric_dependent')}`",
              f"- Ranking reversal: `{pareto.get('ranking_reversal')}`",
              f"- Unstable across cells: `{pareto.get('unstable')}`",
              f"- {pareto.get('ranking_note', pareto.get('reason', ''))}"]
    lines += ["", "## Decision",
              f"- Adoption: `{report['decision']['adoption']['available']}` "
              f"({report['decision']['adoption']['reason']})",
              f"- Threshold: `{report['decision']['threshold']['available']}`"]
    lines += ["", "## Limitations"]
    lines += [f"- {item}" for item in report.get("limitations", [])]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit("Use t0084_audit.py")
