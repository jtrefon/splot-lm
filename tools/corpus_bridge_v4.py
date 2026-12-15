"""Portable canonical ``splot-doc-v1`` JSONL -> tokenized stream bridge (T0054).

This is an independent, synthetic-testable bridge. It does not read T0051 raw
corpora or depend on private acquisition paths. The format is versioned
``splot-pretraining-stream-v4`` and supports V8192/V16384/V32768 with uint16
tokens, stable special IDs and a lossless token-byte table.

Admission is fail-closed: every document carries item-level immutable source
revision, licence/evidence, attribution and family pins validated against a
registry. Exact, normalised and near duplicates are rejected across all splits.
Transitive family components may not cross splits. Test data is written under a
sealed handle that the training reader never exposes.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

FORMAT = "splot-pretraining-stream-v4"
VERSION = 1
SEQUENCE_LENGTH = 512
SUPPORTED_VOCABS = (8192, 16384, 32768)
TOKEN_DTYPE = "uint16"
MAX_SEGMENT_TOKENS = 510
MAX_RECORD_BYTES = 4 * 1024 * 1024
MAX_SHARD_BYTES = 256 * 1024 * 1024
MAX_PAGE_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_REGISTRY_BYTES = 8 * 1024 * 1024
MAX_TOKEN_TABLE_BYTES = 8 * 1024 * 1024
MAX_GROUPS = 65536
MAX_PAGES = 65536
PAGE_CACHE_BYTES = 8 * 1024 * 1024
PAGE_CACHE_PAGES = 8
DEFAULT_BLOCK_PAGE = 2048
DEFAULT_DOCUMENT_PAGE = 4096
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_IDS = {0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>",
               4: "<res0>", 5: "<res1>", 6: "<res2>", 7: "<res3>"}
IGNORE = -100
SPLITS = ("train", "validation", "test")
SPLIT_ORDER = {name: index for index, name in enumerate(SPLITS)}
DOMAINS = ("general", "literature", "history", "geography", "math",
           "physical_science", "life_science", "engineering", "programming",
           "systems", "social_science", "education")
LANGUAGES = ("pl", "en", "code", "mixed")
DERIVATIONS = ("original", "translation", "parallel", "derived")
SCHEDULE_VERSION = 2
DOC_SCHEMA = "splot-doc-v1"
REGISTRY_SCHEMA = "splot-bridge-registry-v1"
TOKEN_TABLE_SCHEMA = "splot-token-bytes-v1"
LABEL_SEMANTICS = ("offset1 and offset2 targets stay inside one document; "
                   "BOS predicts first content token, final content predicts EOS, "
                   "boundary/padding targets are -100; no cross-document labels")
REVISION_RE = re.compile(
    r"^(sha256:[0-9a-f]{64}|archive-sha256:[0-9a-f]{64}|git:[0-9a-f]{40}|tag:[0-9a-f]{40}"
    r"|arxiv:[0-9]{4}\.[0-9]{4,5}v[0-9]+|doi:10\.[^\s]+)$")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,127}$")
UTC_RE = re.compile(r"^20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class BridgeError(ValueError):
    """Invalid registry, document, duplicate, family or stream state."""


def _require(condition, message):
    if not condition:
        raise BridgeError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _hex64(value, name):
    _require(isinstance(value, str) and len(value) == 64
             and all(ch in "0123456789abcdef" for ch in value),
             f"{name} must be 64 lowercase hex characters")
    return value


def _int(value, name, minimum=0, maximum=None):
    _require(type(value) is int and value >= minimum,
             f"{name} must be int >= {minimum}")
    if maximum is not None:
        _require(value <= maximum, f"{name} exceeds {maximum}")
    return value


def _safe_rel(name):
    _require(isinstance(name, str) and name and not name.startswith("/"),
             "unsafe relative path")
    parts = name.split("/")
    _require(all(part not in ("", ".", "..") for part in parts), "unsafe path")
    _require("\\" not in name and "\x00" not in name, "unsafe path")
    _require(not re.search(r"(^|/)\.", name), "hidden path is not allowed")
    return name


def _token_table(values, vocab_size):
    _require(vocab_size in SUPPORTED_VOCABS, "unsupported vocabulary size")
    _require(isinstance(values, (list, tuple)) and len(values) == vocab_size,
             "token table vocabulary mismatch")
    table = []
    for value in values:
        if isinstance(value, str):
            try:
                value = bytes.fromhex(value)
            except ValueError as exc:
                raise BridgeError("token table value is not hex") from exc
        _require(isinstance(value, bytes), "token table values must be bytes")
        table.append(value)
    return tuple(table)


def load_token_table(path, vocab_size):
    data = Path(path).read_bytes()
    _require(len(data) <= MAX_TOKEN_TABLE_BYTES, "token table exceeds cap")
    value = json.loads(data.decode("utf-8"))
    _require(canonical(value) == data, "token table is not canonical")
    _require(value.get("schema") == TOKEN_TABLE_SCHEMA
             and value.get("version") == 1
             and value.get("vocab_size") == vocab_size,
             "token table schema/vocabulary mismatch")
    table = _token_table(value.get("token_bytes"), vocab_size)
    _validate_specials(table, vocab_size)
    return table, data


def _validate_specials(table, vocab_size):
    for index, name in SPECIAL_IDS.items():
        _require(index < vocab_size, "special ID outside vocabulary")
        _require(table[index] in (b"", name.encode("ascii")),
                 "special token bytes are invalid")


def _simhash64(text):
    words = re.findall(r"\S+", text.lower())
    if not words:
        return 0
    width = min(13, len(words))
    counters = [0] * 64
    for index in range(max(1, len(words) - width + 1)):
        shingle = " ".join(words[index:index + width])
        value = int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"),
                                               digest_size=8).digest(), "big")
        for bit in range(64):
            counters[bit] += 1 if (value >> bit) & 1 else -1
    result = 0
    for bit in range(64):
        if counters[bit] >= 0:
            result |= 1 << bit
    return result


def _normalized_hash(text):
    return sha256_bytes(re.sub(r"\W+", "", text.casefold()).encode("utf-8"))


def _near_duplicate(connection, value):
    for band in range(8):
        bucket = (value >> (band * 8)) & 0xFF
        rows = connection.execute(
            "SELECT simhash FROM near_band WHERE band=? AND value=?",
            (band, bucket)).fetchall()
        for (previous,) in rows:
            previous &= (1 << 64) - 1
            if (value ^ previous).bit_count() <= 3:
                return True
    return False


def _insert_near(connection, value):
    stored = value - (1 << 64) if value >= (1 << 63) else value
    for band in range(8):
        connection.execute(
            "INSERT INTO near_band(band,value,simhash) VALUES(?,?,?)",
            (band, (value >> (band * 8)) & 0xFF, stored))


def _validate_registry(value):
    _require(isinstance(value, dict)
             and value.get("schema") == REGISTRY_SCHEMA
             and value.get("version") == 1,
             "registry schema is invalid")
    _require(set(value) == {"schema", "version", "sources"},
             "registry keys are invalid")
    sources = value["sources"]
    _require(isinstance(sources, list) and sources, "registry sources are empty")
    _require(len(sources) <= 4096, "too many registry sources")
    result = {}
    for source in sources:
        _require(isinstance(source, dict), "registry source is invalid")
        source_id = source.get("source_id")
        _require(isinstance(source_id, str) and SLUG_RE.match(source_id),
                 "source ID is not a slug")
        _require(source_id not in result, "duplicate source ID")
        _require(isinstance(source.get("source_family"), str)
                 and SLUG_RE.match(source["source_family"]),
                 "source family is not a slug")
        _require(isinstance(source.get("source_url"), str)
                 and source["source_url"].startswith("https://"),
                 "source URL must be https")
        _require(isinstance(source.get("allowed_domains"), list)
                 and source["allowed_domains"]
                 and all(item in DOMAINS for item in source["allowed_domains"]),
                 "allowed domains are invalid")
        _require(isinstance(source.get("allowed_languages"), list)
                 and source["allowed_languages"]
                 and all(item in LANGUAGES and item != "mixed"
                         for item in source["allowed_languages"]),
                 "allowed languages are invalid")
        if "pins" in source:
            _require(set(source) == {"source_id", "source_family", "source_url",
                                     "allowed_domains", "allowed_languages",
                                     "pins"}, "pinned source keys are invalid")
            pins = source["pins"]
            _require(isinstance(pins, list) and pins, "source pins are empty")
            normalized_pins = []
            for pin in pins:
                required = {"revision", "license_id", "license_version",
                            "license_url", "license_evidence_sha256",
                            "attribution", "item_url_prefix",
                            "allowed_derivations"}
                _require(isinstance(pin, dict) and set(pin) == required,
                         "source pin keys are invalid")
                _require(REVISION_RE.match(pin["revision"]),
                         "source pin revision is not immutable")
                _require(isinstance(pin["license_url"], str)
                         and pin["license_url"].startswith("https://"),
                         "pin licence URL must be https")
                _require(isinstance(pin["item_url_prefix"], str)
                         and pin["item_url_prefix"].startswith("https://"),
                         "pin item URL prefix must be https")
                _hex64(pin["license_evidence_sha256"], "pin licence evidence")
                _require(isinstance(pin["attribution"], str)
                         and pin["attribution"].strip(),
                         "pin attribution is required")
                _require(isinstance(pin["allowed_derivations"], list)
                         and all(item in DERIVATIONS
                                 for item in pin["allowed_derivations"]),
                         "pin derivations are invalid")
                normalized_pins.append(dict(pin))
            result[source_id] = {**source, "pins": normalized_pins}
        else:
            required = {"source_id", "source_family", "revision", "license_id",
                        "license_version", "license_url",
                        "license_evidence_sha256", "attribution",
                        "allowed_domains", "allowed_languages",
                        "allowed_derivations", "item_url_prefix", "source_url"}
            _require(set(source) == required, "registry source keys are invalid")
            _require(REVISION_RE.match(source["revision"]),
                     "source revision is not immutable")
            _require(source["license_url"].startswith("https://"),
                     "licence URL must be https")
            _require(source["item_url_prefix"].startswith("https://"),
                     "item URL prefix must be https")
            _hex64(source["license_evidence_sha256"], "licence evidence")
            _require(isinstance(source["attribution"], str)
                     and source["attribution"].strip(),
                     "attribution is required")
            _require(isinstance(source["allowed_derivations"], list)
                     and all(item in DERIVATIONS
                             for item in source["allowed_derivations"]),
                     "allowed derivations are invalid")
            result[source_id] = source
    return result

def load_registry(path):
    data = Path(path).read_bytes()
    _require(len(data) <= MAX_REGISTRY_BYTES, "registry exceeds cap")
    value = json.loads(data.decode("utf-8"))
    _require(canonical(value) == data, "registry is not canonical")
    _validate_registry(value)
    return value, data


def _validate_document(record, registry, vocab_size, allow_adapter=False):
    _require(isinstance(record, dict), "document is not an object")
    required = {"schema", "doc_id", "source_id", "group_id", "source_url",
                "revision", "license_id", "license_evidence_sha256",
                "attribution", "language", "domain", "subdomain", "genre",
                "split", "content_sha256", "text", "provenance"}
    _require(set(record) in (required, required | {"items"},
                              required | {"items", "component_id"},
                              required | {"component_id"}),
             "document schema/keys are invalid")
    _require(record["schema"] == DOC_SCHEMA, "document schema is invalid")
    _require(record["source_id"] in registry, "document source is unknown")
    _require(record["split"] in SPLITS, "document split is invalid")
    _require(record["language"] in LANGUAGES, "document language is invalid")
    _require(record["domain"] in DOMAINS, "document domain is invalid")
    _require(isinstance(record["subdomain"], str) and record["subdomain"],
             "subdomain is required")
    _require(isinstance(record["genre"], str) and record["genre"],
             "genre is required")
    _require(isinstance(record["text"], str) and record["text"].strip(),
             "text is empty")
    _require(not CONTROL_RE.search(record["text"]),
             "text contains control characters")
    raw = record["text"].encode("utf-8")
    _require(len(raw) <= MAX_RECORD_BYTES, "document exceeds record cap")
    _require(record["content_sha256"] == sha256_bytes(raw),
             "document content hash mismatch")
    if "items" in record:
        items = record["items"]
        _require(isinstance(items, list) and items
                 and len(items) <= 4096, "document items are invalid")
        _require("".join(item.get("text", "") for item in items) == record["text"],
                 "document items do not reconstruct text")
        for item in items:
            _require(isinstance(item, dict)
                     and set(item) == {"text", "item_sha256"},
                     "document item schema is invalid")
            _require(isinstance(item["text"], str) and item["text"],
                     "document item text is empty")
            _require(item["item_sha256"]
                     == sha256_bytes(item["text"].encode("utf-8")),
                     "document item hash mismatch")
    source = registry[record["source_id"]]
    if "pins" in source:
        _require(allow_adapter, "pinned registry requires adapter mode")
        matches = [pin for pin in source["pins"]
                   if pin["revision"] == record["revision"]
                   and pin["license_id"] == record["license_id"]
                   and pin["license_evidence_sha256"]
                   == record["license_evidence_sha256"]
                   and pin["attribution"] == record["attribution"]]
        _require(len(matches) == 1, "document does not match exactly one source pin")
        pin = matches[0]
        _require(record["source_url"].startswith("https://"),
                 "document source_url must be https")
        _require(record["language"] in source["allowed_languages"],
                 "document language is not allowed by source")
        _require(record["domain"] in source["allowed_domains"],
                 "document domain is not allowed by source")
        _require(record["provenance"]["source_revision"] == pin["revision"],
                 "provenance revision mismatch")
        _require(record["provenance"]["license_id"] == pin["license_id"]
                 and record["provenance"]["license_version"]
                 == pin["license_version"]
                 and record["provenance"]["license_url"] == pin["license_url"]
                 and record["provenance"]["license_evidence_sha256"]
                 == pin["license_evidence_sha256"],
                 "provenance licence pins mismatch")
        _require(record["provenance"]["attribution"] == pin["attribution"],
                 "provenance attribution mismatch")
        _require(record["provenance"]["derivation"] in pin["allowed_derivations"],
                 "derivation is not allowed")
        _require(record["provenance"]["item_url"].startswith(
            pin["item_url_prefix"]), "item URL is not pinned to the registry prefix")
        _require(isinstance(record.get("component_id"), str)
                 and record["component_id"], "component ID is required in adapter mode")
        _require(record["provenance"].get("component_id") == record["component_id"],
                 "component ID mismatch")
    else:
        for key in ("revision", "license_id", "license_evidence_sha256",
                    "attribution"):
            _require(record[key] == source[key], f"document {key} disagrees with registry")
        _require(record["source_url"] == source["source_url"],
                 "document source_url disagrees with registry")
        _require(record["language"] in source["allowed_languages"],
                 "document language is not allowed by source")
        _require(record["domain"] in source["allowed_domains"],
                 "document domain is not allowed by source")
    provenance = record["provenance"]
    _require(isinstance(provenance, dict), "provenance is invalid")
    core = {"source_family", "source_revision", "record_id", "item_sha256",
            "item_url", "license_id", "license_version", "license_url",
            "license_evidence_sha256", "license_basis", "attribution",
            "derivation", "parent_record_id", "family_keys", "retrieved_utc"}
    _require(core <= set(provenance), "provenance core fields are missing")
    _require(set(provenance) <= core | {"author", "author_death_year",
                                        "translator_death_years", "edition",
                                        "territorial_basis", "raw_bytes", "notes",
                                        "component_id", "source_group_id"},
             "provenance has unknown fields")
    _require(provenance["source_family"] == source["source_family"],
             "provenance source family mismatch")
    if "pins" not in source:
        _require(provenance["source_revision"] == source["revision"],
                 "provenance revision mismatch")
        _require(provenance["license_id"] == source["license_id"]
                 and provenance["license_version"] == source["license_version"]
                 and provenance["license_url"] == source["license_url"]
                 and provenance["license_evidence_sha256"]
                 == source["license_evidence_sha256"],
                 "provenance licence pins mismatch")
        _require(provenance["attribution"] == source["attribution"],
                 "provenance attribution mismatch")
        _require(isinstance(provenance["license_basis"], str)
                 and provenance["license_basis"].strip(),
                 "licence basis is required")
        _require(provenance["derivation"] in DERIVATIONS
                 and provenance["derivation"] in source["allowed_derivations"],
                 "derivation is not allowed")
        _require(isinstance(provenance["item_url"], str)
                 and provenance["item_url"].startswith(source["item_url_prefix"]),
                 "item URL is not pinned to the registry prefix")
    _require(isinstance(provenance["record_id"], str)
             and provenance["record_id"], "record ID is invalid")
    _hex64(provenance["item_sha256"], "item raw hash")
    _require(allow_adapter or provenance["item_sha256"] == record["content_sha256"],
             "item hash mismatch")
    _require(UTC_RE.match(provenance["retrieved_utc"]),
             "retrieved_utc is invalid")
    family_keys = provenance["family_keys"]
    _require(isinstance(family_keys, list) and family_keys
             and all(isinstance(key, str) and key and not key.isspace()
                     for key in family_keys),
             "family keys are invalid")
    _require(allow_adapter or record["group_id"] in family_keys,
             "group_id must be a family key")
    _require(isinstance(provenance["parent_record_id"], str),
             "parent_record_id is invalid")
    identity = {
        "source_id": record["source_id"],
        "source_family": provenance["source_family"],
        "source_revision": provenance["source_revision"],
        "record_id": provenance["record_id"],
        "parent_record_id": provenance["parent_record_id"],
        "derivation": provenance["derivation"],
    }
    if allow_adapter:
        identity.pop("source_family")
        identity_bytes = json.dumps(identity, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")
    else:
        identity_bytes = canonical(identity)
    _require(record["doc_id"] == sha256_bytes(identity_bytes),
             "doc_id is not the canonical item identity")
    _require(isinstance(record["group_id"], str) and record["group_id"],
             "group ID is invalid")
    return source, raw, identity


def _tokenize(text, tokenizer, table, vocab_size):
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        ids = list(encoded.ids)
    except Exception as exc:
        raise BridgeError("tokenizer failed") from exc
    _require(ids and all(type(token) is int and 8 <= token < vocab_size
                         for token in ids),
             "tokenizer produced an invalid content token")
    raw = b"".join(table[token] for token in ids)
    _require(raw == text.encode("utf-8"),
             "tokenization is not lossless against the byte table")
    return ids


def build_bridge(jsonl_path, registry_path, token_table_path, tokenizer,
                 out_dir, *, corpus_id, vocab_size, tokenizer_artifact_sha256,
                 allow_adapter=False, tokenizer_sha256=None,
                 block_page_size=DEFAULT_BLOCK_PAGE,
                 document_page_size=DEFAULT_DOCUMENT_PAGE,
                 max_shard_bytes=MAX_SHARD_BYTES,
                 max_page_bytes=MAX_PAGE_BYTES,
                 skip_near_dedup=False):
    """Build a v4 stream from one canonical JSONL file.

    The input is externally sorted through SQLite; no full corpus is held in
    memory. Duplicate/family rejection is fatal and reported, not silently
    skipped.
    """
    _require(vocab_size in SUPPORTED_VOCABS, "unsupported vocabulary size")
    _require(isinstance(tokenizer, object), "tokenizer is missing")
    _hex64(tokenizer_artifact_sha256, "tokenizer artifact SHA")
    if tokenizer_sha256 is not None:
        _hex64(tokenizer_sha256, "tokenizer SHA")
    out_dir = Path(out_dir)
    _require(out_dir.parent.is_dir() and not out_dir.parent.is_symlink(),
             "output parent is invalid")
    _require(not out_dir.exists(), "output path exists")
    registry_value, registry_bytes = load_registry(registry_path)
    registry = _validate_registry(registry_value)
    table, table_bytes = load_token_table(token_table_path, vocab_size)
    jsonl_path = Path(jsonl_path)
    _require(jsonl_path.is_file() and not jsonl_path.is_symlink(),
             "JSONL input is not a regular file")
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging-",
                                    dir=out_dir.parent))
    connection = None
    try:
        (staging / "blocks").mkdir()
        (staging / "documents").mkdir()
        (staging / "sealed").mkdir()
        (staging / "registry.json").write_bytes(registry_bytes)
        (staging / "token-bytes.json").write_bytes(table_bytes)
        connection = sqlite3.connect(staging / "staging.sqlite")
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("CREATE TABLE records(seq INTEGER PRIMARY KEY, "
                           "split_order INTEGER, split TEXT, group_id TEXT, "
                           "doc_id TEXT UNIQUE, source_id TEXT, payload BLOB, "
                           "exact TEXT, normalized TEXT, simhash INTEGER)")
        connection.execute("CREATE TABLE exact(hash TEXT PRIMARY KEY, doc_id TEXT)")
        connection.execute("CREATE TABLE normalized(hash TEXT PRIMARY KEY, doc_id TEXT)")
        connection.execute("CREATE TABLE near_band(band INTEGER, value INTEGER, "
                           "simhash INTEGER)")
        connection.execute("CREATE INDEX near_index ON near_band(band,value)")
        connection.execute("CREATE TABLE family(key TEXT, doc_id TEXT, split TEXT)")
        connection.execute("CREATE INDEX family_key ON family(key)")
        seq = 0
        family_edges = {}
        with jsonl_path.open("rb") as handle:
            for line_number, line in enumerate(handle, 1):
                _require(line.endswith(b"\n"), f"JSONL line {line_number} lacks newline")
                _require(len(line) <= MAX_RECORD_BYTES + 2,
                         f"JSONL line {line_number} exceeds cap")
                try:
                    record = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise BridgeError(f"JSONL line {line_number} is invalid") from exc
                _require(canonical(record) == line[:-1],
                         f"JSONL line {line_number} is not canonical")
                source, raw, identity = _validate_document(record, registry,
                                                           vocab_size,
                                                           allow_adapter=allow_adapter)
                exact = sha256_bytes(raw)
                normalized = _normalized_hash(record["text"])
                if connection.execute("SELECT 1 FROM exact WHERE hash=?",
                                      (exact,)).fetchone():
                    raise BridgeError(f"exact duplicate document: {record['doc_id']}")
                if connection.execute("SELECT 1 FROM normalized WHERE hash=?",
                                      (normalized,)).fetchone():
                    raise BridgeError(f"normalized duplicate document: {record['doc_id']}")
                simhash = _simhash64(record["text"])
                if (not skip_near_dedup
                        and _near_duplicate(connection, simhash)):
                    raise BridgeError(f"near-duplicate document: {record['doc_id']}")
                try:
                    connection.execute(
                        "INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (seq, SPLIT_ORDER[record["split"]], record["split"],
                         record["group_id"], record["doc_id"],
                         record["source_id"], line, exact, normalized,
                         simhash - (1 << 64) if simhash >= (1 << 63) else simhash))
                except sqlite3.IntegrityError as exc:
                    raise BridgeError("duplicate document ID") from exc
                connection.execute("INSERT INTO exact VALUES(?,?)",
                                   (exact, record["doc_id"]))
                connection.execute("INSERT INTO normalized VALUES(?,?)",
                                   (normalized, record["doc_id"]))
                if not skip_near_dedup:
                    _insert_near(connection, simhash)
                keys = set(record["provenance"]["family_keys"])
                if allow_adapter:
                    _require(record.get("component_id"), "component ID is required")
                    keys.add(record["component_id"])
                else:
                    keys.add(record["group_id"])
                    if record["provenance"]["parent_record_id"]:
                        keys.add(record["provenance"]["parent_record_id"])
                for key in keys:
                    connection.execute("INSERT INTO family VALUES(?,?,?)",
                                       (key, record["doc_id"], record["split"]))
                family_edges[record["doc_id"]] = sorted(keys)
                seq += 1
        _require(seq > 0, "input JSONL is empty")
        # Transitive family components may not cross splits.
        parent = {}

        def find(key):
            parent.setdefault(key, key)
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        def union(left, right):
            a, b = find(left), find(right)
            if a != b:
                parent[b] = a

        for doc_id, keys in family_edges.items():
            first = keys[0]
            for key in keys[1:]:
                union(first, key)
        component_splits = {}
        for doc_id, keys in family_edges.items():
            root = find(keys[0])
            component_splits.setdefault(root, set()).add(
                connection.execute("SELECT split FROM records WHERE doc_id=?",
                                   (doc_id,)).fetchone()[0])
        crossing = [root for root, splits in component_splits.items()
                    if len(splits) > 1]
        _require(not crossing,
                 "transitive family component crosses splits")
        family_stats = {"components": len({find(key) for key in parent}),
                        "keys": len(parent), "documents": len(family_edges),
                        "cross_split_components": 0}
        # Metadata-only sorted scan, then one tokenization pass.
        rows = connection.execute(
            "SELECT seq,split,group_id,doc_id,source_id,payload,exact,normalized "
            "FROM records ORDER BY split_order,group_id,doc_id").fetchall()
        connection.commit()
        connection.close()
        connection = None
        all_shards = []
        shard_state = {}
        block_pages, document_pages = [], []
        counts = {split: {"blocks": 0, "valid_tokens": 0, "content_tokens": 0,
                          "ntp_labels": 0, "content_target_bytes": 0}
                  for split in SPLITS}
        by_domain, by_language, by_source = {}, {}, {}
        groups = {}
        block_count = segment_count = document_count = 0
        order_key = None
        current_group = None
        current_block = None
        block_page = document_page = None

        def close_shard(split):
            state = shard_state.pop(split, None)
            if state is None:
                return
            state["handle"].flush()
            os.fsync(state["handle"].fileno())
            state["handle"].close()
            meta = state["meta"]
            meta["sha256"] = state["hasher"].hexdigest()
            meta["tokens"] = state["tokens"]
            _require(meta["bytes"] == meta["tokens"] * 2, "shard byte mismatch")
            all_shards.append(meta)

        def shard_for(split, need):
            state = shard_state.get(split)
            if state is not None and state["bytes"] + need > max_shard_bytes:
                close_shard(split)
                state = None
            if state is None:
                index = sum(1 for item in all_shards if item["split"] == split) \
                    + (1 if split in shard_state else 0)
                prefix = "sealed" if split == "test" else ""
                path = (f"{prefix}/tokens-test-{index:03d}.bin" if split == "test"
                        else f"tokens-{split}-{index:03d}.bin")
                handle = (staging / path).open("wb")
                state = {"handle": handle, "hasher": hashlib.sha256(),
                         "bytes": 0, "tokens": 0,
                         "meta": {"split": split, "path": path, "bytes": 0,
                                  "tokens": 0, "sha256": None}}
                shard_state[split] = state
            return state

        def write_tokens(split, ids):
            state = shard_for(split, len(ids) * 2)
            payload = struct.pack("<" + "H" * len(ids), *ids)
            state["handle"].write(payload)
            state["hasher"].update(payload)
            state["bytes"] += len(payload)
            state["meta"]["bytes"] += len(payload)
            state["tokens"] += len(ids)
            return state["meta"]["path"], state["tokens"] - len(ids)

        def flush_page(page, table, kind):
            if page is None:
                return
            page["handle"].flush()
            os.fsync(page["handle"].fileno())
            page["handle"].close()
            data = (staging / page["path"]).read_bytes()
            _require(len(data) <= max_page_bytes, f"{kind} page exceeds cap")
            table.append({"path": page["path"], "sha256": sha256_bytes(data),
                          "bytes": len(data), "count": page["count"],
                          "first": page["first"], "last": page["last"],
                          "split": page["split"]})

        def flush_block_page():
            nonlocal block_page
            if block_page is None:
                return
            flush_page(block_page, block_pages, "block")
            block_page = None

        def flush_document_page():
            nonlocal document_page
            if document_page is None:
                return
            flush_page(document_page, document_pages, "document")
            document_page = None

        def new_block_page(split):
            nonlocal block_page
            flush_block_page()
            prefix = "sealed/" if split == "test" else "blocks/"
            path = f"{prefix}blocks-{len(block_pages):05d}.jsonl"
            block_page = {"handle": (staging / path).open("wb"), "path": path,
                          "count": 0, "bytes": 0, "first": block_count,
                          "last": None, "split": split}

        def new_document_page(split):
            nonlocal document_page
            flush_document_page()
            prefix = "sealed/" if split == "test" else "documents/"
            path = f"{prefix}documents-{len(document_pages):05d}.jsonl"
            document_page = {"handle": (staging / path).open("wb"),
                             "path": path, "count": 0, "bytes": 0,
                             "first": segment_count, "last": None,
                             "split": split}

        def flush_block():
            nonlocal current_block, block_count
            if current_block is None:
                return
            block = current_block
            block["block_id"] = block_count
            block["domains"] = sorted({ref["domain"] for ref in block["documents"]})
            block["languages"] = sorted({ref["language"]
                                         for ref in block["documents"]})
            block["domain"] = block["domains"][0] if len(block["domains"]) == 1 else "mixed"
            block["language"] = (block["languages"][0]
                                 if len(block["languages"]) == 1 else "mixed")
            split = block["split"]
            if block_page is None or block_page["split"] != split:
                new_block_page(split)
            line = canonical(block)
            _require(len(line) + 1 <= max_page_bytes, "block exceeds page cap")
            block_page["handle"].write(line + b"\n")
            block_page["count"] += 1
            block_page["bytes"] += len(line) + 1
            block_page["last"] = block_count
            _require(block_page["bytes"] <= max_page_bytes, "block page exceeds cap")
            group = groups[block["group_id"]]
            if group["block_count"] == 0:
                group["first_block_id"] = block_count
            group["block_count"] += 1
            entity = counts[split]
            entity["blocks"] += 1
            for table_value, keys in ((by_domain, block["domains"]),
                                      (by_language, block["languages"]),
                                      (by_source, [block["source_id"]])):
                for key in keys:
                    item = table_value.setdefault(key, {})
                    item["blocks"] = item.get("blocks", 0) + 1
            block_count += 1
            if (block_page["count"] >= block_page_size
                    or block_page["bytes"] >= max_page_bytes):
                flush_block_page()
            current_block = None

        for seq_value, split, group_id, doc_id, source_id, payload, exact, normalized in rows:
            record = json.loads(payload)
            _require(record["doc_id"] == doc_id, "staged document changed")
            _require(record["split"] == split, "staged split changed")
            record_key = (SPLIT_ORDER[split], group_id, doc_id)
            if order_key is not None:
                _require(record_key >= order_key, "record sort order is invalid")
            order_key = record_key
            provenance = record["provenance"]
            source = registry[source_id]
            if "items" in record:
                item_ids = [_tokenize(item["text"], tokenizer, table, vocab_size)
                            for item in record["items"]]
                segments = []
                for ids in item_ids:
                    segments.extend(ids[start:start + MAX_SEGMENT_TOKENS]
                                    for start in range(0, len(ids),
                                                       MAX_SEGMENT_TOKENS))
            else:
                ids = _tokenize(record["text"], tokenizer, table, vocab_size)
                segments = [ids[start:start + MAX_SEGMENT_TOKENS]
                            for start in range(0, len(ids), MAX_SEGMENT_TOKENS)]
            if current_group is not None and current_group != group_id:
                flush_block()
            current_group = group_id
            document_count += 1
            for segment_index, segment_ids in enumerate(segments):
                content = b"".join(table[token] for token in segment_ids)
                segment_id = sha256_bytes(
                    f"{doc_id}:{segment_index}:{sha256_bytes(content)}".encode())
                shard_path, offset = write_tokens(split, segment_ids)
                ordinal = segment_count
                segment_count += 1
                ref = {"segment_id": segment_id, "ordinal": ordinal,
                       "shard": shard_path, "offset": offset,
                       "count": len(segment_ids),
                       "content_sha256": sha256_bytes(content),
                       "text_bytes": len(content),
                       "native_id": provenance["record_id"],
                       "domain": record["domain"],
                       "language": record["language"]}
                row = {"schema": "splot-segment-v2",
                       "segment_id": segment_id, "ordinal": ordinal,
                       "doc_id": doc_id, "source_id": source_id,
                       "source_family": source["source_family"],
                       "group_id": group_id, "split": split,
                       "domain": record["domain"],
                       "language": record["language"],
                       "subdomain": record["subdomain"],
                       "genre": record["genre"],
                       "record_id": provenance["record_id"],
                       "item_sha256": provenance["item_sha256"],
                       "component_id": record.get("component_id"),
                       "source_group_id": provenance.get("source_group_id"),
                       "item_url": provenance["item_url"],
                       "license_id": provenance["license_id"],
                       "license_evidence_sha256":
                       provenance["license_evidence_sha256"],
                       "attribution": provenance["attribution"],
                       "retrieved_utc": provenance["retrieved_utc"],
                       "segment_index": segment_index,
                       "shard": shard_path, "token_offset": offset,
                       "token_count": len(segment_ids),
                       "content_sha256": sha256_bytes(content),
                       "text_bytes": len(content)}
                line = canonical(row)
                _require(len(line) + 1 <= max_page_bytes,
                         "document record exceeds page cap")
                if (document_page is not None
                        and document_page["bytes"] + len(line) + 1 > max_page_bytes):
                    flush_document_page()
                if document_page is None or document_page["split"] != split:
                    new_document_page(split)
                document_page["handle"].write(line + b"\n")
                document_page["count"] += 1
                document_page["bytes"] += len(line) + 1
                document_page["last"] = segment_id
                _require(document_page["bytes"] <= max_page_bytes,
                         "document page exceeds cap")
                if (document_page["count"] >= document_page_size
                        or document_page["bytes"] >= max_page_bytes):
                    flush_document_page()
                if current_block is not None:
                    used = current_block["content_tokens"] + 2 * len(
                        current_block["documents"])
                    if used + len(segment_ids) + 2 > SEQUENCE_LENGTH:
                        flush_block()
                if current_block is None:
                    current_block = {"split": split, "source_id": source_id,
                                     "group_id": group_id, "documents": [],
                                     "content_tokens": 0, "valid_tokens": 0,
                                     "ntp_labels": 0}
                current_block["documents"].append(ref)
                current_block["content_tokens"] += len(segment_ids)
                current_block["valid_tokens"] += len(segment_ids) + 2
                current_block["ntp_labels"] += len(segment_ids) + 1
                entity = counts[split]
                entity["content_tokens"] += len(segment_ids)
                entity["valid_tokens"] += len(segment_ids) + 2
                entity["ntp_labels"] += len(segment_ids) + 1
                entity["content_target_bytes"] += len(content)
                if group_id not in groups:
                    groups[group_id] = {"group_id": group_id, "split": split,
                                        "source_id": source_id,
                                        "weight": float(len(ids)),
                                        "first_block_id": None,
                                        "block_count": 0,
                                        "content_tokens": 0, "ntp_labels": 0,
                                        "documents": 0}
                group = groups[group_id]
                _require(group["split"] == split and group["source_id"] == source_id,
                         "group metadata is inconsistent")
                group["content_tokens"] += len(segment_ids)
                group["ntp_labels"] += len(segment_ids) + 1
                for table_value, key in ((by_domain, record["domain"]),
                                         (by_language, record["language"]),
                                         (by_source, source_id)):
                    item = table_value.setdefault(key, {"content_tokens": 0,
                                                        "ntp_labels": 0,
                                                        "content_target_bytes": 0})
                    item["content_tokens"] += len(segment_ids)
                    item["ntp_labels"] += len(segment_ids) + 1
                    item["content_target_bytes"] += len(content)
            if group_id in groups:
                groups[group_id]["documents"] += 1
        flush_block()
        flush_block_page()
        flush_document_page()
        for split in SPLITS:
            close_shard(split)
        ordered_groups = sorted(groups.values(),
                                key=lambda item: (SPLIT_ORDER[item["split"]],
                                                  item["group_id"]))
        _require(sum(group["block_count"] for group in ordered_groups) == block_count,
                 "group blocks do not cover corpus")
        for group in ordered_groups:
            group["weight"] = float(max(1, group["content_tokens"]))
        counts["blocks"] = block_count
        counts["valid_tokens"] = sum(counts[s]["valid_tokens"] for s in SPLITS)
        counts["content_tokens"] = sum(counts[s]["content_tokens"] for s in SPLITS)
        counts["ntp_labels"] = sum(counts[s]["ntp_labels"] for s in SPLITS)
        counts["content_target_bytes"] = sum(counts[s]["content_target_bytes"]
                                             for s in SPLITS)
        counts["documents"] = document_count
        counts["segments"] = segment_count
        counts["by_split"] = {split: counts[split] for split in SPLITS}
        counts["by_domain"] = by_domain
        counts["by_language"] = by_language
        counts["by_source"] = by_source
        counts["by_group"] = {group["group_id"]: {
            "split": group["split"], "blocks": group["block_count"],
            "content_tokens": group["content_tokens"],
            "ntp_labels": group["ntp_labels"], "documents": group["documents"]}
            for group in ordered_groups}
        sealed_shards = [item for item in all_shards if item["split"] == "test"]
        sealed_blocks = [item for item in block_pages if item["split"] == "test"]
        sealed_documents = [item for item in document_pages
                            if item["split"] == "test"]
        seal = {"schema": "splot-test-seal-v1", "version": 1,
                "test_blocks": counts["by_split"]["test"]["blocks"],
                "test_content_tokens": counts["by_split"]["test"]["content_tokens"],
                "test_valid_tokens": counts["by_split"]["test"]["valid_tokens"],
                "test_ntp_labels": counts["by_split"]["test"]["ntp_labels"],
                "test_content_target_bytes":
                counts["by_split"]["test"]["content_target_bytes"],
                "shards": sealed_shards, "block_pages": sealed_blocks,
                "document_pages": sealed_documents,
                "shard_bytes_sha256": sha256_bytes(canonical(sealed_shards)),
                "block_pages_sha256": sha256_bytes(canonical(sealed_blocks)),
                "document_pages_sha256": sha256_bytes(canonical(sealed_documents))}
        seal_bytes = canonical(seal)
        (staging / "sealed/test-seal.json").write_bytes(seal_bytes)
        manifest = {
            "format": FORMAT, "version": VERSION, "corpus_id": corpus_id,
            "sequence_length": SEQUENCE_LENGTH, "vocab_size": vocab_size,
            "token_dtype": TOKEN_DTYPE,
            "tokenizer_artifact_sha256": tokenizer_artifact_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "token_bytes_sha256": sha256_bytes(table_bytes),
            "token_bytes_bytes": len(table_bytes),
            "registry_sha256": sha256_bytes(registry_bytes),
            "registry_bytes": len(registry_bytes),
            "sources_sha256": sha256_bytes(registry_bytes),
            "shards": sorted((item for item in all_shards
                              if item["split"] != "test"),
                             key=lambda item: (item["split"], item["path"])),
            "block_pages": [item for item in block_pages if item["split"] != "test"],
            "document_pages": [item for item in document_pages
                               if item["split"] != "test"],
            "groups": [{key: group[key] for key in
                        ("group_id", "split", "source_id", "weight",
                         "first_block_id", "block_count", "content_tokens",
                         "ntp_labels", "documents")}
                       for group in ordered_groups],
            "sampling_weights": {group["group_id"]: group["weight"]
                                 for group in ordered_groups},
            "counts": counts, "admission": {
                "schema": "splot-bridge-admission-v1", "version": 1,
                "exact_normalized_near_cross_split": True,
                "near_dedup": ("external_prepass"
                               if skip_near_dedup else "bridge"),
                "transitive_family_disjoint": True,
                "item_level_provenance": True,
                "family": family_stats,
            },
            "test_seal": {"path": "sealed/test-seal.json",
                          "sha256": sha256_bytes(seal_bytes),
                          "bytes": len(seal_bytes),
                          "blocks": seal["test_blocks"],
                          "content_tokens": seal["test_content_tokens"],
                          "valid_tokens": seal["test_valid_tokens"],
                          "ntp_labels": seal["test_ntp_labels"]},
            "test_blocks_exposed": False, "test_targets_exposed": False,
            "label_semantics": LABEL_SEMANTICS,
            "schedule_version": SCHEDULE_VERSION,
        }
        manifest_bytes = canonical(manifest)
        _require(len(manifest_bytes) <= MAX_MANIFEST_BYTES, "manifest exceeds cap")
        (staging / "manifest.json").write_bytes(manifest_bytes)
        manifest_sha = sha256_bytes(manifest_bytes)
        dataset = V4Dataset.open(staging, manifest_sha)
        dataset.verify_all_shards()
        os.replace(staging, out_dir)
        return {"manifest_sha256": manifest_sha, "manifest": manifest,
                "counts": counts, "dataset": V4Dataset.open(out_dir, manifest_sha)}
    except BaseException:
        for state in locals().get("shard_state", {}).values():
            try:
                state["handle"].close()
            except Exception:
                pass
        for key in ("block_page", "document_page"):
            page = locals().get(key)
            if page is not None:
                try:
                    page["handle"].close()
                except Exception:
                    pass
        if connection is not None:
            connection.close()
        shutil.rmtree(staging, ignore_errors=True)
        raise


@dataclass(frozen=True)
class Shard:
    split: str
    path: str
    bytes: int
    tokens: int
    sha256: str


@dataclass(frozen=True)
class Page:
    path: str
    sha256: str
    bytes: int
    count: int
    first: object
    last: object
    split: str


class _BoundedCache:
    def __init__(self):
        self.items = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0

    def get(self, key):
        if key not in self.items:
            self.misses += 1
            return None
        value = self.items.pop(key)
        self.items[key] = value
        self.hits += 1
        return value[0]

    def put(self, key, value, size):
        self.items[key] = (value, size)
        self.bytes += size
        while len(self.items) > PAGE_CACHE_PAGES or self.bytes > PAGE_CACHE_BYTES:
            _, (_, old) = self.items.popitem(last=False)
            self.bytes -= old
            self.evictions += 1

    def stats(self):
        return {"pages": len(self.items), "bytes": self.bytes,
                "hits": self.hits, "misses": self.misses,
                "evictions": self.evictions,
                "max_pages": PAGE_CACHE_PAGES,
                "max_bytes": PAGE_CACHE_BYTES}


class V4Dataset:
    def __init__(self, root, manifest_sha, manifest, table, registry, shards,
                 block_pages, document_pages, groups, weights):
        self.root = Path(root)
        self.manifest_sha256 = manifest_sha
        self.manifest = manifest
        self.table = table
        self.registry = registry
        self.shards = shards
        self.block_pages = block_pages
        self.document_pages = document_pages
        self.groups = groups
        self.weights = weights
        self._block_cache = _BoundedCache()
        self._document_cache = _BoundedCache()
        self._verified_shards = set()
        self._page_starts = [page.first for page in block_pages]

    @classmethod
    def open(cls, root, manifest_sha):
        root = Path(root)
        _require(root.is_dir() and not root.is_symlink(), "dataset root is invalid")
        manifest_bytes = (root / "manifest.json").read_bytes()
        _require(len(manifest_bytes) <= MAX_MANIFEST_BYTES,
                 "manifest exceeds cap")
        _require(sha256_bytes(manifest_bytes) == manifest_sha,
                 "manifest SHA mismatch")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        _require(canonical(manifest) == manifest_bytes,
                 "manifest is not canonical")
        required = {"format", "version", "corpus_id", "sequence_length",
                    "vocab_size", "token_dtype", "tokenizer_artifact_sha256",
                    "tokenizer_sha256", "token_bytes_sha256", "token_bytes_bytes",
                    "registry_sha256", "registry_bytes", "sources_sha256",
                    "shards", "block_pages", "document_pages", "groups",
                    "sampling_weights", "counts", "admission", "test_seal",
                    "test_blocks_exposed", "test_targets_exposed",
                    "label_semantics", "schedule_version"}
        _require(set(manifest) == required, "manifest fields are invalid")
        _require(manifest["format"] == FORMAT and manifest["version"] == VERSION,
                 "unsupported format/version")
        vocab_size = manifest["vocab_size"]
        _require(vocab_size in SUPPORTED_VOCABS, "unsupported vocabulary")
        _require(manifest["sequence_length"] == SEQUENCE_LENGTH
                 and manifest["token_dtype"] == TOKEN_DTYPE
                 and manifest["label_semantics"] == LABEL_SEMANTICS
                 and manifest["schedule_version"] == SCHEDULE_VERSION,
                 "stream semantics mismatch")
        _require(manifest["test_blocks_exposed"] is False
                 and manifest["test_targets_exposed"] is False,
                 "test exposure flags are invalid")
        table_raw = (root / "token-bytes.json").read_bytes()
        _require(len(table_raw) == manifest["token_bytes_bytes"]
                 and sha256_bytes(table_raw) == manifest["token_bytes_sha256"],
                 "token table identity mismatch")
        table_value = json.loads(table_raw.decode("utf-8"))
        _require(canonical(table_value) == table_raw, "token table is not canonical")
        _require(table_value.get("schema") == TOKEN_TABLE_SCHEMA
                 and table_value.get("version") == 1
                 and table_value.get("vocab_size") == vocab_size,
                 "token table schema is invalid")
        table = _token_table(table_value.get("token_bytes"), vocab_size)
        _validate_specials(table, vocab_size)
        registry_raw = (root / "registry.json").read_bytes()
        _require(len(registry_raw) == manifest["registry_bytes"]
                 and sha256_bytes(registry_raw) == manifest["registry_sha256"],
                 "registry identity mismatch")
        registry_value = json.loads(registry_raw.decode("utf-8"))
        _require(canonical(registry_value) == registry_raw,
                 "registry is not canonical")
        registry = _validate_registry(registry_value)
        shards = {}
        for item in manifest["shards"]:
            _require(set(item) == {"split", "path", "bytes", "tokens", "sha256"},
                     "shard entry is invalid")
            _require(item["split"] in ("train", "validation"),
                     "shard split is invalid")
            _safe_rel(item["path"])
            _int(item["bytes"], "shard bytes")
            _int(item["tokens"], "shard tokens")
            _require(item["bytes"] == item["tokens"] * 2,
                     "shard byte/token mismatch")
            _require(item["path"] not in shards, "duplicate shard path")
            shards[item["path"]] = Shard(**item)
        block_pages = []
        for item in manifest["block_pages"]:
            _require(set(item) == {"path", "sha256", "bytes", "count",
                                   "first", "last", "split"},
                     "block page entry is invalid")
            _safe_rel(item["path"])
            _require(item["split"] in ("train", "validation"),
                     "block page split is invalid")
            page = Page(item["path"], item["sha256"], item["bytes"],
                        item["count"], item["first"], item["last"],
                        item["split"])
            _require(page.count > 0 and page.last == page.first + page.count - 1,
                     "block page range is invalid")
            block_pages.append(page)
        block_pages.sort(key=lambda page: page.first)
        for previous, current in zip(block_pages, block_pages[1:]):
            _require(previous.last < current.first, "block pages overlap")
        document_pages = []
        for item in manifest["document_pages"]:
            _require(set(item) == {"path", "sha256", "bytes", "count",
                                   "first", "last", "split"},
                     "document page entry is invalid")
            _safe_rel(item["path"])
            _require(item["split"] in ("train", "validation"),
                     "document page split is invalid")
            document_pages.append(Page(item["path"], item["sha256"],
                                       item["bytes"], item["count"],
                                       item["first"], item["last"],
                                       item["split"]))
        groups = []
        seen = set()
        for item in manifest["groups"]:
            _require(set(item) == {"group_id", "split", "source_id", "weight",
                                   "first_block_id", "block_count",
                                   "content_tokens", "ntp_labels", "documents"},
                     "group entry is invalid")
            _require(item["group_id"] not in seen, "duplicate group ID")
            seen.add(item["group_id"])
            _require(item["source_id"] in registry, "group source is unknown")
            _require(item["split"] in SPLITS, "group split is invalid")
            groups.append(dict(item))
        groups.sort(key=lambda item: (SPLIT_ORDER[item["split"]],
                                      item["first_block_id"]))
        expected = 0
        for split in SPLITS:
            split_groups = [group for group in groups if group["split"] == split]
            _require(sum(group["block_count"] for group in split_groups)
                     == manifest["counts"]["by_split"][split]["blocks"],
                     "group/split block counts disagree")
            for group in split_groups:
                _require(group["first_block_id"] == expected,
                         "group ranges are not contiguous")
                expected += group["block_count"]
        _require(expected == manifest["counts"]["blocks"],
                 "group ranges do not cover corpus")
        weights = manifest["sampling_weights"]
        _require(set(weights) == seen, "sampling weights do not cover groups")
        seal = manifest["test_seal"]
        seal_raw = (root / seal["path"]).read_bytes()
        _require(len(seal_raw) == seal["bytes"]
                 and sha256_bytes(seal_raw) == seal["sha256"],
                 "test seal identity mismatch")
        return cls(root, manifest_sha, manifest, table, registry, shards,
                   block_pages, document_pages, groups, weights)

    def _file(self, rel, max_bytes):
        _safe_rel(rel)
        path = self.root / rel
        _require(path.is_file() and not path.is_symlink(),
                 "stream file is not a regular file")
        data = path.read_bytes()
        _require(len(data) <= max_bytes, "stream file exceeds cap")
        return data

    def _page(self, page, cache):
        cached = cache.get(page.path)
        if cached is not None:
            return cached
        data = self._file(page.path, max(MAX_PAGE_BYTES, page.bytes))
        _require(len(data) == page.bytes and sha256_bytes(data) == page.sha256,
                 "page identity mismatch")
        rows = []
        for line in data.splitlines():
            _require(line, "blank page line")
            value = json.loads(line.decode("utf-8"))
            _require(canonical(value) == line, "page line is not canonical")
            rows.append(value)
        _require(len(rows) == page.count, "page row count mismatch")
        cache.put(page.path, rows, len(data))
        return rows

    def verify_all_shards(self):
        for path, shard in self.shards.items():
            data = self._file(path, MAX_SHARD_BYTES)
            _require(len(data) == shard.bytes
                     and sha256_bytes(data) == shard.sha256,
                     "shard identity mismatch")
            self._verified_shards.add(path)

    def block_count(self, split):
        _require(split in ("train", "validation"), "test split is not exposed")
        return self.manifest["counts"]["by_split"][split]["blocks"]

    def test_audit(self):
        seal = self.manifest["test_seal"]
        return {"test_blocks_audited": seal["blocks"],
                "test_content_tokens": seal["content_tokens"],
                "test_valid_tokens": seal["valid_tokens"],
                "test_ntp_labels": seal["ntp_labels"],
                "test_blocks_exposed": False,
                "test_targets_exposed": False,
                "seal_sha256": seal["sha256"]}

    def _block_page(self, block_id):
        index = bisect.bisect_right(self._page_starts, block_id) - 1
        _require(index >= 0, "block ID below index")
        page = self.block_pages[index]
        _require(page.first <= block_id <= page.last, "block ID not in page")
        return page

    def _block_record(self, block_id):
        page = self._block_page(block_id)
        _require(page.split != "test", "test blocks are not exposed")
        rows = self._page(page, self._block_cache)
        block = rows[block_id - page.first]
        _require(block.get("block_id") == block_id, "block ID mismatch")
        _require(block.get("split") == page.split, "block split mismatch")
        return block

    def _segment_tokens(self, ref):
        _require(set(ref) == {"segment_id", "ordinal", "shard", "offset",
                              "count", "content_sha256", "text_bytes",
                              "native_id", "domain", "language"},
                 "segment schema is invalid")
        shard = self.shards.get(ref["shard"])
        _require(shard is not None, "segment shard is not registered")
        if ref["shard"] not in self._verified_shards:
            self.verify_all_shards()
        path = self.root / ref["shard"]
        with path.open("rb") as handle:
            handle.seek(ref["offset"] * 2)
            raw = handle.read(ref["count"] * 2)
        _require(len(raw) == ref["count"] * 2, "segment read is truncated")
        ids = list(struct.unpack("<" + "H" * ref["count"], raw))
        _require(all(8 <= token < self.manifest["vocab_size"] for token in ids),
                 "segment token outside vocabulary")
        content = b"".join(self.table[token] for token in ids)
        _require(sha256_bytes(content) == ref["content_sha256"],
                 "segment content hash mismatch")
        _require(len(content) == ref["text_bytes"], "segment byte count mismatch")
        return ids, content

    @staticmethod
    def _labels(tokens):
        one = [IGNORE] * len(tokens)
        two = [IGNORE] * len(tokens)
        for index in range(len(tokens)):
            if index + 1 < len(tokens):
                one[index] = tokens[index + 1]
            if index + 2 < len(tokens):
                two[index] = tokens[index + 2]
        return one, two

    def _materialize(self, block):
        input_ids, document_ids, positions, valid = [], [], [], []
        control, byte_lengths, byte_offsets = [], [], []
        labels1, labels2 = [], []
        for ref in block["documents"]:
            ids, _ = self._segment_tokens(ref)
            tokens = [BOS] + ids + [EOS]
            input_ids.extend(tokens)
            document_ids.extend([ref["ordinal"]] * len(tokens))
            positions.extend(range(len(tokens)))
            valid.extend([True] * len(tokens))
            control.extend([True] + [False] * len(ids) + [True])
            byte_lengths.extend([0] + [len(self.table[token]) for token in ids] + [0])
            offset = 0
            offsets = [0]
            for token in ids:
                offset += len(self.table[token])
                offsets.append(offset)
            byte_offsets.extend([0] + offsets[:-1] + [offset])
            one, two = self._labels(tokens)
            labels1.extend(one)
            labels2.extend(two)
        _require(len(input_ids) <= SEQUENCE_LENGTH, "block exceeds sequence length")
        pad = SEQUENCE_LENGTH - len(input_ids)
        input_ids.extend([PAD] * pad)
        document_ids.extend([-1] * pad)
        positions.extend([0] * pad)
        valid.extend([False] * pad)
        control.extend([True] * pad)
        byte_lengths.extend([0] * pad)
        byte_offsets.extend([-1] * pad)
        labels1.extend([IGNORE] * pad)
        labels2.extend([IGNORE] * pad)
        result = {"input_ids": input_ids, "document_ids": document_ids,
                  "position_ids": positions, "valid": valid,
                  "control_mask": control,
                  "token_byte_lengths": byte_lengths,
                  "token_byte_offsets": byte_offsets,
                  "labels": {1: labels1, 2: labels2},
                  "block_id": block["block_id"], "split": block["split"],
                  "source_id": block["source_id"], "group_id": block["group_id"],
                  "domain": block["domain"], "language": block["language"],
                  "domains": block["domains"], "languages": block["languages"],
                  "content_tokens": block["content_tokens"],
                  "valid_tokens": block["valid_tokens"],
                  "ntp_labels": block["ntp_labels"],
                  "documents": block["documents"]}
        validate_block(result, self.manifest["vocab_size"], self.table, block)
        return result

    def read_block(self, block_id):
        return self._materialize(self._block_record(block_id))

    def iter_blocks(self, split):
        _require(split in ("train", "validation"), "test split is not exposed")
        for page in self.block_pages:
            if page.split != split:
                continue
            for row in self._page(page, self._block_cache):
                yield self._materialize(row)

    def iter_segments(self, split):
        _require(split in ("train", "validation"), "test split is not exposed")
        for page in self.document_pages:
            if page.split != split:
                continue
            yield from self._page(page, self._document_cache)

    def iter_documents(self, split):
        current = None
        for row in self.iter_segments(split):
            if current is None or row["doc_id"] != current["doc_id"]:
                if current is not None:
                    yield current
                current = {"doc_id": row["doc_id"], "source_id": row["source_id"],
                           "group_id": row["group_id"], "split": row["split"],
                           "segments": []}
            current["segments"].append(row)
        if current is not None:
            yield current

    def integrity(self):
        aggregate = hashlib.sha256()
        files = 0
        total = 0
        for name in ("manifest.json", "token-bytes.json", "registry.json",
                     self.manifest["test_seal"]["path"]):
            data = self._file(name, max(MAX_PAGE_BYTES, MAX_TOKEN_TABLE_BYTES))
            aggregate.update(canonical({"path": name,
                                        "sha256": sha256_bytes(data),
                                        "bytes": len(data)}))
            files += 1
            total += len(data)
        for page in list(self.block_pages) + list(self.document_pages):
            data = self._file(page.path, max(MAX_PAGE_BYTES, page.bytes))
            _require(sha256_bytes(data) == page.sha256,
                     "page hash changed during integrity")
            aggregate.update(canonical({"path": page.path,
                                        "sha256": page.sha256,
                                        "bytes": len(data)}))
            files += 1
            total += len(data)
        for path, shard in self.shards.items():
            data = self._file(path, MAX_SHARD_BYTES)
            _require(sha256_bytes(data) == shard.sha256,
                     "shard hash changed during integrity")
            aggregate.update(canonical({"path": path,
                                        "sha256": shard.sha256,
                                        "bytes": len(data)}))
            files += 1
            total += len(data)
        return {"manifest_sha256": self.manifest_sha256,
                "files": files, "bytes": total,
                "aggregate_sha256": aggregate.hexdigest(),
                "block_page_cache": self._block_cache.stats(),
                "document_page_cache": self._document_cache.stats(),
                "test_blocks_exposed": False}

    def memory_accounting(self, batch_size):
        return {"index_pages": len(self.block_pages) + len(self.document_pages),
                "block_page_bytes_max": max((page.bytes for page in self.block_pages),
                                            default=0),
                "token_shards": len(self.shards),
                "token_shard_bytes_max": max((shard.bytes
                                              for shard in self.shards.values()),
                                             default=0),
                "batch_sequence_elements": batch_size * SEQUENCE_LENGTH,
                "page_cache": {"block": self._block_cache.stats(),
                               "document": self._document_cache.stats()},
                "full_corpus_materialized": False}

    def schedule(self, split, batch_size, seed):
        import pretraining_stream_v3 as v3
        return v3.Schedule(self, split, batch_size, seed)


def validate_block(block, vocab_size, table, ref=None):
    _require(isinstance(block, dict), "block is not an object")
    _require(vocab_size in SUPPORTED_VOCABS, "block vocabulary is invalid")
    for key in ("input_ids", "document_ids", "position_ids", "valid",
                "control_mask", "token_byte_lengths", "token_byte_offsets"):
        _require(isinstance(block[key], list)
                 and len(block[key]) == SEQUENCE_LENGTH,
                 f"block {key} length is invalid")
    for value in block["valid"] + block["control_mask"]:
        _require(type(value) is bool, "block masks must be bool")
    for key in ("input_ids", "document_ids", "position_ids",
                "token_byte_lengths", "token_byte_offsets"):
        _require(all(type(value) is int for value in block[key]),
                 f"block {key} must be integers")
    valid = block["valid"]
    valid_n = sum(valid)
    _require(valid_n >= 3 and valid == [True] * valid_n
             + [False] * (SEQUENCE_LENGTH - valid_n),
             "valid mask is not a true prefix")
    for index in range(valid_n, SEQUENCE_LENGTH):
        _require(block["input_ids"][index] == PAD
                 and block["document_ids"][index] == -1
                 and block["position_ids"][index] == 0
                 and block["control_mask"][index] is True
                 and block["token_byte_lengths"][index] == 0
                 and block["token_byte_offsets"][index] == -1,
                 "padding metadata is inconsistent")
    _require(set(block["labels"]) == {1, 2}, "block labels schema is invalid")
    start = 0
    while start < valid_n:
        end = start + 1
        while end < valid_n and block["document_ids"][end] == block["document_ids"][start]:
            end += 1
        _require(end - start >= 3, "document run is too short")
        _require(block["input_ids"][start] == BOS
                 and block["input_ids"][end - 1] == EOS, "document lacks BOS/EOS")
        _require(block["control_mask"][start] is True
                 and block["control_mask"][end - 1] is True,
                 "BOS/EOS control mask is invalid")
        _require(block["position_ids"][start:end] == list(range(end - start)),
                 "document positions are not contiguous")
        for index in range(start + 1, end - 1):
            _require(8 <= block["input_ids"][index] < vocab_size,
                     "content token outside vocabulary")
            _require(block["control_mask"][index] is False,
                     "content token is marked control")
            _require(block["token_byte_lengths"][index]
                     == len(table[block["input_ids"][index]]),
                     "content byte length is invalid")
        for key, offset in ((1, 1), (2, 2)):
            for index in range(start, end):
                expected = (block["input_ids"][index + offset]
                            if index + offset < end else IGNORE)
                _require(block["labels"][key][index] == expected,
                         "label crosses a document or padding boundary")
        start = end
    for key in (1, 2):
        _require(all(value == IGNORE for value in block["labels"][key][valid_n:]),
                 "padding labels must be IGNORE")
    if ref is not None:
        _require(block["content_tokens"] == sum(item["count"]
                                                for item in ref["documents"]),
                 "block content count mismatch")
        _require(block["valid_tokens"] == valid_n, "block valid count mismatch")
        _require(block["ntp_labels"] == sum(item["count"] + 1
                                            for item in ref["documents"]),
                 "block NTP label count mismatch")
