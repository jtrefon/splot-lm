"""T0053 canonical splot-doc-v1 metadata manifest and adapter contract.

The manifest contains no document text.  It is sorted by ``doc_id`` and is
intended for independent Linux reproduction: a producer can reconstruct the
same records from the pinned public sources, then use :func:`validate_doc_v1`
and :func:`verify_manifest` to prove byte/split identity without transferring
raw text or tokenizer artifacts.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

REQUIRED_V1 = ("schema", "doc_id", "source_id", "group_id", "source_url",
               "revision", "license_id", "license_evidence_sha256",
               "attribution", "language", "domain", "subdomain", "genre",
               "split", "content_sha256", "text")
MANIFEST_FIELDS = ("doc_id", "source_id", "component_id", "group_id",
                   "source_revision", "record_id", "item_sha256",
                   "content_sha256", "license_id", "license_url",
                   "license_evidence_sha256", "attribution", "language",
                   "domain", "subdomain", "genre", "split", "bytes")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_doc_v1(record: dict) -> dict:
    """Adapter contract for an independently produced splot-doc-v1 record."""
    missing = [field for field in REQUIRED_V1 if field not in record]
    if missing:
        raise ValueError(f"missing splot-doc-v1 fields: {missing}")
    if record["schema"] != "splot-doc-v1":
        raise ValueError("schema must be splot-doc-v1")
    if record["split"] not in ("train", "validation", "test"):
        raise ValueError("invalid split")
    if record["language"] not in ("pl", "en", "code", "mixed"):
        raise ValueError("invalid language")
    encoded = record["text"].encode("utf-8")
    if sha256(encoded) != record["content_sha256"]:
        raise ValueError("content_sha256 mismatch")
    if len(encoded) > 4 * 1024 * 1024:
        raise ValueError("record exceeds 4 MiB")
    return {"doc_id": record["doc_id"], "bytes": len(encoded),
            "content_sha256": record["content_sha256"]}


def build_manifest(reservoir_path: Path, out_path: Path) -> dict:
    rows = []
    with Path(reservoir_path).open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            prov = record["provenance"]
            encoded = record["text"].encode("utf-8")
            rows.append({
                "doc_id": record["doc_id"],
                "source_id": record["source_id"],
                "component_id": record["component_id"],
                "group_id": record["group_id"],
                "source_revision": prov["source_revision"],
                "record_id": prov["record_id"],
                "item_sha256": prov["item_sha256"],
                "content_sha256": record["content_sha256"],
                "license_id": record["license_id"],
                "license_url": prov["license_url"],
                "license_evidence_sha256": record["license_evidence_sha256"],
                "attribution": record["attribution"],
                "language": record["language"],
                "domain": record["domain"],
                "subdomain": record["subdomain"],
                "genre": record["genre"],
                "split": record["split"],
                "bytes": len(encoded),
            })
    rows.sort(key=lambda value: value["doc_id"])
    plain = b"".join((json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                     for row in rows)
    out_path = Path(out_path)
    with gzip.open(out_path, "wb", compresslevel=9) as handle:
        handle.write(plain)
    return {"documents": len(rows), "bytes": len(plain),
            "manifest_sha256": sha256(plain),
            "manifest_gzip_sha256": sha256(out_path.read_bytes()),
            "manifest_gzip_bytes": out_path.stat().st_size,
            "sorted_by": "doc_id"}


def verify_manifest(manifest_path: Path, reservoir_path: Path) -> dict:
    with gzip.open(manifest_path, "rt", encoding="utf-8") as handle:
        manifest = [json.loads(line) for line in handle if line.strip()]
    order = [row["doc_id"] for row in manifest]
    if order != sorted(order):
        raise ValueError("manifest is not sorted by doc_id")
    if len(set(order)) != len(order):
        raise ValueError("manifest contains duplicate doc_ids")
    expected = {row["doc_id"]: row for row in manifest}
    seen = set()
    with Path(reservoir_path).open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            doc_id = record["doc_id"]
            if doc_id not in expected:
                raise ValueError(f"reservoir doc missing from manifest: {doc_id}")
            row = expected[doc_id]
            encoded = record["text"].encode("utf-8")
            if len(encoded) != row["bytes"]:
                raise ValueError(f"byte mismatch: {doc_id}")
            if sha256(encoded) != row["content_sha256"]:
                raise ValueError(f"content mismatch: {doc_id}")
            if record["split"] != row["split"]:
                raise ValueError(f"split mismatch: {doc_id}")
            if record["component_id"] != row["component_id"]:
                raise ValueError(f"component mismatch: {doc_id}")
            seen.add(doc_id)
    if seen != set(expected):
        raise ValueError("manifest contains records not present in reservoir")
    splits = {split: sum(1 for row in manifest if row["split"] == split)
              for split in ("train", "validation", "test")}
    languages = {}
    for row in manifest:
        languages[row["language"]] = languages.get(row["language"], 0) + row["bytes"]
    return {"documents": len(manifest), "splits": splits, "languages": languages,
            "manifest_sha256": sha256(b"".join(
                (json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                for row in manifest)),
            "status": "passed"}


def build_recipe(out_path: Path, *, build_summary: dict, closure: dict,
                 tokenizer: dict | None, manifest: dict) -> dict:
    recipe = {
        "schema": "splot-T0053-recipe-v1",
        "contract": "splot-doc-v1",
        "source_registry": closure.get("sources", {}),
        "acquisition": {
            "policy": "pinned public sources; no private transfer; no raw text in manifest",
            "caps": {"network_bytes": 8 * 1024 ** 3,
                     "selected_uncompressed_bytes": 8 * 1024 ** 3,
                     "scratch_bytes": 20 * 1024 ** 3,
                     "archive_bytes": 2 * 1024 ** 3,
                     "record_bytes": 4 * 1024 ** 2},
        },
        "selection": build_summary.get("selection", {}),
        "split": build_summary.get("split", {}),
        "dedup": build_summary.get("dedup", {}),
        "manifest": manifest,
        "tokenizer": tokenizer,
        "reproduction": {
            "adapter": "tools/pretraining_corpus/t0053_handover.py:validate_doc_v1",
            "manifest_verify": "tools/pretraining_corpus/t0053_handover.py:verify_manifest",
            "split_unit": "transitive component_id; no component crosses splits",
            "canonical_order": "doc_id ascending",
            "raw_text_published": False,
        },
    }
    Path(out_path).write_text(json.dumps(recipe, indent=2, sort_keys=True,
                                         ensure_ascii=False) + "\n")
    return recipe
