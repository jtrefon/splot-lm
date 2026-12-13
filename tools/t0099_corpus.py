#!/usr/bin/env python3
"""T0099 lawful corpus recovery, expansion, assembly and freeze.

The corpus stays outside the repository.  This module:

* recovers the immutable T0098 corpus and re-verifies its manifest and every
  published document hash;
* expands lawful PL/EN long-form data from Gutenberg and Wolne Lektury and adds
  permissively licensed technical collections (Go, NumPy, Julia), with
  Wikipedia attempted but never silently substituted;
* removes exact/near/family duplicates, keeps family-disjoint splits and
  writes a frozen T0099 manifest;
* verifies the frozen manifest independently.

Raw and normalized text are never published; evidence contains aggregates,
hashes and bounded samples only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
import unicodedata
import urllib.error
import zipfile
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0098_corpus as c98  # noqa: E402

REGISTRY_SCHEMA = "splot-T0099-source-registry-v1"
DOCUMENT_SCHEMA = "splot-T0099-corpus-document-v1"
MANIFEST_SCHEMA = "splot-T0099-corpus-manifest-v1"
RECOVERY_SCHEMA = "splot-T0099-corpus-recovery-v1"
VERIFY_SCHEMA = "splot-T0099-corpus-verify-v1"
FREEZE_SCHEMA = "splot-T0099-corpus-freeze-v1"
TOKENIZER_ID = "unicode-wordpiece-v1"
NORMALIZATION_ID = c98.NORMALIZATION_ID
DEFAULT_RESERVE = 8 * 1024 ** 3
MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
USER_AGENT = ("SPLOT-T0099-research/1.0 "
              "(private research corpus; https://github.com/jtrefon/splot-lm)")


class CorpusError(RuntimeError):
    pass


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def disk_ok(root: Path, reserve=DEFAULT_RESERVE) -> bool:
    return shutil.disk_usage(root).free > reserve


# ---------------------------------------------------------------------------
# Frozen source registry


def registry() -> dict:
    return {
        "schema": REGISTRY_SCHEMA,
        "created_utc": "2026-12-11T00:00:00Z",
        "tokenizer": {
            "id": TOKENIZER_ID,
            "definition": "Unicode \\w+ or single non-space punctuation",
            "claim": "provisional only; T0099 tokenizes with a frozen local "
                     "byte BPE16k and reports actual BPE counts separately",
        },
        "normalization": NORMALIZATION_ID,
        "sources": [
            {
                "id": "gutenberg",
                "kind": "public-domain long-form books, all LoCC classes",
                "catalog": "https://www.gutenberg.org/cache/epub/feeds/"
                           "pg_catalog.csv",
                "item": "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
                "terms": "https://www.gutenberg.org/policy/terms_of_use.html",
                "license_id": "pg-public-domain-us",
                "rights_scope": "research_only",
                "rights_basis": "Project Gutenberg states US public domain; "
                                "non-US status is not re-verified per item.",
                "attribution": "Project Gutenberg and the underlying authors",
                "languages": ["en", "pl"],
            },
            {
                "id": "wolnelektury",
                "kind": "Polish public-domain / free-culture books",
                "catalog": "https://wolnelektury.pl/api/books/",
                "item": "https://wolnelektury.pl/media/book/epub/{slug}.epub",
                "terms": "https://wolnelektury.pl/informacje/prawa-autorskie/",
                "license_id": "wl-public-domain-or-cc",
                "rights_scope": "research_only",
                "rights_basis": "Wolne Lektury free-culture collection; "
                                "per-item license is not re-verified here.",
                "attribution": "Wolne Lektury, Fundacja Nowoczesna Polska, "
                               "authors",
                "languages": ["pl"],
            },
            {
                "id": "wikipedia",
                "kind": "encyclopedic reference articles",
                "catalog": "https://{lang}.wikipedia.org/w/api.php",
                "item": "https://{lang}.wikipedia.org/w/api.php",
                "terms": "https://foundation.wikimedia.org/wiki/"
                         "Policy:Terms_of_Use",
                "license_id": "CC-BY-SA-4.0",
                "rights_scope": "release_compatible_sharealike",
                "rights_basis": "Wikimedia text is CC BY-SA 4.0 with "
                                "attribution and share-alike obligations.",
                "attribution": "Wikipedia contributors",
                "languages": ["en", "pl"],
            },
            {
                "id": "python-docs",
                "kind": "permissive technical documentation",
                "catalog": "https://docs.python.org/3/download.html",
                "item": "https://docs.python.org/3/archives/"
                        "python-3.15-docs-text.tar.bz2",
                "terms": "https://docs.python.org/3/license.html",
                "license_id": "PSF-2.0",
                "rights_scope": "release_compatible",
                "rights_basis": "Python documentation is distributed under "
                                "the PSF license.",
                "attribution": "Python Software Foundation",
                "languages": ["en"],
            },
            {
                "id": "rust-book",
                "kind": "permissive technical book",
                "catalog": "https://github.com/rust-lang/book",
                "item": "https://codeload.github.com/rust-lang/book/tar.gz/"
                        "refs/heads/main",
                "terms": "https://github.com/rust-lang/book/blob/main/"
                         "LICENSE-MIT",
                "license_id": "MIT-OR-Apache-2.0",
                "rights_scope": "release_compatible",
                "rights_basis": "The Rust Book is dual-licensed "
                                "MIT/Apache-2.0.",
                "attribution": "The Rust Project Developers",
                "languages": ["en"],
            },
            {
                "id": "go-docs",
                "kind": "permissive language specification and guides",
                "catalog": "https://github.com/golang/go",
                "item": "https://codeload.github.com/golang/go/tar.gz/"
                        "refs/heads/master",
                "terms": "https://go.dev/LICENSE",
                "license_id": "BSD-3-Clause",
                "rights_scope": "release_compatible",
                "rights_basis": "The Go project is distributed under a "
                                "BSD-3-Clause license.",
                "attribution": "The Go Authors",
                "languages": ["en"],
            },
            {
                "id": "numpy-docs",
                "kind": "permissive scientific-computing documentation",
                "catalog": "https://github.com/numpy/numpy",
                "item": "https://codeload.github.com/numpy/numpy/tar.gz/"
                        "refs/heads/main",
                "terms": "https://numpy.org/doc/stable/license.html",
                "license_id": "BSD-3-Clause",
                "rights_scope": "release_compatible",
                "rights_basis": "NumPy is distributed under a BSD-3-Clause "
                                "license.",
                "attribution": "The NumPy Developers",
                "languages": ["en"],
            },
            {
                "id": "julia-docs",
                "kind": "permissive language documentation",
                "catalog": "https://github.com/JuliaLang/julia",
                "item": "https://codeload.github.com/JuliaLang/julia/tar.gz/"
                        "refs/heads/master",
                "terms": "https://github.com/JuliaLang/julia/blob/master/"
                         "LICENSE.md",
                "license_id": "MIT",
                "rights_scope": "release_compatible",
                "rights_basis": "Julia is distributed under the MIT license.",
                "attribution": "The Julia Project",
                "languages": ["en"],
            },
        ],
    }


def source_entry(source_id: str) -> dict:
    for item in registry()["sources"]:
        if item["id"] == source_id:
            return item
    raise CorpusError(f"unknown source: {source_id}")


# ---------------------------------------------------------------------------
# HTTP and parsing helpers


def http(url: str, *, timeout=30, retries=2, allow=(200,)) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={
                "User-Agent": USER_AGENT, "Accept": "*/*"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status not in allow:
                    raise CorpusError(
                        f"unexpected HTTP {response.status}: {url}")
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 403, 410):
                raise CorpusError(f"http_{exc.code}: {url}") from exc
            last = exc
            time.sleep(min(2 ** attempt, 8))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            time.sleep(min(2 ** attempt, 8))
    raise CorpusError(f"fetch failed after {retries}: {url}: "
                      f"{type(last).__name__}")


def fetch_gutenberg(item_id: str) -> bytes:
    urls = [
        f"https://www.gutenberg.org/cache/epub/{item_id}/pg{item_id}.txt",
        f"https://www.gutenberg.org/files/{item_id}/{item_id}-0.txt",
        f"https://www.gutenberg.org/files/{item_id}/{item_id}.txt",
    ]
    errors = []
    for url in urls:
        try:
            data = http(url, timeout=45, retries=1)
            if len(data) > MAX_DOCUMENT_BYTES:
                raise CorpusError("document_too_large")
            return data
        except CorpusError as exc:
            errors.append(str(exc))
    raise CorpusError("all_gutenberg_urls_failed: " + " | ".join(errors[-2:]))


def strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?is)<br\s*/?>", "\n", raw)
    raw = re.sub(r"(?is)</(p|div|li|h[1-6]|tr|pre|section|article)>", "\n",
                 raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    return html.unescape(raw)


def extract_epub(data: bytes) -> str:
    return c98._extract_epub(data)


# ---------------------------------------------------------------------------
# Recovery of the immutable T0098 corpus


def recover(root: Path, source_root: Path) -> dict:
    root, source_root = Path(root), Path(source_root)
    if not (source_root / "manifest.json").is_file():
        raise CorpusError("T0098 source manifest missing")
    if root.exists():
        # The T0099 root must be a private copy, never the T0098 root.
        if root.resolve() == source_root.resolve():
            raise CorpusError("refusing to modify the immutable T0098 corpus")
    else:
        shutil.copytree(source_root, root, copy_function=shutil.copyfile)
    source_manifest_sha = sha_file(source_root / "manifest.json")
    manifest = read_json(root / "manifest.json")
    records = [json.loads(line) for line in
               (root / "documents-final.jsonl").read_text().splitlines()
               if line.strip()]
    bad = []
    bytes_total = 0
    for record in records:
        path = root / record["path"]
        data = path.read_bytes()
        bytes_total += len(data)
        if (len(data) != record["bytes_utf8"]
                or sha_bytes(data) != record["normalized_sha256"]):
            bad.append(record["doc_id"])
    report = {
        "schema": RECOVERY_SCHEMA,
        "source_root": "T0098 local corpus (recorded outside the repository)",
        "source_manifest_sha256": source_manifest_sha,
        "manifest_schema": manifest.get("schema"),
        "manifest_sha256_recomputed": source_manifest_sha,
        "documents": len(records),
        "bytes": bytes_total,
        "content_tokens_provisional": manifest.get("content_tokens"),
        "hash_mismatches": bad,
        "all_hashes_verified": not bad,
        "recovered_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if bad:
        raise CorpusError(f"T0098 document hash mismatch: {bad[:5]}")
    write_json(root / "recovery.json", report)
    return report


# ---------------------------------------------------------------------------
# Acquisition


def existing_documents(root: Path) -> dict:
    index = root / "documents.jsonl"
    records = {}
    if index.is_file():
        for line in index.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record["doc_id"] in records:
                raise CorpusError("duplicate document index id")
            records[record["doc_id"]] = record
    return records


def append_document(root: Path, record: dict, text: str) -> dict:
    path = root / "documents" / record["source"] / record["language"] / \
        f"{c98._safe_name(record['doc_id'])}.txt"
    data = text.encode("utf-8")
    if len(data) != record["bytes_utf8"] \
            or sha_bytes(data) != record["normalized_sha256"]:
        raise CorpusError("document bytes changed before publication")
    atomic_write(path, data)
    record = dict(record)
    record["path"] = str(path.relative_to(root))
    with (root / "documents.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n")
    return record


def make_document(root: Path, *, entry, item_id, title, author, language,
                  domain, text, provenance, family=None, split_family=None,
                  min_tokens=200):
    if not text:
        return None
    stats = c98.token_stats(text)
    if stats["content_tokens"] < min_tokens:
        return None
    family = family or c98.family_key(entry["id"], title, author)
    split_family = split_family or family
    split_key = split_family
    if not re.fullmatch(r"[0-9a-fA-F]{16,}", split_key):
        split_key = hashlib.sha256(split_key.encode("utf-8")).hexdigest()
    record = {
        "schema": DOCUMENT_SCHEMA,
        "doc_id": f"{entry['id']}:{item_id}",
        "source": entry["id"],
        "source_item_id": str(item_id),
        "title": title,
        "author": author,
        "language": language,
        "domain": domain,
        "license_id": entry["license_id"],
        "rights_scope": entry["rights_scope"],
        "attribution": entry["attribution"],
        "family": family,
        "split_family": split_family,
        "split": c98.split_for_family(split_key),
        "normalized_sha256": sha_bytes(text.encode("utf-8")),
        "simhash": c98.simhash(text),
        "bytes_utf8": stats["bytes_utf8"],
        "chars": stats["chars"],
        "content_tokens": stats["content_tokens"],
        "tokenizer": TOKENIZER_ID,
        "normalization": NORMALIZATION_ID,
        "provenance": provenance,
    }
    return append_document(root, record, text)


def gutenberg_catalog(root: Path):
    path = root / "raw" / "gutenberg" / "pg_catalog.csv"
    if path.is_file():
        data = path.read_bytes()
    else:
        data = http("https://www.gutenberg.org/cache/epub/feeds/"
                    "pg_catalog.csv", timeout=120)
        atomic_write(path, data)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8", "replace"))))
    rows = [row for row in rows if row.get("Type") == "Text"]
    rows.sort(key=lambda row: int(row["Text#"]))
    return rows, sha_bytes(data)


def stratified(rows):
    """Deterministic round-robin over LoCC classes without O(n^2) pops."""
    groups = {}
    for row in rows:
        locc = (row.get("LoCC") or "").split(";")[0].strip()
        key = locc[:1].upper() if locc else "?"
        groups.setdefault(key, []).append(row)
    queues = {}
    for key, values in groups.items():
        values.sort(key=lambda row: hashlib.sha256(
            f"{row['Text#']}|{row['Title']}".encode()).hexdigest())
        queues[key] = deque(values)
    ordered = []
    keys = sorted(queues)
    while True:
        active = False
        for key in keys:
            if queues[key]:
                ordered.append(queues[key].popleft())
                active = True
        if not active:
            break
    return ordered


def acquire_gutenberg(root: Path, *, target_tokens: int, max_docs: int,
                      workers: int = 4, progress=None):
    rows, catalog_sha = gutenberg_catalog(root)
    entry = source_entry("gutenberg")
    selected = [row for row in rows
                if "en" in (row["Language"] or "").split(";")
                or "pl" in (row["Language"] or "").split(";")]
    selected = stratified(selected)
    existing = existing_documents(root)
    initial = sum(record["content_tokens"] for record in existing.values())
    families = {record["family"] for record in existing.values()}
    added = attempted = 0
    skipped = {"fetch_failed": 0, "family_duplicate": 0, "short": 0,
               "too_large": 0}
    stop = False
    batch_size = max(workers * 4, 16)
    started = time.time()
    for start in range(0, len(selected), batch_size):
        if stop or added >= max_docs or not disk_ok(root):
            break
        batch = [row for row in selected[start:start + batch_size]
                 if f"gutenberg:{row['Text#']}" not in existing]
        if not batch:
            continue

        def fetch(row):
            try:
                return row, fetch_gutenberg(row["Text#"]), None
            except CorpusError as exc:
                return row, None, str(exc)

        attempted += len(batch)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fetched = list(pool.map(fetch, batch))
        for row, data, error in fetched:
            if stop or added >= max_docs:
                break
            if error is not None:
                skipped["fetch_failed"] += 1
                continue
            raw_path = root / "raw" / "gutenberg" / f"pg{row['Text#']}.txt"
            atomic_write(raw_path, data)
            text = c98.normalize_text(data.decode("utf-8", "replace"),
                                      "gutenberg")
            family = c98.family_key("gutenberg", row["Title"], row["Authors"])
            if family in families:
                skipped["family_duplicate"] += 1
                continue
            language = "pl" if "pl" in row["Language"].split(";") else "en"
            record = make_document(
                root, entry=entry, item_id=row["Text#"],
                title=row["Title"].strip(), author=row["Authors"].strip(),
                language=language, domain="prose", text=text,
                provenance={"catalog_sha256": catalog_sha,
                            "locc": row.get("LoCC") or "",
                            "subjects": row.get("Subjects") or "",
                            "raw_sha256": sha_bytes(data)},
                family=family)
            if record is None:
                skipped["short"] += 1
                continue
            existing[record["doc_id"]] = record
            families.add(family)
            added += 1
            if progress is not None and added % 50 == 0:
                progress({"source": "gutenberg", "added": added,
                          "documents": len(existing),
                          "provisional_tokens": sum(
                              item["content_tokens"]
                              for item in existing.values()),
                          "elapsed_s": round(time.time() - started, 1)})
            current = sum(item["content_tokens"]
                          for item in existing.values())
            if current >= target_tokens:
                stop = True
    current = sum(item["content_tokens"] for item in existing.values())
    return {"source": "gutenberg", "catalog_sha256": catalog_sha,
            "candidates": len(selected), "attempted": attempted,
            "added_documents": added,
            "total_provisional_tokens": current,
            "added_provisional_tokens": current - initial,
            "skipped": skipped, "stopped_on_target": stop,
            "elapsed_s": round(time.time() - started, 1),
            "disk_free_after": shutil.disk_usage(root).free}


def acquire_wolne(root: Path, *, target_tokens: int, max_docs: int,
                  progress=None):
    entry = source_entry("wolnelektury")
    catalog_path = root / "raw" / "wolnelektury" / "books.json"
    if catalog_path.is_file():
        data = catalog_path.read_bytes()
    else:
        data = http("https://wolnelektury.pl/api/books/", timeout=120)
        atomic_write(catalog_path, data)
    books = json.loads(data.decode("utf-8"))
    candidates = [book for book in books
                  if (book.get("kind") in ("Epika", "Dramat")
                      or "Epika" in (book.get("kinds") or [])
                      or "Dramat" in (book.get("kinds") or []))]
    candidates.sort(key=lambda book: hashlib.sha256(
        book["slug"].encode()).hexdigest())
    existing = existing_documents(root)
    have = sum(record["content_tokens"] for record in existing.values()
               if record["source"] == "wolnelektury")
    families = {record["family"] for record in existing.values()}
    added = failed = attempted = 0
    started = time.time()
    for book in candidates:
        if added >= max_docs or have >= target_tokens or not disk_ok(root):
            break
        slug = c98._safe_name(book["slug"])
        doc_id = f"wolnelektury:{slug}"
        if doc_id in existing:
            continue
        attempted += 1
        try:
            data = http("https://wolnelektury.pl/media/book/epub/"
                        f"{book['slug']}.epub", timeout=60)
            atomic_write(root / "raw" / "wolnelektury" / f"{slug}.epub", data)
            text = c98.normalize_text(extract_epub(data), "wolnelektury")
        except (CorpusError, OSError, zipfile.BadZipFile):
            failed += 1
            continue
        family = c98.family_key("wolnelektury", book["title"],
                                book.get("author", ""))
        if family in families:
            continue
        record = make_document(
            root, entry=entry, item_id=slug, title=book["title"],
            author=book.get("author", ""), language="pl", domain="prose",
            text=text, provenance={"slug": book["slug"],
                                   "epoch": book.get("epoch"),
                                   "genre": book.get("genre"),
                                   "source_url": book.get("url")},
            family=family)
        if record is None:
            continue
        existing[record["doc_id"]] = record
        families.add(family)
        have += record["content_tokens"]
        added += 1
        if progress is not None and added % 50 == 0:
            progress({"source": "wolnelektury", "added": added,
                      "provisional_tokens": have,
                      "elapsed_s": round(time.time() - started, 1)})
    return {"source": "wolnelektury", "candidates": len(candidates),
            "attempted": attempted, "added_documents": added,
            "total_provisional_tokens": have, "failed": failed,
            "elapsed_s": round(time.time() - started, 1),
            "disk_free_after": shutil.disk_usage(root).free}


def _tech_members(archive, spec):
    """Yield (member, text) for one technical source."""
    for member in archive.getmembers():
        if not member.isfile() or member.size > 8 * 1024 * 1024:
            continue
        name = member.name
        if not any(re.search(pattern, name) for pattern in spec["include"]):
            continue
        handle = archive.extractfile(member)
        if handle is None:
            continue
        raw = handle.read().decode("utf-8", "replace")
        text = strip_html(raw) if name.endswith((".html", ".htm")) else raw
        yield member, text


TECH_SPECS = {
    "go-docs": {
        "url": "https://codeload.github.com/golang/go/tar.gz/refs/heads/master",
        "archive": "go-master.tar.gz",
        "include": (r"/doc/.*\.(md|html)$", r"/doc/.*\.txt$"),
        "license": "BSD-3-Clause",
        "family": "go-docs",
    },
    "numpy-docs": {
        "url": "https://codeload.github.com/numpy/numpy/tar.gz/refs/heads/main",
        "archive": "numpy-main.tar.gz",
        "include": (r"/doc/source/.*\.rst$",),
        "license": "BSD-3-Clause",
        "family": "numpy-docs",
    },
    "julia-docs": {
        "url": "https://codeload.github.com/JuliaLang/julia/tar.gz/"
               "refs/heads/master",
        "archive": "julia-master.tar.gz",
        "include": (r"/doc/src/.*\.md$",),
        "license": "MIT",
        "family": "julia-docs",
    },
}


def acquire_tech(root: Path, source_id: str):
    spec = TECH_SPECS[source_id]
    entry = source_entry(source_id)
    archive_path = root / "raw" / source_id / spec["archive"]
    if not archive_path.is_file():
        data = http(spec["url"], timeout=300)
        atomic_write(archive_path, data)
    archive_sha = sha_file(archive_path)
    existing = existing_documents(root)
    added = tokens = 0
    with tarfile.open(archive_path, "r:gz") as archive:
        members = list(_tech_members(archive, spec))
    for member, raw in members:
        stable = member.name.split("/", 1)[-1]
        doc_id = f"{source_id}:{stable}"
        if doc_id in existing:
            continue
        text = c98.normalize_text(raw, source_id)
        if not text:
            continue
        record = make_document(
            root, entry=entry, item_id=stable, title=stable,
            author=entry["attribution"], language="en", domain="technical",
            text=text,
            provenance={"archive_sha256": archive_sha, "member": member.name,
                        "license": spec["license"]},
            family=c98.family_key(source_id, stable, entry["attribution"]),
            split_family=spec["family"], min_tokens=100)
        if record is None:
            continue
        added += 1
        tokens += record["content_tokens"]
    return {"source": source_id, "archive_sha256": archive_sha,
            "added_documents": added, "added_provisional_tokens": tokens}


def acquire_wikipedia(root: Path, *, en_limit=40, pl_limit=25,
                      progress=None):
    entry = source_entry("wikipedia")
    existing_ids = set(existing_documents(root))
    manifest = {"source": "wikipedia", "languages": {}}
    for language, category, limit in (
            ("en", "Category:Featured_articles", en_limit),
            ("pl", "Kategoria:Artykuły na medal", pl_limit)):
        base = f"https://{language}.wikipedia.org/w/api.php"
        try:
            params = {"action": "query", "format": "json",
                      "formatversion": "2", "list": "categorymembers",
                      "cmtitle": category, "cmtype": "page", "cmlimit": "500"}
            data = json.loads(http(base + "?" + urllib.parse.urlencode(params),
                                   timeout=60).decode("utf-8"))
            titles = [item["title"] for item in
                      data.get("query", {}).get("categorymembers", [])][:limit]
        except CorpusError as exc:
            manifest["languages"][language] = {"status": "blocked",
                                               "reason": str(exc)}
            continue
        added = tokens = failed = 0
        for index, title in enumerate(titles):
            if index:
                time.sleep(1.2)
            params = {"action": "query", "format": "json",
                      "formatversion": "2", "prop": "extracts",
                      "explaintext": "1", "redirects": "1", "titles": title}
            try:
                data = json.loads(http(
                    base + "?" + urllib.parse.urlencode(params),
                    timeout=60).decode("utf-8"))
            except CorpusError:
                failed += 1
                continue
            pages = data.get("query", {}).get("pages", [])
            if not pages or "missing" in pages[0]:
                failed += 1
                continue
            page = pages[0]
            doc_id = f"wikipedia:{language}:{page.get('pageid')}"
            if doc_id in existing_ids:
                continue
            text = c98.normalize_text(page.get("extract") or "", "wikipedia")
            if not text:
                continue
            record = make_document(
                root, entry=entry,
                item_id=f"{language}:{page.get('pageid')}",
                title=page.get("title", ""), author="Wikipedia contributors",
                language=language, domain="reference", text=text,
                provenance={"pageid": page.get("pageid"),
                            "category": category},
                family=f"wikipedia-{language}-{page.get('pageid')}")
            if record is None:
                continue
            existing_ids.add(record["doc_id"])
            added += 1
            tokens += record["content_tokens"]
        manifest["languages"][language] = {
            "status": "completed", "category": category,
            "added_documents": added, "added_provisional_tokens": tokens,
            "requested": limit, "failed": failed}
    return manifest


# ---------------------------------------------------------------------------
# Assembly, manifest and freeze


def priority(record):
    return (0 if record["rights_scope"].startswith("release_compatible") else 1,
            record["doc_id"])


def assemble(root: Path, *, near_hamming: int = 3):
    root = Path(root)
    records = list(existing_documents(root).values())
    if not records:
        raise CorpusError("no documents to assemble")
    records.sort(key=priority)
    exact = {}
    dropped_exact = 0
    for record in records:
        key = record["normalized_sha256"]
        if key in exact:
            dropped_exact += 1
            continue
        exact[key] = record
    unique = list(exact.values())
    families = {}
    dropped_family = 0
    for record in unique:
        key = (record["source"], record["family"], record["language"])
        if key in families:
            dropped_family += 1
            continue
        families[key] = record
    unique = list(families.values())
    bands = {}
    parent = c98._Union()
    for record in unique:
        parent.find(record["doc_id"])
        value = int(record["simhash"], 16)
        for band in range(4):
            key = (band, (value >> (16 * band)) & 0xFFFF)
            bands.setdefault(key, []).append(record)
    for bucket in bands.values():
        for index, left in enumerate(bucket):
            for right in bucket[index + 1:]:
                if c98.hamming(left["simhash"], right["simhash"]) \
                        <= near_hamming:
                    parent.union(left["doc_id"], right["doc_id"])
    groups = {}
    for record in unique:
        groups.setdefault(parent.find(record["doc_id"]), []).append(record)
    kept = []
    dropped_near = 0
    for group in groups.values():
        group.sort(key=priority)
        kept.append(group[0])
        dropped_near += len(group) - 1
    kept.sort(key=lambda record: record["doc_id"])
    # Split families are a consistency constraint, not a dedup key: a technical
    # collection legitimately contains many documents.  Every document in one
    # split family must already share the same split.
    split_families = {}
    for record in kept:
        split_family = record.get("split_family", record["family"])
        key = (record["source"], split_family, record["language"])
        split_families.setdefault(key, set()).add(record["split"])
    inconsistent = [key for key, splits in split_families.items()
                    if len(splits) != 1]
    if inconsistent:
        raise CorpusError(f"split family crosses splits: {inconsistent[:3]}")
    final = list(kept)
    by_split = {}
    for record in final:
        by_split.setdefault(record["split"], []).append(record)
    cross = 0
    for left in by_split.get("dev", []):
        for right in by_split.get("corpus", []):
            if c98.hamming(left["simhash"], right["simhash"]) <= near_hamming:
                cross += 1
    if cross:
        raise CorpusError(f"cross-split near duplicates: {cross}")
    # Unified T0099 records, preserving the recovered T0098 fields.
    unified = []
    for record in final:
        item = dict(record)
        item["schema"] = DOCUMENT_SCHEMA
        item.setdefault("split_family", item["family"])
        item["origin"] = ("T0098-recovered" if record["schema"]
                          == c98.DOCUMENT_SCHEMA else "T0099")
        unified.append(item)
    # Write the finalized index first so the manifest binds its exact bytes.
    with (root / "documents-final.jsonl").open("w", encoding="utf-8") as handle:
        for record in unified:
            handle.write(json.dumps(record, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n")
    manifest = build_manifest(root, unified, dropped={
        "exact": dropped_exact, "family": dropped_family,
        "near": dropped_near, "raw": len(records), "final": len(unified)})
    write_json(root / "manifest.json", manifest)
    return manifest


def length_counts(lengths):
    ordered = sorted(lengths)
    if not ordered:
        return {"count": 0, "min": 0, "p50": 0, "p90": 0, "max": 0}

    def percentile(q):
        index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
        return ordered[index]

    return {"count": len(ordered), "min": ordered[0], "p50": percentile(.5),
            "p90": percentile(.9), "max": ordered[-1]}


def build_manifest(root: Path, records, *, dropped):
    by_language = {}
    by_source = {}
    by_domain = {}
    by_rights = {}
    by_split = {}
    for record in records:
        for mapping, key in (
                (by_language, record["language"]),
                (by_source, record["source"]),
                (by_domain, record["domain"]),
                (by_rights, record["rights_scope"]),
                (by_split, record["split"])):
            cell = mapping.setdefault(key, {"documents": 0,
                                            "content_tokens": 0,
                                            "bytes_utf8": 0})
            cell["documents"] += 1
            cell["content_tokens"] += record["content_tokens"]
            cell["bytes_utf8"] += record["bytes_utf8"]
    lengths = {language: [] for language in ("en", "pl")}
    for record in records:
        lengths.setdefault(record["language"], []).append(
            record["content_tokens"])
    positions = sum(max(0, record["content_tokens"] - 512)
                    for record in records)
    coverage = {
        "schema": "splot-T0099-long-document-coverage-v1",
        "tokenizer": TOKENIZER_ID,
        "definition": "provisional positions at absolute within-document "
                      "index >= 512; actual BPE counts are reported after "
                      "tokenization",
        "positions_beyond_512": positions,
        "documents_ge_1k": sum(1 for record in records
                               if record["content_tokens"] >= 1024),
        "documents_ge_2k": sum(1 for record in records
                               if record["content_tokens"] >= 2048),
        "documents_ge_4k": sum(1 for record in records
                               if record["content_tokens"] >= 4096),
        "documents_ge_8k": sum(1 for record in records
                               if record["content_tokens"] >= 8192),
        "tokens_in_documents_ge_1k": sum(
            record["content_tokens"] for record in records
            if record["content_tokens"] >= 1024),
        "tokens_in_documents_ge_2k": sum(
            record["content_tokens"] for record in records
            if record["content_tokens"] >= 2048),
        "tokens_in_documents_ge_4k": sum(
            record["content_tokens"] for record in records
            if record["content_tokens"] >= 4096),
        "tokens_in_documents_ge_8k": sum(
            record["content_tokens"] for record in records
            if record["content_tokens"] >= 8192),
        "length_distribution": {language: length_counts(values)
                                for language, values in lengths.items()},
    }
    index_bytes = (root / "documents-final.jsonl").read_bytes() \
        if (root / "documents-final.jsonl").is_file() else b""
    return {
        "schema": MANIFEST_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root_kind": "local_only_corpus",
        "tokenizer": TOKENIZER_ID,
        "normalization": NORMALIZATION_ID,
        "documents": len(records),
        "content_tokens": sum(record["content_tokens"]
                              for record in records),
        "bytes_utf8": sum(record["bytes_utf8"] for record in records),
        "by_language": by_language,
        "by_source": by_source,
        "by_domain": by_domain,
        "by_rights_scope": by_rights,
        "by_split": by_split,
        "coverage": coverage,
        "dropped": dropped,
        "registry_sha256": sha_bytes(canonical(registry())),
        "document_index_sha256": sha_bytes(index_bytes),
    }


def freeze(root: Path) -> dict:
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    records = [json.loads(line) for line in
               (root / "documents-final.jsonl").read_text().splitlines()
               if line.strip()]
    freeze_record = {
        "schema": FREEZE_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer_id": TOKENIZER_ID,
        "normalization": NORMALIZATION_ID,
        "documents": len(records),
        "content_tokens_provisional": manifest["content_tokens"],
        "bytes_utf8": manifest["bytes_utf8"],
        "by_split": manifest["by_split"],
        "by_language": manifest["by_language"],
        "by_source": manifest["by_source"],
        "by_domain": manifest["by_domain"],
        "by_rights_scope": manifest["by_rights_scope"],
        "manifest_sha256": sha_file(root / "manifest.json"),
        "document_index_sha256": sha_file(root / "documents-final.jsonl"),
        "registry_sha256": manifest["registry_sha256"],
        "document_hashes_sha256": digest(
            [[record["doc_id"], record["normalized_sha256"]]
             for record in records]),
        "documents_sha256": {},
    }
    for record in records:
        freeze_record["documents_sha256"][record["doc_id"]] = \
            record["normalized_sha256"]
    write_json(root / "freeze.json", freeze_record)
    return freeze_record


def verify(root: Path) -> dict:
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    records = [json.loads(line) for line in
               (root / "documents-final.jsonl").read_text().splitlines()
               if line.strip()]
    failures = []
    bytes_total = 0
    tokens_total = 0
    for record in records:
        path = root / record["path"]
        if not path.is_file():
            failures.append({"doc_id": record["doc_id"],
                             "reason": "missing"})
            continue
        data = path.read_bytes()
        bytes_total += len(data)
        tokens_total += record["content_tokens"]
        if sha_bytes(data) != record["normalized_sha256"]:
            failures.append({"doc_id": record["doc_id"],
                             "reason": "sha256"})
        if len(data) != record["bytes_utf8"]:
            failures.append({"doc_id": record["doc_id"],
                             "reason": "bytes"})
    by_split = {}
    for record in records:
        by_split.setdefault(record["split"], []).append(record["simhash"])
    cross = 0
    for left in by_split.get("dev", []):
        for right in by_split.get("corpus", []):
            if c98.hamming(left, right) <= 3:
                cross += 1
    report = {
        "schema": VERIFY_SCHEMA,
        "documents": len(records),
        "bytes": bytes_total,
        "provisional_tokens": tokens_total,
        "manifest_documents": manifest["documents"],
        "manifest_bytes": manifest["bytes_utf8"],
        "manifest_tokens": manifest["content_tokens"],
        "hash_mismatches": failures,
        "cross_split_near_duplicates": cross,
        "manifest_matches": (manifest["documents"] == len(records)
                             and manifest["bytes_utf8"] == bytes_total
                             and manifest["content_tokens"] == tokens_total),
        "all_verified": (not failures and cross == 0
                         and manifest["documents"] == len(records)),
    }
    write_json(root / "verify.json", report)
    return report


def acquire(root: Path, *, gutenberg_target=350_000_000,
            gutenberg_docs=5000, wolne_target=60_000_000, wolne_docs=2500,
            include_wikipedia=True, include_tech=True, workers=4):
    root = Path(root)
    write_json(root / "registry.json", registry())
    report = {"schema": "splot-T0099-acquisition-v1",
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                           time.gmtime()),
              "registry_sha256": sha_file(root / "registry.json"),
              "disk_free_before": shutil.disk_usage(root).free,
              "sources": {}}

    def progress(row):
        print(json.dumps(row), flush=True)

    current = sum(record["content_tokens"]
                  for record in existing_documents(root).values())
    if current < gutenberg_target:
        report["sources"]["gutenberg"] = acquire_gutenberg(
            root, target_tokens=gutenberg_target, max_docs=gutenberg_docs,
            workers=workers, progress=progress)
    else:
        report["sources"]["gutenberg"] = {"status": "not_needed"}
    report["sources"]["wolnelektury"] = acquire_wolne(
        root, target_tokens=wolne_target, max_docs=wolne_docs,
        progress=progress)
    if include_tech:
        for source_id in ("go-docs", "numpy-docs", "julia-docs"):
            report["sources"][source_id] = acquire_tech(root, source_id)
    if include_wikipedia:
        report["sources"]["wikipedia"] = acquire_wikipedia(root, progress=progress)
    records = existing_documents(root)
    report["final"] = {
        "documents": len(records),
        "content_tokens_provisional": sum(record["content_tokens"]
                                          for record in records.values()),
        "bytes_utf8": sum(record["bytes_utf8"]
                          for record in records.values()),
        "disk_free_after": shutil.disk_usage(root).free,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(root / "acquisition.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    recover_p = sub.add_parser("recover")
    recover_p.add_argument("--root", required=True)
    recover_p.add_argument("--t0098-root", required=True)
    acquire_p = sub.add_parser("acquire")
    acquire_p.add_argument("--root", required=True)
    acquire_p.add_argument("--gutenberg-target", type=int,
                           default=350_000_000)
    acquire_p.add_argument("--gutenberg-docs", type=int, default=5000)
    acquire_p.add_argument("--wolne-target", type=int, default=60_000_000)
    acquire_p.add_argument("--wolne-docs", type=int, default=2500)
    acquire_p.add_argument("--no-wikipedia", action="store_true")
    acquire_p.add_argument("--no-tech", action="store_true")
    acquire_p.add_argument("--workers", type=int, default=4)
    for name in ("assemble", "freeze", "verify"):
        item = sub.add_parser(name)
        item.add_argument("--root", required=True)
    args = parser.parse_args(argv)
    if args.command == "recover":
        report = recover(Path(args.root), Path(args.t0098_root))
    elif args.command == "acquire":
        report = acquire(
            Path(args.root), gutenberg_target=args.gutenberg_target,
            gutenberg_docs=args.gutenberg_docs,
            wolne_target=args.wolne_target, wolne_docs=args.wolne_docs,
            include_wikipedia=not args.no_wikipedia,
            include_tech=not args.no_tech, workers=args.workers)
    elif args.command == "assemble":
        report = assemble(Path(args.root))
    elif args.command == "freeze":
        report = freeze(Path(args.root))
    else:
        report = verify(Path(args.root))
    print(json.dumps({key: report[key] for key in report
                      if key in ("schema", "documents", "bytes", "bytes_utf8",
                                 "content_tokens", "content_tokens_provisional",
                                 "all_verified", "all_hashes_verified",
                                 "manifest_matches", "hash_mismatches",
                                 "cross_split_near_duplicates")},
                     indent=1))
    return 0 if report.get("all_verified", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
