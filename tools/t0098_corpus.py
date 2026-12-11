#!/usr/bin/env python3
"""T0098 lawful long-document corpus acquisition, qualification and packing.

The corpus is stored only in a task-owned local directory; evidence contains
aggregates, hashes and bounded samples, never raw text.  Acquisition is
restartable, source-rights aware and disk-bounded.  Token counts use the
declared provisional ``unicode-wordpiece-v1`` tokenizer, never a production
tokenizer claim.

Subcommands
-----------
registry   write the frozen source registry
acquire    streaming acquisition from Gutenberg, Wolne Lektury, Wikipedia,
           Python documentation and the Rust book
assemble   exact/near-duplicate removal, family grouping, dev split, coverage
pack       T0097-compatible exact packing adapter and label oracle
verify     independent re-read/recount/coverage/label verification
"""
from __future__ import annotations

import argparse
import bz2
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
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0097_curriculum as cur  # noqa: E402

TOKENIZER_ID = "unicode-wordpiece-v1"
NORMALIZATION_ID = "nfc-gutenberg-strip-ws-v1"
REGISTRY_SCHEMA = "splot-T0098-source-registry-v1"
DOCUMENT_SCHEMA = "splot-T0098-corpus-document-v1"
MANIFEST_SCHEMA = "splot-T0098-corpus-manifest-v1"
COVERAGE_SCHEMA = "splot-T0098-long-document-coverage-v1"
PACK_SCHEMA = "splot-T0098-pack-adapter-v1"
VERIFY_SCHEMA = "splot-T0098-corpus-verify-v1"
SPLIT_SCHEMA = "splot-T0098-split-v1"
WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
WORD_ONLY_RE = re.compile(r"\w+", re.UNICODE)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MARKER_START = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL)
MARKER_END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*",
                        re.IGNORECASE | re.DOTALL)
DEFAULT_ROOT = Path(
    os.environ.get("SPLOT_T0098_CORPUS",
                   Path.home() / "Projects" / "splot-lm-local" / "T0098" /
                   "attempt-001" / "corpus-v1"))
MAX_RAW_BYTES = 512 * 1024 * 1024
DISK_RESERVE_BYTES = 8 * 1024 ** 3
MAX_SOURCE_BYTES = 1024 ** 3
DEFAULT_RESERVE = 8 * 1024 ** 3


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


def _safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    return value[:120] or "doc"


def normalize_text(raw: str, source: str) -> str:
    """Deterministic document-level normalization; never crosses documents."""
    if not isinstance(raw, str):
        raise CorpusError("raw text must be a string")
    text = raw.replace("\ufeff", "")
    if source == "gutenberg":
        start = MARKER_START.search(text)
        if start:
            text = text[start.end():]
        end = MARKER_END.search(text)
        if end:
            text = text[:end.start()]
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u2007", " ")
    text = text.replace("\u2028", "\n").replace("\u2029", "\n\n")
    text = CONTROL_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t\f\v]+", " ", line).strip()
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def content_tokens(text: str) -> list[str]:
    """Declared provisional tokenizer: Unicode word or single punctuation."""
    return WORD_RE.findall(text)


def token_stats(text: str) -> dict:
    tokens = content_tokens(text)
    return {
        "content_tokens": len(tokens),
        "bytes_utf8": len(text.encode("utf-8")),
        "chars": len(text),
        "tokenizer": TOKENIZER_ID,
    }


def word_shingles(text: str, n: int = 5):
    words = [item.casefold() for item in WORD_ONLY_RE.findall(text)]
    if len(words) < n:
        if words:
            yield " ".join(words)
        return
    for index in range(len(words) - n + 1):
        yield " ".join(words[index:index + n])


def simhash(text: str) -> str:
    """64-bit SimHash over word 5-grams, returned as 16 hex characters."""
    vector = [0] * 64
    count = 0
    for shingle in word_shingles(text):
        value = int.from_bytes(
            hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(),
            "big")
        for bit in range(64):
            vector[bit] += 1 if value >> bit & 1 else -1
        count += 1
    result = 0
    for bit, value in enumerate(vector):
        if value >= 0:
            result |= 1 << bit
    if count == 0:
        result = int.from_bytes(hashlib.blake2b(
            text.encode("utf-8"), digest_size=8).digest(), "big")
    return f"{result:016x}"


def hamming(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def family_key(source: str, title: str, author: str) -> str:
    def clean(value):
        value = unicodedata.normalize("NFKD", value or "")
        value = "".join(ch for ch in value if not unicodedata.combining(ch))
        return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
    author_part = clean(author).split(" ")[0] if clean(author) else ""
    return hashlib.sha256(
        f"{source}|{clean(title)}|{author_part}".encode()).hexdigest()


def split_for_family(family: str, *, dev_modulus: int = 50) -> str:
    return "dev" if int(family[:8], 16) % dev_modulus == 0 else "corpus"


def _atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _http(url: str, *, timeout=90, retries=3):
    last = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent":
                              "SPLOT-T0098-research/1.0 (offline corpus build)"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            time.sleep(min(2 ** attempt, 8))
    raise CorpusError(f"fetch failed after {retries}: {url}: {type(last).__name__}")


def _disk_ok(root: Path, reserve=DISK_RESERVE_BYTES) -> bool:
    return shutil.disk_usage(root).free > reserve


def registry() -> dict:
    return {
        "schema": REGISTRY_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer": {
            "id": TOKENIZER_ID,
            "definition": "Unicode regex \\w+ or single non-space punctuation",
            "claim": "provisional only; not a production tokenizer",
        },
        "normalization": NORMALIZATION_ID,
        "sources": [
            {
                "id": "gutenberg",
                "kind": "public-domain long-form books",
                "catalog": "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv",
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
                "attribution": "Wolne Lektury, Fundacja Nowoczesna Polska, authors",
                "languages": ["pl"],
            },
            {
                "id": "wikipedia",
                "kind": "encyclopedic reference articles",
                "catalog": "https://{lang}.wikipedia.org/w/api.php",
                "item": "https://{lang}.wikipedia.org/w/api.php",
                "terms": "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
                "license_id": "CC-BY-SA-4.0",
                "rights_scope": "release_compatible_sharealike",
                "rights_basis": "Wikimedia text is CC BY-SA 4.0 with attribution "
                                "and share-alike obligations.",
                "attribution": "Wikipedia contributors",
                "languages": ["en", "pl"],
            },
            {
                "id": "python-docs",
                "kind": "permissive technical documentation",
                "catalog": "https://docs.python.org/3/download.html",
                "item": "https://docs.python.org/3/archives/python-3.15-docs-text.tar.bz2",
                "terms": "https://docs.python.org/3/license.html",
                "license_id": "PSF-2.0",
                "rights_scope": "release_compatible",
                "rights_basis": "Python documentation is distributed under the PSF license.",
                "attribution": "Python Software Foundation",
                "languages": ["en"],
            },
            {
                "id": "rust-book",
                "kind": "permissive technical book",
                "catalog": "https://github.com/rust-lang/book",
                "item": "https://codeload.github.com/rust-lang/book/tar.gz/refs/heads/main",
                "terms": "https://github.com/rust-lang/book/blob/main/LICENSE-MIT",
                "license_id": "MIT-OR-Apache-2.0",
                "rights_scope": "release_compatible",
                "rights_basis": "The Rust Book is dual-licensed MIT/Apache-2.0.",
                "attribution": "The Rust Project Developers",
                "languages": ["en"],
            },
        ],
    }


def _source_record(entry):
    return {key: entry[key] for key in (
        "id", "kind", "terms", "license_id", "rights_scope", "rights_basis",
        "attribution")}


def _existing_documents(root: Path) -> dict:
    index = root / "documents.jsonl"
    records = {}
    if index.is_file():
        for line in index.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("doc_id") in records:
                raise CorpusError("duplicate document index id")
            records[record["doc_id"]] = record
    return records


def _append_document(root: Path, record: dict, text: str):
    path = root / "documents" / record["source"] / record["language"] / \
        f"{_safe_name(record['doc_id'])}.txt"
    data = text.encode("utf-8")
    if len(data) != record["bytes_utf8"] or sha_bytes(data) != \
            record["normalized_sha256"]:
        raise CorpusError("document bytes changed before publication")
    _atomic_write(path, data)
    record = dict(record)
    record["path"] = str(path.relative_to(root))
    with (root / "documents.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n")
    return record


def _document(root, *, source_entry, source_item_id, title, author,
              language, domain, text, provenance, family=None):
    stats = token_stats(text)
    if stats["content_tokens"] < 200:
        return None
    family = family or family_key(source_entry["id"], title, author)
    source = source_entry["id"]
    doc_id = f"{source}:{source_item_id}"
    record = {
        "schema": DOCUMENT_SCHEMA,
        "doc_id": doc_id,
        "source": source,
        "source_item_id": str(source_item_id),
        "title": title,
        "author": author,
        "language": language,
        "domain": domain,
        "license_id": source_entry["license_id"],
        "rights_scope": source_entry["rights_scope"],
        "attribution": source_entry["attribution"],
        "family": family,
        "split": split_for_family(family),
        "normalized_sha256": sha_bytes(text.encode("utf-8")),
        "simhash": simhash(text),
        "bytes_utf8": stats["bytes_utf8"],
        "chars": stats["chars"],
        "content_tokens": stats["content_tokens"],
        "tokenizer": TOKENIZER_ID,
        "normalization": NORMALIZATION_ID,
        "provenance": provenance,
    }
    return _append_document(root, record, text)


def _gutenberg_catalog(root: Path):
    path = root / "raw" / "gutenberg" / "pg_catalog.csv"
    if path.is_file():
        data = path.read_bytes()
    else:
        data = _http("https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv",
                     timeout=120)
        _atomic_write(path, data)
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8", "replace"))))
    rows = [row for row in rows if row.get("Type") == "Text"]
    rows.sort(key=lambda row: int(row["Text#"]))
    return rows, sha_bytes(data)


def _stratified(rows):
    groups = {}
    for row in rows:
        locc = (row.get("LoCC") or "").split(";")[0].strip()
        key = locc[:1].upper() if locc else "?"
        groups.setdefault(key, []).append(row)
    for key in groups:
        groups[key].sort(key=lambda row: hashlib.sha256(
            f"{row['Text#']}|{row['Title']}".encode()).hexdigest())
    ordered = []
    keys = sorted(groups)
    while any(groups[key] for key in keys):
        for key in keys:
            if groups[key]:
                ordered.append(groups[key].pop(0))
    return ordered


def acquire_gutenberg(root: Path, *, target_tokens: int, max_docs: int = 4000,
                      workers: int = 6):
    rows, catalog_sha = _gutenberg_catalog(root)
    entry = next(item for item in registry()["sources"]
                 if item["id"] == "gutenberg")
    selected = [row for row in rows
                if "en" in (row["Language"] or "").split(";") or
                "pl" in (row["Language"] or "").split(";")]
    selected = _stratified(selected)
    existing = _existing_documents(root)
    have = initial_have = sum(record["content_tokens"]
                              for record in existing.values())
    families = {record["family"] for record in existing.values()}
    added = 0
    attempted = 0
    skipped = {"short": 0, "family_duplicate": 0, "fetch_failed": 0,
               "missing": 0}
    stop = False

    def fetch(row):
        item_id = row["Text#"]
        try:
            data = _http(f"https://www.gutenberg.org/cache/epub/{item_id}/"
                         f"pg{item_id}.txt", timeout=90)
            return row, data, None
        except CorpusError as exc:
            return row, None, str(exc)

    batch_size = max(workers * 2, 8)
    for start in range(0, len(selected), batch_size):
        if stop or added >= max_docs or not _disk_ok(root):
            break
        batch = selected[start:start + batch_size]
        attempted += len(batch)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fetched = list(pool.map(fetch, batch))
        for row, data, error in fetched:
            if stop or added >= max_docs:
                break
            item_id = row["Text#"]
            doc_id = f"gutenberg:{item_id}"
            if doc_id in existing:
                continue
            if error is not None:
                skipped["fetch_failed"] += 1
                continue
            if data is None:
                skipped["missing"] += 1
                continue
            raw_path = root / "raw" / "gutenberg" / f"pg{item_id}.txt"
            _atomic_write(raw_path, data)
            raw = data.decode("utf-8", "replace")
            text = normalize_text(raw, "gutenberg")
            if not text:
                skipped["short"] += 1
                continue
            family = family_key("gutenberg", row["Title"], row["Authors"])
            if family in families:
                skipped["family_duplicate"] += 1
                continue
            title = row["Title"].strip()
            author = row["Authors"].strip()
            language = "pl" if "pl" in row["Language"].split(";") else "en"
            record = _document(
                root, source_entry=entry, source_item_id=item_id,
                title=title, author=author, language=language,
                domain="prose", text=text,
                provenance={"catalog_sha256": catalog_sha,
                            "raw_path": str(raw_path.relative_to(root)),
                            "raw_sha256": sha_bytes(data)},
                family=family)
            if record is None:
                skipped["short"] += 1
                continue
            existing[record["doc_id"]] = record
            families.add(family)
            have += record["content_tokens"]
            added += 1
            if have >= target_tokens:
                stop = True
    return {"source": "gutenberg", "catalog_sha256": catalog_sha,
            "candidates": len(selected), "attempted": attempted,
            "added_documents": added,
            "added_content_tokens": have - initial_have,
            "total_content_tokens": have,
            "skipped": skipped, "disk_free_after": shutil.disk_usage(root).free,
            "stopped_on_target": stop}


def _extract_epub(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        spine = []
        opf_names = [name for name in names if name.endswith(".opf")]
        if opf_names:
            try:
                import xml.etree.ElementTree as ET
                root = ET.fromstring(archive.read(opf_names[0]))
                manifest = {}
                for item in root.iter():
                    if item.tag.endswith("item") and item.get("id"):
                        manifest[item.get("id")] = item.get("href")
                for item in root.iter():
                    if item.tag.endswith("itemref") and item.get("idref") in manifest:
                        href = manifest[item.get("idref")]
                        base = opf_names[0].rsplit("/", 1)[0]
                        spine.append(str(Path(base) / href))
            except Exception:
                spine = []
        if not spine:
            spine = sorted(name for name in names
                           if name.endswith((".xhtml", ".html")))
        parts = []
        for name in spine:
            if name not in names:
                continue
            raw = archive.read(name).decode("utf-8", "replace")
            raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
            raw = re.sub(r"(?is)<br\s*/?>", "\n", raw)
            raw = re.sub(r"(?is)</p>", "\n\n", raw)
            raw = re.sub(r"(?s)<[^>]+>", " ", raw)
            parts.append(html.unescape(raw))
        return "\n\n".join(parts)


def acquire_wolnelektury(root: Path, *, target_tokens: int,
                         max_docs: int = 400, workers: int = 4):
    entry = next(item for item in registry()["sources"]
                 if item["id"] == "wolnelektury")
    catalog_path = root / "raw" / "wolnelektury" / "books.json"
    if catalog_path.is_file():
        data = catalog_path.read_bytes()
    else:
        data = _http("https://wolnelektury.pl/api/books/", timeout=120)
        _atomic_write(catalog_path, data)
    books = json.loads(data.decode("utf-8"))
    candidates = [book for book in books
                  if (book.get("kind") in ("Epika", "Dramat")
                      or "Epika" in (book.get("kinds") or [])
                      or "Dramat" in (book.get("kinds") or []))]
    candidates.sort(key=lambda book: hashlib.sha256(
        book["slug"].encode()).hexdigest())
    existing = _existing_documents(root)
    have = sum(record["content_tokens"] for record in existing.values()
               if record["source"] == "wolnelektury")
    families = {record["family"] for record in existing.values()}
    added = 0
    failed = 0
    attempted = 0
    for book in candidates:
        if added >= max_docs or have >= target_tokens or not _disk_ok(root):
            break
        attempted += 1
        slug = _safe_name(book["slug"])
        doc_id = f"wolnelektury:{slug}"
        if doc_id in existing:
            continue
        try:
            data = _http("https://wolnelektury.pl/media/book/epub/"
                         f"{book['slug']}.epub", timeout=120)
            _atomic_write(root / "raw" / "wolnelektury" / f"{slug}.epub", data)
            text = normalize_text(_extract_epub(data), "wolnelektury")
            _atomic_write(root / "raw" / "wolnelektury" / f"{slug}.txt",
                          text.encode("utf-8"))
        except (CorpusError, zipfile.BadZipFile, OSError):
            failed += 1
            continue
        if not text:
            failed += 1
            continue
        family = family_key("wolnelektury", book["title"], book.get("author", ""))
        if family in families:
            continue
        record = _document(
            root, source_entry=entry, source_item_id=slug,
            title=book["title"], author=book.get("author", ""),
            language="pl", domain="prose", text=text,
            provenance={"slug": book["slug"], "epoch": book.get("epoch"),
                        "genre": book.get("genre"),
                        "source_url": book.get("url")},
            family=family)
        if record is None:
            continue
        existing[record["doc_id"]] = record
        families.add(family)
        have += record["content_tokens"]
        added += 1
    return {"source": "wolnelektury", "candidates": len(candidates),
            "attempted": attempted, "added_documents": added,
            "total_source_content_tokens": have, "failed": failed,
            "disk_free_after": shutil.disk_usage(root).free}


def _wiki_titles(language: str, category: str, *, limit: int):
    base = f"https://{language}.wikipedia.org/w/api.php"
    params = {"action": "query", "format": "json", "formatversion": "2",
              "list": "categorymembers", "cmtitle": category,
              "cmtype": "page", "cmlimit": "500"}
    titles = []
    continuation = {}
    while len(titles) < limit:
        query = dict(params)
        query.update(continuation)
        data = json.loads(_http(base + "?" + urllib.parse.urlencode(query),
                                timeout=90).decode("utf-8"))
        batch = data.get("query", {}).get("categorymembers", [])
        titles.extend(item["title"] for item in batch)
        if "continue" not in data or not batch:
            break
        continuation = data["continue"]
    return titles[:limit]


def _wiki_extract(language: str, title: str):
    base = f"https://{language}.wikipedia.org/w/api.php"
    params = {"action": "query", "format": "json", "formatversion": "2",
              "prop": "extracts", "explaintext": "1", "redirects": "1",
              "titles": title}
    data = json.loads(_http(base + "?" + urllib.parse.urlencode(params),
                            timeout=120).decode("utf-8"))
    pages = data.get("query", {}).get("pages", [])
    if not pages or "missing" in pages[0]:
        return None
    page = pages[0]
    return {"pageid": page.get("pageid"), "title": page.get("title"),
            "extract": page.get("extract") or ""}


def acquire_wikipedia(root: Path, *, en_limit: int = 80,
                      pl_limit: int = 50):
    entry = next(item for item in registry()["sources"]
                 if item["id"] == "wikipedia")
    manifest = {"source": "wikipedia", "languages": {}}
    for language, category, limit in (
            ("en", "Category:Featured_articles", en_limit),
            ("pl", "Kategoria:Artykuły na medal", pl_limit)):
        try:
            titles = _wiki_titles(language, category, limit=limit)
        except CorpusError as exc:
            manifest["languages"][language] = {"status": "blocked",
                                               "reason": str(exc)}
            continue
        added = 0
        tokens = 0
        failed = 0
        errors = {}
        for index, title in enumerate(titles):
            if index:
                time.sleep(1.05)  # Wikimedia anonymous rate guidance
            try:
                page = _wiki_extract(language, title)
            except CorpusError as exc:
                failed += 1
                errors[type(exc).__name__] = errors.get(
                    type(exc).__name__, 0) + 1
                continue
            if page is None:
                failed += 1
                continue
            doc_id = f"wikipedia:{language}:{page['pageid']}"
            if doc_id in _existing_documents(root):
                continue
            text = normalize_text(page.get("extract") or "", "wikipedia")
            if not text:
                continue
            record = _document(
                root, source_entry=entry,
                source_item_id=f"{language}:{page['pageid']}",
                title=page.get("title", ""), author="Wikipedia contributors",
                language=language, domain="reference", text=text,
                provenance={"pageid": page.get("pageid"),
                            "category": category})
            if record is None:
                continue
            added += 1
            tokens += record["content_tokens"]
        manifest["languages"][language] = {
            "status": "completed", "category": category,
            "added_documents": added, "added_content_tokens": tokens,
            "requested": limit, "failed": failed, "errors": errors}
    return manifest


def acquire_python_docs(root: Path):
    entry = next(item for item in registry()["sources"]
                 if item["id"] == "python-docs")
    archive_path = root / "raw" / "python-docs" / "python-3.15-docs-text.tar.bz2"
    if not archive_path.is_file():
        data = _http("https://docs.python.org/3/archives/"
                     "python-3.15-docs-text.tar.bz2", timeout=180)
        _atomic_write(archive_path, data)
    added = 0
    tokens = 0
    with tarfile.open(archive_path, "r:bz2") as archive:
        members = [member for member in archive.getmembers()
                   if member.isfile() and member.name.endswith(".txt")]
        members.sort(key=lambda member: member.name)
        for member in members:
            if member.size > 8 * 1024 * 1024:
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            text = normalize_text(handle.read().decode("utf-8", "replace"),
                                  "python-docs")
            if not text:
                continue
            stable = member.name.split("/", 1)[-1]
            doc_id = f"python-docs:{stable}"
            if doc_id in _existing_documents(root):
                continue
            record = _document(
                root, source_entry=entry, source_item_id=stable,
                title=stable, author="Python Software Foundation",
                language="en", domain="technical", text=text,
                provenance={"archive_sha256": sha_file(archive_path),
                            "member": member.name})
            if record is None:
                continue
            added += 1
            tokens += record["content_tokens"]
    return {"source": "python-docs", "added_documents": added,
            "added_content_tokens": tokens}


def acquire_rust_book(root: Path):
    entry = next(item for item in registry()["sources"]
                 if item["id"] == "rust-book")
    archive_path = root / "raw" / "rust-book" / "book-main.tar.gz"
    if not archive_path.is_file():
        data = _http("https://codeload.github.com/rust-lang/book/tar.gz/"
                     "refs/heads/main", timeout=180)
        _atomic_write(archive_path, data)
    added = 0
    tokens = 0
    with tarfile.open(archive_path, "r:gz") as archive:
        members = [member for member in archive.getmembers()
                   if member.isfile() and "/src/" in member.name
                   and member.name.endswith(".md")]
        members.sort(key=lambda member: member.name)
        for member in members:
            handle = archive.extractfile(member)
            if handle is None:
                continue
            text = normalize_text(handle.read().decode("utf-8", "replace"),
                                  "rust-book")
            if not text:
                continue
            stable = member.name.split("/src/", 1)[-1]
            doc_id = f"rust-book:{stable}"
            if doc_id in _existing_documents(root):
                continue
            record = _document(
                root, source_entry=entry, source_item_id=stable,
                title=stable, author="The Rust Project Developers",
                language="en", domain="technical", text=text,
                provenance={"archive_sha256": sha_file(archive_path),
                            "member": member.name})
            if record is None:
                continue
            added += 1
            tokens += record["content_tokens"]
    return {"source": "rust-book", "added_documents": added,
            "added_content_tokens": tokens}


def acquire(root: Path, *, target_tokens: int, gutenberg_docs: int = 4000,
            wolne_docs: int = 500, workers: int = 6,
            include_wikipedia: bool = True):
    root = Path(root)
    registry_path = root / "registry.json"
    if not registry_path.is_file():
        write_json(registry_path, registry())
    report = {"schema": "splot-T0098-acquisition-v1",
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "registry_sha256": sha_file(registry_path),
              "target_content_tokens": target_tokens,
              "disk": {"free_before": shutil.disk_usage(root).free,
                       "reserve_bytes": DISK_RESERVE_BYTES},
              "sources": {}}
    report["sources"]["python-docs"] = acquire_python_docs(root)
    report["sources"]["rust-book"] = acquire_rust_book(root)
    current = sum(record["content_tokens"]
                  for record in _existing_documents(root).values())
    report["sources"]["wolnelektury"] = acquire_wolnelektury(
        root, target_tokens=12_000_000, max_docs=wolne_docs, workers=4)
    current = sum(record["content_tokens"]
                  for record in _existing_documents(root).values())
    if include_wikipedia:
        report["sources"]["wikipedia"] = acquire_wikipedia(root)
    current = sum(record["content_tokens"]
                  for record in _existing_documents(root).values())
    if current < target_tokens:
        report["sources"]["gutenberg"] = acquire_gutenberg(
            root, target_tokens=target_tokens, max_docs=gutenberg_docs,
            workers=workers)
    else:
        report["sources"]["gutenberg"] = {"status": "not_needed"}
    records = _existing_documents(root)
    report["final"] = {
        "documents": len(records),
        "content_tokens": sum(record["content_tokens"]
                              for record in records.values()),
        "bytes_utf8": sum(record["bytes_utf8"] for record in records.values()),
        "disk_free_after": shutil.disk_usage(root).free,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(root / "acquisition.json", report)
    return report


class _Union:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[right] = left


def _priority(record):
    return (0 if record["rights_scope"].startswith("release_compatible") else 1,
            record["doc_id"])


def assemble(root: Path, *, near_hamming: int = 3):
    root = Path(root)
    records = list(_existing_documents(root).values())
    if not records:
        raise CorpusError("no documents to assemble")
    records.sort(key=_priority)
    exact = {}
    dropped_exact = 0
    for record in records:
        key = record["normalized_sha256"]
        if key in exact:
            dropped_exact += 1
            continue
        exact[key] = record
    unique = list(exact.values())
    # Family grouping: one deterministic representative per source family.
    families = {}
    dropped_family = 0
    for record in unique:
        key = (record["source"], record["family"], record["language"])
        if key in families:
            dropped_family += 1
            continue
        families[key] = record
    unique = list(families.values())
    # Near-duplicate LSH over 4 x 16-bit bands.
    bands = {}
    parent = _Union()
    for record in unique:
        parent.find(record["doc_id"])
        value = int(record["simhash"], 16)
        for band in range(4):
            key = (band, (value >> (16 * band)) & 0xFFFF)
            bands.setdefault(key, []).append(record)
    dropped_near = 0
    for bucket in bands.values():
        for index, left in enumerate(bucket):
            for right in bucket[index + 1:]:
                if hamming(left["simhash"], right["simhash"]) <= near_hamming:
                    parent.union(left["doc_id"], right["doc_id"])
    groups = {}
    for record in unique:
        groups.setdefault(parent.find(record["doc_id"]), []).append(record)
    kept = []
    for group in groups.values():
        group.sort(key=_priority)
        kept.append(group[0])
        dropped_near += len(group) - 1
    kept.sort(key=lambda record: record["doc_id"])
    # Preserve family/split consistency after near-dedup.
    split_groups = {}
    for record in kept:
        split_groups.setdefault((record["source"], record["family"],
                                 record["language"]), []).append(record)
    final = []
    for group in split_groups.values():
        group.sort(key=_priority)
        final.append(group[0])
    final.sort(key=lambda record: record["doc_id"])
    by_split = {}
    for record in final:
        by_split.setdefault(record["split"], []).append(record)
    cross = 0
    for left in by_split.get("dev", []):
        for right in by_split.get("corpus", []):
            if hamming(left["simhash"], right["simhash"]) <= near_hamming:
                cross += 1
    if cross:
        raise CorpusError(f"cross-split near duplicates: {cross}")
    manifest = build_manifest(root, final, dropped={
        "exact": dropped_exact, "family": dropped_family,
        "near": dropped_near, "raw": len(records), "final": len(final)})
    write_json(root / "manifest.json", manifest)
    with (root / "documents-final.jsonl").open("w", encoding="utf-8") as handle:
        for record in final:
            handle.write(json.dumps(record, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n")
    return manifest


def _length_counts(lengths):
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
            cell = mapping.setdefault(key, {"documents": 0, "content_tokens": 0,
                                            "bytes_utf8": 0})
            cell["documents"] += 1
            cell["content_tokens"] += record["content_tokens"]
            cell["bytes_utf8"] += record["bytes_utf8"]
    lengths = {language: [] for language in ("en", "pl")}
    for record in records:
        lengths.setdefault(record["language"], []).append(record["content_tokens"])
    coverage = {
        "schema": COVERAGE_SCHEMA,
        "tokenizer": TOKENIZER_ID,
        "definition": "positions at absolute within-document index >= 512",
        "positions_beyond_512": sum(max(0, record["content_tokens"] - 512)
                                    for record in records),
        "documents_ge_1k": sum(1 for record in records
                               if record["content_tokens"] >= 1024),
        "documents_ge_2k": sum(1 for record in records
                               if record["content_tokens"] >= 2048),
        "documents_ge_4k": sum(1 for record in records
                               if record["content_tokens"] >= 4096),
        "documents_ge_8k": sum(1 for record in records
                               if record["content_tokens"] >= 8192),
        "tokens_in_documents_ge_1k": sum(record["content_tokens"]
                                         for record in records
                                         if record["content_tokens"] >= 1024),
        "tokens_in_documents_ge_2k": sum(record["content_tokens"]
                                         for record in records
                                         if record["content_tokens"] >= 2048),
        "tokens_in_documents_ge_4k": sum(record["content_tokens"]
                                         for record in records
                                         if record["content_tokens"] >= 4096),
        "tokens_in_documents_ge_8k": sum(record["content_tokens"]
                                         for record in records
                                         if record["content_tokens"] >= 8192),
        "length_distribution": {language: _length_counts(values)
                                for language, values in lengths.items()},
    }
    return {
        "schema": MANIFEST_SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root_kind": "local_only_corpus",
        "tokenizer": TOKENIZER_ID,
        "normalization": NORMALIZATION_ID,
        "documents": len(records),
        "content_tokens": sum(record["content_tokens"] for record in records),
        "bytes_utf8": sum(record["bytes_utf8"] for record in records),
        "by_language": by_language,
        "by_source": by_source,
        "by_domain": by_domain,
        "by_rights_scope": by_rights,
        "by_split": by_split,
        "dropped": dropped,
        "coverage": coverage,
        "document_index_sha256": digest(records),
        "registry_sha256": sha_file(root / "registry.json"),
    }


def _load_final(root: Path):
    path = root / "documents-final.jsonl"
    if not path.is_file():
        raise CorpusError("assemble must run before pack/verify")
    records = [json.loads(line) for line in
               path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise CorpusError("empty final document index")
    return records


def _doc_tokens(record, root: Path):
    text = (root / record["path"]).read_text(encoding="utf-8")
    tokens = content_tokens(text)
    if len(tokens) != record["content_tokens"]:
        raise CorpusError(f"token recount mismatch: {record['doc_id']}")
    fitted = tokens[:cur.MAX_DOCUMENT_TOKENS]
    byte_lengths = tuple(len(token.encode("utf-8")) for token in fitted)
    vocabulary = {token: index + 3
                  for index, token in enumerate(sorted(set(fitted)))}
    ids = tuple(vocabulary[token] for token in fitted)
    return cur.Document(
        doc_id=record["doc_id"], tokens=ids, byte_lengths=byte_lengths,
        language=record["language"], domain=record["domain"])


def pack(root: Path, *, lengths=(512, 1024, 2048, 4096, 8192),
         sample_docs=48, seed=97):
    root = Path(root)
    records = _load_final(root)
    records.sort(key=lambda record: hashlib.sha256(
        f"{seed}|{record['doc_id']}".encode()).hexdigest())
    by_language = {}
    for record in records:
        by_language.setdefault(record["language"], []).append(record)
    sample = []
    languages = sorted(by_language)
    while len(sample) < min(sample_docs, len(records)):
        for language in languages:
            if by_language[language] and len(sample) < sample_docs:
                sample.append(by_language[language].pop(0))
    windows = []
    for record in sample:
        document = _doc_tokens(record, root)
        for length in lengths:
            if len(document.tokens) < length:
                continue
            stage = cur.Stage(length, len(document.tokens) - 1, seed)
            target_end = min(len(document.tokens), length)
            window = cur.build_window(
                document, stage, target_start=0, target_end=target_end,
                window_index=0, stage_index=0)
            oracle = cur.oracle_window(
                document, stage, target_start=0, target_end=target_end)
            comparison = cur.compare_window(window, document, stage)
            if not comparison["passed"]:
                raise CorpusError(f"packing oracle failed: {record['doc_id']}")
            windows.append({
                "doc_id": record["doc_id"], "length": length,
                "content_tokens": window.content_tokens,
                "source_tokens": record["content_tokens"],
                "capped_at_t0097_document_limit": record["content_tokens"] >
                cur.MAX_DOCUMENT_TOKENS,
                "ntp_targets": window.ntp_labels,
                "a2_targets": window.a2_labels,
                "bytes": window.target_bytes,
                "oracle_sha256": digest(oracle),
                "passed": True,
            })
    eligible = {}
    for length in lengths:
        docs = [record for record in records if record["content_tokens"] > length]
        eligible[str(length)] = {
            "documents": len(docs),
            "full_windows": sum((record["content_tokens"] - 1) // length
                                for record in docs),
            "documents_ge_length": len(docs),
            "bytes_in_eligible_documents": sum(record["bytes_utf8"]
                                               for record in docs),
        }
    report = {
        "schema": PACK_SCHEMA,
        "adapter": "t0097_curriculum.build_window/oracle_window",
        "tokenizer": TOKENIZER_ID,
        "provisional": True,
        "lengths": list(lengths),
        "sample_documents": len(sample),
        "sample_windows": windows,
        "eligible": eligible,
        "all_oracles_passed": all(window["passed"] for window in windows),
        "note": "Integer ids are local per-document vocabulary indices used "
                "only for packing/label accounting; retokenize with the "
                "approved production tokenizer before training.",
    }
    write_json(root / "pack.json", report)
    return report


def verify(root: Path, *, sample_size=24, seed=97):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    records = _load_final(root)
    if len(records) != manifest["documents"]:
        raise CorpusError("document count mismatch")
    totals = {"content_tokens": 0, "bytes_utf8": 0}
    by_language = {}
    for record in records:
        totals["content_tokens"] += record["content_tokens"]
        totals["bytes_utf8"] += record["bytes_utf8"]
        cell = by_language.setdefault(record["language"],
                                      {"documents": 0, "content_tokens": 0,
                                       "bytes_utf8": 0})
        cell["documents"] += 1
        cell["content_tokens"] += record["content_tokens"]
        cell["bytes_utf8"] += record["bytes_utf8"]
        if split_for_family(record["family"]) != record["split"]:
            raise CorpusError(f"split mismatch: {record['doc_id']}")
    if totals["content_tokens"] != manifest["content_tokens"]:
        raise CorpusError("manifest token total mismatch")
    if by_language != manifest["by_language"]:
        raise CorpusError("manifest language totals mismatch")
    coverage = manifest["coverage"]
    if coverage["positions_beyond_512"] != sum(
            max(0, record["content_tokens"] - 512) for record in records):
        raise CorpusError("long-document coverage mismatch")
    ordered = sorted(records, key=lambda record: record["doc_id"])
    sample = [ordered[index] for index in sorted(set(
        int(hashlib.sha256(f"{seed}|{index}".encode()).hexdigest()[:8], 16) %
        len(ordered) for index in range(sample_size)))]
    recounts = []
    for record in sample:
        text = (root / record["path"]).read_text(encoding="utf-8")
        tokens = content_tokens(text)
        if sha_bytes(text.encode("utf-8")) != record["normalized_sha256"]:
            raise CorpusError(f"content hash mismatch: {record['doc_id']}")
        if len(tokens) != record["content_tokens"]:
            raise CorpusError(f"token count mismatch: {record['doc_id']}")
        if simhash(text) != record["simhash"]:
            raise CorpusError(f"simhash mismatch: {record['doc_id']}")
        recounts.append({"doc_id": record["doc_id"],
                         "sha256": record["normalized_sha256"],
                         "content_tokens": len(tokens), "passed": True})
    cross = 0
    dev = [record for record in records if record["split"] == "dev"]
    corpus = [record for record in records if record["split"] == "corpus"]
    for left in dev:
        for right in corpus:
            if (left["normalized_sha256"] == right["normalized_sha256"]
                    or hamming(left["simhash"], right["simhash"]) <= 3):
                cross += 1
    if cross:
        raise CorpusError("cross-split duplicate detected")
    pack_report = read_json(root / "pack.json")
    if not pack_report["all_oracles_passed"]:
        raise CorpusError("packing oracle failed")
    report = {
        "schema": VERIFY_SCHEMA,
        "manifest_sha256": sha_file(root / "manifest.json"),
        "documents_verified": len(records),
        "sample_recounts": recounts,
        "sample_recount_count": len(recounts),
        "cross_split_exact_or_near_duplicates": cross,
        "pack_windows_checked": len(pack_report["sample_windows"]),
        "coverage_positions_beyond_512": coverage["positions_beyond_512"],
        "total_content_tokens": totals["content_tokens"],
        "total_bytes_utf8": totals["bytes_utf8"],
        "passed": True,
    }
    write_json(root / "verify.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("registry", "acquire", "wikipedia",
                                            "assemble", "pack", "verify"))
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--target-tokens", type=int, default=110_000_000)
    parser.add_argument("--gutenberg-docs", type=int, default=4000)
    parser.add_argument("--wolne-docs", type=int, default=500)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-wikipedia", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if args.command == "registry":
        value = registry()
        write_json(root / "registry.json", value)
    elif args.command == "acquire":
        value = acquire(root, target_tokens=args.target_tokens,
                        gutenberg_docs=args.gutenberg_docs,
                        wolne_docs=args.wolne_docs, workers=args.workers,
                        include_wikipedia=not args.no_wikipedia)
    elif args.command == "wikipedia":
        value = acquire_wikipedia(root)
    elif args.command == "assemble":
        value = assemble(root)
    elif args.command == "pack":
        value = pack(root)
    else:
        value = verify(root)
    if args.out:
        write_json(args.out, value)
    print(json.dumps({"command": args.command,
                      "summary": {key: value[key] for key in value
                                  if key in ("documents", "content_tokens",
                                             "positions_beyond_512",
                                             "passed", "all_oracles_passed")}},
                     sort_keys=True))


if __name__ == "__main__":
    main()
