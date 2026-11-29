"""Bounded bilingual multi-domain reservoir builder (T0049).

Streams a small, reused set of reviewed public sources, normalizes to
splot-doc-v1, deduplicates exactly, freezes a group split and writes private
JSONL plus a sanitized coverage report. No text is committed.
"""
import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from html import unescape
from pathlib import Path

DOMAINS = ("general", "literature", "history", "geography", "math",
           "physical_science", "life_science", "engineering", "programming",
           "systems", "social_science", "education")
LANGUAGES = ("pl", "en", "code", "mixed")
PERMISSIVE = {"Public Domain", "CC0", "CC0-1.0", "CC-By", "CC BY", "MIT",
              "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "Unlicense",
              "Various open data", "Various open science",
              "Open Parliament Licence v3.0", "PSF", "public-domain"}
EXCLUDED = {"CC-By-SA", "CC BY-SA", "CC BY-NC", "CC BY-ND", "GFDL"}
MAX_RECORD_BYTES = 4 * 1024 * 1024
MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
NETWORK_CAP = 8 * 1024 * 1024 * 1024
USER_AGENT = "splot-t0049/1.0"


@dataclass
class Doc:
    source_id: str
    group_id: str
    record_id: str
    text: str
    language: str
    domain: str
    subdomain: str
    genre: str
    license_id: str
    license_url: str
    license_evidence_sha256: str
    attribution: str
    source_url: str
    revision: str

    @property
    def content_sha256(self):
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def doc_id(self):
        identity = {"source_id": self.source_id, "revision": self.revision,
                    "record_id": self.record_id}
        return hashlib.sha256(json.dumps(identity, sort_keys=True,
                                         separators=(",", ":")).encode()).hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def clean_text(value):
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value)
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n{4,}", "\n\n\n", value)
    return value.strip()


def fetch(url, *, max_bytes=MAX_ARCHIVE_BYTES, timeout=60, headers=None):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        length = response.headers.get("Content-Length")
        if length is not None and int(length) > max_bytes:
            raise ValueError(f"content length exceeds cap: {url}")
        chunks, total = [], 0
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise ValueError(f"stream exceeded cap: {url}")
            chunks.append(block)
        return b"".join(chunks), response.geturl()


def license_evidence(url):
    data, final = fetch(url, max_bytes=1 << 20)
    return {"url": final, "sha256": sha256_bytes(data), "bytes": len(data)}


# ---------------------------------------------------------------- Common Corpus
def common_corpus(license_map, *, max_docs=40000, max_bytes=180 * 1024 * 1024):
    from datasets import load_dataset
    stream = load_dataset("PleIAs/common_corpus", split="train", streaming=True)
    language_map = {"English": "en", "Polish": "pl"}
    domain_map = {
        "Github Open Source": ("programming", "code", "source"),
        "US-PD-Newspapers": ("history", "newspaper", "news"),
        "VoxPopuli": ("social_science", "parliament", "speech"),
        "Open Parliament": ("social_science", "parliament", "proceedings"),
        "USPTO": ("engineering", "patents", "technical"),
        "US-PD-Books": ("literature", "us-pd-books", "book"),
        "LibriLight": ("literature", "librilight", "book"),
        "English-PD": ("literature", "english-pd", "book"),
        "Caselaw Access Project": ("social_science", "caselaw", "legal"),
        "UK Hansard – House of Commons": ("social_science", "hansard", "proceedings"),
        "UK Hansard – Written Answers": ("social_science", "hansard", "proceedings"),
        "EUR-Lex": ("social_science", "eurlex", "legal"),
        "SEC": ("social_science", "sec", "filings"),
        "GovInfo": ("social_science", "govinfo", "government"),
        "NewZealand-PD-Newspapers": ("history", "newspapers", "news"),
    }
    produced = 0
    total = 0
    for row in stream:
        if produced >= max_docs or total >= max_bytes:
            break
        license_id = row.get("license") or ""
        collection = row.get("collection") or ""
        if license_id in EXCLUDED or license_id not in PERMISSIVE:
            continue
        if collection == "Wikipedia" or "Court" in collection or collection == "Wikidata":
            continue
        language = language_map.get(row.get("language"))
        if language is None and collection == "Github Open Source":
            language = "code"
            domain, subdomain, genre = domain_map[collection]
        elif language is None:
            continue
        else:
            domain, subdomain, genre = domain_map.get(
                collection, ("general", collection.lower()[:40] or "web", "prose"))
        text = clean_text(row.get("text") or "")
        if len(text.encode()) < 200 or len(text.encode()) > MAX_RECORD_BYTES:
            continue
        yield Doc(
            source_id="common-corpus", group_id=f"cc:{row.get('identifier') or sha256_bytes(text.encode())[:16]}",
            record_id=str(row.get("identifier") or sha256_bytes(text.encode())),
            text=text, language=language, domain=domain, subdomain=subdomain,
            genre=genre, license_id=license_id,
            license_url=license_map["common-corpus"]["url"],
            license_evidence_sha256=license_map["common-corpus"]["sha256"],
            attribution="Common Corpus (PleIAs); row-level licence and collection",
            source_url="https://huggingface.co/datasets/PleIAs/common_corpus",
            revision="streaming-2026-11-29")
        produced += 1
        total += len(text.encode())


# ------------------------------------------------------------------------ PPC
def ppc(license_map, private, *, max_bytes=8 * 1024 * 1024):
    documents = json.loads((private / "documents.json").read_text())
    total = 0
    for row in documents:
        path = private / "text" / f"{row['doc_id']}.txt"
        if not path.is_file():
            continue
        text = clean_text(path.read_text(encoding="utf-8"))
        if not text:
            continue
        encoded = len(text.encode())
        if total + encoded > max_bytes:
            break
        total += encoded
        yield Doc(
            source_id="ppc-term", group_id=row["doc_id"], record_id=row["doc_id"],
            text=text, language="pl", domain="social_science",
            subdomain="parliament", genre="proceedings",
            license_id="public-domain", license_url=license_map["ppc-term"]["url"],
            license_evidence_sha256=license_map["ppc-term"]["sha256"],
            attribution="Polish Parliamentary Corpus, IPI PAN; public-domain text",
            source_url="https://clip.ipipan.waw.pl/PPC",
            revision="archive-sha256:578892db577bd6f258b34a415b24b3ca05a1625df0d8ebcaf0873987525a800a")


# ------------------------------------------------------------------- Gutenberg
def gutenberg(license_map, *, limit=30, max_bytes=60 * 1024 * 1024):
    total = 0
    for language in ("pl", "en"):
        listing, _ = fetch(f"https://gutendex.com/books?languages={language}&copyright=false",
                           max_bytes=8 << 20)
        books = json.loads(listing)["results"]
        for book in books[:limit]:
            formats = book.get("formats") or {}
            url = formats.get("text/plain; charset=utf-8") or formats.get("text/plain")
            if not url:
                continue
            try:
                data, final = fetch(url, max_bytes=MAX_RECORD_BYTES)
            except (OSError, ValueError):
                continue
            text = clean_text(data.decode("utf-8", errors="replace"))
            if len(text.encode()) < 2000 or len(text.encode()) > MAX_RECORD_BYTES:
                continue
            if total + len(text.encode()) > max_bytes:
                return
            total += len(text.encode())
            subjects = " ".join(book.get("subjects") or []).lower()
            if any(word in subjects for word in ("history", "historical")):
                domain, genre = "history", "book"
            elif any(word in subjects for word in ("geography", "travel", "description")):
                domain, genre = "geography", "book"
            elif any(word in subjects for word in ("science", "physics", "chemistry", "biology")):
                domain, genre = "physical_science", "book"
            elif any(word in subjects for word in ("philosophy", "economics", "law", "politics")):
                domain, genre = "social_science", "book"
            else:
                domain, genre = "literature", "fiction"
            yield Doc(
                source_id="gutenberg", group_id=f"gutenberg:{book['id']}",
                record_id=str(book["id"]), text=text, language=language,
                domain=domain, subdomain="books", genre=genre,
                license_id="Public Domain", license_url=license_map["gutenberg"]["url"],
                license_evidence_sha256=license_map["gutenberg"]["sha256"],
                attribution="Project Gutenberg; public-domain text",
                source_url=final, revision=f"gutenberg:{book['id']}")


# ------------------------------------------------------------- Standard Ebooks
def standard_ebooks(license_map, *, books, max_bytes=20 * 1024 * 1024):
    total = 0
    for slug in books:
        url = f"https://standardebooks.org/ebooks/{slug}/downloads/{slug.split('/')[-1]}.epub"
        try:
            data, final = fetch(url, max_bytes=MAX_RECORD_BYTES * 2)
        except (OSError, ValueError):
            continue
        try:
            archive = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile:
            continue
        paragraphs = []
        for name in archive.namelist():
            if not name.endswith((".xhtml", ".html")):
                continue
            if any(token in name.lower() for token in ("titlepage", "imprint", "colophon",
                                                       "uncopyright", "endnotes")):
                continue
            raw = archive.read(name).decode("utf-8", errors="replace")
            raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
            raw = re.sub(r"</(p|div|h[1-6]|li|br)>", "\n", raw, flags=re.I)
            text = unescape(re.sub(r"<[^>]+>", " ", raw))
            paragraphs.append(clean_text(text))
        text = clean_text("\n\n".join(part for part in paragraphs if part))
        if len(text.encode()) < 2000 or len(text.encode()) > MAX_RECORD_BYTES:
            continue
        if total + len(text.encode()) > max_bytes:
            return
        total += len(text.encode())
        yield Doc(
            source_id="standard-ebooks", group_id=f"se:{slug}",
            record_id=slug, text=text, language="en", domain="literature",
            subdomain="books", genre="fiction", license_id="CC0",
            license_url=license_map["standard-ebooks"]["url"],
            license_evidence_sha256=license_map["standard-ebooks"]["sha256"],
            attribution="Standard Ebooks; CC0 edition",
            source_url=final, revision=f"se:{slug}")


# --------------------------------------------------------------------- TLDR
def tldr(license_map, *, max_bytes=8 * 1024 * 1024):
    data, final = fetch("https://codeload.github.com/tldr-pages/tldr/tar.gz/refs/heads/main",
                        max_bytes=64 << 20)
    total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith(".md"):
                continue
            if "/pages/" not in member.name and "/pages.pl/" not in member.name:
                continue
            language = "pl" if "/pages.pl/" in member.name else "en"
            handle = archive.extractfile(member)
            if handle is None:
                continue
            text = clean_text(handle.read().decode("utf-8", errors="replace"))
            if len(text.encode()) < 40:
                continue
            if total + len(text.encode()) > max_bytes:
                return
            total += len(text.encode())
            yield Doc(
                source_id="tldr", group_id=f"tldr:{member.name}",
                record_id=member.name, text=text, language=language,
                domain="systems", subdomain="cli", genre="reference",
                license_id="CC BY 4.0", license_url=license_map["tldr"]["url"],
                license_evidence_sha256=license_map["tldr"]["sha256"],
                attribution="tldr-pages contributors; CC BY 4.0",
                source_url="https://github.com/tldr-pages/tldr",
                revision="main@2026-11-29")


# --------------------------------------------------------------- CPython docs
def cpython_docs(license_map, *, max_bytes=40 * 1024 * 1024):
    data, final = fetch("https://codeload.github.com/python/cpython/tar.gz/refs/tags/v3.13.7",
                        max_bytes=256 << 20)
    total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith((".rst", ".md")):
                continue
            if "/Doc/" not in member.name:
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            text = clean_text(handle.read().decode("utf-8", errors="replace"))
            if len(text.encode()) < 200:
                continue
            if total + len(text.encode()) > max_bytes:
                return
            total += len(text.encode())
            yield Doc(
                source_id="cpython-docs", group_id=f"cpython:{member.name.split('/Doc/')[1].split('/')[0]}",
                record_id=member.name, text=text, language="en",
                domain="programming", subdomain="language-docs", genre="documentation",
                license_id="PSF", license_url=license_map["cpython-docs"]["url"],
                license_evidence_sha256=license_map["cpython-docs"]["sha256"],
                attribution="Python Software Foundation; CPython documentation",
                source_url="https://github.com/python/cpython",
                revision="v3.13.7")


# ---------------------------------------------------------------- Europe PMC
def europe_pmc(license_map, *, max_articles=150, max_bytes=30 * 1024 * 1024):
    query = urllib.parse.quote('(OPEN_ACCESS:Y) AND (LICENSE:"cc by" OR LICENSE:"cc0") AND (LANG:"eng")')
    listing, _ = fetch("https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
                       f"query={query}&format=json&pageSize=100&resultType=core",
                       max_bytes=32 << 20)
    results = json.loads(listing)["resultList"]["result"]
    listing_sha = sha256_bytes(listing)
    total = 0
    for item in results[:max_articles]:
        pmcid = item.get("pmcid")
        if not pmcid:
            continue
        try:
            data, final = fetch(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                                max_bytes=MAX_RECORD_BYTES)
        except (OSError, ValueError):
            continue
        raw = data.decode("utf-8", errors="replace")
        body = re.search(r"<body[^>]*>(.*)</body>", raw, re.S)
        if not body:
            continue
        text = unescape(re.sub(r"<[^>]+>", " ", body.group(1)))
        text = clean_text(re.sub(r"\s+", " ", text))
        if len(text.encode()) < 1000:
            continue
        if total + len(text.encode()) > max_bytes:
            return
        total += len(text.encode())
        yield Doc(
            source_id="europe-pmc", group_id=f"pmc:{pmcid}",
            record_id=pmcid, text=text, language="en",
            domain="life_science", subdomain="biomedicine", genre="article",
            license_id="CC BY/CC0", license_url=license_map.get("europe-pmc", {}).get(
                "url", "https://europepmc.org/downloads/openaccess"),
            license_evidence_sha256=listing_sha,
            attribution=f"Europe PMC {pmcid}; open-access CC BY/CC0",
            source_url=final, revision=f"pmcid:{pmcid}")


# ------------------------------------------------------------------ Reservoir
def split_for(group_id):
    value = int(hashlib.sha256(group_id.encode()).hexdigest(), 16) / (1 << 256)
    return "train" if value < 0.98 else "validation" if value < 0.99 else "test"


def build(sources, out_dir, *, max_total_bytes=700 * 1024 * 1024):
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_content, seen_normalized = set(), set()
    rows = []
    duplicates = 0
    rejected = 0
    total = 0
    for doc in sources:
        encoded = doc.text.encode("utf-8")
        if len(encoded) > MAX_RECORD_BYTES or total + len(encoded) > max_total_bytes:
            rejected += 1
            continue
        content_hash = doc.content_sha256
        normalized = hashlib.sha256(re.sub(r"\s+", " ", doc.text.lower()).encode()).hexdigest()
        if content_hash in seen_content or normalized in seen_normalized:
            duplicates += 1
            continue
        seen_content.add(content_hash)
        seen_normalized.add(normalized)
        total += len(encoded)
        rows.append(doc)
    records = []
    for doc in rows:
        record = asdict(doc)
        record.update({"schema": "splot-doc-v1", "doc_id": doc.doc_id,
                       "content_sha256": doc.content_sha256,
                       "split": split_for(doc.group_id)})
        records.append(record)
    records.sort(key=lambda row: row["doc_id"])
    with (out_dir / "reservoir.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    return records, {"documents": len(records), "bytes": total,
                     "duplicates": duplicates, "rejected": rejected}


# --------------------------------------------------------------------- arXiv
def arxiv_cc(license_map, *, categories=("math.AP", "math.CO", "physics.optics"),
             max_articles=40, max_bytes=30 * 1024 * 1024):
    import xml.etree.ElementTree as ET
    ns = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    total, produced = 0, 0
    for category in categories:
        if produced >= max_articles or total >= max_bytes:
            return
        query, _ = fetch("https://export.arxiv.org/api/query?search_query=cat:"
                         f"{urllib.parse.quote(category)}&start=0&max_results=100",
                         max_bytes=8 << 20)
        root = ET.fromstring(query)
        for entry in root.findall("a:entry", ns):
            if produced >= max_articles or total >= max_bytes:
                return
            identifier = entry.findtext("a:id", default="", namespaces=ns).rsplit("/", 1)[-1]
            if not identifier:
                continue
            abs_url = f"https://arxiv.org/abs/{identifier}"
            try:
                page, _ = fetch(abs_url, max_bytes=1 << 20)
            except (OSError, ValueError):
                continue
            page_text = page.decode("utf-8", errors="replace")
            if "Creative Commons" not in page_text:
                continue
            match = re.search(r"https://creativecommons.org/licenses/([^\"']+)", page_text)
            if not match:
                continue
            license_path = match.group(1)
            if any(token in license_path for token in ("nc", "nd", "sa")):
                continue
            pdf_url = f"https://arxiv.org/pdf/{identifier}"
            try:
                pdf, _ = fetch(pdf_url, max_bytes=MAX_RECORD_BYTES)
                text = subprocess.run(["pdftotext", "-", "-"], input=pdf,
                                      capture_output=True, timeout=60).stdout.decode(
                                          "utf-8", errors="replace")
            except (OSError, ValueError, subprocess.SubprocessError):
                continue
            text = clean_text(re.sub(r"\s+\n", "\n", text))
            if len(text.encode()) < 2000:
                continue
            if total + len(text.encode()) > max_bytes:
                return
            total += len(text.encode())
            produced += 1
            domain = "math" if category.startswith("math") else "physical_science"
            yield Doc(
                source_id="arxiv-cc", group_id=f"arxiv:{identifier}",
                record_id=identifier, text=text, language="en", domain=domain,
                subdomain=category.replace(".", "-"), genre="article",
                license_id="CC BY", license_url=f"https://creativecommons.org/licenses/{license_path}",
                license_evidence_sha256=sha256_bytes(page),
                attribution=f"arXiv {identifier}; CC BY",
                source_url=abs_url, revision=f"arxiv:{identifier}")
