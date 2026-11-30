"""Strict, bounded source adapters for T0051 Polish corpus recovery.

Every adapter yields :class:`provenance.SourceItem` objects with an exact item
hash, an immutable revision pin, item-level licence evidence and a family key.
Adapters never silently substitute a different edition or an aggregate licence
for an item licence; failures are appended to the shared ``errors`` list.
"""
from __future__ import annotations

import hashlib
import html
import io
import json
import re
import subprocess
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import provenance as prov

YEAR = 2026
USER_AGENT = "splot-t0051/1.0 (+https://github.com/jtrefon/splot-lm)"
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- #
# HTTP with redirect/host/byte caps
# --------------------------------------------------------------------------- #
class FetchError(RuntimeError):
    pass


class _Redirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, allowed_hosts: set[str] | None, max_redirects: int):
        self.allowed_hosts = allowed_hosts
        self.max_redirects = max_redirects
        self.count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != "https":
            raise FetchError(f"redirect to non-https URL: {newurl}")
        if self.allowed_hosts and parsed.hostname not in self.allowed_hosts:
            raise FetchError(f"redirect to disallowed host: {parsed.hostname}")
        self.count += 1
        if self.count > self.max_redirects:
            raise FetchError(f"redirect limit exceeded: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@dataclass
class Fetched:
    data: bytes
    final_url: str
    content_type: str
    status: int


class HttpClient:
    def __init__(self, *, timeout: int = 60, max_redirects: int = 5):
        self.timeout = timeout
        self.max_redirects = max_redirects
        self.bytes_read = 0
        self.requests = 0

    def fetch(self, url: str, *, max_bytes: int, allowed_hosts: set[str] | None = None,
              content_types: tuple[str, ...] | None = None,
              headers: dict[str, str] | None = None) -> Fetched:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https":
            raise FetchError(f"refusing non-https URL: {url}")
        if allowed_hosts and parsed.hostname not in allowed_hosts:
            raise FetchError(f"host not allowed: {parsed.hostname}")
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT, "Accept": "*/*", **(headers or {})})
        opener = urllib.request.build_opener(
            _Redirect(allowed_hosts, self.max_redirects))
        with opener.open(request, timeout=self.timeout) as response:
            length = response.headers.get("Content-Length")
            if length is not None and int(length) > max_bytes:
                raise FetchError(f"content length {length} exceeds cap {max_bytes}: {url}")
            content_type = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if content_types and content_type not in content_types:
                raise FetchError(f"unexpected content type {content_type!r}: {url}")
            self.requests += 1
            chunks, total = [], 0
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                total += len(block)
                if total > max_bytes:
                    raise FetchError(f"stream exceeded cap {max_bytes}: {url}")
                chunks.append(block)
            data = b"".join(chunks)
            self.bytes_read += len(data)
            return Fetched(data, response.geturl(), content_type,
                           int(getattr(response, "status", 200)))
    def json(self, url: str, *, max_bytes: int, allowed_hosts: set[str] | None = None,
             headers: dict[str, str] | None = None):
        found = self.fetch(url, max_bytes=max_bytes, allowed_hosts=allowed_hosts,
                           content_types=("application/json", "text/json",
                                          "application/vnd.github+json"),
                           headers=headers)
        return json.loads(found.data), found


def evidence(client: HttpClient, url: str, *, allowed_hosts: set[str],
             max_bytes: int = 2 * 1024 * 1024) -> dict:
    found = client.fetch(url, max_bytes=max_bytes, allowed_hosts=allowed_hosts)
    return {"url": found.final_url, "sha256": sha256(found.data),
            "bytes": len(found.data), "retrieved_utc": utc_now()}


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean(value: str) -> str:
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _CONTROL.sub("", value)
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"[ \t]{2,}", " ", value)
    value = re.sub(r"\n{4,}", "\n\n\n", value)
    return value.strip()


def chunk_text(text: str, *, target: int = 700 * 1024,
               hard_max: int = prov.MAX_RECORD_BYTES,
               min_bytes: int = 400) -> list[str]:
    text = clean(text)
    if not text:
        return []
    blocks = re.split(r"\n{2,}|\f", text)
    chunks, current, size = [], [], 0
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        encoded = len(block.encode("utf-8"))
        if encoded > hard_max:
            for line in block.splitlines():
                line_size = len(line.encode("utf-8"))
                if size + line_size + 1 > target and current:
                    chunks.append("\n".join(current))
                    current, size = [], 0
                current.append(line)
                size += line_size + 1
            continue
        if size + encoded + 1 > target and current:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(block)
        size += encoded + 1
    if current:
        chunks.append("\n".join(current))
    return [chunk for chunk in chunks if len(chunk.encode("utf-8")) >= min_bytes]


def pdf_text(data: bytes, *, timeout: int = 180) -> str:
    try:
        result = subprocess.run(["pdftotext", "-layout", "-", "-"], input=data,
                                capture_output=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FetchError(f"pdftotext failed: {exc}") from exc
    if result.returncode != 0:
        raise FetchError(f"pdftotext exit {result.returncode}: {result.stderr[:200]!r}")
    return result.stdout.decode("utf-8", errors="replace")


def _item(**values) -> prov.SourceItem:
    text, redactions = prov.redact(clean(values.pop("text")))
    if redactions:
        values.setdefault("notes", "")
        values["notes"] = (values["notes"] + " redactions=" +
                           json.dumps(redactions, sort_keys=True)).strip()
    return prov.SourceItem(text=text, **values)


# --------------------------------------------------------------------------- #
# Wolne Lektury — Polish PD prose with per-author death dates
# --------------------------------------------------------------------------- #
WL_HOSTS = {"wolnelektury.pl"}
WL_LICENSE_URL = "https://wolnelektury.pl/info/o-projekcie/"
PROSE_MARKERS = ("powieść", "opowiadanie", "nowela", "rozprawa", "esej",
                 "publicystyka", "pamiętnik", "reportaż", "felieton", "list",
                 "baśń", "poemat prozą", "gawęda")


def _death_year(description: str) -> int | None:
    for pattern in (r"Zm\.</dt><dd>[^<]*?(\d{4})",
                    r"(?i)zmar[^\d]{0,80}(\d{4})",
                    r"(?i)zm\.\s*[^\d]{0,40}(\d{4})"):
        match = re.search(pattern, description)
        if match:
            return int(match.group(1))
    return None


def _wl_domain(book: dict) -> tuple[str, str, str]:
    genres = " ".join((genre.get("name") or "") for genre in (book.get("genres") or []))
    title = book.get("title") or ""
    haystack = (genres + " " + title).casefold()
    if any(word in haystack for word in ("pamiętnik", "histori", "kronik")):
        return "history", "memoir", "pamiętnik"
    if any(word in haystack for word in ("esej", "publicyst", "felieton",
                                         "reportaż", "rozprawa", "list")):
        return "general", "essay", "esej"
    return "literature", "prose", "powieść"


def _epub_text(data: bytes) -> tuple[str, list[str]]:
    archive = zipfile.ZipFile(io.BytesIO(data))
    parts, included = [], []
    for name in sorted(archive.namelist()):
        low = name.casefold()
        if not low.endswith((".xhtml", ".html")):
            continue
        if any(token in low for token in ("przypis", "footnote", "endnote",
                                          "titlepage", "title.xhtml", "nav.xhtml",
                                          "cover", "colophon", "copyright",
                                          "imprint", "license")):
            continue
        raw = archive.read(name).decode("utf-8", errors="replace")
        raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw,
                     flags=re.S | re.I)
        raw = re.sub(r'<[^>]*class="[^"]*(przypis|footnote|endnote)[^"]*"[^>]*>.*?</[^>]+>',
                     " ", raw, flags=re.S | re.I)
        raw = re.sub(r"</(p|div|h[1-6]|li|br|tr|blockquote)>", "\n", raw,
                     flags=re.I)
        text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
        text = clean(text)
        if text:
            parts.append(text)
            included.append(name)
    return clean("\n\n".join(parts)), included


def wolne_lektury(client: HttpClient, *, max_bytes: int, errors: list[dict],
                  max_books: int = 400) -> object:
    found = client.fetch(
        "https://wolnelektury.pl/api/books/?format=json", max_bytes=16 << 20,
        allowed_hosts=WL_HOSTS, content_types=("application/json",))
    books = json.loads(found.data)
    listing_sha = sha256(found.data)
    licence = evidence(client, WL_LICENSE_URL, allowed_hosts=WL_HOSTS)
    candidates = []
    for book in books:
        genre = (book.get("genre") or "").casefold()
        if book.get("kind") != "Epika":
            continue
        if not any(marker in genre for marker in PROSE_MARKERS):
            continue
        candidates.append(book)
    candidates.sort(key=lambda book: ((book.get("author") or "").casefold(),
                                      book.get("slug") or ""))
    authors: dict[str, tuple[int | None, str]] = {}
    produced = total = 0
    for book in candidates:
        if total >= max_bytes or produced >= max_books:
            return
        slug = book.get("slug")
        try:
            detail_found = client.fetch(f"https://wolnelektury.pl/api/books/{slug}/",
                                        max_bytes=2 << 20, allowed_hosts=WL_HOSTS,
                                        content_types=("application/json",))
            detail = json.loads(detail_found.data)
            if detail.get("translators"):
                continue
            author_rows = detail.get("authors") or []
            if not author_rows:
                continue
            deaths = []
            for author in author_rows:
                author_slug = author.get("slug")
                if author_slug not in authors:
                    author_found = client.fetch(
                        f"https://wolnelektury.pl/api/authors/{author_slug}/",
                        max_bytes=2 << 20, allowed_hosts=WL_HOSTS,
                        content_types=("application/json",))
                    info = json.loads(author_found.data)
                    authors[author_slug] = (_death_year(info.get("description") or ""),
                                            info.get("name") or author.get("name") or "")
                death, name = authors[author_slug]
                deaths.append((death, name))
            if any(death is None or death + 70 >= YEAR for death, _ in deaths):
                continue
            epub_url = detail.get("epub")
            if not epub_url:
                continue
            epub_found = client.fetch(epub_url, max_bytes=64 << 20,
                                      allowed_hosts=WL_HOSTS,
                                      content_types=("application/epub+zip",
                                                     "application/zip",
                                                     "application/octet-stream"))
            text, included = _epub_text(epub_found.data)
            if len(text.encode("utf-8")) < 2000:
                continue
            domain, subdomain, genre = _wl_domain(detail)
            names = ", ".join(name for _, name in deaths if name)
            group = prov.family_key("wl", "author", author_rows[0].get("slug"))
            for index, chunk in enumerate(chunk_text(text)):
                if total >= max_bytes:
                    return
                size = len(chunk.encode("utf-8"))
                if total + size > max_bytes:
                    return
                yield _item(
                    source_id="wolne-lektury", source_family="wolne-lektury",
                    source_revision=f"sha256:{sha256(epub_found.data)}",
                    record_id=f"{slug}#{index}" if index else slug,
                    item_sha256=sha256(epub_found.data), item_url=epub_url,
                    text=chunk, language="pl", domain=domain,
                    subdomain=subdomain, genre=genre,
                    license_id="PD", license_version="",
                    license_url=WL_LICENSE_URL,
                    license_evidence_sha256=licence["sha256"],
                    license_basis=("author death " +
                                   ",".join(str(death) for death, _ in deaths) +
                                   "; life+70; editorial annotations excluded"),
                    attribution=f"{names}, {detail.get('title')}; Wolne Lektury",
                    author=names,
                    author_death_year=max(death for death, _ in deaths),
                    translator_death_years=(), edition="Wolne Lektury EPUB",
                    territorial_basis="Poland life+70; work public domain",
                    derivation="original", parent_record_id="",
                    family_keys=(group, prov.family_key("wl", "work",
                                                        detail.get("title") or slug)),
                    group_id=group, retrieved_utc=utc_now(),
                    raw_bytes=len(epub_found.data),
                    source_url="https://wolnelektury.pl/",
                    notes=("EPUB chapters only; footnotes/annotations excluded; "
                           f"book_api_sha256={sha256(json.dumps(detail, sort_keys=True).encode())}; "
                           f"listing_sha256={listing_sha}"))
                total += size
                produced += 1
        except Exception as exc:  # per-book failure is recorded, not hidden
            errors.append({"source": "wolne-lektury", "record": slug,
                           "error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# OpenStax Poland — CC BY 4.0 Polish textbooks
# --------------------------------------------------------------------------- #
OSPL_HOSTS = {"openstax.pl"}
OSPL_DOMAINS = {
    "Fizyka_dla_szkół_wyższych_tom_1": ("physical_science", "physics", "textbook"),
    "Fizyka_dla_szkół_wyższych_tom_2": ("physical_science", "physics", "textbook"),
    "Fizyka_dla_szkół_wyższych_tom_3": ("physical_science", "physics", "textbook"),
    "Psychologia": ("social_science", "psychology", "textbook"),
    "Mikroekonomia–Podstawy": ("social_science", "economics", "textbook"),
    "Makroekonomia–Podstawy": ("social_science", "economics", "textbook"),
    "Marketing-podstawy": ("social_science", "marketing", "textbook"),
    "Zywienie": ("life_science", "nutrition", "textbook"),
}


def openstax_pl(client: HttpClient, *, max_bytes: int, errors: list[dict]) -> object:
    page = client.fetch("https://openstax.pl/en/books", max_bytes=8 << 20,
                        allowed_hosts=OSPL_HOSTS,
                        content_types=("text/html",))
    slugs = sorted(set(urllib.parse.unquote(slug) for slug in re.findall(
        r"https://openstax\.pl/en/book-details\?book=([^\"&]+)", page.data.decode(
            "utf-8", errors="replace"))))
    total = 0
    for slug in slugs:
        if total >= max_bytes:
            return
        domain, subdomain, genre = OSPL_DOMAINS.get(
            slug, ("general", "textbook", "textbook"))
        url = "https://openstax.pl/en/book-details?book=" + urllib.parse.quote(slug, safe="")
        try:
            found = client.fetch(url, max_bytes=8 << 20, allowed_hosts=OSPL_HOSTS,
                                 content_types=("text/html",))
            body = found.data.decode("utf-8", errors="replace")
            if "Creative Commons Attribution License v4.0" not in body and \
                    "CC BY 4.0" not in body:
                errors.append({"source": "openstax-pl", "record": slug,
                               "error": "no explicit CC BY 4.0 statement"})
                continue
            match = re.search(
                r'href="(https://openstax\.pl/wp-content/uploads/[^"]+\.pdf)"', body)
            if not match:
                errors.append({"source": "openstax-pl", "record": slug,
                               "error": "no direct PDF export"})
                continue
            pdf_url = html.unescape(match.group(1))
            pdf = client.fetch(pdf_url, max_bytes=256 << 20,
                               allowed_hosts=OSPL_HOSTS,
                               content_types=("application/pdf",))
            text = pdf_text(pdf.data)
            pdf_sha = sha256(pdf.data)
            for index, chunk in enumerate(chunk_text(text)):
                size = len(chunk.encode("utf-8"))
                if total >= max_bytes:
                    return
                if total + size > max_bytes:
                    return
                yield _item(
                    source_id="openstax-pl", source_family="openstax-pl",
                    source_revision=f"sha256:{pdf_sha}",
                    record_id=f"{slug}:chunk{index}", item_sha256=pdf_sha,
                    item_url=pdf_url, text=chunk, language="pl",
                    domain=domain, subdomain=subdomain, genre=genre,
                    license_id="CC-BY-4.0", license_version="4.0",
                    license_url="https://creativecommons.org/licenses/by/4.0/",
                    license_evidence_sha256=sha256(found.data),
                    license_basis="OpenStax Polska book page states CC BY 4.0",
                    attribution=f"OpenStax Polska, {slug}; CC BY 4.0",
                    author="OpenStax Polska", author_death_year=None,
                    translator_death_years=(), edition=slug,
                    territorial_basis="CC BY 4.0 worldwide",
                    derivation="original", parent_record_id="",
                    family_keys=(prov.family_key("ospl", slug),),
                    group_id=prov.family_key("ospl", slug),
                    retrieved_utc=utc_now(), raw_bytes=len(pdf.data),
                    source_url=url,
                    notes="PDF body text; cover/front matter included")
                total += size
        except Exception as exc:
            errors.append({"source": "openstax-pl", "record": slug,
                           "error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# DGT-TM — EU reuse, parallel PL/EN legal text
# --------------------------------------------------------------------------- #
DGT_HOSTS = {"wt-public.emm4u.eu", "eur-lex.europa.eu"}
DGT_LICENSE_URL = ("https://eur-lex.europa.eu/legal-content/EN/TXT/"
                   "?uri=CELEX:32011D0833")
DGT_VOLUMES = (
    ("DGT-TM-2011", "Vol_2010_4.zip"),
    ("DGT-TM-2012", "Vol_2011_1.zip"),
    ("DGT-TM-2013", "Vol_2012_1.zip"),
)


def _tmx_pairs(data: bytes):
    import xml.etree.ElementTree as ET
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16")
        text = re.sub(r'encoding="[^"]+"', 'encoding="utf-8"', text, count=1)
        data = text.encode("utf-8")
    pairs = []
    for event, elem in ET.iterparse(io.BytesIO(data), events=("end",)):
        if not elem.tag.endswith("tu"):
            continue
        langs = {}
        tuid = elem.get("tuid") or ""
        for tuv in elem.iter():
            if not tuv.tag.endswith("tuv"):
                continue
            lang = (tuv.get("lang") or tuv.get(XML_LANG) or "").lower().split("-")[0]
            seg = None
            for child in tuv.iter():
                if child.tag.endswith("seg"):
                    seg = child
                    break
            if lang and seg is not None and seg.text:
                langs[lang] = seg.text.strip()
        if "pl" in langs and "en" in langs:
            pairs.append((tuid, langs["pl"], langs["en"]))
        elem.clear()
    return pairs


def dgt_tm(client: HttpClient, *, max_bytes: int, errors: list[dict]) -> object:
    licence = evidence(client, DGT_LICENSE_URL, allowed_hosts={"eur-lex.europa.eu"})
    total = 0
    for volume, name in DGT_VOLUMES:
        if total >= max_bytes:
            return
        url = f"https://wt-public.emm4u.eu/Resources/{volume}/{name}"
        try:
            archive = client.fetch(url, max_bytes=256 << 20, allowed_hosts=DGT_HOSTS,
                                   content_types=("application/zip",
                                                  "application/octet-stream"))
            zip_sha = sha256(archive.data)
            with zipfile.ZipFile(io.BytesIO(archive.data)) as bundle:
                for member in sorted(bundle.namelist()):
                    if not member.casefold().endswith(".tmx"):
                        continue
                    pairs = _tmx_pairs(bundle.read(member))
                    if not pairs:
                        continue
                    group = prov.family_key("dgt", volume, Path(member).stem)
                    document_family = group
                    pl_parts, en_parts = [], []
                    chunk_index = 0
                    for tuid, pl, en in pairs:
                        pl_parts.append(pl)
                        en_parts.append(en)
                        if (sum(len(part.encode()) for part in pl_parts) >= 4000 or
                                sum(len(part.encode()) for part in en_parts) >= 4000):
                            chunk_group = prov.family_key("dgtchunk", volume,
                                                          Path(member).stem,
                                                          str(chunk_index))
                            for language, parts in (("pl", pl_parts), ("en", en_parts)):
                                text = clean("\n".join(parts))
                                size = len(text.encode("utf-8"))
                                if size < 200:
                                    continue
                                if total + size > max_bytes:
                                    return
                                yield _item(
                                    source_id="dgt-tm", source_family="dgt-tm",
                                    source_revision=f"sha256:{zip_sha}",
                                    record_id=f"{member}:{chunk_index}:{language}",
                                    item_sha256=zip_sha, item_url=url,
                                    text=text, language=language,
                                    domain="social_science", subdomain="law",
                                    genre="legal",
                                    license_id="EU-REUSE-2011-833",
                                    license_version="2011/833/EU",
                                    license_url=DGT_LICENSE_URL,
                                    license_evidence_sha256=licence["sha256"],
                                    license_basis=("Commission Decision 2011/833/EU "
                                                   "reuse; official DGT-TM distribution"),
                                    attribution="European Commission, DGT Translation Memory",
                                    author="European Commission", author_death_year=None,
                                    translator_death_years=(), edition=f"{volume}/{name}",
                                    territorial_basis="EU reuse decision; worldwide with acknowledgement",
                                    derivation="parallel",
                                    parent_record_id=f"{member}:{chunk_index}",
                                    family_keys=(chunk_group, document_family),
                                    group_id=chunk_group, retrieved_utc=utc_now(),
                                    raw_bytes=len(archive.data), source_url=url,
                                    notes=f"TMX parallel segment; first_tuid={tuid}")
                                total += size
                            pl_parts, en_parts = [], []
                            chunk_index += 1
        except Exception as exc:
            errors.append({"source": "dgt-tm", "record": f"{volume}/{name}",
                           "error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# PPC — exact T0046 item evidence reconstruction
# --------------------------------------------------------------------------- #
PPC_ARCHIVE_SHA = "578892db577bd6f258b34a415b24b3ca05a1625df0d8ebcaf0873987525a800a"
PPC_ARCHIVE_URL = "https://kdp.ipipan.waw.pl/static/ppcdump-tei/2005-2007-tei.zip"


def ppc(private: Path, *, max_bytes: int, errors: list[dict]) -> object:
    root = private / "term"
    documents = json.loads((root / "documents.json").read_text())
    rights = (private / "rights-page.html").read_bytes()
    rights_sha = sha256(rights)
    total = 0
    for row in sorted(documents, key=lambda value: value["doc_id"]):
        path = root / "text" / f"{row['doc_id']}.txt"
        if not path.is_file():
            errors.append({"source": "ppc", "record": row["doc_id"],
                           "error": "text file missing"})
            continue
        text = clean(path.read_text(encoding="utf-8"))
        size = len(text.encode("utf-8"))
        if size < 200:
            continue
        if total + size > max_bytes:
            return
        group = prov.family_key("ppc", row["doc_id"])
        yield _item(
            source_id="ppc", source_family="ppc",
            source_revision=f"sha256:{PPC_ARCHIVE_SHA}",
            record_id=row["doc_id"], item_sha256=row["text_sha256"],
            item_url="https://clip.ipipan.waw.pl/PPC",
            text=text, language="pl", domain="social_science",
            subdomain="parliament", genre="proceedings",
            license_id="PD-PROVIDER", license_version="",
            license_url="https://clip.ipipan.waw.pl/PPC",
            license_evidence_sha256=rights_sha,
            license_basis=("PPC provider states parliamentary data is public "
                           "domain; annotations CC BY and excluded"),
            attribution="Polish Parliamentary Corpus, IPI PAN; Sejm RP",
            author="Sejm RP", author_death_year=None, translator_death_years=(),
            edition="PPC 2005-2007 TEI utterance text",
            territorial_basis="Poland; parliamentary proceedings public domain",
            derivation="original", parent_record_id="",
            family_keys=(group,), group_id=group, retrieved_utc=utc_now(),
            raw_bytes=size, source_url="https://clip.ipipan.waw.pl/PPC",
            notes=f"archive_sha256={PPC_ARCHIVE_SHA}; {PPC_ARCHIVE_URL}")
        total += size


# --------------------------------------------------------------------------- #
# OpenStax US — only CC BY 4.0 books
# --------------------------------------------------------------------------- #
OS_HOSTS = {"openstax.org", "assets.openstax.org"}
OS_SLUGS = {"physics": ("physical_science", "physics", "textbook"),
            "statistics": ("math", "statistics", "textbook")}


def openstax_us(client: HttpClient, *, max_bytes: int, errors: list[dict]) -> object:
    found = client.fetch(
        "https://openstax.org/apps/cms/api/v2/pages/?type=books.Book"
        "&fields=title,slug,license_name,license_version,license_url,pdf_url,book_state"
        "&limit=200", max_bytes=8 << 20, allowed_hosts=OS_HOSTS,
        content_types=("application/json", "text/html"))
    payload = json.loads(found.data)
    listing_sha = sha256(found.data)
    total = 0
    for book in payload.get("items", []):
        slug = (book.get("meta") or {}).get("slug")
        if slug not in OS_SLUGS:
            continue
        if book.get("license_name") != "Creative Commons Attribution License" or \
                book.get("license_version") != "4.0":
            continue
        domain, subdomain, genre = OS_SLUGS[slug]
        try:
            pdf = client.fetch(book["pdf_url"], max_bytes=256 << 20,
                               allowed_hosts=OS_HOSTS,
                               content_types=("application/pdf",))
            text = pdf_text(pdf.data)
            pdf_sha = sha256(pdf.data)
            for index, chunk in enumerate(chunk_text(text)):
                size = len(chunk.encode("utf-8"))
                if total >= max_bytes:
                    return
                if total + size > max_bytes:
                    return
                group = prov.family_key("openstax", slug)
                yield _item(
                    source_id="openstax-us", source_family="openstax-us",
                    source_revision=f"sha256:{pdf_sha}",
                    record_id=f"{slug}:chunk{index}", item_sha256=pdf_sha,
                    item_url=book["pdf_url"], text=chunk, language="en",
                    domain=domain, subdomain=subdomain, genre=genre,
                    license_id="CC-BY-4.0", license_version="4.0",
                    license_url="https://creativecommons.org/licenses/by/4.0/",
                    license_evidence_sha256=listing_sha,
                    license_basis="OpenStax CMS metadata license_name CC BY 4.0",
                    attribution=f"OpenStax, {book.get('title')}; CC BY 4.0",
                    author="OpenStax", author_death_year=None,
                    translator_death_years=(), edition=book.get("title") or slug,
                    territorial_basis="CC BY 4.0 worldwide",
                    derivation="original", parent_record_id="",
                    family_keys=(group,), group_id=group,
                    retrieved_utc=utc_now(), raw_bytes=len(pdf.data),
                    source_url=book.get("license_url", ""),
                    notes="PDF body text")
                total += size
        except Exception as exc:
            errors.append({"source": "openstax-us", "record": slug,
                           "error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# arXiv — per-item CC BY 4.0 only
# --------------------------------------------------------------------------- #
ARXIV_HOSTS = {"arxiv.org", "export.arxiv.org"}
ARXIV_CATEGORIES = {
    "math.CO": ("math", "combinatorics"),
    "math.AP": ("math", "analysis"),
    "math.ST": ("math", "statistics"),
    "physics.optics": ("physical_science", "optics"),
    "quant-ph": ("physical_science", "quantum"),
    "cond-mat.stat-mech": ("physical_science", "statistical-mechanics"),
}


def arxiv_cc(client: HttpClient, *, max_bytes: int, errors: list[dict],
             max_per_category: int = 6) -> object:
    total = 0
    for category, (domain, subdomain) in ARXIV_CATEGORIES.items():
        if total >= max_bytes:
            return
        try:
            query = client.fetch(
                "https://export.arxiv.org/api/query?search_query=cat:"
                f"{urllib.parse.quote(category)}&start=0&max_results=40",
                max_bytes=8 << 20, allowed_hosts=ARXIV_HOSTS,
                content_types=("application/atom+xml", "application/xml",
                               "text/xml", "application/octet-stream"))
            import xml.etree.ElementTree as ET
            ns = {"a": "http://www.w3.org/2005/Atom"}
            root = ET.fromstring(query.data)
            entries = root.findall("a:entry", ns)[:max_per_category]
            for entry in entries:
                if total >= max_bytes:
                    return
                identifier = entry.findtext("a:id", default="", namespaces=ns).rsplit("/", 1)[-1]
                title = clean(" ".join(entry.findtext("a:title", default="",
                                                      namespaces=ns).split()))
                authors = [author.findtext("a:name", default="", namespaces=ns)
                           for author in entry.findall("a:author", ns)]
                if not identifier:
                    continue
                abs_url = f"https://arxiv.org/abs/{identifier}"
                try:
                    page = client.fetch(abs_url, max_bytes=2 << 20,
                                        allowed_hosts=ARXIV_HOSTS,
                                        content_types=("text/html",))
                    body = page.data.decode("utf-8", errors="replace")
                    match = re.search(r'class="abs-license".*?href="([^"]+)"', body, re.S)
                    if not match:
                        continue
                    license_url = match.group(1).replace("http://", "https://")
                    if license_url.rstrip("/") != "https://creativecommons.org/licenses/by/4.0":
                        continue
                    pdf = client.fetch(f"https://arxiv.org/pdf/{identifier}",
                                       max_bytes=32 << 20, allowed_hosts=ARXIV_HOSTS,
                                       content_types=("application/pdf",))
                    text = pdf_text(pdf.data)
                    pdf_sha = sha256(pdf.data)
                    group = prov.family_key("arxiv", identifier.split("v")[0])
                    first_author = authors[0] if authors else ""
                    for index, chunk in enumerate(chunk_text(text)):
                        size = len(chunk.encode("utf-8"))
                        if total + size > max_bytes:
                            return
                        yield _item(
                            source_id="arxiv-cc", source_family="arxiv-cc",
                            source_revision=f"arxiv:{identifier}",
                            record_id=f"{identifier}:chunk{index}",
                            item_sha256=pdf_sha, item_url=abs_url,
                            text=chunk, language="en", domain=domain,
                            subdomain=subdomain, genre="article",
                            license_id="CC-BY-4.0", license_version="4.0",
                            license_url=license_url,
                            license_evidence_sha256=sha256(page.data),
                            license_basis="arXiv abs page licence link CC BY 4.0",
                            attribution=f"{', '.join(authors[:3])}, {title}; arXiv {identifier}",
                            author=first_author, author_death_year=None,
                            translator_death_years=(), edition=f"arXiv {identifier}",
                            territorial_basis="CC BY 4.0 worldwide",
                            derivation="original", parent_record_id="",
                            family_keys=(group, prov.family_key("author", first_author)),
                            group_id=group, retrieved_utc=utc_now(),
                            raw_bytes=len(pdf.data), source_url=abs_url,
                            notes=f"category={category}")
                        total += size
                except Exception as exc:
                    errors.append({"source": "arxiv-cc", "record": identifier,
                                   "error": f"{type(exc).__name__}: {exc}"})
                time.sleep(3)
        except Exception as exc:
            errors.append({"source": "arxiv-cc", "record": category,
                           "error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# Europe PMC — per-item CC BY/CC0 licence from article XML
# --------------------------------------------------------------------------- #
PMC_HOSTS = {"www.ebi.ac.uk", "europepmc.org"}


def europe_pmc(client: HttpClient, *, max_bytes: int, errors: list[dict],
               max_articles: int = 100) -> object:
    query = urllib.parse.quote('(OPEN_ACCESS:Y) AND (LICENSE:"cc by" OR LICENSE:"cc0") '
                               'AND (LANG:"eng")')
    found = client.fetch(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        f"query={query}&format=json&pageSize=100&resultType=core",
        max_bytes=16 << 20, allowed_hosts=PMC_HOSTS,
        content_types=("application/json",))
    payload = json.loads(found.data)
    listing_sha = sha256(found.data)
    total = 0
    for item in payload.get("resultList", {}).get("result", [])[:max_articles]:
        if total >= max_bytes:
            return
        pmcid = item.get("pmcid")
        if not pmcid:
            continue
        try:
            xml = client.fetch(
                f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                max_bytes=prov.MAX_RECORD_BYTES, allowed_hosts=PMC_HOSTS,
                content_types=("application/xml", "text/xml"))
            body = xml.data.decode("utf-8", errors="replace")
            licence_match = re.search(r'<license[^>]+xlink:href="([^"]+)"', body)
            if not licence_match:
                continue
            licence_url = licence_match.group(1).replace("http://", "https://")
            if "creativecommons.org/licenses/by/4.0" in licence_url:
                licence_id, version = "CC-BY-4.0", "4.0"
            elif "creativecommons.org/publicdomain/zero/1.0" in licence_url:
                licence_id, version = "CC0-1.0", "1.0"
            else:
                continue
            body_match = re.search(r"<body[^>]*>(.*)</body>", body, re.S)
            if not body_match:
                continue
            text = html.unescape(re.sub(r"<[^>]+>", " ",
                                        body_match.group(1)))
            text = clean(re.sub(r"\s+", " ", text))
            if len(text.encode("utf-8")) < 1000:
                continue
            title = clean(item.get("title") or pmcid)
            group = prov.family_key("pmc", pmcid)
            for index, chunk in enumerate(chunk_text(text)):
                size = len(chunk.encode("utf-8"))
                if total + size > max_bytes:
                    return
                yield _item(
                    source_id="europe-pmc", source_family="europe-pmc",
                    source_revision=f"sha256:{sha256(xml.data)}",
                    record_id=f"{pmcid}:chunk{index}",
                    item_sha256=sha256(xml.data),
                    item_url=f"https://europepmc.org/article/PMC/{pmcid}",
                    text=chunk, language="en", domain="life_science",
                    subdomain="biomedicine", genre="article",
                    license_id=licence_id, license_version=version,
                    license_url=licence_url,
                    license_evidence_sha256=listing_sha,
                    license_basis="Europe PMC full-text XML licence URL",
                    attribution=f"{title}; Europe PMC {pmcid}",
                    author=item.get("authorString") or "", author_death_year=None,
                    translator_death_years=(), edition=pmcid,
                    territorial_basis="CC licence worldwide",
                    derivation="original", parent_record_id="",
                    family_keys=(group,), group_id=group,
                    retrieved_utc=utc_now(), raw_bytes=len(xml.data),
                    source_url=f"https://europepmc.org/article/PMC/{pmcid}",
                    notes="body text only")
                total += size
        except Exception as exc:
            errors.append({"source": "europe-pmc", "record": pmcid,
                           "error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# CPython and TLDR — pinned git commits
# --------------------------------------------------------------------------- #
GITHUB_HOSTS = {"api.github.com", "codeload.github.com", "raw.githubusercontent.com"}


def _github_commit(client: HttpClient, repo: str, ref: str) -> str:
    found = client.fetch(f"https://api.github.com/repos/{repo}/commits/{ref}",
                         max_bytes=4 << 20, allowed_hosts=GITHUB_HOSTS,
                         content_types=("application/json",))
    return json.loads(found.data)["sha"]


def _tarball(client: HttpClient, repo: str, commit: str, *, max_bytes: int) -> bytes:
    found = client.fetch(f"https://codeload.github.com/{repo}/tar.gz/{commit}",
                         max_bytes=max_bytes, allowed_hosts=GITHUB_HOSTS,
                         content_types=("application/x-gzip", "application/gzip",
                                        "application/octet-stream"))
    return found.data


def cpython(client: HttpClient, *, max_bytes: int, errors: list[dict]) -> object:
    try:
        commit = _github_commit(client, "python/cpython", "v3.13.7")
        archive = _tarball(client, "python/cpython", commit, max_bytes=128 << 20)
        archive_sha = sha256(archive)
        licence = client.fetch(
            f"https://raw.githubusercontent.com/python/cpython/{commit}/LICENSE",
            max_bytes=2 << 20, allowed_hosts=GITHUB_HOSTS,
            content_types=("text/plain", "application/octet-stream"))
        licence_sha = sha256(licence.data)
        total = 0
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
            for member in sorted(bundle.getmembers(), key=lambda value: value.name):
                if not member.isfile() or not member.name.endswith((".rst", ".md")):
                    continue
                if "/Doc/" not in member.name:
                    continue
                handle = bundle.extractfile(member)
                if handle is None:
                    continue
                text = clean(handle.read().decode("utf-8", errors="replace"))
                if len(text.encode("utf-8")) < 200:
                    continue
                size = len(text.encode("utf-8"))
                if total + size > max_bytes:
                    return
                group = "repo:cpython"
                yield _item(
                    source_id="cpython-docs", source_family="cpython-docs",
                    source_revision=f"git:{commit}",
                    record_id=member.name, item_sha256=archive_sha,
                    item_url=f"https://github.com/python/cpython/blob/{commit}/{member.name}",
                    text=text, language="en", domain="programming",
                    subdomain="language-docs", genre="documentation",
                    license_id="PSF-2.0", license_version="2.0",
                    license_url="https://docs.python.org/3/license.html",
                    license_evidence_sha256=licence_sha,
                    license_basis="CPython repository LICENSE at pinned commit",
                    attribution=f"Python Software Foundation, CPython {commit}",
                    author="Python Software Foundation", author_death_year=None,
                    translator_death_years=(), edition="CPython v3.13.7",
                    territorial_basis="PSF licence; worldwide",
                    derivation="original", parent_record_id="",
                    family_keys=(group,), group_id=group,
                    retrieved_utc=utc_now(), raw_bytes=size,
                    source_url=f"https://github.com/python/cpython/tree/{commit}",
                    notes="Doc tree only")
                total += size
    except Exception as exc:
        errors.append({"source": "cpython-docs", "record": "tarball",
                       "error": f"{type(exc).__name__}: {exc}"})


def tldr(client: HttpClient, *, max_bytes: int, errors: list[dict]) -> object:
    try:
        commit = _github_commit(client, "tldr-pages/tldr", "main")
        archive = _tarball(client, "tldr-pages/tldr", commit, max_bytes=64 << 20)
        archive_sha = sha256(archive)
        licence = client.fetch(
            f"https://raw.githubusercontent.com/tldr-pages/tldr/{commit}/LICENSE.md",
            max_bytes=2 << 20, allowed_hosts=GITHUB_HOSTS,
            content_types=("text/plain", "application/octet-stream"))
        licence_sha = sha256(licence.data)
        total = 0
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
            for member in sorted(bundle.getmembers(), key=lambda value: value.name):
                if not member.isfile() or not member.name.endswith(".md"):
                    continue
                if "/pages/" not in member.name and "/pages.pl/" not in member.name:
                    continue
                language = "pl" if "/pages.pl/" in member.name else "en"
                handle = bundle.extractfile(member)
                if handle is None:
                    continue
                text = clean(handle.read().decode("utf-8", errors="replace"))
                if len(text.encode("utf-8")) < 40:
                    continue
                size = len(text.encode("utf-8"))
                if total + size > max_bytes:
                    return
                command = Path(member.name).stem
                group = prov.family_key("tldr", command)
                yield _item(
                    source_id="tldr", source_family="tldr",
                    source_revision=f"git:{commit}",
                    record_id=member.name, item_sha256=archive_sha,
                    item_url=f"https://github.com/tldr-pages/tldr/blob/{commit}/{member.name}",
                    text=text, language=language, domain="systems",
                    subdomain="cli", genre="reference",
                    license_id="CC-BY-4.0", license_version="4.0",
                    license_url="https://creativecommons.org/licenses/by/4.0/",
                    license_evidence_sha256=licence_sha,
                    license_basis="tldr repository LICENSE.md at pinned commit",
                    attribution="tldr-pages contributors; CC BY 4.0",
                    author="tldr-pages contributors", author_death_year=None,
                    translator_death_years=(), edition=f"tldr {commit}",
                    territorial_basis="CC BY 4.0 worldwide",
                    derivation="original", parent_record_id="",
                    family_keys=(group, "repo:tldr"), group_id=group,
                    retrieved_utc=utc_now(), raw_bytes=size,
                    source_url=f"https://github.com/tldr-pages/tldr/tree/{commit}",
                    notes="translations grouped by command")
                total += size
    except Exception as exc:
        errors.append({"source": "tldr", "record": "tarball",
                       "error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# USGS, IES/WWC, NASA — US Government public domain
# --------------------------------------------------------------------------- #
USGS_HOSTS = {"pubs.usgs.gov"}
USGS_LICENSE_URL = ("https://www.usgs.gov/information-policies-and-instructions/"
                    "copyrights-and-credits")


def usgs(client: HttpClient, *, max_bytes: int, errors: list[dict],
         max_documents: int = 12) -> object:
    licence = evidence(client, USGS_LICENSE_URL, allowed_hosts={"www.usgs.gov"})
    total = produced = 0
    for query in ("geography", "earth science", "geologic map"):
        if total >= max_bytes or produced >= max_documents:
            return
        try:
            found = client.fetch(
                "https://pubs.usgs.gov/pubs-services/publication/"
                f"?q={urllib.parse.quote(query)}&page_size=40",
                max_bytes=16 << 20, allowed_hosts=USGS_HOSTS,
                content_types=("application/json",))
            data = json.loads(found.data)
            listing_sha = sha256(found.data)
            for record in data.get("records", []):
                if total >= max_bytes or produced >= max_documents:
                    return
                pdf_url = ""
                for link in record.get("links") or []:
                    candidate = link.get("url") or ""
                    if "pubs.usgs.gov" in candidate and candidate.endswith(".pdf") \
                            and "spanish" not in candidate.casefold():
                        pdf_url = candidate
                        break
                if not pdf_url:
                    continue
                try:
                    head = client.fetch(pdf_url, max_bytes=48 << 20,
                                        allowed_hosts=USGS_HOSTS,
                                        content_types=("application/pdf",))
                    text = pdf_text(head.data)
                    pdf_sha = sha256(head.data)
                    title = clean(record.get("title") or record.get("id"))
                    group = prov.family_key("usgs", str(record.get("id")))
                    for index, chunk in enumerate(chunk_text(text)):
                        size = len(chunk.encode("utf-8"))
                        if total + size > max_bytes:
                            return
                        yield _item(
                            source_id="usgs", source_family="usgs",
                            source_revision=f"sha256:{pdf_sha}",
                            record_id=f"{record.get('id')}:chunk{index}",
                            item_sha256=pdf_sha, item_url=pdf_url,
                            text=chunk, language="en", domain="geography",
                            subdomain="earth-science", genre="report",
                            license_id="US-GOV-PD", license_version="",
                            license_url=USGS_LICENSE_URL,
                            license_evidence_sha256=licence["sha256"],
                            license_basis="US Government work; 17 U.S.C. 105",
                            attribution=f"USGS, {title}",
                            author="United States Geological Survey",
                            author_death_year=None, translator_death_years=(),
                            edition=str(record.get("id")), territorial_basis="US Government public domain",
                            derivation="original", parent_record_id="",
                            family_keys=(group,), group_id=group,
                            retrieved_utc=utc_now(), raw_bytes=len(head.data),
                            source_url=pdf_url,
                            notes=f"query={query}; listing_sha256={listing_sha}")
                        total += size
                    produced += 1
                except Exception as exc:
                    errors.append({"source": "usgs", "record": record.get("id"),
                                   "error": f"{type(exc).__name__}: {exc}"})
        except Exception as exc:
            errors.append({"source": "usgs", "record": query,
                           "error": f"{type(exc).__name__}: {exc}"})


IES_HOSTS = {"ies.ed.gov"}
IES_LICENSE_URL = "https://ies.ed.gov/ncee/wwc/"


def ies(client: HttpClient, *, max_bytes: int, errors: list[dict]) -> object:
    total = 0
    try:
        page = client.fetch("https://ies.ed.gov/ncee/wwc/PracticeGuides",
                            max_bytes=8 << 20, allowed_hosts=IES_HOSTS,
                            content_types=("text/html",))
        body = page.data.decode("utf-8", errors="replace")
        page_sha = sha256(page.data)
        links = sorted(set(re.findall(r'href="([^"]+\.pdf)"', body)))
        for link in links:
            if total >= max_bytes:
                return
            url = urllib.parse.urljoin("https://ies.ed.gov", link)
            try:
                pdf = client.fetch(url, max_bytes=32 << 20, allowed_hosts=IES_HOSTS,
                                   content_types=("application/pdf",))
                text = pdf_text(pdf.data)
                pdf_sha = sha256(pdf.data)
                name = Path(urllib.parse.urlparse(url).path).stem
                group = prov.family_key("ies", name)
                for index, chunk in enumerate(chunk_text(text)):
                    size = len(chunk.encode("utf-8"))
                    if total + size > max_bytes:
                        return
                    yield _item(
                        source_id="ies-wwc", source_family="ies-wwc",
                        source_revision=f"sha256:{pdf_sha}",
                        record_id=f"{name}:chunk{index}", item_sha256=pdf_sha,
                        item_url=url, text=chunk, language="en",
                        domain="education", subdomain="practice-guide",
                        genre="guide",
                        license_id="US-GOV-PD", license_version="",
                        license_url=IES_LICENSE_URL,
                        license_evidence_sha256=page_sha,
                        license_basis="US Government work; 17 U.S.C. 105",
                        attribution="Institute of Education Sciences, What Works Clearinghouse",
                        author="Institute of Education Sciences", author_death_year=None,
                        translator_death_years=(), edition=name,
                        territorial_basis="US Government public domain",
                        derivation="original", parent_record_id="",
                        family_keys=(group,), group_id=group,
                        retrieved_utc=utc_now(), raw_bytes=len(pdf.data),
                        source_url=url, notes="WWC practice guide")
                    total += size
            except Exception as exc:
                errors.append({"source": "ies-wwc", "record": link,
                               "error": f"{type(exc).__name__}: {exc}"})
    except Exception as exc:
        errors.append({"source": "ies-wwc", "record": "listing",
                       "error": f"{type(exc).__name__}: {exc}"})


NASA_HOSTS = {"ntrs.nasa.gov"}
NASA_LICENSE_URL = "https://www.nasa.gov/nasa-brand-center/images-and-media/"


def nasa(client: HttpClient, *, max_bytes: int, errors: list[dict],
         max_documents: int = 5) -> object:
    licence = evidence(client, NASA_LICENSE_URL, allowed_hosts={"www.nasa.gov"})
    total = produced = 0
    try:
        found = client.fetch(
            "https://ntrs.nasa.gov/api/citations/search?q=technical%20report&page.size=40",
            max_bytes=16 << 20, allowed_hosts=NASA_HOSTS,
            content_types=("application/json",))
        data = json.loads(found.data)
        listing_sha = sha256(found.data)
        for record in data.get("results", []):
            if total >= max_bytes or produced >= max_documents:
                return
            copyright_info = record.get("copyright") or {}
            if not (copyright_info.get("belongsToUsGov") or
                    copyright_info.get("determinationType") in
                    ("GOV_PUBLIC_USE_PERMITTED", "PUBLIC_USE_PERMITTED")):
                continue
            downloads = record.get("downloads") or []
            pdf = next((item for item in downloads
                        if (item.get("mimetype") == "application/pdf")
                        and item.get("links", {}).get("original")), None)
            if not pdf:
                continue
            url = urllib.parse.urljoin("https://ntrs.nasa.gov",
                                       pdf["links"]["original"])
            try:
                found_pdf = client.fetch(url, max_bytes=64 << 20,
                                         allowed_hosts=NASA_HOSTS,
                                         content_types=("application/pdf",
                                                        "application/octet-stream"))
                text = pdf_text(found_pdf.data)
                pdf_sha = sha256(found_pdf.data)
                title = clean(record.get("title") or record.get("id"))
                group = prov.family_key("nasa", str(record.get("id")))
                for index, chunk in enumerate(chunk_text(text)):
                    size = len(chunk.encode("utf-8"))
                    if total + size > max_bytes:
                        return
                    yield _item(
                        source_id="nasa-ntrs", source_family="nasa-ntrs",
                        source_revision=f"sha256:{pdf_sha}",
                        record_id=f"{record.get('id')}:chunk{index}",
                        item_sha256=pdf_sha, item_url=url, text=chunk,
                        language="en", domain="engineering",
                        subdomain="aerospace", genre="report",
                        license_id="NASA-PD", license_version="",
                        license_url=NASA_LICENSE_URL,
                        license_evidence_sha256=licence["sha256"],
                        license_basis="NASA NTRS copyright metadata; US Government work",
                        attribution=f"NASA, {title}",
                        author="NASA", author_death_year=None,
                        translator_death_years=(), edition=str(record.get("id")),
                        territorial_basis="US Government public domain",
                        derivation="original", parent_record_id="",
                        family_keys=(group,), group_id=group,
                        retrieved_utc=utc_now(), raw_bytes=len(found_pdf.data),
                        source_url=url,
                        notes=f"listing_sha256={listing_sha}; copyright={json.dumps(copyright_info, sort_keys=True)[:200]}")
                    total += size
                produced += 1
            except Exception as exc:
                errors.append({"source": "nasa-ntrs", "record": record.get("id"),
                               "error": f"{type(exc).__name__}: {exc}"})
    except Exception as exc:
        errors.append({"source": "nasa-ntrs", "record": "listing",
                       "error": f"{type(exc).__name__}: {exc}"})


# --------------------------------------------------------------------------- #
# PLOS — item-level CC BY 4.0 article pages (life sciences)
# --------------------------------------------------------------------------- #
PLOS_HOSTS = {"api.plos.org", "journals.plos.org"}
PLOS_LICENSE_URL = "https://journals.plos.org/plosone/s/licenses-and-copyright"


def _plos_body(page: str) -> str:
    from html.parser import HTMLParser

    class Parser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.depth = 0
            self.root = None
            self.skip = 0
            self.parts = []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag in ("script", "style", "noscript"):
                self.skip += 1
                return
            if self.skip:
                return
            if self.depth == 0 and tag == "section" and \
                    "article-body" in (attrs.get("class") or "").split():
                self.depth, self.root = 1, tag
                return
            if self.depth:
                if tag == self.root:
                    self.depth += 1
                if tag in ("p", "h1", "h2", "h3", "h4", "li", "br", "section", "tr"):
                    self.parts.append("\n")

        def handle_endtag(self, tag):
            if tag in ("script", "style", "noscript"):
                self.skip = max(0, self.skip - 1)
                return
            if self.depth and tag == self.root:
                self.depth -= 1

        def handle_data(self, data):
            if self.depth and not self.skip:
                self.parts.append(data)

    parser = Parser()
    parser.feed(page)
    text = re.sub(r"\s+", " ", " ".join(parser.parts)).strip()
    start = text.find("Abstract")
    if start > 0:
        text = text[start:]
    for end_marker in (" References ", " Supporting Information ",
                       " Acknowledgments "):
        index = text.find(end_marker)
        if index > 2000:
            text = text[:index]
    return clean(text)


def plos(client: HttpClient, *, max_bytes: int, errors: list[dict],
         max_articles: int = 80) -> object:
    policy = evidence(client, PLOS_LICENSE_URL, allowed_hosts=PLOS_HOSTS)
    total = 0
    try:
        found = client.fetch(
            "https://api.plos.org/search?q=doc_type:full&fl=id,title,author_display"
            "&rows=60&wt=json", max_bytes=8 << 20, allowed_hosts=PLOS_HOSTS,
            content_types=("application/json",))
        payload = json.loads(found.data)
        listing_sha = sha256(found.data)
        seen = set()
        for record in payload.get("response", {}).get("docs", [])[:max_articles]:
            if total >= max_bytes:
                return
            doi = record.get("id") or ""
            if doi.count("/") != 1 or not doi.startswith("10.1371/journal.") or doi in seen:
                continue
            seen.add(doi)
            url = f"https://journals.plos.org/plosone/article?id={doi}"
            try:
                page = client.fetch(url, max_bytes=8 << 20, allowed_hosts=PLOS_HOSTS,
                                    content_types=("text/html",))
                body = page.data.decode("utf-8", errors="replace")
                if "Creative Commons Attribution License" not in body:
                    continue
                text = _plos_body(body)
                if len(text.encode("utf-8")) < 2000:
                    continue
                page_sha = sha256(page.data)
                title = clean(record.get("title") or doi)
                authors = record.get("author_display") or ""
                if isinstance(authors, list):
                    authors = ", ".join(str(value) for value in authors)
                group = prov.family_key("plos", doi)
                for index, chunk in enumerate(chunk_text(text)):
                    size = len(chunk.encode("utf-8"))
                    if total + size > max_bytes:
                        return
                    yield _item(
                        source_id="plos", source_family="plos",
                        source_revision=f"sha256:{page_sha}",
                        record_id=f"{doi}:chunk{index}", item_sha256=page_sha,
                        item_url=url, text=chunk, language="en",
                        domain="life_science", subdomain="biology",
                        genre="article",
                        license_id="CC-BY-4.0", license_version="4.0",
                        license_url="https://creativecommons.org/licenses/by/4.0/",
                        license_evidence_sha256=sha256(page.data),
                        license_basis=("PLOS article page states Creative Commons "
                                       "Attribution License; PLOS policy CC BY 4.0"),
                        attribution=f"{authors}, {title}; PLOS ONE",
                        author=authors, author_death_year=None,
                        translator_death_years=(), edition=doi,
                        territorial_basis="CC BY 4.0 worldwide",
                        derivation="original", parent_record_id="",
                        family_keys=(group,), group_id=group,
                        retrieved_utc=utc_now(), raw_bytes=len(page.data),
                        source_url=url,
                        notes=f"listing_sha256={listing_sha}; policy_sha256={policy['sha256']}")
                    total += size
            except Exception as exc:
                errors.append({"source": "plos", "record": doi,
                               "error": f"{type(exc).__name__}: {exc}"})
    except Exception as exc:
        errors.append({"source": "plos", "record": "listing",
                       "error": f"{type(exc).__name__}: {exc}"})
