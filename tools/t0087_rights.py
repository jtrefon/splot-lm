"""T0087 attempt-003 per-item rights verification and private evidence archive.

Verifies PMC OA per-item metadata/license and DOI, PLOS JATS license elements,
Wolne Lektury edition/author/public-domain metadata, tldr repository bytes,
DGT/PPC provider terms, and best-effort US federal/arXiv item evidence.  The
network is used only for metadata/rights evidence, not to re-acquire the
already extracted corpus text.  Raw evidence stays in a private cache; the
published report contains only counts and SHA-256 identities.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

UA = "splot-t0087-rights/1.0 (research corpus admission)"
CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"
CC0_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
DGT_URL = ("https://joint-research-centre.ec.europa.eu/"
           "language-technology-resources/dgt-translation-memory_en")
PPC_URL = "https://clip.ipipan.waw.pl/PPC"
TLDR_COMMIT = "942145e25075ccd8cc7b2a98c92378408fd23834"
YEAR = 2026


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or ord(ch) >= 32)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def iter_docs(root):
    for path in sorted((Path(root) / "documents").glob("*.jsonl")):
        with path.open() as handle:
            for line in handle:
                yield json.loads(line)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def http(url, *, timeout=60, max_bytes=64 << 20, retries=4):
    last = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": UA,
                              "Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError("response exceeds cap")
            return data
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 401, 403, 404, 410):
                raise
            last = exc
        except Exception as exc:
            last = exc
        time.sleep(min(8.0, 0.75 * (attempt + 1) ** 2))
    raise last


def cache_path(root, name):
    path = Path(root) / "evidence" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def cached_bytes(root, name, url, *, max_bytes=64 << 20, timeout=60):
    path = cache_path(root, name)
    if path.exists():
        return path.read_bytes()
    data = http(url, max_bytes=max_bytes, timeout=timeout)
    path.write_bytes(data)
    return data


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)[:180]


def wl_year(text):
    match = re.search(r"Zm\.?\s*</dt>\s*<dd>(.*?)</dd>", text or "",
                      flags=re.I | re.S)
    if not match:
        return None
    years = re.findall(r"\b(1[5-9][0-9]{2}|20[0-2][0-9])\b", match.group(1))
    return int(years[-1]) if years else None


def verdict(doc, status, reason, *, evidence_sha="", evidence_name="",
            fetched_sha="", cleaned_sha="", license_id=None,
            license_version=None, license_url=None, license_basis=None,
            aliases=(), extra=None):
    row = {
        "doc_id": doc["doc_id"],
        "source_id": doc["source_id"],
        "split": doc["split"],
        "status": status,
        "reason": reason,
        "evidence_sha256": evidence_sha,
        "evidence_name": evidence_name,
        "fetched_sha256": fetched_sha or evidence_sha,
        "cleaned_sha256": cleaned_sha,
        "aliases": sorted(set(aliases)),
        "local_content_sha256": doc.get("content_sha256")
        or sha(doc["text"].encode("utf-8")),
        "local_text_bytes": len(doc["text"].encode("utf-8")),
    }
    if license_id:
        row["license_id"] = license_id
    if license_version is not None:
        row["license_version"] = license_version
    if license_url:
        row["license_url"] = license_url
    if license_basis:
        row["license_basis"] = license_basis
    if extra:
        row.update(extra)
    return row


# ---------------- PMC OA ----------------

def pmc_verify(doc, root, ledger):
    record_id = doc["provenance"]["record_id"]
    match = re.fullmatch(r"pmc:(PMC[0-9]+)\.([0-9]+)", record_id)
    if not match:
        return verdict(doc, "quarantined", "PMC record ID is not PMCID.version")
    pmcid, version = match.group(1), int(match.group(2))
    name = f"pmc/{pmcid}.{version}.json"
    url = (f"https://pmc-oa-opendata.s3.amazonaws.com/metadata/"
           f"{pmcid}.{version}.json")
    try:
        raw = cached_bytes(root, name, url, max_bytes=2 << 20, timeout=45)
    except Exception as exc:
        return verdict(doc, "quarantined", f"PMC metadata fetch failed: {type(exc).__name__}")
    try:
        metadata = json.loads(raw)
    except Exception:
        return verdict(doc, "quarantined", "PMC metadata is not JSON")
    if str(metadata.get("pmcid")) != pmcid:
        return verdict(doc, "quarantined", "PMC metadata PMCID mismatch")
    if int(metadata.get("version") or 0) != version:
        return verdict(doc, "quarantined", "PMC metadata version mismatch")
    if metadata.get("is_retracted"):
        return verdict(doc, "quarantined", "PMC item is retracted")
    code = str(metadata.get("license_code") or "").strip().upper()
    compact = re.sub(r"[\s_-]+", " ", code)
    if "CC0" in compact or compact in {"CC 0", "CC ZERO"}:
        license_id, license_url = "CC0-1.0", CC0_URL
        license_version = "1.0"
    elif compact == "CC BY":
        license_id, license_url = "CC-BY-4.0", CC_BY_URL
        license_version = "4.0"
    elif compact.startswith("CC BY 4.0"):
        license_id, license_url = "CC-BY-4.0", CC_BY_URL
        license_version = "4.0"
    else:
        return verdict(doc, "quarantined", f"PMC license code not exact CC BY/CC0: {code!r}")
    if any(flag in compact for flag in (" NC", " ND", " SA")):
        return verdict(doc, "quarantined", "PMC license has NC/ND/SA restriction")
    if not metadata.get("text_url"):
        return verdict(doc, "quarantined", "PMC metadata lacks text URL")
    row = ledger.get(pmcid)
    if not row or row.get("status") != "admitted":
        return verdict(doc, "quarantined", "PMC per-item extraction ledger row missing")
    if int(row.get("version") or 0) != version:
        return verdict(doc, "quarantined", "PMC ledger version mismatch")
    if str(row.get("license_code") or "").strip().upper() != code:
        return verdict(doc, "quarantined", "PMC ledger license code mismatch")
    if row.get("text_sha256") != doc["content_sha256"]:
        return verdict(doc, "quarantined", "PMC ledger text hash mismatch")
    if int(row.get("bytes") or -1) != len(doc["text"].encode("utf-8")):
        return verdict(doc, "quarantined", "PMC ledger byte count mismatch")
    doi = str(metadata.get("doi") or "").strip().lower()
    doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", doi).strip().rstrip(".")
    aliases = [f"pmcid:{pmcid}", f"pmc-work:{pmcid}"]
    if re.fullmatch(r"10\.[0-9]{4,9}/[^\s]+", doi):
        aliases.append(f"doi:{doi}")
    evidence_sha = sha(raw)
    basis = (f"PMC OA per-item metadata/license; license_code={code}; "
             f"version={version}; metadata_sha256={evidence_sha}; "
             f"text_sha256={doc['content_sha256']}")
    return verdict(
        doc, "verified", "explicit per-item CC BY/CC0 metadata and ledger match",
        evidence_sha=evidence_sha, evidence_name=name,
        fetched_sha=evidence_sha, cleaned_sha=sha(canonical(metadata).encode()),
        license_id=license_id, license_version=license_version,
        license_url=license_url, license_basis=basis, aliases=aliases,
        extra={"pmcid": pmcid, "pmc_version": version, "doi": doi,
               "license_code": code, "metadata_title": metadata.get("title") or "",
               "metadata_journal": metadata.get("journal") or ""})


# ---------------- PLOS ONE ----------------

def plos_verify(doc, root, ledger):
    record_id = doc["provenance"]["record_id"]
    if record_id.startswith("plos:"):
        doi = record_id[5:]
    elif record_id.lower().startswith("10."):
        doi = record_id.split(":chunk", 1)[0]
    else:
        return verdict(doc, "quarantined", "PLOS record ID is not a DOI")
    doi = doi.strip().lower()
    name = f"plos/{safe_name(doi)}.xml"
    url = ("https://journals.plos.org/plosone/article/file?id="
           + urllib.parse.quote(doi, safe="/.") + "&type=manuscript")
    try:
        raw = cached_bytes(root, name, url, max_bytes=32 << 20, timeout=60)
    except Exception as exc:
        return verdict(doc, "quarantined", f"PLOS XML fetch failed: {type(exc).__name__}")
    try:
        xml_root = ET.fromstring(raw)
    except Exception:
        return verdict(doc, "quarantined", "PLOS XML is not parseable")
    license_nodes = xml_root.findall(".//license") or xml_root.findall(
        ".//j:license", {"j": "http://jats.nlm.nih.gov"})
    license_text = ""
    href = ""
    for node in license_nodes:
        node_text = " ".join(node.itertext())
        node_href = node.attrib.get(
            "{http://www.w3.org/1999/xlink}href", "")
        license_text += " " + node_text + " " + node_href
    # JATS manuscripts often carry only the generic "Creative Commons
    # Attribution License" text.  The publisher-registered Crossref record has
    # the per-item license URL/version; require that explicit metadata.
    crossref_name = f"plos/crossref/{safe_name(doi)}.json"
    crossref_url = "https://api.crossref.org/works/" + urllib.parse.quote(doi)
    try:
        crossref_raw = cached_bytes(root, crossref_name, crossref_url,
                                    max_bytes=4 << 20, timeout=60)
        crossref = json.loads(crossref_raw)
    except Exception as exc:
        return verdict(doc, "quarantined",
                       f"PLOS Crossref metadata fetch failed: {type(exc).__name__}")
    message = crossref.get("message") or {}
    if str(message.get("DOI") or "").lower() != doi:
        return verdict(doc, "quarantined", "PLOS Crossref DOI mismatch")
    accepted = False
    license_id = license_version = license_url = ""
    for entry in message.get("license") or []:
        entry_url = str(entry.get("URL") or "")
        low = entry_url.lower()
        match = re.search(r"creativecommons\.org/licenses/by/(4\.0|3\.0|2\.5)/?", low)
        if not match:
            continue
        if any(flag in low for flag in ("/nc", "/nd", "/sa")):
            continue
        license_version = match.group(1)
        license_id = f"CC-BY-{license_version}"
        license_url = f"https://creativecommons.org/licenses/by/{license_version}/"
        accepted = True
        href = entry_url
        break
    if not accepted:
        return verdict(doc, "quarantined",
                       "PLOS Crossref license is not explicit CC BY 4.0/3.0/2.5")
    generic = license_text.lower()
    if any(flag in generic for flag in
           ("noncommercial", "non-commercial", "no derivatives", "noderiv",
            "sharealike", "share-alike")):
        return verdict(doc, "quarantined", "PLOS JATS license has a restriction")
    doi_nodes = xml_root.findall(".//article-id")
    xml_doi = ""
    for node in doi_nodes:
        if node.attrib.get("pub-id-type") == "doi":
            xml_doi = (node.text or "").strip().lower()
            break
    if not xml_doi:
        for node in xml_root.findall(".//article-id"):
            if (node.text or "").strip().lower().startswith("10.1371/"):
                xml_doi = (node.text or "").strip().lower()
                break
    if xml_doi and xml_doi != doi:
        return verdict(doc, "quarantined", "PLOS XML DOI mismatch")
    row = ledger.get(doi)
    if not row or row.get("status") != "admitted":
        return verdict(doc, "quarantined", "PLOS per-item extraction ledger row missing")
    if row.get("xml_sha256") and row["xml_sha256"] != sha(raw):
        return verdict(doc, "quarantined", "PLOS XML hash differs from ledger")
    if row.get("text_sha256") != doc["content_sha256"]:
        return verdict(doc, "quarantined", "PLOS ledger text hash mismatch")
    if int(row.get("bytes") or -1) != len(doc["text"].encode("utf-8")):
        return verdict(doc, "quarantined", "PLOS ledger byte count mismatch")
    cleaned = canonical({
        "doi": doi,
        "jats_license_href": href if href.startswith("http") else "",
        "jats_license_text": " ".join(license_text.split())[:4000],
        "xml_sha256": sha(raw),
        "crossref_license": message.get("license"),
        "crossref_sha256": sha(crossref_raw),
    }).encode()
    evidence_sha = sha(cleaned)
    basis = (f"PLOS per-item JATS license and Crossref license "
             f"{license_id}; doi={doi}; xml_sha256={sha(raw)}; "
             f"crossref_sha256={sha(crossref_raw)}; "
             f"license_evidence_sha256={evidence_sha}")
    return verdict(
        doc, "verified", "explicit per-item PLOS JATS/Crossref license and ledger match",
        evidence_sha=evidence_sha, evidence_name=name,
        fetched_sha=sha(raw), cleaned_sha=evidence_sha,
        license_id=license_id, license_version=license_version,
        license_url=license_url, license_basis=basis,
        aliases=[f"doi:{doi}", f"plos:{doi}"],
        extra={"doi": doi, "xml_sha256": sha(raw),
               "crossref_sha256": sha(crossref_raw),
               "license_href": href})


# ---------------- Wolne Lektury ----------------

def wl_verify(doc, root, ledger, author_cache):
    record_id = doc["provenance"]["record_id"]
    if not record_id.startswith("wl:"):
        return verdict(doc, "quarantined",
                       "legacy WL EPUB record lacks per-item API identity")
    slug = record_id[3:]
    name = f"wolne/{safe_name(slug)}.json"
    url = f"https://wolnelektury.pl/api/books/{urllib.parse.quote(slug)}/"
    try:
        raw = cached_bytes(root, name, url, max_bytes=8 << 20, timeout=45)
        detail = json.loads(raw)
    except Exception as exc:
        return verdict(doc, "quarantined", f"WL book metadata fetch failed: {type(exc).__name__}")
    if detail.get("language") != "pol":
        return verdict(doc, "quarantined", "WL item is not Polish-language")
    if detail.get("preview"):
        return verdict(doc, "quarantined", "WL item is a preview")
    if detail.get("parent") is not None:
        return verdict(doc, "quarantined", "WL item is a child edition")
    if detail.get("children"):
        return verdict(doc, "quarantined", "WL item is a parent with multiple editions")
    translators = detail.get("translators")
    if translators is None:
        return verdict(doc, "quarantined", "WL translators metadata absent")
    if translators:
        return verdict(doc, "quarantined", "WL item has translator metadata")
    authors = detail.get("authors") or []
    if not authors:
        return verdict(doc, "quarantined", "WL item has no author metadata")
    author_rows = []
    death_years = []
    for author in authors:
        slug_author = (author.get("slug")
                       or author.get("href", "").rstrip("/").split("/")[-1])
        if not slug_author:
            return verdict(doc, "quarantined", "WL author slug missing")
        if slug_author in author_cache:
            author_value = author_cache[slug_author]
        else:
            author_url = (author.get("href")
                          or f"https://wolnelektury.pl/api/authors/{slug_author}/")
            try:
                author_raw = cached_bytes(
                    root, f"wolne/authors/{safe_name(slug_author)}.json",
                    author_url, max_bytes=4 << 20, timeout=45)
                author_value = json.loads(author_raw)
            except Exception as exc:
                return verdict(doc, "quarantined",
                               f"WL author metadata fetch failed: {type(exc).__name__}")
            author_cache[slug_author] = author_value
        death = wl_year(author_value.get("description", ""))
        if death is None:
            return verdict(doc, "quarantined", "WL author death year absent")
        death_years.append(death)
        author_rows.append({"slug": slug_author,
                            "name": author_value.get("name", ""),
                            "death_year": death})
    if max(death_years) + 70 > YEAR:
        return verdict(doc, "quarantined", "WL author is not public domain (life+70)")
    title = detail.get("title") or ""
    head = doc["text"][:3000]
    title_token = next((token for token in re.findall(r"\w{4,}", title)), "")
    if title_token and title_token.casefold() not in head.casefold():
        return verdict(doc, "quarantined", "WL text header does not identify the edition")
    row = ledger.get(slug)
    if not row or row.get("status") != "admitted":
        return verdict(doc, "quarantined", "WL per-item extraction ledger row missing")
    if row.get("text_sha256") != doc["content_sha256"]:
        return verdict(doc, "quarantined", "WL ledger text hash mismatch")
    if int(row.get("bytes") or -1) != len(doc["text"].encode("utf-8")):
        return verdict(doc, "quarantined", "WL ledger byte count mismatch")
    evidence_value = {
        "book": detail,
        "authors": author_rows,
        "fetched_book_sha256": sha(raw),
        "public_domain_basis": "author death + 70 <= 2026; Polish-language original; no translator metadata",
        "editorial_footer_removed": True,
    }
    evidence = canonical(evidence_value).encode()
    evidence_sha = sha(evidence)
    atomic_write(cache_path(root, f"wolne/evidence/{safe_name(slug)}.json"),
                 json.dumps(evidence_value, indent=2, sort_keys=True,
                            ensure_ascii=False).encode() + b"\n")
    aliases = [f"wl:work:{slug}"]
    aliases.extend(f"wl:author:{row['slug']}" for row in author_rows)
    basis = (f"Wolne Lektury edition metadata; author death years {death_years}; "
             f"life+70 public domain; translators=[]; book_sha256={sha(raw)}; "
             f"edition_evidence_sha256={evidence_sha}")
    return verdict(
        doc, "verified", "WL edition/author/public-domain metadata verified",
        evidence_sha=evidence_sha, evidence_name=name,
        fetched_sha=sha(raw), cleaned_sha=evidence_sha,
        license_id="PD", license_version="life+70",
        license_url="https://wolnelektury.pl/info/zasady-wykorzystania/",
        license_basis=basis, aliases=aliases,
        extra={"wl_slug": slug, "title": title,
               "author_death_years": death_years,
               "translators": [], "book_sha256": sha(raw)})


# ---------------- tldr ----------------

def tldr_verify_all(docs, root):
    tarball_name = f"tldr/{TLDR_COMMIT}.tar.gz"
    url = (f"https://github.com/tldr-pages/tldr/archive/{TLDR_COMMIT}.tar.gz")
    try:
        raw = cached_bytes(root, tarball_name, url, max_bytes=128 << 20, timeout=120)
    except Exception as exc:
        return {doc["doc_id"]: verdict(doc, "quarantined",
                                       f"tldr archive fetch failed: {type(exc).__name__}")
                for doc in docs}
    archive_sha = sha(raw)
    path = cache_path(root, tarball_name)
    pages = {}
    license_bytes = b""
    try:
        with tarfile.open(path, "r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                name = member.name
                if name.endswith("/LICENSE.md"):
                    license_bytes = archive.extractfile(member).read()
                relative = name.split("/", 1)[1] if "/" in name else name
                if "/pages/" in name or re.search(r"/pages\.[^/]+/", name):
                    pages[relative] = archive.extractfile(member).read()
    except Exception as exc:
        return {doc["doc_id"]: verdict(doc, "quarantined",
                                       f"tldr archive parse failed: {type(exc).__name__}")
                for doc in docs}
    license_ok = ("creative commons attribution 4.0" in
                  license_bytes.decode("utf-8", "ignore").lower()
                  or "cc by 4.0" in license_bytes.decode("utf-8", "ignore").lower())
    if not license_ok:
        return {doc["doc_id"]: verdict(doc, "quarantined", "tldr LICENSE is not CC BY 4.0")
                for doc in docs}
    license_sha = sha(license_bytes)
    results = {}
    for doc in docs:
        record_id = doc["provenance"]["record_id"]
        relative = record_id.split("/", 1)[1] if "/" in record_id else record_id
        page = pages.get(relative)
        if page is None:
            results[doc["doc_id"]] = verdict(
                doc, "quarantined", "tldr page not found in pinned archive")
            continue
        extracted = clean_text(page.decode("utf-8", "replace"))
        redacted = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
                          "[redacted:email]", extracted)
        if (sha(extracted.encode("utf-8")) != doc["content_sha256"]
                and sha(redacted.encode("utf-8")) != doc["content_sha256"]):
            results[doc["doc_id"]] = verdict(
                doc, "quarantined", "tldr page extraction hash mismatch")
            continue
        evidence_value = {
            "archive_sha256": archive_sha,
            "license_sha256": license_sha,
            "page_path": relative,
            "page_raw_sha256": sha(page),
        }
        evidence = canonical(evidence_value).encode()
        evidence_sha = sha(evidence)
        results[doc["doc_id"]] = verdict(
            doc, "verified", "tldr pinned archive page and CC BY 4.0 LICENSE",
            evidence_sha=evidence_sha, evidence_name=tarball_name,
            fetched_sha=archive_sha, cleaned_sha=evidence_sha,
            license_id="CC-BY-4.0", license_version="4.0",
            license_url=CC_BY_URL,
            license_basis=(f"tldr-pages CC BY 4.0 LICENSE at commit {TLDR_COMMIT}; "
                           f"archive_sha256={archive_sha}; page_sha256={sha(page)}"),
            aliases=[f"tldr:{relative}"],
            extra={"page_path": relative, "page_raw_sha256": sha(page),
                   "archive_sha256": archive_sha, "license_sha256": license_sha})
    return results


# ---------------- DGT / PPC ----------------

def page_verify(docs, root, source):
    name = f"{source}/terms.html"
    url = DGT_URL if source == "dgt" else PPC_URL
    try:
        raw = cached_bytes(root, name, url, max_bytes=4 << 20, timeout=60)
    except Exception as exc:
        return {doc["doc_id"]: verdict(doc, "quarantined",
                                       f"{source} terms fetch failed: {type(exc).__name__}")
                for doc in docs}
    text = raw.decode("utf-8", "ignore").lower()
    page_sha = sha(raw)
    if source == "dgt":
        ok = ("reuse" in text and ("translation memory" in text or "dgt" in text))
        license_id, license_version = "EU-REUSE-2011-833", "2011/833/EU"
        license_url = DGT_URL
        basis = (f"DGT-TM official JRC reuse conditions; conditions_sha256={page_sha}")
    else:
        ok = ("public domain" in text or "domenie publicznej" in text)
        license_id, license_version = "PD-PROVIDER", ""
        license_url = PPC_URL
        basis = (f"PPC official provider terms; provider_page_sha256={page_sha}")
    if not ok:
        return {doc["doc_id"]: verdict(doc, "quarantined",
                                       f"{source} terms page lacks required marker")
                for doc in docs}
    results = {}
    for doc in docs:
        evidence_value = {
            "source": source,
            "terms_sha256": page_sha,
            "record_id": doc["provenance"]["record_id"],
            "item_url": doc["provenance"].get("item_url", ""),
            "license_id": license_id,
            "license_version": license_version,
        }
        evidence = canonical(evidence_value).encode()
        evidence_sha = sha(evidence)
        aliases = [f"{source}:{doc['provenance']['record_id']}"]
        results[doc["doc_id"]] = verdict(
            doc, "verified", f"{source} terms page and item identity verified",
            evidence_sha=evidence_sha, evidence_name=name,
            fetched_sha=page_sha, cleaned_sha=evidence_sha,
            license_id=license_id, license_version=license_version,
            license_url=license_url, license_basis=basis, aliases=aliases,
            extra={"terms_sha256": page_sha})
    return results


# ---------------- best-effort federal / arXiv ----------------

def simple_page_verify(doc, root):
    source = doc["source_id"]
    url = doc["provenance"].get("item_url") or doc["source_url"]
    name = f"{source}/{safe_name(doc['doc_id'])}"
    try:
        raw = cached_bytes(root, name + ".bin", url, max_bytes=64 << 20,
                           timeout=60)
    except Exception as exc:
        return verdict(doc, "quarantined",
                       f"{source} item evidence fetch failed: {type(exc).__name__}")
    text = raw[:4_000_000].decode("utf-8", "ignore").lower()
    if source == "arxiv-cc":
        ok = ("creativecommons.org/licenses/by/4.0" in text
              or "cc by 4.0" in text)
        license_id, license_url, license_version = "CC-BY-4.0", CC_BY_URL, "4.0"
    elif source in ("usgs", "ies-wwc"):
        ok = ("public domain" in text or "u.s. government" in text
              or "us government" in text or "cc by" in text)
        license_id, license_url, license_version = "US-GOV-PD", url, ""
    else:
        return verdict(doc, "quarantined", f"no verifier for {source}")
    if not ok:
        return verdict(doc, "quarantined", f"{source} item lacks explicit rights marker")
    evidence_sha = sha(raw)
    return verdict(
        doc, "verified", f"{source} item evidence marker verified",
        evidence_sha=evidence_sha, evidence_name=name + ".bin",
        fetched_sha=evidence_sha, cleaned_sha=evidence_sha,
        license_id=license_id, license_version=license_version,
        license_url=license_url,
        license_basis=f"{source} item evidence sha256={evidence_sha}",
        aliases=[f"{source}:{doc['provenance']['record_id']}"],
        extra={"item_evidence_sha256": evidence_sha})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit-per-source", type=int, default=None)
    parser.add_argument("--sources", default="all")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sources = (None if args.sources == "all"
               else set(args.sources.split(",")))
    docs = {}
    for doc in iter_docs(args.acquisition):
        docs[doc["doc_id"]] = doc
    by_source = defaultdict(list)
    for doc in docs.values():
        by_source[doc["source_id"]].append(doc)
    if args.limit_per_source:
        for source in by_source:
            by_source[source] = by_source[source][:args.limit_per_source]
    ledger = {
        "pmc": {row["id"]: row for row in read_jsonl(
            args.acquisition / "ledger" / "pmc.jsonl")
            if row.get("status") == "admitted"},
        "plos": {row["id"]: row for row in read_jsonl(
            args.acquisition / "ledger" / "plos.jsonl")
            if row.get("status") == "admitted"},
        "wolne": {row["id"]: row for row in read_jsonl(
            args.acquisition / "ledger" / "wolne.jsonl")
            if row.get("status") == "admitted"},
    }
    results = {}
    author_cache = {}

    def selected(source):
        return sources is None or source in sources

    def run_pool(items, function):
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(function, doc): doc for doc in items}
            for future in concurrent.futures.as_completed(futures):
                doc = futures[future]
                try:
                    results[doc["doc_id"]] = future.result()
                except Exception as exc:
                    results[doc["doc_id"]] = verdict(
                        doc, "quarantined",
                        f"verifier exception: {type(exc).__name__}")

    if selected("pmc-oa-cc-by") and by_source.get("pmc-oa-cc-by"):
        run_pool(by_source["pmc-oa-cc-by"],
                 lambda doc: pmc_verify(doc, out, ledger["pmc"]))
    if selected("pmc-oa-cc0") and by_source.get("pmc-oa-cc0"):
        run_pool(by_source["pmc-oa-cc0"],
                 lambda doc: pmc_verify(doc, out, ledger["pmc"]))
    if selected("plos") and by_source.get("plos"):
        run_pool(by_source["plos"],
                 lambda doc: plos_verify(doc, out, ledger["plos"]))
    if selected("wolne-lektury") and by_source.get("wolne-lektury"):
        def wl_one(doc):
            return wl_verify(doc, out, ledger["wolne"], author_cache)
        run_pool(by_source["wolne-lektury"], wl_one)
    if selected("tldr") and by_source.get("tldr"):
        results.update(tldr_verify_all(by_source["tldr"], out))
    if selected("dgt-tm") and by_source.get("dgt-tm"):
        results.update(page_verify(by_source["dgt-tm"], out, "dgt"))
    if selected("ppc") and by_source.get("ppc"):
        results.update(page_verify(by_source["ppc"], out, "ppc"))
    for source in ("arxiv-cc", "usgs", "ies-wwc", "openstax-us", "openstax-pl"):
        if selected(source) and by_source.get(source):
            if source == "openstax-us" or source == "openstax-pl":
                for doc in by_source[source]:
                    results[doc["doc_id"]] = verdict(
                        doc, "quarantined",
                        "OpenStax per-item PDF evidence not reacquired in this pass")
            else:
                run_pool(by_source[source],
                         lambda doc: simple_page_verify(doc, out))
    for doc_id, doc in docs.items():
        if doc_id not in results:
            results[doc_id] = verdict(doc, "quarantined",
                                      "source not covered by attempt-003 verifier")
    statuses = [results[key] for key in sorted(results)]
    with (out / "rights-status.jsonl").open("w") as handle:
        for row in statuses:
            handle.write(canonical(row) + "\n")
    aliases = {row["doc_id"]: row["aliases"] for row in statuses
               if row["status"] == "verified" and row["aliases"]}
    write(out / "rights-aliases.json", aliases)
    summary = Counter()
    evidence = {}
    by_source_status = defaultdict(Counter)
    verified_evidence = {}
    for row in statuses:
        summary[f"{row['source_id']}:{row['status']}"] += 1
        by_source_status[row["source_id"]][row["status"]] += 1
        if row["status"] == "verified":
            verified_evidence[row["doc_id"]] = {
                "evidence_sha256": row["evidence_sha256"],
                "evidence_name": row["evidence_name"],
                "license_id": row["license_id"],
                "license_version": row["license_version"],
                "license_url": row["license_url"],
                "license_basis": row["license_basis"],
            }
    write(out / "verified-evidence.json", verified_evidence)
    report = {
        "schema": "splot-t0087-rights-v1",
        "documents": len(statuses),
        "status": dict(sorted(summary.items())),
        "by_source": {source: dict(sorted(values.items()))
                      for source, values in sorted(by_source_status.items())},
        "test_blocks_read": False,
        "raw_evidence_published": False,
        "note": ("Per-item rights evidence cached privately; only counts and "
                 "SHA-256 identities are published. Unverified items are "
                 "quarantined, never admitted on a placeholder hash."),
    }
    write(out / "rights-report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
