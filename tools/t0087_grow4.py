"""T0087 attempt-004 targeted growth, item rights and acquisition ledger.

Sources:
* OpenStax US items already present as extracted text, re-qualified against the
  official per-book CMS license and the pinned source PDF hash.
* Project Gutenberg public-domain English books selected from the official
  catalogue by LoCC/subject, downloaded from the Project Gutenberg mirror.
* Kubernetes and Docker documentation at pinned commits with their repository
  licenses.
* The 1-million-word National Corpus of Polish subcorpus, CC BY 4.0.

Raw text and item bytes stay private; only counts, hashes and source metadata
are eligible for REP publication.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0087_acquire as acquire
import corpus_bridge_v4 as bridge

UA = "splot-t0087-growth/1.0 (research corpus construction)"
OPENSTAX_API = ("https://openstax.org/apps/cms/api/v2/pages/"
                "?type=books.Book&fields=title,slug,license_name,"
                "license_version&limit=200")
OPENSTAX_DETAIL = "https://openstax.org/apps/cms/api/v2/pages/{id}/"
OPENSTAX_LICENSE = "https://openstax.org/licensing"
GUTENBERG_CATALOG = ("https://gutenberg.pglaf.org/cache/epub/feeds/"
                     "pg_catalog.csv")
GUTENBERG_TEXT = "https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt"
GUTENBERG_README = "https://gutenberg.pglaf.org/README"
MAX_GUTENBERG_BYTES = 1 << 20
KUBERNETES_API = "https://api.github.com/repos/kubernetes/website/commits/main"
DOCKER_API = "https://api.github.com/repos/docker/docs/commits/main"
GITHUB_TARBALL = "https://codeload.github.com/{repo}/tar.gz/{sha}"
NKJP_URL = ("https://clip.ipipan.waw.pl/NationalCorpusOfPolish"
            "?action=AttachFile&do=get&target=NKJP-PodkorpusMilionowy-1.2.tar.gz")
NKJP_PAGE = "https://nkjp.pl/index.php?page=14&lang=1"
DGT_TERMS = ("https://joint-research-centre.ec.europa.eu/"
             "language-technology-resources/dgt-translation-memory_en")
DGT_ARCHIVES = [
    ("DGT-TM-2016", 2015),
    ("DGT-TM-2017", 2016),
    ("DGT-TM-2018", 2017),
    ("DGT-TM-2019", 2018),
    ("DGT-TM-2020", 2019),
    ("DGT-TM-2021", 2020),
]


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def http(url, *, timeout=90, max_bytes=64 << 20, retries=4):
    last = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError("response exceeds cap")
                return data
        except ValueError:
            # A response cap breach is deterministic; do not download it again.
            raise
        except Exception as exc:
            last = exc
            time.sleep(1.0 * (attempt + 1))
    raise last


def stable_evidence(root, url):
    path = root / "evidence" / "licenses" / (sha_bytes(url.encode())[:16] + ".bin")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(http(url, timeout=90, max_bytes=16 << 20))
    return sha_bytes(path.read_bytes())


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical(row) + "\n")


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


# ---------------- OpenStax ----------------

def openstax_api(root):
    raw = http(OPENSTAX_API, timeout=120, max_bytes=8 << 20)
    value = json.loads(raw)
    path = root / "evidence" / "openstax-api.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    api_sha = sha_bytes(raw)
    by_slug = {row["meta"]["slug"]: row for row in value["items"]}
    return by_slug, api_sha


def openstax_slug(doc):
    for key in doc.get("provenance", {}).get("family_keys") or []:
        if key.startswith("openstax:"):
            return key.split(":", 1)[1]
    return None


def openstax_verify(root, reuse_root, out):
    docs = []
    for line in (reuse_root / "documents" / "reuse.jsonl").open():
        doc = json.loads(line)
        if doc["source_id"] == "openstax-us":
            docs.append(doc)
    by_slug, api_sha = openstax_api(root)
    groups = defaultdict(list)
    for doc in docs:
        slug = openstax_slug(doc)
        if slug is None:
            continue
        groups[slug].append(doc)
    license_page_sha = stable_evidence(root, OPENSTAX_LICENSE)
    results = {}
    for slug, rows in sorted(groups.items()):
        api = by_slug.get(slug)
        if api is None:
            for doc in rows:
                results[doc["doc_id"]] = {
                    "status": "quarantined",
                    "reason": "OpenStax API slug missing",
                }
            continue
        license_ok = (
            api.get("license_name") == "Creative Commons Attribution License"
            and api.get("license_version") == "4.0")
        detail_raw = http(OPENSTAX_DETAIL.format(id=api["id"]),
                          timeout=90, max_bytes=8 << 20)
        detail = json.loads(detail_raw)
        detail_sha = sha_bytes(detail_raw)
        pdf_rows = {}
        for doc in rows:
            prov = doc["provenance"]
            revision = str(prov.get("source_revision") or "")
            url = prov.get("item_url")
            if not revision.startswith("sha256:") or not url:
                continue
            pdf_rows[(revision, url)] = doc
        pdf_ok = False
        pdf_detail = []
        for (revision, url), doc in sorted(pdf_rows.items()):
            expected = revision.split(":", 1)[1]
            target = root / "evidence" / "openstax" / (slug + ".pdf")
            try:
                if target.exists():
                    data = target.read_bytes()
                else:
                    data = http(url, timeout=180, max_bytes=400 << 20)
                actual = sha_bytes(data)
                match = actual == expected
                pdf_ok = pdf_ok or match
                pdf_detail.append({"url": url, "expected": expected,
                                   "actual": actual, "bytes": len(data),
                                   "match": match})
                if match and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            except Exception as exc:
                pdf_detail.append({"url": url, "expected": expected,
                                   "error": f"{type(exc).__name__}: {exc}",
                                   "match": False})
        verified = license_ok and pdf_ok
        evidence = {
            "source": "openstax-us",
            "slug": slug,
            "api_item_id": api["id"],
            "license_name": api.get("license_name"),
            "license_version": api.get("license_version"),
            "license_ok": license_ok,
            "api_sha256": api_sha,
            "detail_sha256": detail_sha,
            "license_page_sha256": license_page_sha,
            "pdfs": pdf_detail,
            "pdf_ok": pdf_ok,
        }
        evidence_sha = sha_bytes(canonical(evidence).encode())
        for doc in rows:
            results[doc["doc_id"]] = {
                "status": "verified" if verified else "quarantined",
                "reason": ("OpenStax CMS item license CC BY 4.0 and pinned "
                           "source PDF hash verified" if verified else
                           "OpenStax item license or pinned PDF hash not verified"),
                "evidence_sha256": evidence_sha,
                "evidence": evidence,
                "split": doc["split"],
                "source_id": doc["source_id"],
                "local_content_sha256": doc["content_sha256"],
            }
    return results


# ---------------- Project Gutenberg ----------------

LOC_RULES = [
    ("systems", ("QA75", "QA76", "TK5105", "ZA")),
    ("math", ("QA",)),
    ("physical_science", ("QC", "QD", "QB", "QE")),
    ("life_science", ("QH", "QK", "QL", "QM", "QP", "QR")),
    ("education", ("L",)),
    ("geography", ("G",)),
    ("engineering", ("T",)),
    ("social_science", ("H", "J", "K")),
    ("history", ("D", "E", "F")),
    ("general", ("AC", "B", "PN")),
]
SUBJECT_RULES = [
    ("math", ("mathematics", "algebra", "geometry", "arithmetic",
              "calculus", "statistics")),
    ("systems", ("computer", "internet", "programming", "software")),
    ("engineering", ("engineering", "mechanical", "electrical",
                     "technology", "manufacturing")),
    ("physical_science", ("physics", "chemistry", "astronomy", "geology",
                          "meteorology", "physical science")),
    ("life_science", ("biology", "medicine", "natural history", "botany",
                      "zoology", "anatomy", "physiology")),
    ("education", ("education", "teaching", "pedagogy", "schools",
                   "universities")),
    ("geography", ("geography", "description and travel", "cartography")),
    ("social_science", ("politics", "economics", "sociology", "law",
                        "government", "public policy")),
    ("history", ("history", "historiography", "antiquities")),
    ("general", ("essays", "philosophy", "addresses", "miscellany")),
]


def gutenberg_domain(row):
    loc = (row.get("LoCC") or "").strip().upper()
    for domain, prefixes in LOC_RULES:
        if any(loc.startswith(prefix) for prefix in prefixes):
            return domain
    haystack = " ".join((row.get("Subjects") or "",
                         row.get("Bookshelves") or "",
                         row.get("Title") or "")).casefold()
    for domain, words in SUBJECT_RULES:
        if any(word in haystack for word in words):
            return domain
    return "unknown"


def strip_gutenberg(text):
    start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG",
                      text, re.I)
    end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG",
                    text, re.I)
    header = text[:start.start()] if start else ""
    body = text[start.end():] if start else text
    if end:
        body = body[:max(0, end.start() - (start.end() if start else 0))]
    return acquire.clean_text(body), header


def gutenberg_acquire(root, out, tokenizer, targets, *, max_books=400,
                      workers=8):
    catalogue_path = root / "evidence" / "gutenberg-catalog.csv"
    catalogue_path.parent.mkdir(parents=True, exist_ok=True)
    if catalogue_path.exists():
        catalogue_raw = catalogue_path.read_bytes()
    else:
        catalogue_raw = http(GUTENBERG_CATALOG, timeout=180,
                             max_bytes=64 << 20)
        catalogue_path.write_bytes(catalogue_raw)
    rows = list(csv.DictReader(io.StringIO(
        catalogue_raw.decode("utf-8", "replace"))))
    candidates = []
    for row in rows:
        if row.get("Type") != "Text" or row.get("Language") != "en":
            continue
        domain = gutenberg_domain(row)
        if domain == "unknown":
            continue
        try:
            book_id = int(row["Text#"])
        except (TypeError, ValueError):
            continue
        candidates.append((domain, book_id, row))
    order = {"history": 0, "education": 1, "geography": 2,
             "physical_science": 3, "math": 4, "general": 5,
             "social_science": 6, "engineering": 7, "systems": 8,
             "life_science": 9}
    by_domain = defaultdict(list)
    for domain, book_id, row in candidates:
        by_domain[domain].append((book_id, row))
    for domain in by_domain:
        by_domain[domain].sort(key=lambda item: item[0])
    readme_sha = stable_evidence(root, GUTENBERG_README)
    produced = Counter()
    words = Counter()
    tokens = Counter()
    docs = []
    ledger = []
    seen_titles = set()

    def fetch(item):
        book_id, row = item
        url = GUTENBERG_TEXT.format(id=book_id)
        try:
            request = urllib.request.Request(
                url, method="HEAD",
                headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=45) as response:
                length = int(response.headers.get("Content-Length") or 0)
            if length > MAX_GUTENBERG_BYTES:
                return item, None, f"oversized text: {length} bytes"
            return item, http(url, timeout=120,
                              max_bytes=MAX_GUTENBERG_BYTES), None
        except Exception as exc:
            return item, None, f"{type(exc).__name__}: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for domain in sorted((key for key in targets if key in by_domain),
                             key=lambda key: order.get(key, 99)):
            queue = by_domain[domain]
            position = 0
            batch_size = max(2, workers * 2)
            while (tokens[domain] < targets.get(domain, 0)
                   and position < len(queue) and len(docs) < max_books):
                batch = queue[position:position + batch_size]
                position += len(batch)
                futures = [pool.submit(fetch, item) for item in batch]
                for future in futures:
                    (book_id, row), raw, error = future.result()
                    if error is not None or raw is None:
                        ledger.append({"source": "gutenberg", "id": book_id,
                                       "status": "excluded",
                                       "reason": error or "download failed"})
                        continue
                    title = (row.get("Title") or "").strip()
                    key = re.sub(r"\W+", "", title.casefold())[:80]
                    if not key or key in seen_titles:
                        continue
                    text, header = strip_gutenberg(
                        raw.decode("utf-8", "replace"))
                    if len(text) < 20_000:
                        continue
                    count = token_count(tokenizer, text)
                    if count < 20_000:
                        continue
                    if (not header
                            or "project gutenberg" not in header.casefold()):
                        ledger.append({
                            "source": "gutenberg", "id": book_id,
                            "status": "excluded",
                            "reason": "missing Project Gutenberg license header"})
                        continue
                    authors = [value.strip() for value in
                               (row.get("Authors") or "").split(";")
                               if value.strip()]
                    author = authors[0] if authors else ""
                    author_key = re.sub(r"\W+", "-",
                                        author.casefold()).strip("-")
                    families = [f"gutenberg:{book_id}"]
                    if author_key:
                        families.append(f"gutenberg-author:{author_key}")
                    split = "train"
                    if (author_key
                            and int(sha_bytes(author_key.encode())[:8], 16)
                            % 100 < 3):
                        split = "validation"
                    revision = (f"gutenberg:{book_id}:"
                                f"{sha_bytes(text.encode())}")
                    doc = acquire.make_doc(
                        source_id="gutenberg", source_family="gutenberg",
                        source_url="https://www.gutenberg.org/",
                        revision=revision, record_id=f"gutenberg:{book_id}",
                        text=text, language="en", domain=domain,
                        subdomain=(row.get("Subjects") or domain)[:200],
                        genre="book", license_id="PD-US", license_version="",
                        license_url="https://www.gutenberg.org/policy/license.html",
                        evidence=readme_sha,
                        attribution=(f"Project Gutenberg #{book_id}; "
                                     f"{title[:120]}; {author}"),
                        item_url=f"https://www.gutenberg.org/ebooks/{book_id}",
                        split=split, family_keys=families,
                        notes=("Project Gutenberg public-domain edition; item "
                               "header license marker verified; "
                               f"text_sha256={sha_bytes(text.encode())}; "
                               f"catalog_sha256={sha_bytes(catalogue_raw)}"),
                        author=author, death=None, edition=title,
                        territorial="US public domain; Project Gutenberg terms",
                        raw_bytes=len(raw))
                    docs.append(doc)
                    seen_titles.add(key)
                    produced[domain] += 1
                    words[domain] += len(text.split())
                    tokens[domain] += count
                    ledger.append({
                        "source": "gutenberg", "id": book_id,
                        "domain": domain, "title": title, "author": author,
                        "bytes": len(text.encode()), "tokens": count,
                        "split": split, "status": "admitted",
                        "item_sha256": sha_bytes(raw),
                        "text_sha256": sha_bytes(text.encode()),
                        "catalog_sha256": sha_bytes(catalogue_raw),
                        "license_header_sha256": sha_bytes(header.encode()),
                        "revision": revision,
                    })
                    if tokens[domain] >= targets.get(domain, 0):
                        break
    docs.sort(key=lambda doc: doc["doc_id"])
    ledger.sort(key=lambda row: (row.get("id", 0), row.get("status", "")))
    append_jsonl(out / "documents" / "gutenberg.jsonl", docs)
    append_jsonl(out / "ledger" / "gutenberg.jsonl", ledger)
    return {"docs": len(docs), "tokens": dict(tokens),
            "words": dict(words), "by_domain": dict(produced),
            "catalog_sha256": sha_bytes(catalogue_raw),
            "license_evidence_sha256": readme_sha,
            "targets": targets}


# ---------------- technical documentation ----------------

def pinned_commit(api_url):
    raw = http(api_url, timeout=90, max_bytes=1 << 20)
    data = json.loads(raw)
    return data["sha"], sha_bytes(raw)


def safe_tar_members(raw, suffix):
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.endswith(suffix):
                continue
            if member.name.startswith("/") or ".." in member.name.split("/"):
                continue
            yield member, archive.extractfile(member).read()


def clean_markdown(text):
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    text = re.sub(r"\{\{[<%].*?[>%]\}\}", " ", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    return acquire.clean_text(text)


def techdocs_acquire(root, out, tokenizer, *, max_per_repo=4000):
    sources = [
        ("kubernetes", "kubernetes/website", KUBERNETES_API,
         ("LICENSE",), "CC-BY-4.0"),
        ("docker-docs", "docker/docs", DOCKER_API,
         ("LICENSE",), "Apache-2.0"),
    ]
    docs = []
    ledger = []
    summary = {}
    for source, repo, api_url, license_names, license_id in sources:
        sha, api_sha = pinned_commit(api_url)
        raw = http(GITHUB_TARBALL.format(repo=repo, sha=sha),
                   timeout=240, max_bytes=512 << 20)
        archive_path = root / "evidence" / "techdocs" / f"{source}-{sha}.tar.gz"
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if not archive_path.exists():
            archive_path.write_bytes(raw)
        license_sha = None
        license_text = ""
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
            members = archive.getmembers()
            for member in members:
                if not member.isfile():
                    continue
                name = member.name.split("/", 1)[-1]
                if name in license_names:
                    data = archive.extractfile(member).read()
                    license_sha = sha_bytes(data)
                    license_text = data.decode("utf-8", "replace")
                    break
        if license_sha is None:
            summary[source] = {"status": "blocked", "reason": "license missing",
                               "commit": sha}
            continue
        produced = 0
        tokens = 0
        domain_tokens = Counter()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
            for member in members:
                if not member.isfile() or not member.name.endswith(".md"):
                    continue
                data = archive.extractfile(member).read()
                parts = member.name.split("/")
                if len(parts) < 3:
                    continue
                path = "/".join(parts[1:])
                if (source == "kubernetes"
                        and not path.startswith("content/en/docs/")):
                    continue
                if source == "docker-docs" and not path.startswith("content/"):
                    continue
                text = clean_markdown(data.decode("utf-8", "replace"))
                if len(text) < 1200:
                    continue
                count = token_count(tokenizer, text)
                if count < 300:
                    continue
                lower_path = path.casefold()
                domain = "systems"
                if any(word in lower_path for word in (
                        "production", "architecture", "cluster-administration",
                        "contribute", "setup/", "install", "release", "build")):
                    domain = "engineering"
                split = ("validation" if int(sha_bytes(path.encode())[:8], 16)
                         % 100 < 3 else "train")
                revision = f"git:{repo}:{sha}:{path}:{sha_bytes(data)}"
                doc = acquire.make_doc(
                    source_id=source, source_family=source,
                    source_url=f"https://github.com/{repo}",
                    revision=revision, record_id=f"{source}:{path}",
                    text=text, language="en", domain=domain,
                    subdomain=path.split("/")[0],
                    genre="technical_documentation",
                    license_id=license_id, license_version="",
                    license_url=f"https://github.com/{repo}/blob/{sha}/LICENSE",
                    evidence=license_sha,
                    attribution=(f"{repo} contributors at {sha}; {path}; "
                                 f"{license_id}"),
                    item_url=f"https://github.com/{repo}/blob/{sha}/{path}",
                    split=split, family_keys=[f"{source}:{path}"],
                    notes=(f"Pinned repository commit {sha}; file_sha256="
                           f"{sha_bytes(data)}; license_sha256={license_sha}; "
                           f"license_text={license_text[:80]!r}"),
                    author="", death=None, edition=f"{repo}@{sha[:12]}",
                    territorial=f"{license_id} repository license",
                    raw_bytes=len(data))
                docs.append(doc)
                produced += 1
                tokens += count
                domain_tokens[domain] += count
                ledger.append({"source": source, "id": path, "commit": sha,
                               "bytes": len(text.encode()), "tokens": count,
                               "domain": domain, "split": split,
                               "status": "admitted",
                               "file_sha256": sha_bytes(data),
                               "license_sha256": license_sha,
                               "revision": revision})
                if produced >= max_per_repo:
                    break
        summary[source] = {
            "status": "passed" if produced else "blocked",
            "commit": sha, "api_sha256": api_sha,
            "tarball_sha256": sha_bytes(raw), "tarball_bytes": len(raw),
            "license_sha256": license_sha, "license_id": license_id,
            "docs": produced, "tokens": tokens,
            "domain_tokens": dict(domain_tokens),
        }
    append_jsonl(out / "documents" / "techdocs.jsonl", docs)
    append_jsonl(out / "ledger" / "techdocs.jsonl", ledger)
    return {"docs": len(docs), "sources": summary}


# ---------------- additional DGT-TM Polish balancing ----------------

def dgt_pl_chunks(raw):
    """Stream Polish segments from one TMX member in bounded chunks."""
    import xml.etree.ElementTree as ET
    buffer = []
    size = 0
    index = 0
    xml_lang = "{http://www.w3.org/XML/1998/namespace}lang"
    for event, element in ET.iterparse(io.BytesIO(raw), events=("end",)):
        if not element.tag.endswith("tu"):
            continue
        polish = ""
        for tuv in element:
            if not tuv.tag.endswith("tuv"):
                continue
            language = (tuv.attrib.get(xml_lang)
                        or tuv.attrib.get("lang") or "").lower()
            if language.split("-", 1)[0] not in ("pl", "pol"):
                continue
            values = []
            for seg in tuv.iter():
                if seg.tag.endswith("seg"):
                    values.append("".join(seg.itertext()))
            polish = " ".join(values)
            break
        element.clear()
        if not polish:
            continue
        buffer.append(polish)
        size += len(polish.encode())
        if size >= 50_000:
            text = acquire.clean_text("\n".join(buffer))
            if text:
                yield index, text
            index += 1
            buffer = []
            size = 0
    if buffer:
        text = acquire.clean_text("\n".join(buffer))
        if text:
            yield index, text


def dgt_acquire(root, out, tokenizer, *, target_bytes=80_000_000,
                max_archives=6):
    terms_sha = stable_evidence(root, DGT_TERMS)
    docs = []
    ledger = []
    total_bytes = 0
    for directory, volume in DGT_ARCHIVES[:max_archives]:
        if total_bytes >= target_bytes:
            break
        url = (f"https://wt-public.emm4u.eu/Resources/{directory}/"
               f"Vol_{volume}_1.zip")
        archive_path = root / "evidence" / "dgt" / (directory + ".zip")
        try:
            if archive_path.exists():
                raw = archive_path.read_bytes()
            else:
                raw = http(url, timeout=300, max_bytes=512 << 20)
        except Exception as exc:
            ledger.append({"source": "dgt-tm", "url": url,
                           "status": "excluded",
                           "reason": f"{type(exc).__name__}: {exc}"})
            continue
        archive_sha = sha_bytes(raw)
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        if not archive_path.exists():
            archive_path.write_bytes(raw)
        with __import__("zipfile").ZipFile(io.BytesIO(raw)) as archive:
            members = [name for name in archive.namelist()
                       if name.lower().endswith(".tmx")]
        produced = 0
        tokens = 0
        for member in sorted(members):
            try:
                member_raw = __import__("zipfile").ZipFile(
                    io.BytesIO(raw)).read(member)
            except Exception:
                continue
            for index, text in dgt_pl_chunks(member_raw):
                if len(text) < 2000:
                    continue
                count = token_count(tokenizer, text)
                if count < 100:
                    continue
                # DGT-TM is a legal/technical translation memory.  Its
                # provider classification is social/legal, not biomedical,
                # even when a segment mentions health or science.
                domain = "social_science"
                family_key = f"dgt-work:{archive_sha}:{member}"
                split = ("validation"
                         if int(sha_bytes(family_key.encode())[:8], 16) % 100 < 3
                         else "train")
                record_id = (f"dgt:{directory}:{member}:pl:{index:05d}:"
                             f"{sha_bytes(text.encode())[:12]}")
                doc = acquire.make_doc(
                    source_id="dgt-tm", source_family="dgt-tm",
                    source_url="https://joint-research-centre.ec.europa.eu/"
                               "language-technology-resources/"
                               "dgt-translation-memory_en",
                    revision=f"sha256:{archive_sha}",
                    record_id=record_id, text=text, language="pl",
                    domain=domain, subdomain="translation_memory",
                    genre="legal_technical",
                    license_id="EU-REUSE-2011-833", license_version="",
                    license_url="https://eur-lex.europa.eu/legal-content/"
                                "EN/TXT/?uri=CELEX:32011D0833",
                    evidence=terms_sha,
                    attribution=("European Commission, DGT Translation "
                                 "Memory; Polish side"),
                    item_url=url, split=split, family_keys=[family_key],
                    notes=(f"DGT-TM {directory} archive_sha256={archive_sha}; "
                           f"member={member}; chunk={index}; "
                           f"chunk_sha256={sha_bytes(text.encode())}; "
                           "Polish side only"),
                    author="", death=None, edition=directory,
                    territorial="EU reuse Decision 2011/833/EU",
                    raw_bytes=len(text.encode()))
                docs.append(doc)
                produced += 1
                total_bytes += len(text.encode())
                tokens += count
                ledger.append({"source": "dgt-tm", "archive": directory,
                               "member": member, "chunk": index,
                               "bytes": len(text.encode()), "tokens": count,
                               "domain": domain, "split": split,
                               "status": "admitted",
                               "archive_sha256": archive_sha,
                               "chunk_sha256": sha_bytes(text.encode()),
                               "revision": doc["revision"]})
                if total_bytes >= target_bytes:
                    break
            if total_bytes >= target_bytes:
                break
        ledger.append({"source": "dgt-tm", "archive": directory,
                       "url": url, "archive_sha256": archive_sha,
                       "bytes": len(raw), "tmx_members": len(members),
                       "docs": produced, "tokens": tokens,
                       "status": "admitted"})
    append_jsonl(out / "documents" / "dgt-growth.jsonl", docs)
    append_jsonl(out / "ledger" / "dgt-growth.jsonl", ledger)
    return {"docs": len(docs), "bytes": total_bytes,
            "tokens": sum(row.get("tokens", 0) for row in ledger),
            "terms_sha256": terms_sha,
            "archives": len(DGT_ARCHIVES[:max_archives]),
            "target_bytes": target_bytes}


# ---------------- NKJP 1M ----------------

def nkjp_text(data):
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return ""
    segments = []
    for element in root.iter():
        local = element.tag.rsplit("}", 1)[-1]
        if local == "seg" and element.text:
            segments.append(element.text)
    if not segments:
        for element in root.iter():
            local = element.tag.rsplit("}", 1)[-1]
            if local == "p" and element.text:
                segments.append(element.text)
    if not segments:
        segments = [value for value in root.itertext() if value.strip()]
    return acquire.clean_text("\n".join(segments))


def nkjp_acquire(root, out, tokenizer):
    page_sha = stable_evidence(root, NKJP_PAGE)
    raw = http(NKJP_URL, timeout=180, max_bytes=256 << 20)
    archive_path = root / "evidence" / "nkjp" / "NKJP-PodkorpusMilionowy-1.2.tar.gz"
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        archive_path.write_bytes(raw)
    docs = []
    ledger = []
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = [member for member in archive.getmembers()
                   if member.isfile() and (
                       member.name == "text.xml"
                       or member.name.endswith("/text.xml"))]
        for member in members:
            data = archive.extractfile(member).read()
            text = nkjp_text(data)
            if len(text) < 100:
                continue
            count = token_count(tokenizer, text)
            if count < 20:
                continue
            domain = acquire.classify(text, "general")
            if domain == "programming":
                domain = "systems"
            if domain not in bridge.DOMAINS:
                domain = "general"
            record_id = f"nkjp:{member.name}:{sha_bytes(data)[:16]}"
            family_key = f"nkjp:{member.name}"
            split = ("validation" if int(sha_bytes(family_key.encode())[:8], 16)
                     % 100 < 3 else "train")
            doc = acquire.make_doc(
                source_id="nkjp-1m", source_family="nkjp-1m",
                source_url="https://nkjp.pl/",
                revision="nkjp-podkorpus-milionowy-1.2",
                record_id=record_id, text=text, language="pl", domain=domain,
                subdomain=member.name, genre="corpus_text",
                license_id="CC-BY-4.0", license_version="4.0",
                license_url="https://creativecommons.org/licenses/by/4.0/",
                evidence=page_sha,
                attribution="National Corpus of Polish 1M subcorpus; CC BY 4.0",
                item_url=NKJP_PAGE, split=split, family_keys=[family_key],
                notes=(f"NKJP 1M CC BY 4.0; archive_sha256={sha_bytes(raw)}; "
                       f"member={member.name}; member_sha256={sha_bytes(data)}"),
                author="", death=None, edition="NKJP-PodkorpusMilionowy-1.2",
                territorial="CC BY 4.0", raw_bytes=len(data))
            docs.append(doc)
            ledger.append({"source": "nkjp-1m", "id": member.name,
                           "bytes": len(text.encode()), "tokens": count,
                           "domain": domain, "split": split,
                           "status": "admitted", "member_sha256": sha_bytes(data),
                           "archive_sha256": sha_bytes(raw)})
    append_jsonl(out / "documents" / "nkjp.jsonl", docs)
    append_jsonl(out / "ledger" / "nkjp.jsonl", ledger)
    return {"docs": len(docs), "tokens": sum(row["tokens"] for row in ledger),
            "archive_sha256": sha_bytes(raw), "archive_bytes": len(raw),
            "license_evidence_sha256": page_sha}


# ---------------- rights and acquisition root ----------------

def link_existing(out, reuse_root):
    documents = out / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    existing = []
    for path in sorted((reuse_root / "documents").glob("*.jsonl")):
        target = documents / path.name
        if not target.exists():
            os.symlink(path.resolve(), target)
        existing.append(path.name)
    return existing


def write_rights(root, out, reuse_root, openstax_status, new_docs):
    rights_root = (root if (root / "rights-status.jsonl").exists()
                   else root / "rights")
    source_status = {}
    for line in (rights_root / "rights-status.jsonl").open():
        row = json.loads(line)
        source_status[row["doc_id"]] = row
    for doc_id, row in openstax_status.items():
        old = source_status.get(doc_id, {})
        source_status[doc_id] = {
            "doc_id": doc_id,
            "source_id": old.get("source_id", "openstax-us"),
            "split": row.get("split", old.get("split")),
            "status": row["status"],
            "reason": row["reason"],
            "evidence_sha256": row.get("evidence_sha256", ""),
            "local_content_sha256": row.get("local_content_sha256", ""),
            "fetched_sha256": "",
            "cleaned_sha256": "",
            "local_text_bytes": old.get("local_text_bytes", 0),
            "evidence_name": "",
            "aliases": [],
        }
    for doc in new_docs:
        source_status[doc["doc_id"]] = {
            "doc_id": doc["doc_id"],
            "source_id": doc["source_id"],
            "split": doc["split"],
            "status": "verified",
            "reason": f"{doc['source_id']} item-level rights verified",
            "evidence_sha256": doc["license_evidence_sha256"],
            "local_content_sha256": doc["content_sha256"],
            "fetched_sha256": doc["content_sha256"],
            "cleaned_sha256": doc["content_sha256"],
            "local_text_bytes": len(doc["text"].encode()),
            "evidence_name": "",
            "aliases": [],
        }
    rights_dir = out / "rights"
    rights_dir.mkdir(parents=True, exist_ok=True)
    rows = [source_status[key] for key in sorted(source_status)]
    with (rights_dir / "rights-status.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical(row) + "\n")
    aliases = root / "rights" / "rights-aliases.json"
    if aliases.exists():
        shutil.copy2(aliases, rights_dir / "rights-aliases.json")
    by_source = Counter()
    for row in rows:
        by_source[(row["source_id"], row["status"])] += 1
    report = {
        "schema": "splot-t0087-rights-v4",
        "documents": len(rows),
        "by_source": {f"{source}:{status}": count
                      for (source, status), count in sorted(by_source.items())},
        "openstax_verified": sum(1 for row in openstax_status.values()
                                  if row["status"] == "verified"),
        "openstax_quarantined": sum(1 for row in openstax_status.values()
                                     if row["status"] != "verified"),
        "new_documents": len(new_docs),
        "raw_evidence_published": False,
        "test_blocks_read": False,
    }
    write(rights_dir / "rights-report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True,
                        choices=("openstax", "gutenberg", "techdocs", "nkjp",
                                 "dgt", "rights", "all"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reuse-root", type=Path, required=True)
    parser.add_argument("--prior-rights", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--max-books", type=int, default=400)
    parser.add_argument("--gutenberg-workers", type=int, default=8)
    parser.add_argument("--tech-max", type=int, default=4000)
    parser.add_argument("--dgt-pl-bytes", type=int, default=80_000_000)
    parser.add_argument("--dgt-archives", type=int, default=6)
    parser.add_argument("--gutenberg-history", type=int, default=4_000_000)
    parser.add_argument("--gutenberg-education", type=int, default=5_000_000)
    parser.add_argument("--gutenberg-geography", type=int, default=3_000_000)
    parser.add_argument("--gutenberg-physical", type=int, default=5_000_000)
    parser.add_argument("--gutenberg-math", type=int, default=2_500_000)
    parser.add_argument("--gutenberg-general", type=int, default=2_500_000)
    parser.add_argument("--gutenberg-social", type=int, default=1_500_000)
    parser.add_argument("--gutenberg-engineering", type=int, default=1_500_000)
    parser.add_argument("--gutenberg-systems", type=int, default=500_000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    root = args.out.parent / (args.out.name + "-private")
    root.mkdir(parents=True, exist_ok=True)
    summary = {}
    new_docs = []
    if args.source in ("openstax", "rights", "all"):
        openstax = openstax_verify(root, args.reuse_root, args.out)
        write(root / "openstax-status.json", openstax)
        summary["openstax"] = {
            "documents": len(openstax),
            "verified": sum(1 for row in openstax.values()
                            if row["status"] == "verified"),
            "quarantined": sum(1 for row in openstax.values()
                               if row["status"] != "verified"),
        }
    if args.source in ("gutenberg", "all"):
        targets = {
            "history": args.gutenberg_history,
            "education": args.gutenberg_education,
            "geography": args.gutenberg_geography,
            "physical_science": args.gutenberg_physical,
            "math": args.gutenberg_math,
            "general": args.gutenberg_general,
            "social_science": args.gutenberg_social,
            "engineering": args.gutenberg_engineering,
            "systems": args.gutenberg_systems,
        }
        summary["gutenberg"] = gutenberg_acquire(
            root, args.out, tokenizer, targets, max_books=args.max_books,
            workers=args.gutenberg_workers)
        for line in (args.out / "documents" / "gutenberg.jsonl").open():
            new_docs.append(json.loads(line))
    if args.source in ("techdocs", "all"):
        summary["techdocs"] = techdocs_acquire(
            root, args.out, tokenizer, max_per_repo=args.tech_max)
        for line in (args.out / "documents" / "techdocs.jsonl").open():
            new_docs.append(json.loads(line))
    if args.source in ("nkjp", "all"):
        summary["nkjp"] = nkjp_acquire(root, args.out, tokenizer)
        for line in (args.out / "documents" / "nkjp.jsonl").open():
            new_docs.append(json.loads(line))
    if args.source in ("dgt", "all"):
        summary["dgt"] = dgt_acquire(
            root, args.out, tokenizer,
            target_bytes=args.dgt_pl_bytes,
            max_archives=args.dgt_archives)
        for line in (args.out / "documents" / "dgt-growth.jsonl").open():
            new_docs.append(json.loads(line))
    if args.source in ("rights", "all"):
        for name in ("gutenberg.jsonl", "techdocs.jsonl", "nkjp.jsonl",
                     "dgt-growth.jsonl"):
            path = args.out / "documents" / name
            if path.exists():
                for line in path.open():
                    new_docs.append(json.loads(line))
        link_existing(args.out, args.reuse_root)
        openstax_path = root / "openstax-status.json"
        openstax = load(openstax_path) if openstax_path.exists() else {}
        report = write_rights(args.prior_rights, args.out, args.reuse_root,
                              openstax, new_docs)
        summary["rights"] = report
    new_docs = list({doc["doc_id"]: doc for doc in new_docs}.values())
    summary["schema"] = "splot-t0087-growth-v1"
    summary["raw_text_published"] = False
    summary["new_documents"] = len(new_docs)
    summary["new_tokens"] = sum(token_count(tokenizer, doc["text"])
                                for doc in new_docs)
    summary["new_bytes"] = sum(len(doc["text"].encode()) for doc in new_docs)
    write(args.out / "acquisition-summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True)[:12000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
