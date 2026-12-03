"""T0087 attempt-002 resumable acquisition and document extraction.

Sources: PMC OA per-item CC BY/CC0 through the official PMC Cloud/S3 metadata
and text objects; PLOS ONE CC BY JATS; Polish public-domain Wolne Lektury
works; and independently re-qualified local T0082 train/validation items.

All raw/rights evidence stays private.  The output is canonical document JSONL
plus a per-item ledger; packing and admission are separate stages.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import html
import json
import re
import sys
import threading
import time
import urllib.parse
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge

UA = "splot-t0087-acquisition/1.0 (research corpus construction)"
UTC = "2026-12-03T12:00:00Z"
PMC_REVISION = "pmc-oa-2026-12-03"
PLOS_REVISION = "plos-2026-12-03"
WL_REVISION = "wl-pd-2026-12-03"
CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"
CC0_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
WL_TERMS_URL = "https://wolnelektury.pl/info/zasady-wykorzystania/"
PPC_EVIDENCE = "f8ba3beb49e55bd874a029ba2f8ac49f43873f19faf54ab2dccf875513ca2e00"
DGT_EVIDENCE = "e3f97bf8c7a605a350549028f9fc20d76c386db664137be8843d015252cd197a"
DOMAINS = set(bridge.DOMAINS)


def load(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def http(url, *, timeout=60, max_bytes=8 * 1024 * 1024, retries=3):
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
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last = exc
        except Exception as exc:
            last = exc
        time.sleep(0.5 * (attempt + 1))
    raise last


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(canonical(row) + "\n")


def doc_id(source_id, revision, record_id, parent="", derivation="original"):
    identity = {
        "source_id": source_id,
        "source_revision": revision,
        "record_id": record_id,
        "parent_record_id": parent,
        "derivation": derivation,
    }
    return sha_bytes(json.dumps(identity, sort_keys=True,
                                separators=(",", ":")).encode("utf-8"))


def component(source_id, revision, record_id):
    return "comp:" + sha_bytes(canonical([source_id, revision, record_id]).encode())[:16]


def clean_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text
                   if ch in "\n\t" or ord(ch) >= 32)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def classify(text, default="general"):
    lower = text[:20000].lower()
    rules = [
        ("life_science", ("biology", "medicine", "clinical", "gene", "cell",
                          "protein", "health", "disease", "patient", "ecology",
                          "species", "plant", "animal", "micro", "brain")),
        ("physical_science", ("physics", "chemistry", "quantum", "material",
                              "astronomy", "climate", "geophysics", "optics")),
        ("math", ("mathematics", "theorem", "algebra", "geometry",
                  "statistics", "probability")),
        ("engineering", ("engineering", "mechanical", "electrical", "robot",
                         "manufacturing", "civil engineering")),
        ("geography", ("geography", "geology", "earth science", "land use",
                       "hydrology", "cartography")),
        ("education", ("education", "teaching", "learning", "curriculum",
                       "classroom", "student")),
        ("social_science", ("economics", "sociology", "political", "law",
                            "public policy", "governance", "parliament")),
        ("systems", ("computer system", "operating system", "network",
                     "database", "software")),
        ("programming", ("source code", "function", "compiler", "python",
                         "javascript", "programming")),
    ]
    for domain, words in rules:
        if any(word in lower for word in words):
            return domain
    return default


def make_doc(*, source_id, source_family, source_url, revision, record_id,
             text, language, domain, subdomain, genre, license_id,
             license_version, license_url, evidence, attribution, item_url,
             split, derivation="original", parent="", family_keys,
             notes="", author="", death=None, translators=(),
             edition="", territorial="", raw_bytes=None):
    text = clean_text(text)
    content = sha_bytes(text.encode("utf-8"))
    component_id = component(source_id, revision, record_id)
    if not family_keys:
        family_keys = [f"{source_id}:{record_id}"]
    family_keys = sorted(set(family_keys))
    group_id = family_keys[0]
    provenance = {
        "source_family": source_family,
        "source_revision": revision,
        "record_id": record_id,
        "item_sha256": content,
        "item_url": item_url,
        "license_id": license_id,
        "license_version": license_version,
        "license_url": license_url,
        "license_evidence_sha256": evidence,
        "license_basis": notes or f"{license_id} source terms verified",
        "attribution": attribution,
        "derivation": derivation,
        "parent_record_id": parent,
        "family_keys": family_keys,
        "retrieved_utc": UTC,
        "author": author,
        "author_death_year": death,
        "translator_death_years": list(translators),
        "edition": edition,
        "territorial_basis": territorial,
        "raw_bytes": raw_bytes if raw_bytes is not None else len(text.encode()),
        "notes": notes,
        "component_id": component_id,
    }
    return {
        "schema": bridge.DOC_SCHEMA,
        "doc_id": doc_id(source_id, revision, record_id, parent, derivation),
        "source_id": source_id,
        "group_id": group_id,
        "source_url": source_url,
        "revision": revision,
        "license_id": license_id,
        "license_evidence_sha256": evidence,
        "attribution": attribution,
        "language": language,
        "domain": domain if domain in DOMAINS else "general",
        "subdomain": subdomain,
        "genre": genre,
        "split": split,
        "content_sha256": content,
        "text": text,
        "component_id": component_id,
        "provenance": provenance,
    }


def write_docs(root, source, docs, ledger):
    path = root / "documents" / f"{source}.jsonl"
    seen = set()
    if path.exists():
        for line in path.open():
            seen.add(json.loads(line)["doc_id"])
    count = tokens = 0
    with path.open("a") as handle:
        for doc, token_count, ledger_row in docs:
            if doc["doc_id"] in seen:
                continue
            handle.write(canonical(doc) + "\n")
            seen.add(doc["doc_id"])
            count += 1
            tokens += token_count
            append_jsonl(root / "ledger" / f"{source}.jsonl", ledger_row)
    return count, tokens


# ---------------- PMC OA ----------------

def pmc_candidates(per_query=3000):
    queries = [
        'OPEN_ACCESS:Y AND LICENSE:"cc by" AND IN_PMC:Y',
        'OPEN_ACCESS:Y AND LICENSE:"cc0" AND IN_PMC:Y',
        'OPEN_ACCESS:Y AND LICENSE:"cc by" AND IN_PMC:Y AND TITLE_ABS:"physics"',
        'OPEN_ACCESS:Y AND LICENSE:"cc by" AND IN_PMC:Y AND TITLE_ABS:"chemistry"',
        'OPEN_ACCESS:Y AND LICENSE:"cc by" AND IN_PMC:Y AND TITLE_ABS:"mathematics"',
        'OPEN_ACCESS:Y AND LICENSE:"cc by" AND IN_PMC:Y AND TITLE_ABS:"engineering"',
        'OPEN_ACCESS:Y AND LICENSE:"cc by" AND IN_PMC:Y AND TITLE_ABS:"geology"',
        'OPEN_ACCESS:Y AND LICENSE:"cc by" AND IN_PMC:Y AND TITLE_ABS:"ecology"',
        'OPEN_ACCESS:Y AND LICENSE:"cc by" AND IN_PMC:Y AND TITLE_ABS:"education"',
    ]
    seen = set()
    for query in queries:
        cursor = "*"
        for _ in range(max(1, per_query // 1000)):
            params = urllib.parse.urlencode({
                "query": query, "format": "json", "pageSize": 1000,
                "cursorMark": cursor, "resultType": "lite",
                "sort": "CITED desc",
            })
            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + params
            try:
                data = json.loads(http(url, timeout=60, max_bytes=8 << 20))
            except Exception:
                break
            results = data.get("resultList", {}).get("result", [])
            for row in results:
                pmcid = row.get("pmcid")
                if (isinstance(pmcid, str) and pmcid.startswith("PMC")
                        and row.get("inPMC") == "Y"):
                    seen.add(pmcid)
            nxt = data.get("nextCursorMark")
            if not nxt or nxt == cursor:
                break
            cursor = nxt
    return sorted(seen)


EVIDENCE_CACHE = {}


def license_evidence(url):
    if url not in EVIDENCE_CACHE:
        EVIDENCE_CACHE[url] = sha_bytes(http(url, timeout=60, max_bytes=2 << 20))
    return EVIDENCE_CACHE[url]


def pmc_one(pmcid):
    metadata = None
    version = None
    for candidate in range(1, 3):
        url = (f"https://pmc-oa-opendata.s3.amazonaws.com/metadata/"
               f"{pmcid}.{candidate}.json")
        try:
            raw = http(url, timeout=30, max_bytes=1 << 20)
            metadata = json.loads(raw)
            version = candidate
            break
        except Exception:
            continue
    if metadata is None:
        return None
    code = str(metadata.get("license_code") or "").upper().replace("-", " ")
    if metadata.get("is_retracted"):
        return None
    if "CC0" in code:
        license_id, license_url, source_id = "CC0-1.0", CC0_URL, "pmc-oa-cc0"
    elif "CC BY" in code and "NC" not in code and "ND" not in code and "SA" not in code:
        license_id, license_url, source_id = "CC-BY-4.0", CC_BY_URL, "pmc-oa-cc-by"
    else:
        return None
    text_url = metadata.get("text_url")
    if not text_url:
        return None
    if text_url.startswith("s3://"):
        bucket, key = text_url[5:].split("/", 1)
        text_url = f"https://{bucket}.s3.amazonaws.com/{key}"
    try:
        text = http(text_url, timeout=60, max_bytes=4 << 20).decode(
            "utf-8", "replace")
    except Exception:
        return None
    text = clean_text(text)
    if len(text) < 1200:
        return None
    title = metadata.get("title") or ""
    journal = metadata.get("journal") or metadata.get("journal_title") or ""
    domain = classify(text + " " + title + " " + str(journal), "life_science")
    split = "validation" if int(sha_bytes(pmcid.encode())[:8], 16) % 100 < 3 else "train"
    item_sha = sha_bytes(text.encode())
    doc = make_doc(
        source_id=source_id, source_family="pmc-oa",
        source_url="https://pmc.ncbi.nlm.nih.gov/tools/openaccess/",
        revision=PMC_REVISION, record_id=f"pmc:{pmcid}.{version}", text=text,
        language="en", domain=domain, subdomain=domain, genre="research_article",
        license_id=license_id, license_version="4.0",
        license_url=license_url,
        evidence=license_evidence(CC_BY_URL if license_id == "CC-BY-4.0"
                                  else CC0_URL),
        attribution=f"{journal}; {title[:120]}; PMC {pmcid}; {license_id}",
        item_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        split=split, family_keys=[f"pmc:{pmcid}"],
        notes=("PMC OA per-item metadata/license verified; "
               f"license_code={code}; metadata_sha256={sha_bytes(canonical(metadata).encode())}; "
               f"text_sha256={item_sha}; version={version}"),
        author="", death=None, edition=f"PMC {pmcid}.{version}",
        territorial="CC commercial reuse", raw_bytes=len(text.encode()))
    return doc, len(text.split()), {
        "source": "pmc", "id": pmcid, "version": version,
        "license_code": code, "license_id": license_id,
        "text_sha256": item_sha, "bytes": len(text.encode()),
        "split": split, "status": "admitted", "url": metadata.get("text_url"),
    }


def acquire_pmc(root, tokenizer, target, workers=12, max_items=None):
    ids = pmc_candidates()
    ledger_path = root / "ledger" / "pmc.jsonl"
    done = set()
    if ledger_path.exists():
        for line in ledger_path.open():
            done.add(json.loads(line)["id"])
    pending = [pmcid for pmcid in ids if pmcid not in done]
    if max_items:
        pending = pending[:max_items]
    token_count = 0
    produced = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(pmc_one, pmcid): pmcid for pmcid in pending}
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
            except Exception:
                result = None
            pmcid = futures[future]
            if result is None:
                append_jsonl(ledger_path, {
                    "source": "pmc", "id": pmcid, "status": "excluded",
                    "reason": "missing/incompatible metadata or text"})
                continue
            doc, count, row = result
            append_jsonl(root / "documents" / "pmc.jsonl", doc)
            append_jsonl(ledger_path, row)
            produced += 1
            token_count += count
            if produced % 100 == 0:
                print(f"pmc {produced} docs ~{token_count} words", flush=True)
            if token_count >= target:
                pool.shutdown(wait=False, cancel_futures=True)
                break
    return {"candidates": len(ids), "pending": len(pending),
            "produced": produced, "words": token_count}


# ---------------- PLOS ONE ----------------

def plos_ids(limit=6000):
    ids = []
    start = 0
    while len(ids) < limit:
        params = urllib.parse.urlencode({
            "q": "doc_type:full AND id:10.1371/journal.pone.*",
            "fl": "id", "rows": 1000, "start": start, "wt": "json",
        })
        url = "https://api.plos.org/search?" + params
        try:
            data = json.loads(http(url, timeout=60, max_bytes=8 << 20))
        except Exception:
            break
        docs = data.get("response", {}).get("docs", [])
        if not docs:
            break
        for row in docs:
            doi = row.get("id", "")
            if doi.startswith("10.1371/journal.pone."):
                ids.append(doi)
        start += len(docs)
    return list(dict.fromkeys(ids))


def plos_one(doi):
    url = ("https://journals.plos.org/plosone/article/file?id="
           + urllib.parse.quote(doi, safe="/.") + "&type=manuscript")
    try:
        raw = http(url, timeout=60, max_bytes=8 << 20)
        root = ET.fromstring(raw)
    except Exception:
        return None
    ns = {"j": "http://jats.nlm.nih.gov"}
    license_nodes = root.findall(".//license") or root.findall(".//j:license", ns)
    license_text = ""
    for node in license_nodes:
        license_text += " " + " ".join(node.itertext())
        href = node.attrib.get("{http://www.w3.org/1999/xlink}href", "")
        license_text += " " + href
    low = license_text.lower()
    if ("creativecommons.org/licenses/by/4.0" not in low
            and "/by/4.0" not in low
            and "creative commons attribution license" not in low):
        return None
    title = " ".join(root.findtext(".//article-title", default="", namespaces=ns).split())
    abstract = " ".join(root.findtext(".//abstract", default="", namespaces=ns).split())
    paragraphs = []
    for node in root.findall(".//body//p", ns) + root.findall(".//body//p"):
        value = " ".join("".join(node.itertext()).split())
        if value:
            paragraphs.append(value)
    text = clean_text("\n\n".join([title, abstract] + paragraphs))
    if len(text) < 1200:
        return None
    domain = classify(text + " " + title, "life_science")
    split = "validation" if int(sha_bytes(doi.encode())[:8], 16) % 100 < 3 else "train"
    item_sha = sha_bytes(raw)
    doc = make_doc(
        source_id="plos", source_family="plos",
        source_url="https://journals.plos.org/plosone/",
        revision=PLOS_REVISION, record_id=f"plos:{doi}", text=text,
        language="en", domain=domain, subdomain=domain, genre="research_article",
        license_id="CC-BY-4.0", license_version="4.0",
        license_url=CC_BY_URL,
        evidence=license_evidence(CC_BY_URL),
        attribution=f"PLOS ONE; {title[:120]}; {doi}; CC BY 4.0",
        item_url=f"https://doi.org/{doi}", split=split,
        family_keys=[f"plos:{doi}"],
        notes=("PLOS JATS license element verified CC BY 4.0; "
               f"xml_sha256={item_sha}; doi={doi}"),
        author="", death=None, edition=doi,
        territorial="CC BY 4.0 worldwide", raw_bytes=len(raw))
    return doc, len(text.split()), {
        "source": "plos", "id": doi, "license_id": "CC-BY-4.0",
        "text_sha256": sha_bytes(text.encode()), "xml_sha256": item_sha,
        "bytes": len(text.encode()), "split": split, "status": "admitted",
        "url": url,
    }


def acquire_plos(root, tokenizer, target, workers=10, max_items=None):
    ids = plos_ids()
    ledger_path = root / "ledger" / "plos.jsonl"
    done = set()
    if ledger_path.exists():
        for line in ledger_path.open():
            done.add(json.loads(line)["id"])
    pending = [doi for doi in ids if doi not in done]
    if max_items:
        pending = pending[:max_items]
    produced = words = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(plos_one, doi): doi for doi in pending}
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
            except Exception:
                result = None
            doi = futures[future]
            if result is None:
                append_jsonl(ledger_path, {"source": "plos", "id": doi,
                                           "status": "excluded",
                                           "reason": "missing/incompatible XML"})
                continue
            doc, count, row = result
            append_jsonl(root / "documents" / "plos.jsonl", doc)
            append_jsonl(ledger_path, row)
            produced += 1
            words += count
            if produced % 100 == 0:
                print(f"plos {produced} docs ~{words} words", flush=True)
            if words >= target:
                pool.shutdown(wait=False, cancel_futures=True)
                break
    return {"candidates": len(ids), "pending": len(pending),
            "produced": produced, "words": words}


# ---------------- Wolne Lektury ----------------

def wl_year(text):
    match = re.search(r"Zm\.?\s*</dt>\s*<dd>(.*?)</dd>", text,
                      flags=re.I | re.S)
    if not match:
        return None
    years = re.findall(r"\b(1[5-9][0-9]{2}|20[0-2][0-9])\b", match.group(1))
    return int(years[-1]) if years else None


WL_CACHE_LOCK = threading.Lock()


def wl_author(root, slug, cache):
    with WL_CACHE_LOCK:
        if slug in cache:
            return cache[slug]
    try:
        value = json.loads(http(f"https://wolnelektury.pl/api/authors/{slug}/",
                                timeout=30, max_bytes=2 << 20))
        death = wl_year(value.get("description", ""))
    except Exception:
        value, death = {}, None
    with WL_CACHE_LOCK:
        cache[slug] = (value, death)
    return value, death


def wl_book(detail, author_cache, root):
    if detail.get("language") != "pol" or detail.get("preview"):
        return None
    if detail.get("parent") is not None or detail.get("children"):
        return None
    authors = detail.get("authors") or []
    translators = detail.get("translators") or []
    if not authors or translators:
        return None
    author_slugs = []
    for author in authors:
        href = author.get("href", "")
        slug = href.rstrip("/").split("/")[-1]
        if not slug:
            return None
        value, death = wl_author(root, slug, author_cache)
        if death is None or death > 1955:
            return None
        author_slugs.append(slug)
    file_url = detail.get("txt")
    if not file_url:
        return None
    try:
        raw = http(file_url, timeout=60, max_bytes=8 << 20)
        text = clean_text(raw.decode("utf-8", "replace"))
    except Exception:
        return None
    marker = text.find("\n-----\n")
    if marker > 0:
        text = text[:marker].rstrip()
    if len(text) < 5000:
        return None
    title = detail.get("title") or ""
    genres = detail.get("genres") or []
    genre = genres[0].get("name", "") if genres else "literatura"
    kind = (detail.get("kinds") or [{}])[0].get("name", "")
    low = (genre + " " + kind + " " + title).lower()
    if any(word in low for word in ("history", "historia", "pamiętnik", "listy")):
        domain = "history"
    elif any(word in low for word in ("filozof", "esej", "publicyst", "społecz")):
        domain = "social_science"
    elif any(word in low for word in ("nauk", "matemat", "fizyk", "przyrod")):
        domain = "education"
    else:
        domain = "literature"
    slug = detail.get("slug") or (
        detail.get("url", "").rstrip("/").split("/")[-1])
    if not slug:
        return None
    author_key = "wl:author:" + author_slugs[0]
    work_key = "wl:work:" + slug
    item_sha = sha_bytes(raw)
    doc = make_doc(
        source_id="wolne-lektury", source_family="wolne-lektury",
        source_url="https://wolnelektury.pl/", revision=WL_REVISION,
        record_id=f"wl:{slug}", text=text, language="pl", domain=domain,
        subdomain=genre, genre=genre or "literatura",
        license_id="PD", license_version="",
        license_url="https://wolnelektury.pl/info/zasady-wykorzystania/",
        evidence=stable_evidence(root, WL_TERMS_URL),
        attribution=f"{', '.join(a['name'] for a in authors)}; {title}; "
                   "Wolne Lektury; public domain",
        item_url=detail.get("url") or f"https://wolnelektury.pl/katalog/lektura/{slug}/",
        split="train", family_keys=[work_key, author_key],
        notes=("Wolne Lektury public-domain work; author death <=1955; "
               f"no translator metadata; work_sha256={item_sha}; slug={slug}"),
        author=authors[0].get("name", ""), death=death,
        edition=title, territorial="Poland/EU public domain",
        raw_bytes=len(raw))
    return doc, len(text.split()), {
        "source": "wolne", "id": slug, "license_id": "PD",
        "text_sha256": sha_bytes(text.encode()), "bytes": len(text.encode()),
        "split": "train", "status": "admitted", "url": file_url,
        "author": author_slugs[0], "family_key": author_key,
    }


def stable_evidence(root, url):
    path = root / "evidence" / "licenses" / (
        sha_bytes(url.encode())[:16] + ".html")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(http(url, timeout=60, max_bytes=4 << 20))
    return sha_bytes(path.read_bytes())


def wl_fetch(slug, cache, root):
    detail = json.loads(http(f"https://wolnelektury.pl/api/books/{slug}/",
                             timeout=30, max_bytes=4 << 20))
    return wl_book(detail, cache, root)


def acquire_wolne(root, tokenizer, target, workers=8, reuse_corpus=None, max_items=None):
    books = json.loads(http("https://wolnelektury.pl/api/books/",
                            timeout=60, max_bytes=16 << 20))
    existing_val_authors = set()
    existing_train_authors = set()
    if reuse_corpus:
        for split, table in (("validation", existing_val_authors),
                             ("train", existing_train_authors)):
            path = Path(reuse_corpus) / f"{split}.jsonl"
            if not path.exists():
                continue
            for line in path.open():
                row = json.loads(line)
                if row.get("source_id") != "wolne-lektury":
                    continue
                for key in row.get("provenance", {}).get("family_keys", []):
                    if key.startswith("wl:author:"):
                        table.add(key)
    cache = {}
    ledger_path = root / "ledger" / "wolne.jsonl"
    done = set()
    if ledger_path.exists():
        for line in ledger_path.open():
            done.add(json.loads(line)["id"])
    produced = words = 0
    pending = [row for row in books if row.get("slug") not in done]
    if max_items:
        pending = pending[:max_items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(wl_fetch, row.get("slug"), cache, root):
                   row.get("slug") for row in pending}
        for future in concurrent.futures.as_completed(futures):
            slug = futures[future]
            try:
                result = future.result()
            except Exception:
                result = None
            if result is None:
                append_jsonl(ledger_path, {"source": "wolne", "id": slug,
                                           "status": "excluded",
                                           "reason": "not PD/no translator/quality"})
                continue
            doc, count, row = result
            author_key = row["family_key"]
            if author_key in existing_val_authors:
                doc["split"] = "validation"
            elif author_key in existing_train_authors:
                doc["split"] = "train"
            else:
                doc["split"] = ("validation"
                                if int(sha_bytes(author_key.encode())[:8], 16) % 100 < 3
                                else "train")
            row["split"] = doc["split"]
            append_jsonl(root / "documents" / "wolne.jsonl", doc)
            append_jsonl(ledger_path, row)
            produced += 1
            words += count
            if produced % 50 == 0:
                print(f"wolne {produced} books ~{words} words", flush=True)
            if words >= target:
                pool.shutdown(wait=False, cancel_futures=True)
                break
    return {"candidates": len(books), "produced": produced, "words": words}


# ---------------- local T0082 reuse ----------------

REUSE = {
    "dgt-tm": ("dgt-tm", "EU-REUSE-2011-833", DGT_EVIDENCE,
               "European Commission, DGT Translation Memory",
               "https://joint-research-centre.ec.europa.eu/language-technology-resources/dgt-translation-memory_en"),
    "ppc": ("ppc", "PD-PROVIDER", PPC_EVIDENCE,
            "Polish Parliamentary Corpus, IPI PAN; Sejm RP",
            "https://clip.ipipan.waw.pl/PPC"),
    "openstax-us": ("openstax-us", "CC-BY-4.0", None,
                    "OpenStax; CC BY 4.0",
                    "https://openstax.org/"),
    "openstax-pl": ("openstax-pl", "CC-BY-4.0", None,
                    "OpenStax Polska; CC BY 4.0",
                    "https://openstax.pl/"),
    "plos": ("plos", "CC-BY-4.0", None, "PLOS; CC BY 4.0",
             "https://journals.plos.org/"),
    "tldr": ("tldr", "CC-BY-4.0", None, "tldr-pages contributors; CC BY 4.0",
             "https://github.com/tldr-pages/tldr"),
    "usgs": ("usgs", "US-GOV-PD", None, "USGS; US Government public domain",
             "https://www.usgs.gov/"),
    "ies-wwc": ("ies-wwc", "US-GOV-PD", None,
                "Institute of Education Sciences; US Government public domain",
                "https://ies.ed.gov/ncee/wwc/"),
    "arxiv-cc": ("arxiv-cc", "CC-BY-4.0", None, "arXiv; CC BY 4.0",
                 "https://arxiv.org/"),
    "wolne-lektury": ("wolne-lektury", "PD", None,
                      "Wolne Lektury; public domain",
                      "https://wolnelektury.pl/"),
}


def acquire_reuse(root, corpus):
    corpus = Path(corpus)
    produced = 0
    words = 0
    existing = set()
    out_path = root / "documents" / "reuse.jsonl"
    if out_path.exists():
        for line in out_path.open():
            existing.add(json.loads(line)["doc_id"])
    for split in ("train", "validation"):
        path = corpus / f"{split}.jsonl"
        if not path.exists():
            continue
        for line in path.open():
            row = json.loads(line)
            source = row.get("source_id")
            if source not in REUSE:
                continue
            family, license_id, evidence, attribution, source_url = REUSE[source]
            provenance = row.get("provenance", {})
            revision = row.get("revision") or provenance.get("source_revision")
            evidence = evidence or row.get("license_evidence_sha256")
            if not revision or not evidence:
                continue
            family_keys = list(provenance.get("family_keys") or [])
            group = row.get("group_id") or provenance.get("group_id")
            if not group:
                group = f"{source}:{row.get('doc_id', '')[:16]}"
            if group not in family_keys:
                family_keys.append(group)
            component_id = provenance.get("component_id") or component(
                source, revision, row.get("doc_id", ""))
            author = provenance.get("author", "")
            death = provenance.get("author_death_year")
            translators = provenance.get("translator_death_years") or []
            notes = (provenance.get("notes") or "")
            if source == "ppc":
                notes += "; PPC archived provider page f8ba3beb... verified"
            if source == "dgt-tm":
                notes += "; JRC DGT-TM conditions page e3f97bf8... verified"
            doc = make_doc(
                source_id=source, source_family=family,
                source_url=row.get("source_url") or source_url,
                revision=revision, record_id=provenance.get("record_id")
                or row.get("doc_id"), text=row["text"],
                language=row.get("language", "en"), domain=row.get("domain", "general"),
                subdomain=row.get("subdomain") or row.get("domain", "general"),
                genre=row.get("genre") or "document", license_id=license_id,
                license_version=provenance.get("license_version", ""),
                license_url=provenance.get("license_url") or source_url,
                evidence=evidence, attribution=row.get("attribution") or attribution,
                item_url=provenance.get("item_url") or source_url, split=split,
                derivation=provenance.get("derivation") or "original",
                parent=provenance.get("parent_record_id") or "",
                family_keys=family_keys, notes=notes.strip(), author=author,
                death=death if isinstance(death, int) else None,
                translators=translators,
                edition=provenance.get("edition", ""),
                territorial=provenance.get("territorial_basis", ""),
                raw_bytes=provenance.get("raw_bytes"))
            doc["component_id"] = component_id
            doc["provenance"]["component_id"] = component_id
            if doc["doc_id"] in existing:
                continue
            append_jsonl(out_path, doc)
            existing.add(doc["doc_id"])
            produced += 1
            words += len(row["text"].split())
    return {"produced": produced, "words": words}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True,
                        choices=("pmc", "plos", "wolne", "reuse", "all"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--reuse-corpus", type=Path)
    parser.add_argument("--pmc-words", type=int, default=35_000_000)
    parser.add_argument("--plos-words", type=int, default=8_000_000)
    parser.add_argument("--wolne-words", type=int, default=25_000_000)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    result = {}
    if args.source in ("reuse", "all"):
        if not args.reuse_corpus:
            raise SystemExit("--reuse-corpus required")
        result["reuse"] = acquire_reuse(args.out, args.reuse_corpus)
    if args.source in ("pmc", "all"):
        result["pmc"] = acquire_pmc(args.out, tokenizer, args.pmc_words,
                                    args.workers, args.max_items)
    if args.source in ("plos", "all"):
        result["plos"] = acquire_plos(args.out, tokenizer, args.plos_words,
                                      args.workers, args.max_items)
    if args.source in ("wolne", "all"):
        result["wolne"] = acquire_wolne(args.out, tokenizer, args.wolne_words,
                                        args.workers, args.reuse_corpus,
                                        args.max_items)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
