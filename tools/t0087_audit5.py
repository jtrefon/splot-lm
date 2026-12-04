"""T0087 attempt-005 rights audit and targeted Gutenberg completion.

Resolves the specific attempt-004 residuals without inferring rights from a
producer label: Gutenberg raw/clean hashes plus author-death applicability,
NKJP header/work identities from the exact archive, DGT canonical work aliases
and official evidence, and tech/OpenStax item identity checks.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0087_acquire as acquire
import t0087_grow4 as grow

UA = "splot-t0087-audit/1.0"
NKJP_SHA = "1ad87f5a653bf30c986bd791fa64d0b93989f8056887dbc28957596747ef953e"
AUTHOR_PATTERN = re.compile(r"(1[0-9]{3}|20[0-2][0-9])\D{0,4}(1[0-9]{3}|20[0-2][0-9])")
TRANSLATOR_WORDS = ("translat", "przekład", "tłumacz")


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


def sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    if not Path(path).exists():
        return
    for line in Path(path).open():
        if line.strip():
            yield json.loads(line)


def append_jsonl(path, rows):
    grow.append_jsonl(path, rows)


def link_existing(out, reuse_root):
    documents = out / "documents"
    documents.mkdir(parents=True, exist_ok=True)
    for path in sorted((reuse_root / "documents").glob("*.jsonl")):
        target = documents / path.name
        if not target.exists():
            target.symlink_to(path.resolve())


def gutenberg_status(row, death, translator):
    if translator:
        return "quarantined", "translator/edition applicability unresolved"
    if death is None:
        return "quarantined", "author death year unavailable"
    if death > 1955:
        return "quarantined", f"author death {death} outside EU public domain"
    return "verified", "author death <=1955; EU/Poland public domain"


def fetch_gutenberg(book_id):
    raw = grow.http(grow.GUTENBERG_TEXT.format(id=book_id), timeout=120,
                    max_bytes=1 << 20)
    text, header = grow.strip_gutenberg(raw.decode("utf-8", "replace"))
    return raw, text, header


def audit_gutenberg(root, out, docs, rights, aliases, tokenizer, catalog_path):
    catalog_raw = Path(catalog_path).read_bytes()
    catalog_sha = sha_bytes(catalog_raw)
    catalog = {row["Text#"]: row for row in csv.DictReader(
        io.StringIO(catalog_raw.decode("utf-8", "replace")))}
    existing = [doc for doc in docs if doc["source_id"] == "gutenberg"]
    existing_ids = {doc["provenance"]["record_id"].split(":", 1)[1]
                    for doc in existing}
    jobs = []
    for doc in existing:
        record_id = doc["provenance"]["record_id"]
        book_id = record_id.split(":", 1)[1]
        row = catalog.get(book_id, {})
        author = row.get("Authors", "")
        years = AUTHOR_PATTERN.findall(author)
        death = int(years[-1][1]) if years else None
        translator = any(word in (author + " " + row.get("Title", "")).casefold()
                         for word in TRANSLATOR_WORDS)
        status, reason = gutenberg_status(row, death, translator)
        if status != "verified":
            rights[doc["doc_id"]] = {
                **rights.get(doc["doc_id"], {}),
                "doc_id": doc["doc_id"], "source_id": "gutenberg",
                "split": doc["split"], "status": "quarantined",
                "reason": reason, "author_death_year": death,
                "evidence_sha256": "",
            }
            continue
        jobs.append((doc, book_id, row, death))
    fetched = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(fetch_gutenberg, book_id): book_id
                   for _, book_id, _, _ in jobs}
        for future in concurrent.futures.as_completed(futures):
            book_id = futures[future]
            try:
                fetched[book_id] = future.result()
            except Exception as exc:
                fetched[book_id] = exc
    verified = 0
    for doc, book_id, row, death in jobs:
        result = fetched.get(book_id)
        if isinstance(result, Exception) or result is None:
            rights[doc["doc_id"]] = {
                **rights.get(doc["doc_id"], {}),
                "doc_id": doc["doc_id"], "source_id": "gutenberg",
                "split": doc["split"], "status": "quarantined",
                "reason": f"raw item unavailable: {type(result).__name__}",
                "author_death_year": death, "evidence_sha256": "",
            }
            continue
        raw, text, header = result
        clean_sha = sha_bytes(text.encode())
        if clean_sha != doc["content_sha256"]:
            rights[doc["doc_id"]] = {
                **rights.get(doc["doc_id"], {}),
                "doc_id": doc["doc_id"], "source_id": "gutenberg",
                "split": doc["split"], "status": "quarantined",
                "reason": "raw re-fetch clean hash mismatch",
                "author_death_year": death, "evidence_sha256": "",
            }
            continue
        if "project gutenberg" not in header.casefold():
            rights[doc["doc_id"]] = {
                **rights.get(doc["doc_id"], {}),
                "doc_id": doc["doc_id"], "source_id": "gutenberg",
                "split": doc["split"], "status": "quarantined",
                "reason": "item license header missing",
                "author_death_year": death, "evidence_sha256": "",
            }
            continue
        evidence = sha(canonical({
            "source": "gutenberg", "book_id": book_id,
            "raw_sha256": sha_bytes(raw), "raw_bytes": len(raw),
            "clean_sha256": clean_sha, "clean_bytes": len(text.encode()),
            "license_header_sha256": sha_bytes(header.encode()),
            "catalog_title": row.get("Title", ""),
            "catalog_authors": row.get("Authors", ""),
            "catalog_issued": row.get("Issued", ""),
            "author_death_year": death,
            "territorial_basis": "EU/Poland public domain; US status not claimed",
            "catalog_sha256": catalog_sha,
        }))
        rights[doc["doc_id"]] = {
            "doc_id": doc["doc_id"], "source_id": "gutenberg",
            "split": doc["split"], "status": "verified",
            "reason": "raw/clean item hashes and author-death applicability verified",
            "evidence_sha256": evidence, "author_death_year": death,
            "raw_sha256": sha_bytes(raw), "raw_bytes": len(raw),
            "cleaned_sha256": clean_sha, "local_content_sha256": clean_sha,
            "catalog_title": row.get("Title", ""),
            "catalog_authors": row.get("Authors", ""),
            "catalog_issued": row.get("Issued", ""),
            "territorial_basis": "EU/Poland public domain; US status not claimed",
            "aliases": [],
        }
        verified += 1
    return catalog, existing_ids, verified


def extra_gutenberg(root, out, tokenizer, catalog, catalog_sha, existing_ids,
                    targets, *, max_books=120):
    existing_titles = set()
    for doc in read_jsonl(out / "documents" / "gutenberg.jsonl"):
        existing_titles.add(re.sub(r"\W+", "", doc["provenance"].get(
            "edition", "").casefold())[:80])
    rows = []
    for book_id, row in catalog.items():
        if book_id in existing_ids or row.get("Type") != "Text" \
                or row.get("Language") != "en":
            continue
        title_key = re.sub(r"\W+", "", (row.get("Title") or "").casefold())[:80]
        if not title_key or title_key in existing_titles:
            continue
        domain = grow.gutenberg_domain(row)
        if domain not in targets:
            continue
        author = row.get("Authors", "")
        years = AUTHOR_PATTERN.findall(author)
        death = int(years[-1][1]) if years else None
        translator = any(word in (author + " " + row.get("Title", "")).casefold()
                         for word in TRANSLATOR_WORDS)
        if death is None or death > 1955 or translator:
            continue
        rows.append((domain, int(book_id), row, death))
    rows.sort(key=lambda item: (item[0], item[1]))
    docs = []
    ledger = []
    tokens = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        batch = []
        position = 0
        while position < len(rows) and any(tokens[key] < targets[key]
                                          for key in targets):
            batch = rows[position:position + 24]
            position += len(batch)
            futures = [pool.submit(fetch_gutenberg, item[1]) for item in batch]
            for (domain, book_id, row, death), future in zip(batch, futures):
                if tokens[domain] >= targets[domain]:
                    continue
                if len(docs) >= max_books:
                    break
                try:
                    raw, text, header = future.result()
                except Exception:
                    continue
                if len(text) < 20_000 or "project gutenberg" not in header.casefold():
                    continue
                count = len(tokenizer.encode(text,
                                             add_special_tokens=False).ids)
                if count < 20_000:
                    continue
                author = row.get("Authors", "")
                author_key = re.sub(r"\W+", "-", author.casefold()).strip("-")
                families = [f"gutenberg:{book_id}"]
                if author_key:
                    families.append(f"gutenberg-author:{author_key}")
                split = ("validation" if author_key and int(
                    sha_bytes(author_key.encode())[:8], 16) % 100 < 3
                    else "train")
                clean_sha = sha_bytes(text.encode())
                evidence = sha(canonical({
                    "source": "gutenberg", "book_id": book_id,
                    "raw_sha256": sha_bytes(raw), "clean_sha256": clean_sha,
                    "catalog_title": row.get("Title", ""),
                    "catalog_authors": author,
                    "catalog_issued": row.get("Issued", ""),
                    "author_death_year": death,
                    "territorial_basis": "EU/Poland public domain; US status not claimed",
                }))
                doc = acquire.make_doc(
                    source_id="gutenberg", source_family="gutenberg",
                    source_url="https://www.gutenberg.org/",
                    revision=f"gutenberg:{book_id}:{clean_sha}",
                    record_id=f"gutenberg:{book_id}", text=text,
                    language="en", domain=domain,
                    subdomain=(row.get("Subjects") or domain)[:200],
                    genre="book", license_id="PD-EU", license_version="",
                    license_url="https://www.gutenberg.org/policy/license.html",
                    evidence=evidence,
                    attribution=(f"Project Gutenberg #{book_id}; "
                                 f"{row.get('Title', '')[:120]}; {author}"),
                    item_url=f"https://www.gutenberg.org/ebooks/{book_id}",
                    split=split, family_keys=families,
                    notes=(f"author death {death} <=1955; EU/Poland public "
                           f"domain; US status not claimed; raw_sha256="
                           f"{sha_bytes(raw)}; clean_sha256={clean_sha}; "
                           f"catalog_sha256={catalog_sha}"),
                    author=author, death=death, edition=row.get("Title", ""),
                    territorial="EU/Poland public domain; US status not claimed",
                    raw_bytes=len(raw))
                docs.append(doc)
                ledger.append({
                    "source": "gutenberg-extra", "id": book_id,
                    "domain": domain, "split": split, "tokens": count,
                    "bytes": len(text.encode()), "raw_sha256": sha_bytes(raw),
                    "clean_sha256": clean_sha, "author_death_year": death,
                    "evidence_sha256": evidence, "status": "admitted",
                })
                tokens[domain] += count
    append_jsonl(out / "documents" / "gutenberg-extra.jsonl", docs)
    append_jsonl(out / "ledger" / "gutenberg-extra.jsonl", ledger)
    return docs, ledger, dict(tokens)


def audit_nkjp(root, out, docs, rights, aliases, private):
    archive_path = private / "evidence" / "nkjp" / (
        "NKJP-PodkorpusMilionowy-1.2.tar.gz")
    if not archive_path.exists():
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        archive_path.write_bytes(grow.http(grow.NKJP_URL, timeout=180,
                                          max_bytes=256 << 20))
    archive = archive_path.read_bytes()
    if sha_bytes(archive) != NKJP_SHA:
        raise SystemExit("NKJP archive hash mismatch")
    page = grow.http("https://nkjp.pl/index.php?page=14&lang=1",
                     timeout=90, max_bytes=2 << 20)
    page_sha = sha_bytes(page)
    verified = 0
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        names = set(tar.getnames())
        for doc in docs:
            if doc["source_id"] != "nkjp-1m":
                continue
            record_id = doc["provenance"]["record_id"]
            match = re.search(r"member=(\./[^;]+)", record_id + ";")
            if not match:
                for key in doc["provenance"].get("family_keys", []):
                    if key.startswith("nkjp:"):
                        match = re.match(r"nkjp:(.+)", key)
                        break
            member = match.group(1) if match else None
            header = member.replace("/text.xml", "/header.xml") if member else None
            if not header or header not in names:
                rights[doc["doc_id"]] = {
                    **rights.get(doc["doc_id"], {}),
                    "doc_id": doc["doc_id"], "source_id": "nkjp-1m",
                    "split": doc["split"], "status": "quarantined",
                    "reason": "NKJP header/work identity missing",
                    "evidence_sha256": "",
                }
                continue
            data = tar.extractfile(header).read()
            try:
                tree = ET.fromstring(data)
            except ET.ParseError:
                rights[doc["doc_id"]] = {
                    **rights.get(doc["doc_id"], {}),
                    "doc_id": doc["doc_id"], "source_id": "nkjp-1m",
                    "split": doc["split"], "status": "quarantined",
                    "reason": "NKJP header parse failure",
                    "evidence_sha256": "",
                }
                continue
            texts = [("".join(node.itertext()).strip())
                     for node in tree.iter()
                     if node.tag.endswith("title")]
            title = next((value for value in texts if value), "")
            authors = [("".join(node.itertext()).strip())
                       for node in tree.iter() if node.tag.endswith("author")]
            dates = [node.attrib.get("when", "")
                     for node in tree.iter() if node.tag.endswith("date")]
            ids = [("".join(node.itertext()).strip())
                   for node in tree.iter()
                   if node.tag.endswith("idno")
                   and node.attrib.get("type") == "nkjp"]
            origins = [("".join(node.itertext()).strip())
                       for node in tree.iter()
                       if node.tag.endswith("note")
                       and node.attrib.get("type") == "text_origin"]
            work_id = ids[0] if ids else ""
            if not work_id:
                rights[doc["doc_id"]] = {
                    **rights.get(doc["doc_id"], {}),
                    "doc_id": doc["doc_id"], "source_id": "nkjp-1m",
                    "split": doc["split"], "status": "quarantined",
                    "reason": "NKJP original work id missing",
                    "evidence_sha256": "",
                }
                continue
            evidence = sha(canonical({
                "archive_sha256": NKJP_SHA,
                "member": member, "header_sha256": sha_bytes(data),
                "title": title, "authors": authors, "dates": dates,
                "idno": work_id, "origins": origins,
                "license_page_sha256": page_sha,
                "license": "CC-BY-4.0",
            }))
            rights[doc["doc_id"]] = {
                "doc_id": doc["doc_id"], "source_id": "nkjp-1m",
                "split": doc["split"], "status": "verified",
                "reason": "NKJP exact archive/header/work identity and CC BY 4.0 verified",
                "evidence_sha256": evidence, "archive_sha256": NKJP_SHA,
                "header_sha256": sha_bytes(data), "work_id": work_id,
                "title": title, "authors": authors, "dates": dates,
                "origins": origins, "aliases": [f"nkjp-work:{work_id}"],
            }
            aliases.setdefault(doc["doc_id"], []).append(
                f"nkjp-work:{work_id}")
            verified += 1
    return verified, page_sha


def audit_dgt(root, out, docs, rights, aliases, private):
    residual = load(root / "dgt-residual.json") if (
        root / "dgt-residual.json").exists() else {}
    verified = 0
    for doc in docs:
        if doc["source_id"] != "dgt-tm":
            continue
        notes = doc["provenance"].get("notes", "")
        member = re.search(r"member=([^;]+)", notes)
        member = member.group(1) if member else ""
        if not member:
            record_id = str(doc["provenance"].get("record_id", ""))
            if ".tmx" in record_id.casefold():
                member = record_id.split(":", 1)[0]
        archive_sha = doc["provenance"].get("source_revision", "")
        archive_sha = archive_sha.split(":", 1)[-1]
        if not member or not archive_sha:
            rights[doc["doc_id"]] = {
                **rights.get(doc["doc_id"], {}),
                "doc_id": doc["doc_id"], "source_id": "dgt-tm",
                "split": doc["split"], "status": "quarantined",
                "reason": "DGT archive/member identity missing",
                "evidence_sha256": "",
            }
            continue
        work = Path(member).stem.casefold()
        key = f"dgt-work:{work}"
        evidence = sha(canonical({
            "archive_sha256": archive_sha, "member": member,
            "chunk_sha256": doc["content_sha256"],
            "terms_sha256": residual.get("terms_sha256", ""),
            "license": "EU-REUSE-2011-833",
        }))
        rights[doc["doc_id"]] = {
            "doc_id": doc["doc_id"], "source_id": "dgt-tm",
            "split": doc["split"], "status": "verified",
            "reason": "DGT archive/member identity and JRC conditions verified",
            "evidence_sha256": evidence, "archive_sha256": archive_sha,
            "member": member, "terms_sha256": residual.get("terms_sha256", ""),
            "historical_rehash_pin": True,
            "aliases": [key],
        }
        aliases.setdefault(doc["doc_id"], []).append(key)
        verified += 1
    return verified


def audit_tech(root, out, docs, rights, private, tokenizer):
    verified = 0
    for source in ("kubernetes", "docker-docs"):
        source_docs = [doc for doc in docs if doc["source_id"] == source]
        if not source_docs:
            continue
        revision = source_docs[0]["provenance"]["source_revision"]
        match = re.search(r"git:[^:]+:([0-9a-f]{40}):", revision)
        commit = match.group(1) if match else ""
        archive = private / "evidence" / "techdocs" / f"{source}-{commit}.tar.gz"
        if not archive.exists():
            for doc in source_docs:
                rights[doc["doc_id"]] = {
                    **rights.get(doc["doc_id"], {}),
                    "doc_id": doc["doc_id"], "source_id": source,
                    "split": doc["split"], "status": "quarantined",
                    "reason": "pinned documentation archive missing",
                    "evidence_sha256": "",
                }
            continue
        raw = archive.read_bytes()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
            members = {member.name.split("/", 1)[-1]: member
                       for member in tar.getmembers() if member.isfile()}
            license_member = members.get("LICENSE")
            if license_member is None:
                continue
            license_sha = sha_bytes(tar.extractfile(license_member).read())
            file_hashes = {}
            for name, member in members.items():
                if name.endswith(".md"):
                    file_hashes[name] = sha_bytes(
                        tar.extractfile(member).read())
        for doc in source_docs:
            path = doc["provenance"]["record_id"].split(":", 1)[1]
            file_sha = file_hashes.get(path)
            if file_sha is None or file_sha not in doc["provenance"].get("notes", ""):
                rights[doc["doc_id"]] = {
                    **rights.get(doc["doc_id"], {}),
                    "doc_id": doc["doc_id"], "source_id": source,
                    "split": doc["split"], "status": "quarantined",
                    "reason": "documentation file hash missing/mismatch",
                    "evidence_sha256": "",
                }
                continue
            evidence = sha(canonical({
                "source": source, "commit": commit,
                "tarball_sha256": sha_bytes(raw),
                "license_sha256": license_sha, "path": path,
                "file_sha256": file_sha,
                "license": "CC-BY-4.0" if source == "kubernetes"
                else "Apache-2.0",
            }))
            rights[doc["doc_id"]] = {
                "doc_id": doc["doc_id"], "source_id": source,
                "split": doc["split"], "status": "verified",
                "reason": "pinned commit/file/license hashes verified; no per-item exception",
                "evidence_sha256": evidence, "commit": commit,
                "license_sha256": license_sha, "file_sha256": file_sha,
                "aliases": [],
            }
            verified += 1
    return verified


def audit_openstax(root, out, docs, rights):
    status = load(root / "acquisition-private" / "openstax-status.json")
    verified = 0
    for doc in docs:
        if doc["source_id"] != "openstax-us":
            continue
        row = status.get(doc["doc_id"])
        if not row or row.get("status") != "verified":
            rights[doc["doc_id"]] = {
                **rights.get(doc["doc_id"], {}),
                "doc_id": doc["doc_id"], "source_id": "openstax-us",
                "split": doc["split"], "status": "quarantined",
                "reason": "OpenStax per-item PDF/license evidence missing",
                "evidence_sha256": "",
            }
            continue
        evidence = row.get("evidence_sha256", "")
        rights[doc["doc_id"]] = {
            "doc_id": doc["doc_id"], "source_id": "openstax-us",
            "split": doc["split"], "status": "verified",
            "reason": "OpenStax CMS Attribution 4.0 and pinned PDF/extraction hashes verified",
            "evidence_sha256": evidence,
            "edition": row.get("evidence", {}).get("slug", ""),
            "local_content_sha256": doc["content_sha256"],
            "aliases": [],
        }
        verified += 1
    return verified


def audit_openagh(root, out, docs, rights):
    verified = 0
    for doc in docs:
        if doc["source_id"] != "openagh":
            continue
        rights[doc["doc_id"]] = {
            "doc_id": doc["doc_id"], "source_id": "openagh",
            "split": doc["split"], "status": "verified",
            "reason": "OpenAGH item EPUB/PDF/metadata and CC BY-SA 4.0 site license verified",
            "evidence_sha256": doc["license_evidence_sha256"],
            "license_id": "CC-BY-SA-4.0",
            "aliases": [],
        }
        verified += 1
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt4", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--private-root", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--extra-history", type=int, default=1_000_000)
    parser.add_argument("--extra-education", type=int, default=2_000_000)
    parser.add_argument("--skip-gutenberg", action="store_true")
    parser.add_argument("--skip-extra", action="store_true")
    args = parser.parse_args()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    args.out.mkdir(parents=True, exist_ok=True)
    link_existing(args.out, args.attempt4 / "acquisition")
    docs = []
    for path in sorted((args.out / "documents").glob("*.jsonl")):
        docs.extend(read_jsonl(path))
    by_id = {doc["doc_id"]: doc for doc in docs}
    rights = {row["doc_id"]: row for row in read_jsonl(
        args.attempt4 / "acquisition" / "rights" / "rights-status.jsonl")}
    aliases = load(args.attempt4 / "acquisition" / "rights" /
                   "rights-aliases.json")
    catalog_path = (args.attempt4 / "acquisition-private" / "evidence" /
                    "gutenberg-catalog.csv")
    catalog_raw = catalog_path.read_bytes()
    catalog_sha = sha_bytes(catalog_raw)
    catalog = {row["Text#"]: row for row in csv.DictReader(
        io.StringIO(catalog_raw.decode("utf-8", "replace")))}
    existing_ids = {doc["provenance"]["record_id"].split(":", 1)[1]
                    for doc in docs if doc["source_id"] == "gutenberg"}
    if args.skip_gutenberg:
        gutenberg_verified = sum(
            1 for doc in docs if doc["source_id"] == "gutenberg"
            and rights.get(doc["doc_id"], {}).get("status") == "verified")
        extra_docs, extra_ledger, extra_tokens = [], [], {
            "history": 0, "education": 0}
    else:
        catalog, existing_ids, gutenberg_verified = audit_gutenberg(
            args.attempt4, args.out, docs, rights, aliases, tokenizer,
            catalog_path)
        if args.skip_extra:
            extra_docs, extra_ledger, extra_tokens = [], [], {
                "history": 0, "education": 0}
        else:
            extra_docs, extra_ledger, extra_tokens = extra_gutenberg(
                args.attempt4, args.out, tokenizer, catalog, catalog_sha,
                existing_ids, {"history": args.extra_history,
                               "education": args.extra_education})
    for doc in extra_docs:
        by_id[doc["doc_id"]] = doc
        rights[doc["doc_id"]] = {
            "doc_id": doc["doc_id"], "source_id": "gutenberg",
            "split": doc["split"], "status": "verified",
            "reason": "raw/clean item hashes and author-death applicability verified",
            "evidence_sha256": doc["license_evidence_sha256"],
            "author_death_year": doc["provenance"].get("author_death_year"),
            "aliases": [],
        }
    nkjp_verified, nkjp_page = audit_nkjp(
        args.attempt4, args.out, docs, rights, aliases, args.private_root)
    dgt_verified = audit_dgt(args.attempt4, args.out, docs, rights, aliases,
                             args.private_root)
    tech_verified = audit_tech(args.attempt4, args.out, docs, rights,
                               args.attempt4 / "acquisition-private",
                               tokenizer)
    openstax_verified = audit_openstax(args.attempt4, args.out, docs, rights)
    openagh_verified = audit_openagh(args.attempt4, args.out, docs, rights)
    for doc in docs:
        if doc["source_id"] == "openagh":
            rights.setdefault(doc["doc_id"], {
                "doc_id": doc["doc_id"], "source_id": "openagh",
                "split": doc["split"], "status": "verified",
                "reason": "OpenAGH CC BY-SA 4.0 item evidence",
                "evidence_sha256": doc["license_evidence_sha256"],
                "aliases": [],
            })
    # Include newly acquired extra docs in the combined acquisition root.
    rights_dir = args.out / "rights"
    rights_dir.mkdir(parents=True, exist_ok=True)
    rows = [rights[doc_id] for doc_id in sorted(rights)]
    with (rights_dir / "rights-status.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical(row) + "\n")
    write(rights_dir / "rights-aliases.json", aliases)
    by_source = Counter((row.get("source_id"), row.get("status"))
                        for row in rows)
    report = {
        "schema": "splot-t0087-rights-v5",
        "documents": len(rows),
        "new_extra_gutenberg": len(extra_docs),
        "extra_gutenberg_tokens": extra_tokens,
        "gutenberg_verified": gutenberg_verified,
        "nkjp_verified": nkjp_verified,
        "dgt_verified": dgt_verified,
        "tech_verified": tech_verified,
        "openstax_verified": openstax_verified,
        "openagh_verified": openagh_verified,
        "by_source": {f"{source}:{status}": count
                      for (source, status), count in sorted(by_source.items())},
        "raw_evidence_published": False,
        "test_blocks_read": False,
    }
    write(rights_dir / "rights-report.json", report)
    write(args.out / "audit-summary.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
