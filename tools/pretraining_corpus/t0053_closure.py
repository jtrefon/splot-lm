"""T0053 provenance closure: per-item author/edition/licence evidence.

The T0051 review found that a project-level rights page or a listing hash was
not item-level evidence.  This module re-fetches the missing per-item records
(WL author and book metadata, OpenStax US book licence fields, DGT decision,
PLOS policy, pinned repository licences, US Government policy pages), stores
sanitized hashes and verifies the fields required by T0053.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import t0051_sources as net

YEAR = 2026
WL_HOSTS = {"wolnelektury.pl"}
OS_HOSTS = {"openstax.org"}
DGT_HOSTS = {"eur-lex.europa.eu"}
PLOS_HOSTS = {"journals.plos.org"}
GITHUB_HOSTS = {"raw.githubusercontent.com"}
GOV_HOSTS = {"www.usgs.gov", "www.nasa.gov", "ies.ed.gov"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _death_year(description: str) -> int | None:
    for pattern in (r"Zm\.</dt><dd>[^<]*?(\d{4})",
                    r"(?i)zmar[^\d]{0,80}(\d{4})",
                    r"(?i)zm\.\s*[^\d]{0,40}(\d{4})"):
        match = re.search(pattern, description)
        if match:
            return int(match.group(1))
    return None


def verify_fields(records: list[dict]) -> dict:
    required = ("source_id", "source_revision", "record_id", "item_sha256",
                "license_id", "license_evidence_sha256", "attribution",
                "license_basis", "territorial_basis", "language", "domain",
                "group_id", "component_id", "split")
    missing = defaultdict(Counter)
    for record in records:
        prov = record.get("provenance", {})
        for field in required:
            value = record.get(field) if field in record else prov.get(field)
            if value in (None, "", [], {}):
                missing[record["source_id"]][field] += 1
        if prov.get("license_id") == "PD" and not isinstance(prov.get("author_death_year"), int):
            missing[record["source_id"]]["author_death_year"] += 1
        if prov.get("license_id") in ("CC-BY-4.0", "CC-BY-3.0", "CC0-1.0"):
            if not str(prov.get("license_url", "")).startswith("https://creativecommons.org/"):
                missing[record["source_id"]]["cc_license_url"] += 1
    return {"documents": len(records),
            "missing": {source: dict(counts) for source, counts in sorted(missing.items())},
            "status": "passed" if not missing else "blocked"}


def close(records: list[dict], out_dir: Path, *, timeout: int = 60,
          ppc_rights_page: Path | None = None) -> dict:
    """Fetch and hash the evidence that T0051 left at project/listing level."""
    out_dir.mkdir(parents=True, exist_ok=True)
    client = net.HttpClient(timeout=timeout)
    report: dict = {"schema": "splot-T0053-closure-v1",
                    "field_verification": verify_fields(records),
                    "sources": {}, "errors": []}
    by_source = defaultdict(list)
    for record in records:
        by_source[record["source_id"]].append(record)

    # Wolne Lektury: individual author death record and book edition metadata.
    if "wolne-lektury" in by_source:
        authors, books = {}, {}
        rows = by_source["wolne-lektury"]
        for record in rows:
            prov = record["provenance"]
            slug = prov["record_id"].split("#")[0]
            author_slug = record["group_id"].rsplit(":", 1)[-1]
            if author_slug not in authors:
                try:
                    found = client.fetch(
                        f"https://wolnelektury.pl/api/authors/{author_slug}/",
                        max_bytes=2 << 20, allowed_hosts=WL_HOSTS,
                        content_types=("application/json",))
                    info = json.loads(found.data)
                    death = _death_year(info.get("description") or "")
                    authors[author_slug] = {
                        "sha256": sha(found.data), "name": info.get("name"),
                        "death_year": death,
                        "matches_item": death == prov.get("author_death_year"),
                    }
                except Exception as exc:
                    report["errors"].append({"source": "wolne-lektury",
                                             "record": author_slug,
                                             "error": f"{type(exc).__name__}: {exc}"})
            if slug not in books:
                try:
                    found = client.fetch(
                        f"https://wolnelektury.pl/api/books/{slug}/",
                        max_bytes=2 << 20, allowed_hosts=WL_HOSTS,
                        content_types=("application/json",))
                    detail = json.loads(found.data)
                    books[slug] = {
                        "sha256": sha(found.data),
                        "title": detail.get("title"),
                        "translators": [t.get("name") for t in (detail.get("translators") or [])],
                        "authors": [a.get("name") for a in (detail.get("authors") or [])],
                        "epub": detail.get("epub"),
                    }
                except Exception as exc:
                    report["errors"].append({"source": "wolne-lektury",
                                             "record": slug,
                                             "error": f"{type(exc).__name__}: {exc}"})
        (out_dir / "wl-authors.json").write_text(
            json.dumps(authors, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        (out_dir / "wl-books.json").write_text(
            json.dumps(books, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        report["sources"]["wolne-lektury"] = {
            "authors": len(authors), "books": len(books),
            "author_death_mismatches": [k for k, v in authors.items() if not v["matches_item"]],
            "translations_present": [k for k, v in books.items() if v["translators"]],
            "authors_sha256": sha((out_dir / "wl-authors.json").read_bytes()),
            "books_sha256": sha((out_dir / "wl-books.json").read_bytes()),
            "territorial_basis": "author death + life+70; editorial annotations excluded",
        }

    # OpenStax US: per-book licence fields, not just the listing hash.
    if "openstax-us" in by_source:
        try:
            found = client.fetch(
                "https://openstax.org/apps/cms/api/v2/pages/?type=books.Book"
                "&fields=title,slug,license_name,license_version,license_url,pdf_url,book_state"
                "&limit=200", max_bytes=8 << 20, allowed_hosts=OS_HOSTS,
                content_types=("application/json", "text/html"))
            payload = json.loads(found.data)
            books = {}
            for book in payload.get("items", []):
                slug = (book.get("meta") or {}).get("slug")
                if slug in ("physics", "statistics"):
                    books[slug] = {
                        "title": book.get("title"),
                        "license_name": book.get("license_name"),
                        "license_version": book.get("license_version"),
                        "license_url": book.get("license_url"),
                        "pdf_url": book.get("pdf_url"),
                    }
            (out_dir / "os-us-books.json").write_text(
                json.dumps(books, indent=2, sort_keys=True) + "\n")
            report["sources"]["openstax-us"] = {
                "books": books, "listing_sha256": sha(found.data),
                "books_sha256": sha((out_dir / "os-us-books.json").read_bytes()),
                "all_cc_by": all(v["license_name"] == "Creative Commons Attribution License"
                                 and v["license_version"] == "4.0"
                                 for v in books.values()),
            }
        except Exception as exc:
            report["errors"].append({"source": "openstax-us", "record": "cms",
                                     "error": f"{type(exc).__name__}: {exc}"})

    # Policy/decision/repository licence archives.
    targets = {
        "dgt-tm": ("https://joint-research-centre.ec.europa.eu/language-technology-resources/dgt-translation-memory_en",
                   {"joint-research-centre.ec.europa.eu"}, "reuse-notice"),
        "plos": ("https://journals.plos.org/plosone/s/licenses-and-copyright",
                 PLOS_HOSTS, "policy"),
        "usgs": ("https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits",
                 {"www.usgs.gov"}, "policy"),
        "nasa-ntrs": ("https://www.nasa.gov/nasa-brand-center/images-and-media/",
                      {"www.nasa.gov"}, "policy"),
        "ies-wwc": ("https://ies.ed.gov/ncee/wwc/", {"ies.ed.gov"}, "policy"),
    }
    for source, (url, hosts, kind) in targets.items():
        if source not in by_source:
            continue
        try:
            found = client.fetch(url, max_bytes=2 << 20, allowed_hosts=hosts)
            if not found.data:
                raise ValueError("empty evidence response")
            key = f"{source}-{kind}-sha256"
            (out_dir / f"{source}-{kind}.html").write_bytes(found.data)
            report["sources"][source] = {
                "kind": kind, "url": found.final_url, "sha256": sha(found.data),
                "bytes": len(found.data),
                **({"decision": "Commission Decision 2011/833/EU; JRC DGT-TM reuse notice"}
                   if source == "dgt-tm" else {}),
            }
        except Exception as exc:
            report["errors"].append({"source": source, "record": kind,
                                     "error": f"{type(exc).__name__}: {exc}"})

    # Pinned repository licences.
    for source, repo, filename in (("cpython-docs", "python/cpython", "LICENSE"),
                                   ("tldr", "tldr-pages/tldr", "LICENSE.md")):
        if source not in by_source:
            continue
        revision = by_source[source][0]["provenance"]["source_revision"]
        commit = revision.split(":", 1)[1]
        try:
            found = client.fetch(
                f"https://raw.githubusercontent.com/{repo}/{commit}/{filename}",
                max_bytes=2 << 20, allowed_hosts=GITHUB_HOSTS,
                content_types=("text/plain", "application/octet-stream"))
            report["sources"][source] = {
                "kind": "repository-licence", "commit": commit,
                "sha256": sha(found.data), "bytes": len(found.data),
            }
        except Exception as exc:
            report["errors"].append({"source": source, "record": "licence",
                                     "error": f"{type(exc).__name__}: {exc}"})

    # PPC rights page supplied by the operator; never a committed path.
    if "ppc" in by_source:
        rights = Path(ppc_rights_page) if ppc_rights_page else None
        if rights is not None and rights.is_file():
            report["sources"]["ppc"] = {
                "kind": "provider-rights", "sha256": sha(rights.read_bytes()),
                "bytes": rights.stat().st_size,
            }
        else:
            report["errors"].append({"source": "ppc", "record": "rights-page",
                                     "error": "preserved T0046 rights page missing"})

    report["status"] = ("passed" if not report["errors"]
                        and report["field_verification"]["status"] == "passed"
                        else "blocked")
    (out_dir / "closure.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return report
