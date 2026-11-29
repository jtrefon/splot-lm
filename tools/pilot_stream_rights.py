"""Bounded item-specific rights-page archiver for the frozen T0036 corpus.

Only official HTTPS Standard Ebooks/Wolne Lektury item pages are requested. No
corpus text, part files or edition downloads are performed. Pages are stored in
private scratch; only hashes, byte counts, URLs and short rights statements are
published in evidence.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

SCHEMA = "splot-pilot-stream-rights-v1"
ALLOWED_HOSTS = {"standardebooks.org", "wolnelektury.pl"}
MAX_RESPONSE_BYTES = 128 * 1024
MAX_COMBINED_BYTES = 3 * 1024 * 1024
MAX_PRIVATE_BYTES = 128 * 1024 * 1024
MAX_ITEMS = 16
MAX_REFERENCES = 8
TIMEOUT = 45
KEYWORDS = ("public domain", "public-domain", "cc0", "creative commons",
            "domen", "licenc", "prawa autorskie", "copyright")


class RightsError(ValueError):
    pass


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise RightsError("rights URL must be official HTTPS host")
    if parsed.username or parsed.password:
        raise RightsError("rights URL must not contain credentials")


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def page_text(data: bytes) -> tuple[str, str]:
    try:
        html = data.decode("utf-8", errors="replace")
    except UnicodeDecodeError:
        html = data.decode("latin-1", errors="replace")
    title = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    title_text = re.sub(r"\s+", " ", title.group(1)).strip() if title else ""
    parser = _Text()
    parser.feed(html)
    text = re.sub(r"\s+", " ", " ".join(parser.parts)).strip()
    return title_text, text


def rights_snippets(text: str, limit: int = 900) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    selected = []
    for sentence in sentences:
        lower = sentence.casefold()
        if any(keyword in lower for keyword in KEYWORDS):
            cleaned = sentence.strip()
            if cleaned and cleaned not in selected:
                selected.append(cleaned)
    blob = " ".join(selected)
    if len(blob) > limit:
        blob = blob[:limit].rsplit(" ", 1)[0] + " ..."
    return [blob] if blob else []


def identification(text: str, registry: dict) -> dict:
    lower = text.casefold()
    translator = None
    editor = None
    for pattern, key in (
            (r"translated by ([^.;]{1,120})", "translator"),
            (r"edited by ([^.;]{1,120})", "editor"),
            (r"tłumaczenie[:\s]+([^.;]{1,120})", "translator"),
            (r"opracowanie[:\s]+([^.;]{1,120})", "editor")):
        match = re.search(pattern, lower)
        if match:
            value = match.group(1).strip()
            if key == "translator":
                translator = value
            else:
                editor = value
    return {"title": registry["title"], "author": registry["author"],
            "translator": translator, "editor": editor,
            "edition_url": registry["source_url"]}


def classify(registry: dict, text: str) -> dict:
    lower = text.casefold()
    if registry["language"] == "en":
        statement = ("public domain" in lower or "public-domain" in lower or "cc0" in lower) \
            and ("copyright" in lower or "cc0" in lower)
        scope = "Standard Ebooks production and underlying text rights statement"
        territory = "US/EU public-domain assessment only; not a legal opinion"
        paratext = "editorial matter, illustrations and endnotes are separately identified/excluded"
    else:
        statement = any(re.search(pattern, lower) for pattern in (
            r"(tekst|utwór|utwor|dzieło|dzielo|powieść|powiesc)[^.]{0,180}(domenie publicznej|domena publiczna)",
            r"(domena publiczna)[^.]{0,180}(tekst|utwór|utwor|dzieło|dzielo|powieść|powiesc)",
            r"licencj[a-ząćęłńóśźż]*[^.]{0,140}(cc by|cc0|domena publiczna)",
        ))
        scope = "Wolne Lektury underlying text and separately licensed annotation statement"
        territory = "EU/Polish/US public-domain assessment only; not a legal opinion"
        paratext = "annotations/motifs are separately licensed and excluded from text selection"
    return {"statement_found": statement, "scope": scope,
            "territory": territory, "paratext": paratext}


def fetch_page(url: str, *, timeout: int = TIMEOUT) -> dict:
    validate_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": "splot-t0040/1.0"})
    started = _utc()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(MAX_RESPONSE_BYTES + 1)
        final_url = response.geturl()
        status = getattr(response, "status", None)
    return {"requested_url": url, "final_url": final_url, "status": status,
            "retrieved_at_utc": started, "bytes": len(data),
            "oversize": len(data) > MAX_RESPONSE_BYTES,
            "data": data if len(data) <= MAX_RESPONSE_BYTES else None}


def archive_item(registry: dict, private_root, *, timeout: int = TIMEOUT) -> dict:
    root = Path(private_root)
    pages = root / "rights" / "pages"
    meta_dir = root / "rights" / "items"
    pages.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    existing = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    if existing > MAX_PRIVATE_BYTES:
        raise RightsError("private total already exceeds cap")
    result = fetch_page(registry["rights_evidence_url"], timeout=timeout)
    record = {
        "schema": SCHEMA, "candidate_id": registry["candidate_id"],
        "family_id": registry["family_id"], "language": registry["language"],
        "split": registry["split"], "provider": registry["provider"],
        "requested_url": result["requested_url"], "final_url": result["final_url"],
        "http_status": result["status"], "retrieved_at_utc": result["retrieved_at_utc"],
        "response_bytes": result["bytes"], "response_sha256": None,
        "oversize": result["oversize"], "rights_status": "blocked",
        "reason": None, "title": registry["title"], "author": registry["author"],
        "identification": identification("", registry),
        "statement": [], "scope": None, "territory": None, "paratext": None,
        "page_path": None,
    }
    if result["oversize"] or result["data"] is None:
        record["reason"] = "response exceeds 128 KiB cap; no statement archived"
        (meta_dir / f"{registry['candidate_id']}.json").write_text(
            json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8")
        return record
    data = result["data"]
    record["response_sha256"] = _sha(data)
    if existing + len(data) > MAX_PRIVATE_BYTES:
        record["reason"] = "private total cap would be exceeded"
        return record
    page_path = pages / f"{registry['candidate_id']}.html"
    page_path.write_bytes(data)
    record["page_path"] = str(page_path.relative_to(root))
    title, text = page_text(data)
    record["page_title"] = title
    record["identification"] = identification(text, registry)
    snippets = rights_snippets(text)
    record.update(classify(registry, text))
    record["statement"] = snippets
    if record["statement_found"] and snippets:
        record["rights_status"] = "archived"
        record["reason"] = "current official item-page statement archived"
    else:
        record["reason"] = "no unambiguous item-specific statement found"
    (meta_dir / f"{registry['candidate_id']}.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return record


def archive_reference(registry: dict, url: str, private_root, *,
                      timeout: int = TIMEOUT, label: str = "reference") -> dict:
    """Archive one official rights/edition reference page (bounded request)."""
    validate_url(url)
    root = Path(private_root)
    pages = root / "rights" / "references"
    meta_dir = root / "rights" / "reference-meta"
    pages.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    result = fetch_page(url, timeout=timeout)
    record = {
        "schema": f"{SCHEMA}-reference-v1", "candidate_id": registry["candidate_id"],
        "label": label, "requested_url": url, "final_url": result["final_url"],
        "http_status": result["status"], "retrieved_at_utc": result["retrieved_at_utc"],
        "response_bytes": result["bytes"], "response_sha256": None,
        "oversize": result["oversize"], "rights_status": "blocked",
        "reason": None, "page_title": None, "statement": [],
        "statement_found": False, "scope": None, "territory": None,
        "paratext": None, "page_path": None,
    }
    if result["oversize"] or result["data"] is None:
        record["reason"] = "reference response exceeds 128 KiB cap"
    else:
        data = result["data"]
        record["response_sha256"] = _sha(data)
        page_path = pages / f"{registry['candidate_id']}-{label}.html"
        page_path.write_bytes(data)
        record["page_path"] = str(page_path.relative_to(root))
        title, text = page_text(data)
        record["page_title"] = title
        record["statement"] = rights_snippets(text)
        record.update(classify(registry, text))
        if record["statement_found"] and record["statement"]:
            record["rights_status"] = "archived"
            record["reason"] = "official reference statement archived"
        else:
            record["reason"] = "no unambiguous statement on reference page"
    (meta_dir / f"{registry['candidate_id']}-{label}.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return record


def archive_all(registry_path, private_root, *, timeout: int = TIMEOUT) -> dict:
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    if len(registry["sources"]) > MAX_ITEMS:
        raise RightsError("registry exceeds item request cap")
    results = []
    combined = 0
    for item in registry["sources"]:
        record = archive_item(item, private_root, timeout=timeout)
        combined += record["response_bytes"] if not record["oversize"] else MAX_RESPONSE_BYTES + 1
        if combined > MAX_COMBINED_BYTES:
            raise RightsError("combined response cap exceeded")
        results.append(record)
    summary = {
        "schema": f"{SCHEMA}-summary-v1",
        "items_requested": len(results),
        "references_requested": 0,
        "combined_response_bytes": combined,
        "combined_cap_bytes": MAX_COMBINED_BYTES,
        "private_total_bytes": sum(path.stat().st_size for path in Path(private_root).rglob("*") if path.is_file()),
        "private_cap_bytes": MAX_PRIVATE_BYTES,
        "archived": sum(1 for item in results if item["rights_status"] == "archived"),
        "blocked": sum(1 for item in results if item["rights_status"] != "archived"),
        "items": results,
    }
    return summary


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    archive = sub.add_parser("archive-item-rights")
    archive.add_argument("--registry", required=True)
    archive.add_argument("--private-root", required=True)
    archive.add_argument("--timeout", type=int, default=TIMEOUT)
    args = parser.parse_args(argv)
    if args.command == "archive-item-rights":
        print(json.dumps(archive_all(args.registry, args.private_root,
                                    timeout=args.timeout),
                         indent=2, sort_keys=True, ensure_ascii=False))
    else:
        raise SystemExit("unknown command")


if __name__ == "__main__":
    main(sys.argv[1:])
