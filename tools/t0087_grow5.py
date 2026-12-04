"""T0087 attempt-005 targeted Polish STEM acquisition: Open AGH e-handbooks.

The official Open AGH catalogue exposes 83 handbooks with item metadata,
downloadable EPUBs and a CC BY-SA 4.0 license.  Raw EPUBs and metadata remain
private; only counts, hashes and source identities are published.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0087_acquire as acquire
import t0087_grow4 as grow

BASE = "https://epodreczniki.open.agh.edu.pl"
SITE = "https://open.agh.edu.pl/"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
UA = "splot-t0087-openagh/1.0"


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


def sha(data):
    return hashlib.sha256(data).hexdigest()


def http_json(url, timeout=90):
    return json.loads(grow.http(url, timeout=timeout, max_bytes=16 << 20))


def category_domain(name):
    value = (name or "").casefold()
    if "matemat" in value:
        return "math"
    if "chem" in value:
        return "physical_science"
    if "fizyk" in value:
        return "physical_science"
    if "geolog" in value or "geodez" in value:
        return "geography"
    if "informat" in value:
        return "systems"
    if "fotowolt" in value:
        return "engineering"
    if "społecz" in value:
        return "social_science"
    return "general"


def pdf_text(data):
    import fitz
    document = fitz.open(stream=data, filetype="pdf")
    try:
        return acquire.clean_text("\n\n".join(page.get_text("text")
                                                for page in document))
    finally:
        document.close()


def epub_text(data):
    """Extract readable XHTML text in OPF spine order, with a safe fallback."""
    from bs4 import BeautifulSoup
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        opf_names = [name for name in names if name.lower().endswith(".opf")]
        order = []
        if opf_names:
            try:
                opf = ET.fromstring(archive.read(opf_names[0]))
                base = opf_names[0].rsplit("/", 1)[0] if "/" in opf_names[0] else ""
                manifest = {}
                for item in opf.iter():
                    if item.tag.endswith("item"):
                        manifest[item.attrib.get("id")] = item.attrib.get("href", "")
                for item in opf.iter():
                    if item.tag.endswith("itemref"):
                        href = manifest.get(item.attrib.get("idref"))
                        if href:
                            order.append((base + "/" + href) if base else href)
            except Exception:
                order = []
        if not order:
            order = sorted(name for name in names
                           if name.lower().endswith((".xhtml", ".html", ".htm")))
        texts = []
        for name in order:
            if name not in names:
                continue
            try:
                soup = BeautifulSoup(archive.read(name), "html.parser")
            except Exception:
                continue
            for tag in soup(["script", "style", "nav", "svg"]):
                tag.decompose()
            text = soup.get_text("\n")
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                texts.append(text)
    return acquire.clean_text("\n\n".join(texts))


def fetch_handbook(handbook):
    handbook_id = handbook["id"]
    metadata = http_json(f"{BASE}/rest/handbooks/{handbook_id}/metadata")
    try:
        data = grow.http(f"{BASE}/rpc/download/handbooks/{handbook_id}/epub",
                         timeout=180, max_bytes=128 << 20)
        return handbook, metadata, data, "epub"
    except Exception:
        data = grow.http(f"{BASE}/rpc/download/handbooks/{handbook_id}/pdf",
                         timeout=240, max_bytes=256 << 20)
        return handbook, metadata, data, "pdf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--private-root", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-books", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    private = args.private_root
    private.mkdir(parents=True, exist_ok=True)
    license_page = grow.http(SITE, timeout=90, max_bytes=8 << 20)
    license_sha = sha(license_page)
    categories = {row["id"]: row["name"] for row in
                  http_json(f"{BASE}/rest/categories")}
    handbooks = http_json(f"{BASE}/rest/handbooks")
    handbooks.sort(key=lambda row: row["id"])
    existing_ids = set()
    existing_path = args.out / "documents" / "openagh.jsonl"
    if args.resume and existing_path.exists():
        for line in existing_path.open():
            doc = json.loads(line)
            existing_ids.add(doc["provenance"]["record_id"])
        handbooks = [row for row in handbooks
                     if f"openagh:{row['id']}" not in existing_ids]
    if args.max_books:
        handbooks = handbooks[:args.max_books]
    docs = []
    ledger = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch_handbook, row) for row in handbooks]
        for future in futures:
            try:
                handbook, metadata, data, item_format = future.result()
            except Exception as exc:
                ledger.append({"source": "openagh", "status": "excluded",
                               "reason": f"{type(exc).__name__}: {exc}"})
                continue
            handbook_id = handbook["id"]
            category = categories.get(
                handbook["_embedded"]["metadata"]["_embedded"]["category"]["id"],
                "unknown")
            text = epub_text(data) if item_format == "epub" else pdf_text(data)
            if len(text) < 2000:
                ledger.append({"source": "openagh", "id": handbook_id,
                               "status": "excluded", "reason": "short text"})
                continue
            count = len(tokenizer.encode(text, add_special_tokens=False).ids)
            if count < 300:
                ledger.append({"source": "openagh", "id": handbook_id,
                               "status": "excluded", "reason": "short tokens"})
                continue
            domain = category_domain(category)
            metadata_sha = sha(canonical(metadata).encode())
            item_bytes_sha = sha(data)
            item_sha = sha(text.encode())
            revision = f"openagh:{handbook_id}:{item_bytes_sha}"
            family_key = f"openagh:{handbook_id}"
            split = ("validation" if int(sha(family_key.encode())[:8], 16) % 100 < 3
                     else "train")
            title = handbook["title"]
            affiliation = metadata.get("affiliation") or metadata.get("publisher") or ""
            evidence = sha(canonical({
                "site": SITE,
                "site_sha256": license_sha,
                "license": LICENSE,
                "metadata_sha256": metadata_sha,
                "item_sha256": item_bytes_sha,
                "item_format": item_format,
            }).encode())
            doc = acquire.make_doc(
                source_id="openagh", source_family="openagh",
                source_url=SITE, revision=revision,
                record_id=f"openagh:{handbook_id}", text=text,
                language="pl", domain=domain, subdomain=category,
                genre="textbook", license_id="CC-BY-SA-4.0",
                license_version="4.0", license_url=LICENSE,
                evidence=evidence,
                attribution=(f"Open AGH e-Podręczniki; {title}; "
                             f"{affiliation}; CC BY-SA 4.0"),
                item_url=f"{BASE}/handbook/{handbook_id}",
                split=split, family_keys=[family_key],
                notes=(f"Open AGH catalogue item {handbook_id}; "
                       f"category={category}; metadata_sha256={metadata_sha}; "
                       f"item_format={item_format}; item_sha256={item_bytes_sha}; "
                       f"text_sha256={item_sha}; site_license_sha256={license_sha}"),
                author=affiliation, death=None, edition=title,
                territorial="CC BY-SA 4.0 worldwide",
                raw_bytes=len(data))
            docs.append(doc)
            ledger.append({
                "source": "openagh", "id": handbook_id, "title": title,
                "category": category, "domain": domain, "split": split,
                "tokens": count, "bytes": len(text.encode()),
                "item_format": item_format, "item_bytes": len(data),
                "item_sha256": item_bytes_sha,
                "metadata_sha256": metadata_sha, "text_sha256": item_sha,
                "revision": revision, "status": "admitted",
            })
    grow.append_jsonl(args.out / "documents" / "openagh.jsonl", docs)
    grow.append_jsonl(args.out / "ledger" / "openagh.jsonl", ledger)
    all_docs = []
    if existing_path.exists():
        for line in existing_path.open():
            all_docs.append(json.loads(line))
    all_tokens = sum(len(tokenizer.encode(doc["text"],
                                          add_special_tokens=False).ids)
                     for doc in all_docs)
    summary = {
        "schema": "splot-t0087-openagh-v1",
        "items": len(all_docs),
        "new_items": len(docs),
        "tokens": all_tokens,
        "bytes": sum(len(doc["text"].encode()) for doc in all_docs),
        "item_bytes": sum(int(doc["provenance"].get("raw_bytes") or 0)
                          for doc in all_docs),
        "formats": dict(Counter(row.get("item_format", "excluded")
                                for row in ledger)),
        "by_category": dict(Counter(doc["subdomain"] for doc in all_docs)),
        "by_domain": dict(Counter(doc["domain"] for doc in all_docs)),
        "license_id": "CC-BY-SA-4.0",
        "license_url": LICENSE,
        "site_license_sha256": license_sha,
        "raw_text_published": False,
    }
    write(args.out / "openagh-summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
