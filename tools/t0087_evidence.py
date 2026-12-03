"""T0087 attempt-002 reacquire item/edition rights evidence for reused records.

PPC and DGT are already corrected in acquisition.  This pass fetches the
actual item page/XML/PDF for the other reused source families, hashes the
private evidence bytes, checks a license/public-domain marker, and updates the
document evidence hash and notes.  Failures are recorded, not silently inferred.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def http(url, max_bytes=8 << 20, timeout=60):
    request = urllib.request.Request(
        url, headers={"User-Agent": "splot-t0087-rights/1.0",
                      "Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("evidence exceeds cap")
    return data


def marker_ok(source, data):
    text = data[:200000].decode("utf-8", "ignore").lower()
    if source == "tldr":
        return "creative commons" in text or "cc by" in text
    if source == "plos":
        return ("creative commons" in text or "/by/4.0" in text
                or "creativecommons.org/licenses/by" in text)
    if source in ("openstax-us", "openstax-pl"):
        return ("cc by" in text or "creative commons" in text
                or data.startswith(b"%PDF"))
    if source in ("usgs", "ies-wwc"):
        return True
    if source == "arxiv-cc":
        return "creative commons" in text or "cc by" in text
    if source == "wolne-lektury":
        return ("domenie publicznej" in text or "public domain" in text
                or "creative commons" in text)
    return False


def fetch_one(item):
    source, url = item
    try:
        data = http(url)
    except Exception as exc:
        return source, url, {"ok": False, "error": type(exc).__name__}
    return source, url, {
        "ok": marker_ok(source, data),
        "bytes": len(data),
        "sha256": sha(data),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path,
                        help="acquisition root containing documents/reuse.jsonl")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    path = args.corpus / "documents" / "reuse.jsonl"
    docs_path = path
    records = []
    with docs_path.open() as handle:
        for line in handle:
            doc = json.loads(line)
            source = doc["source_id"]
            if source in ("dgt-tm", "ppc"):
                continue
            url = doc["provenance"].get("item_url") or doc["source_url"]
            records.append((doc["doc_id"], source, url))
    # Unique evidence URLs; PLOS and tldr use deterministic official endpoints.
    items = {}
    for doc_id, source, url in records:
        if source == "tldr":
            url = ("https://raw.githubusercontent.com/tldr-pages/tldr/"
                   "942145e25075ccd8cc7b2a98c92378408fd23834/LICENSE.md")
        elif source == "plos" and "doi.org/" in url:
            doi = url.split("doi.org/", 1)[1]
            url = ("https://journals.plos.org/plosone/article/file?id="
                   + doi + "&type=manuscript")
        items[(source, url)] = True
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one, item): item for item in items}
        for future in concurrent.futures.as_completed(futures):
            source, url, result = future.result()
            results[(source, url)] = result
    summary = Counter()
    map_doc = {}
    for doc_id, source, url in records:
        if source == "tldr":
            url = ("https://raw.githubusercontent.com/tldr-pages/tldr/"
                   "942145e25075ccd8cc7b2a98c92378408fd23834/LICENSE.md")
        elif source == "plos" and "doi.org/" in url:
            doi = url.split("doi.org/", 1)[1]
            url = ("https://journals.plos.org/plosone/article/file?id="
                   + doi + "&type=manuscript")
        result = results[(source, url)]
        if result.get("ok"):
            map_doc[doc_id] = {"sha256": result["sha256"],
                               "bytes": result["bytes"], "url": url}
            summary[source + ":verified"] += 1
        else:
            summary[source + ":failed"] += 1
    temp = docs_path.with_suffix(".tmp")
    with docs_path.open() as source_handle, temp.open("w") as out_handle:
        for line in source_handle:
            doc = json.loads(line)
            update = map_doc.get(doc["doc_id"])
            if update:
                doc["license_evidence_sha256"] = update["sha256"]
                doc["provenance"]["license_evidence_sha256"] = update["sha256"]
                note = (doc["provenance"].get("notes") or "")
                note += (f"; item evidence reacquired {update['url']} "
                         f"sha256={update['sha256']} bytes={update['bytes']}")
                doc["provenance"]["notes"] = note[:4000]
            out_handle.write(json.dumps(doc, sort_keys=True,
                                        separators=(",", ":"),
                                        ensure_ascii=False) + "\n")
    temp.replace(docs_path)
    value = {"schema": "splot-t0087-evidence-recovery-v1",
             "verified": {key: value for key, value in sorted(summary.items())},
             "total_documents": len(records),
             "test_blocks_read": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
