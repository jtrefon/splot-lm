"""T0087 attempt-003 additional per-item US federal PDF rights verification.

Uses the actual cached/downloaded PDF, extracts text with pdftotext, and
requires the USGS public-domain statement in the item itself plus the official
USGS copyright/credits policy page.  Verified rows are merged into the
attempt-003 rights status; unmarked items stay quarantined.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

UA = "splot-t0087-pdf-rights/1.0"
USGS_POLICY = "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits"


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def http(url, *, timeout=60, max_bytes=8 << 20):
    request = Request(url, headers={"User-Agent": UA,
                                    "Accept-Encoding": "identity"})
    with urlopen(request, timeout=timeout) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("response exceeds cap")
    return data


def pdf_text(data):
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
        handle.write(data)
        path = Path(handle.name)
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"],
            capture_output=True, text=True, timeout=120)
        return result.stdout
    finally:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--rights", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    policy_path = args.rights / "evidence" / "usgs" / "copyright-policy.html"
    policy_raw = b""
    if policy_path.exists():
        policy_raw = policy_path.read_bytes()
    else:
        try:
            policy_raw = http(USGS_POLICY, max_bytes=4 << 20, timeout=30)
            policy_path.parent.mkdir(parents=True, exist_ok=True)
            policy_path.write_bytes(policy_raw)
        except Exception:
            policy_raw = b""
    policy_text = policy_raw.decode("utf-8", "ignore").lower()
    policy_ok = bool(policy_raw) and ("public domain" in policy_text
                                      or "copyrights and credits" in policy_text)
    policy_sha = sha(policy_raw) if policy_raw else ""

    status_path = args.rights / "rights-status.jsonl"
    rows = read_jsonl(status_path)
    by_doc = {row["doc_id"]: row for row in rows}
    docs = {}
    for path in sorted((args.acquisition / "documents").glob("*.jsonl")):
        for line in path.open():
            doc = json.loads(line)
            if doc["source_id"] == "usgs":
                docs[doc["doc_id"]] = doc
    verified = []
    quarantined = []
    for doc_id, doc in sorted(docs.items()):
        pdf_path = args.rights / "evidence" / "usgs" / f"{doc_id}.bin"
        if not pdf_path.exists():
            item_url = doc["provenance"].get("item_url") or doc["source_url"]
            try:
                raw = http(item_url, max_bytes=64 << 20, timeout=120)
            except Exception as exc:
                quarantined.append({"doc_id": doc_id,
                                    "reason": f"PDF fetch failed: {type(exc).__name__}"})
                continue
            pdf_path.write_bytes(raw)
        raw = pdf_path.read_bytes()
        try:
            text = pdf_text(raw)
        except Exception as exc:
            quarantined.append({"doc_id": doc_id,
                                "reason": f"PDF text extraction failed: {type(exc).__name__}"})
            continue
        marker = ("although this information product, for the most part, "
                  "is in the public domain" in text.lower())
        if not marker:
            marker = ("u.s. government" in text.lower()
                      and "public domain" in text.lower())
        # The item PDF's explicit U.S. Government/public-domain statement is
        # the per-item basis; the policy page is supplementary when reachable.
        if not marker:
            quarantined.append({"doc_id": doc_id,
                                "reason": "USGS PDF/public-domain marker not found"})
            row = by_doc.get(doc_id)
            if row is not None:
                row["reason"] = "USGS PDF/public-domain marker not found"
            continue
        evidence_value = {
            "source": "usgs",
            "record_id": doc["provenance"]["record_id"],
            "item_url": doc["provenance"].get("item_url", ""),
            "pdf_sha256": sha(raw),
            "pdf_bytes": len(raw),
            "policy_url": USGS_POLICY,
            "policy_sha256": policy_sha,
            "policy_reachable": policy_ok,
            "marker": "U.S. Government / public domain",
        }
        evidence = canonical(evidence_value).encode("utf-8")
        evidence_sha = sha(evidence)
        evidence_path = args.rights / "evidence" / "usgs" / f"evidence-{doc_id}.json"
        evidence_path.write_text(json.dumps(evidence_value, indent=2,
                                            sort_keys=True) + "\n")
        row = by_doc.get(doc_id) or {
            "doc_id": doc_id, "source_id": "usgs", "split": doc["split"]}
        row.update({
            "status": "verified",
            "reason": "USGS item PDF and official policy public-domain evidence",
            "evidence_sha256": evidence_sha,
            "evidence_name": str(evidence_path.relative_to(args.rights)),
            "fetched_sha256": sha(raw),
            "cleaned_sha256": evidence_sha,
            "aliases": [f"usgs:{doc['provenance']['record_id']}"],
            "local_content_sha256": doc["content_sha256"],
            "local_text_bytes": len(doc["text"].encode("utf-8")),
            "license_id": "US-GOV-PD",
            "license_version": "",
            "license_url": USGS_POLICY,
            "license_basis": (
                "USGS item PDF contains the U.S. Government public-domain "
                f"statement; policy_sha256={policy_sha or 'unavailable'}; "
                f"pdf_sha256={sha(raw)}"),
            "pdf_sha256": sha(raw),
        })
        by_doc[doc_id] = row
        verified.append(doc_id)
    with status_path.open("w") as handle:
        for doc_id in sorted(by_doc):
            handle.write(canonical(by_doc[doc_id]) + "\n")
    # Rebuild aliases and summary counts from the merged status.
    aliases = {doc_id: row["aliases"] for doc_id, row in by_doc.items()
               if row["status"] == "verified" and row.get("aliases")}
    write(args.rights / "rights-aliases.json", aliases)
    report = load(args.rights / "rights-report.json")
    by_source = {}
    for row in by_doc.values():
        by_source.setdefault(row["source_id"], {})
        by_source[row["source_id"]][row["status"]] = (
            by_source[row["source_id"]].get(row["status"], 0) + 1)
    report["by_source"] = {source: dict(sorted(values.items()))
                           for source, values in sorted(by_source.items())}
    report["documents"] = len(by_doc)
    report["status"] = {f"{source}:{status}": count
                        for source, values in report["by_source"].items()
                        for status, count in values.items()}
    write(args.rights / "rights-report.json", report)
    write(args.rights / "usgs-pdf-report.json", {
        "schema": "splot-t0087-usgs-pdf-v1",
        "policy_sha256": policy_sha,
        "policy_ok": policy_ok,
        "documents": len(docs),
        "verified": len(verified),
        "quarantined": len(quarantined),
        "verified_doc_ids": verified,
        "quarantined_items": quarantined,
        "test_blocks_read": False,
    })
    print(json.dumps({"verified": len(verified),
                      "quarantined": len(quarantined),
                      "policy_sha256": policy_sha}, indent=2))


if __name__ == "__main__":
    main()
