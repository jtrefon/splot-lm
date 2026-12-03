"""T0087 attempt-003 IES/WWC per-item public-domain verification.

Uses the actual WWC PDF identity and the official IES/WWC Permissions &
Disclaimers page, which states that WWC information is in the public domain
unless otherwise noted.  Verified rows are merged into rights status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

UA = "splot-t0087-ies-rights/1.0"
IES_POLICY = "https://ies.ed.gov/ncee/wwc/PermissionsAndDisclaimers"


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
    args = parser.parse_args()
    policy_path = args.rights / "evidence" / "ies-wwc" / "permissions.html"
    if policy_path.exists():
        policy_raw = policy_path.read_bytes()
    else:
        policy_raw = http(IES_POLICY, max_bytes=4 << 20)
        policy_path.parent.mkdir(parents=True, exist_ok=True)
        policy_path.write_bytes(policy_raw)
    policy_text = policy_raw.decode("utf-8", "ignore").lower()
    policy_ok = "public domain" in policy_text
    policy_sha = sha(policy_raw)
    rows = read_jsonl(args.rights / "rights-status.jsonl")
    by_doc = {row["doc_id"]: row for row in rows}
    docs = {}
    for path in sorted((args.acquisition / "documents").glob("*.jsonl")):
        for line in path.open():
            doc = json.loads(line)
            if doc["source_id"] == "ies-wwc":
                docs[doc["doc_id"]] = doc
    verified = []
    quarantined = []
    for doc_id, doc in sorted(docs.items()):
        pdf_path = args.rights / "evidence" / "ies-wwc" / f"{doc_id}.bin"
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
        low = text.lower()
        item_marker = ("what works clearinghouse" in low
                       or "institute of education sciences" in low
                       or "u.s. department of education" in low)
        if not (policy_ok and item_marker):
            quarantined.append({"doc_id": doc_id,
                                "reason": "IES/WWC item or policy marker not found"})
            continue
        evidence_value = {
            "source": "ies-wwc",
            "record_id": doc["provenance"]["record_id"],
            "item_url": doc["provenance"].get("item_url", ""),
            "pdf_sha256": sha(raw),
            "pdf_bytes": len(raw),
            "policy_url": IES_POLICY,
            "policy_sha256": policy_sha,
            "marker": "IES/WWC public-domain policy and item identity",
        }
        evidence = canonical(evidence_value).encode("utf-8")
        evidence_sha = sha(evidence)
        evidence_path = args.rights / "evidence" / "ies-wwc" / f"evidence-{doc_id}.json"
        evidence_path.write_text(json.dumps(evidence_value, indent=2,
                                            sort_keys=True) + "\n")
        row = by_doc.get(doc_id) or {
            "doc_id": doc_id, "source_id": "ies-wwc", "split": doc["split"]}
        row.update({
            "status": "verified",
            "reason": "IES/WWC PDF and official public-domain policy verified",
            "evidence_sha256": evidence_sha,
            "evidence_name": str(evidence_path.relative_to(args.rights)),
            "fetched_sha256": sha(raw),
            "cleaned_sha256": evidence_sha,
            "aliases": [f"ies-wwc:{doc['provenance']['record_id']}"],
            "local_content_sha256": doc["content_sha256"],
            "local_text_bytes": len(doc["text"].encode("utf-8")),
            "license_id": "US-GOV-PD",
            "license_version": "",
            "license_url": IES_POLICY,
            "license_basis": (
                "IES/WWC Permissions & Disclaimers public-domain statement; "
                f"policy_sha256={policy_sha}; pdf_sha256={sha(raw)}"),
            "pdf_sha256": sha(raw),
        })
        by_doc[doc_id] = row
        verified.append(doc_id)
    with (args.rights / "rights-status.jsonl").open("w") as handle:
        for doc_id in sorted(by_doc):
            handle.write(canonical(by_doc[doc_id]) + "\n")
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
    write(args.rights / "ies-pdf-report.json", {
        "schema": "splot-t0087-ies-pdf-v1",
        "policy_url": IES_POLICY,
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
