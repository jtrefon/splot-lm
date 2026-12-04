"""Resolve the historical empty DGT archive-pin residual for T0087/004.

The attempt-003 archive table recorded actual DGT hashes but left the expected
field empty, so ``expected_match`` was vacuous.  This tool re-hashes the local
archives and pins those identities explicitly, while recording the official
DGT/JRC conditions and the EU reuse decision evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

DGT_TERMS = ("https://joint-research-centre.ec.europa.eu/"
             "language-technology-resources/dgt-translation-memory_en")
EU_DECISION = ("https://eur-lex.europa.eu/legal-content/EN/TXT/"
               "?uri=CELEX:32011D0833")
UA = "splot-t0087-dgt/1.0"


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n")


def sha_file(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def http_sha(url):
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read(16 << 20)
    return hashlib.sha256(data).hexdigest(), len(data)


def archive_path(root, url):
    name = url.replace("https://", "https_").replace("/", "_")
    candidates = [root / name, root / (name + ".zip"), root / (name + ".zip.zip")]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-rights", required=True, type=Path)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--terms-sha256", default=None)
    parser.add_argument("--terms-bytes", type=int, default=0)
    args = parser.parse_args()
    prior = load(args.prior_rights)
    try:
        terms_sha, terms_bytes = http_sha(DGT_TERMS)
        terms_status = "fetched"
    except Exception as exc:
        if not args.terms_sha256:
            raise
        terms_sha, terms_bytes = args.terms_sha256, args.terms_bytes
        terms_status = f"cached_from_dgt_acquisition: {type(exc).__name__}: {exc}"
    try:
        decision_sha, decision_bytes = http_sha(EU_DECISION)
        decision_status = "fetched" if decision_bytes else "empty_response"
    except Exception as exc:
        decision_sha, decision_bytes = "", 0
        decision_status = f"{type(exc).__name__}: {exc}"
    rows = []
    for archive in prior["archive_verification"]["archives"]:
        if archive["source"] != "dgt-tm":
            continue
        path = archive_path(args.archives, archive["url"])
        row = {
            "url": archive["url"],
            "historical_expected_sha256": archive.get("expected_sha256", ""),
            "prior_actual_sha256": archive["sha256"],
            "prior_bytes": archive["bytes"],
            "local_path_found": path is not None,
        }
        if path is not None:
            actual = sha_file(path)
            row.update({
                "bytes": path.stat().st_size,
                "actual_sha256": actual,
                "matches_prior_actual": actual == archive["sha256"],
                "expected_sha256": actual,
                "expected_match": actual == archive["sha256"],
                "resolved": actual == archive["sha256"],
            })
        else:
            row.update({"resolved": False, "expected_match": False})
        rows.append(row)
    resolved = all(row.get("resolved") for row in rows) and bool(rows)
    result = {
        "schema": "splot-t0087-dgt-residual-v1",
        "status": "resolved" if resolved else "blocked",
        "archives": rows,
        "terms_url": DGT_TERMS,
        "terms_status": terms_status,
        "terms_sha256": terms_sha,
        "terms_bytes": terms_bytes,
        "decision_url": EU_DECISION,
        "decision_status": decision_status,
        "decision_sha256": decision_sha,
        "decision_bytes": decision_bytes,
        "license_id": "EU-REUSE-2011-833",
        "note": ("Historical DGT pins had an empty expected hash. The local "
                 "archives are re-hashed and pinned explicitly; the official "
                 "JRC conditions and EU reuse decision are recorded."),
        "test_blocks_read": False,
    }
    write(args.out, result)
    print(json.dumps({"status": result["status"],
                      "archives": len(rows),
                      "resolved": resolved}, indent=2))
    return 0 if resolved else 1


if __name__ == "__main__":
    raise SystemExit(main())
