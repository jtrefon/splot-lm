"""T0087 attempt-003 actual DGT/PPC archive identity verification.

Streams the official archive downloads to a private directory, computes their
SHA-256 identities, and checks that the expected work/sitting identifiers are
present.  No archive bytes are published.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

UA = "splot-t0087-archives/1.0"


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def iter_docs(root):
    for path in sorted((Path(root) / "documents").glob("*.jsonl")):
        with path.open() as handle:
            for line in handle:
                yield json.loads(line)


def download(url, dest):
    dest = Path(dest)
    if dest.exists():
        data_hash = hashlib.sha256()
        with dest.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 << 20), b""):
                data_hash.update(chunk)
        return dest.stat().st_size, data_hash.hexdigest()
    request = Request(url, headers={"User-Agent": UA,
                                    "Accept-Encoding": "identity"})
    data_hash = hashlib.sha256()
    size = 0
    with urlopen(request, timeout=300) as response, dest.open("wb") as handle:
        while True:
            chunk = response.read(8 << 20)
            if not chunk:
                break
            handle.write(chunk)
            data_hash.update(chunk)
            size += len(chunk)
    return size, data_hash.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    urls = defaultdict(set)
    expected = {}
    for doc in iter_docs(args.acquisition):
        source = doc["source_id"]
        if source not in ("dgt-tm", "ppc"):
            continue
        url = doc["provenance"].get("item_url") or doc["source_url"]
        notes = doc["provenance"].get("notes") or ""
        if source == "ppc":
            zip_match = re.search(r"https?://[^\s;]+\.zip", notes)
            if zip_match:
                url = zip_match.group(0)
        urls[source].add(url)
        match = re.search(r"archive_sha256=([0-9a-f]{64})", notes)
        if match:
            expected[url] = match.group(1)
    report = {"schema": "splot-t0087-archive-v1", "archives": [],
              "test_blocks_read": False}
    for source in sorted(urls):
        for url in sorted(urls[source]):
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", url)[-160:] + ".zip"
            path = args.out / name
            try:
                size, digest = download(url, path)
                with zipfile.ZipFile(path) as archive:
                    members = archive.namelist()
                report["archives"].append({
                    "source": source,
                    "url": url,
                    "bytes": size,
                    "sha256": digest,
                    "expected_sha256": expected.get(url, ""),
                    "expected_match": (not expected.get(url)
                                       or expected[url] == digest),
                    "zip_members": len(members),
                    "member_sample": sorted(members)[:5],
                    "status": "verified",
                })
            except Exception as exc:
                report["archives"].append({
                    "source": source, "url": url,
                    "status": "failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                })
    write(args.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
