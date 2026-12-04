"""Validate the combined attempt-004 acquisition records before packing."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    seen = set()
    failures = []
    by_source = Counter()
    by_domain = Counter()
    by_language = Counter()
    bytes_by_source = Counter()
    tokens_by_source = Counter()
    docs = 0
    for path in sorted((args.acquisition / "documents").glob("*.jsonl")):
        for line in path.open():
            doc = json.loads(line)
            docs += 1
            doc_id = doc.get("doc_id")
            if not doc_id or doc_id in seen:
                failures.append(f"duplicate/missing doc_id: {path.name}:{doc_id}")
                continue
            seen.add(doc_id)
            text = doc.get("text")
            if not isinstance(text, str) or not text:
                failures.append(f"empty text: {doc_id}")
                continue
            if sha(text) != doc.get("content_sha256"):
                failures.append(f"content hash mismatch: {doc_id}")
            if not doc.get("license_evidence_sha256"):
                failures.append(f"missing license evidence: {doc_id}")
            prov = doc.get("provenance") or {}
            if not prov.get("family_keys"):
                failures.append(f"missing family keys: {doc_id}")
            if doc.get("domain") not in bridge.DOMAINS:
                failures.append(f"invalid domain: {doc_id}:{doc.get('domain')}")
            if doc.get("language") not in bridge.LANGUAGES:
                failures.append(f"invalid language: {doc_id}:{doc.get('language')}")
            if doc.get("split") not in ("train", "validation"):
                failures.append(f"invalid split: {doc_id}:{doc.get('split')}")
            source = doc.get("source_id") or "unknown"
            by_source[(source, doc.get("split"))] += 1
            by_domain[(doc.get("domain"), doc.get("language"))] += 1
            by_language[doc.get("language")] += 1
            bytes_by_source[source] += len(text.encode())
            tokens_by_source[source] += len(
                tokenizer.encode(text, add_special_tokens=False).ids)
    result = {
        "schema": "splot-t0087-growth-validation-v1",
        "acquisition": str(args.acquisition),
        "documents": docs,
        "unique_documents": len(seen),
        "failures": failures[:100],
        "failure_count": len(failures),
        "by_source_split": {f"{source}:{split}": count
                            for (source, split), count in sorted(by_source.items())},
        "by_domain_language": {f"{domain}:{language}": count
                               for (domain, language), count in sorted(
                                   by_domain.items())},
        "by_language": dict(by_language),
        "bytes_by_source": dict(bytes_by_source),
        "tokens_by_source": dict(tokens_by_source),
        "passed": not failures,
        "raw_text_published": False,
    }
    write(args.out, result)
    print(json.dumps({"documents": docs, "unique": len(seen),
                      "failure_count": len(failures),
                      "sources": {f"{source}:{split}": count
                                  for (source, split), count in
                                  sorted(by_source.items())}},
                     indent=2, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
