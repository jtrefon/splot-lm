"""CLI for the bounded T0049 reservoir and its sanitized coverage report."""
import argparse
import itertools
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import build_reservoir as corpus

LICENSES = {
    "common-corpus": "https://huggingface.co/datasets/PleIAs/common_corpus",
    "ppc-term": "https://clip.ipipan.waw.pl/PPC",
    "gutenberg": "https://www.gutenberg.org/policy/license.html",
    "standard-ebooks": "https://standardebooks.org/about",
    "tldr": "https://raw.githubusercontent.com/tldr-pages/tldr/main/LICENSE.md",
    "cpython-docs": "https://raw.githubusercontent.com/python/cpython/v3.13.7/LICENSE",
    "europe-pmc": "https://europepmc.org/downloads/openaccess",
    "openstax-pl": "https://openstax.pl/en/faq",
}


def evidence():
    result = {}
    for key, url in LICENSES.items():
        try:
            result[key] = corpus.license_evidence(url)
        except Exception as exc:  # network failures are recorded, not hidden
            result[key] = {"url": url, "error": f"{type(exc).__name__}: {exc}"}
    return result


def iter_sources(license_map, private, *, cc_bytes, include, errors):
    factories = {
        "common-corpus": lambda: corpus.common_corpus(license_map, max_bytes=cc_bytes),
        "ppc": lambda: corpus.ppc(license_map, private),
        "gutenberg": lambda: corpus.gutenberg(license_map),
        "standard-ebooks": lambda: corpus.standard_ebooks(license_map, books=(
            "jane-austen/pride-and-prejudice",
            "mary-shelley/frankenstein",
            "lewis-carroll/alices-adventures-in-wonderland",
            "herman-melville/moby-dick",
            "oscar-wilde/the-picture-of-dorian-gray",
            "bram-stoker/dracula",
        )),
        "tldr": lambda: corpus.tldr(license_map),
        "cpython": lambda: corpus.cpython_docs(license_map),
        "europe-pmc": lambda: corpus.europe_pmc(license_map),
        "arxiv": lambda: corpus.arxiv_cc(license_map),
    }
    for name in include:
        if name not in factories:
            continue
        produced = 0
        try:
            for doc in factories[name]():
                produced += 1
                yield doc
        except Exception as exc:  # bounded failure: record and continue
            errors.append({"source": name, "produced": produced,
                           "error": f"{type(exc).__name__}: {exc}"})
            print(f"source {name} stopped after {produced} docs: {type(exc).__name__}: {exc}",
                  file=sys.stderr)


def coverage(records, out_dir):
    by = defaultdict(lambda: {"documents": 0, "bytes": 0})
    matrix = defaultdict(lambda: defaultdict(lambda: {"documents": 0, "bytes": 0}))
    sources = defaultdict(lambda: {"documents": 0, "bytes": 0, "licenses": Counter()})
    for row in records:
        size = len(row["text"].encode())
        key = (row["language"], row["domain"], row["split"])
        by[key]["documents"] += 1
        by[key]["bytes"] += size
        matrix[row["language"]][row["domain"]]["documents"] += 1
        matrix[row["language"]][row["domain"]]["bytes"] += size
        sources[row["source_id"]]["documents"] += 1
        sources[row["source_id"]]["bytes"] += size
        sources[row["source_id"]]["licenses"][row["license_id"]] += 1
    report = {
        "schema": "splot-T0049-coverage-v1",
        "documents": len(records),
        "bytes": sum(len(row["text"].encode()) for row in records),
        "by_language_domain_split": {"|".join(key): value for key, value in sorted(by.items())},
        "matrix": {language: dict(domains) for language, domains in matrix.items()},
        "sources": {source: {**value, "licenses": dict(value["licenses"])}
                    for source, value in sources.items()},
        "missing_cells": [f"{language}:{domain}" for language in corpus.LANGUAGES
                          for domain in corpus.DOMAINS
                          if language != "code" or domain in ("programming", "systems", "math")
                          if matrix.get(language, {}).get(domain, {}).get("documents", 0) == 0],
    }
    (out_dir / "coverage.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--common-corpus-bytes", type=int, default=180 * 1024 * 1024)
    parser.add_argument("--max-total-bytes", type=int, default=700 * 1024 * 1024)
    parser.add_argument("--include", default="common-corpus,ppc,gutenberg,standard-ebooks,tldr,cpython,europe-pmc")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--remap", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lic = evidence()
    (args.out / "license-evidence.json").write_text(json.dumps(lic, indent=2, sort_keys=True) + "\n")
    errors = []
    fields = set(corpus.Doc.__dataclass_fields__)
    base = []
    if args.reuse and (args.out / "reservoir.jsonl").is_file():
        remap = {"us-pd-books": "literature", "librilight": "literature",
                 "english-pd": "literature", "caselaw access project": "social_science",
                 "uk hansard – house of commons": "social_science",
                 "uk hansard – written answers": "social_science",
                 "eurlex": "social_science", "sec": "social_science",
                 "govinfo": "social_science", "newzealand-pd-newspapers": "history"}
        for line in (args.out / "reservoir.jsonl").read_text().splitlines():
            row = json.loads(line)
            if args.remap and row.get("subdomain") in remap:
                row["domain"] = remap[row["subdomain"]]
            base.append(corpus.Doc(**{key: row[key] for key in fields}))
    sources = iter_sources(lic, args.private, cc_bytes=args.common_corpus_bytes,
                           include=set(args.include.split(",")), errors=errors)
    sources = itertools.chain(base, sources)
    records, stats = corpus.build(sources, args.out, max_total_bytes=args.max_total_bytes)
    (args.out / "source-errors.json").write_text(json.dumps(errors, indent=2, sort_keys=True) + "\n")
    report = coverage(records, args.out)
    summary = {"stats": stats, "coverage": report["documents"], "bytes": report["bytes"],
               "missing_cells": report["missing_cells"],
               "sources": report["sources"]}
    (args.out / "build-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
