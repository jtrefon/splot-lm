"""CLI for T0051 acquisition, fail-closed build and coverage report."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import provenance as prov
from . import t0051_sources as sources

SOURCE_CAPS = {
    "cpython-docs": 14 * 1024 * 1024,
    "tldr": 6 * 1024 * 1024,
    "openstax-us": 8 * 1024 * 1024,
    "arxiv-cc": 10 * 1024 * 1024,
    "europe-pmc": 8 * 1024 * 1024,
    "usgs": 12 * 1024 * 1024,
    "ies-wwc": 3 * 1024 * 1024,
    "nasa-ntrs": 5 * 1024 * 1024,
    "dgt-tm": 12 * 1024 * 1024,
    "ppc": 7 * 1024 * 1024,
    "openstax-pl": 25 * 1024 * 1024,
    "wolne-lektury": 60 * 1024 * 1024,
    "plos": 6 * 1024 * 1024,
}

BUILD_ORDER = ("cpython-docs", "tldr", "openstax-us", "arxiv-cc", "europe-pmc",
               "usgs", "ies-wwc", "nasa-ntrs", "dgt-tm", "ppc",
               "openstax-pl", "plos", "wolne-lektury")


def _source(name: str, client, private: Path, ppc_private: Path,
            errors: list[dict], cap: int):
    if name == "wolne-lektury":
        return sources.wolne_lektury(client, max_bytes=cap, errors=errors)
    if name == "openstax-pl":
        return sources.openstax_pl(client, max_bytes=cap, errors=errors)
    if name == "dgt-tm":
        return sources.dgt_tm(client, max_bytes=cap, errors=errors)
    if name == "ppc":
        if ppc_private is None:
            raise ValueError("--ppc-private is required for the PPC source")
        return sources.ppc(ppc_private, max_bytes=cap, errors=errors)
    if name == "openstax-us":
        return sources.openstax_us(client, max_bytes=cap, errors=errors)
    if name == "arxiv-cc":
        return sources.arxiv_cc(client, max_bytes=cap, errors=errors)
    if name == "europe-pmc":
        return sources.europe_pmc(client, max_bytes=cap, errors=errors)
    if name == "cpython-docs":
        return sources.cpython(client, max_bytes=cap, errors=errors)
    if name == "tldr":
        return sources.tldr(client, max_bytes=cap, errors=errors)
    if name == "usgs":
        return sources.usgs(client, max_bytes=cap, errors=errors)
    if name == "ies-wwc":
        return sources.ies(client, max_bytes=cap, errors=errors)
    if name == "nasa-ntrs":
        return sources.nasa(client, max_bytes=cap, errors=errors)
    if name == "plos":
        return sources.plos(client, max_bytes=cap, errors=errors)
    raise KeyError(name)


def acquire(args) -> int:
    args.items.mkdir(parents=True, exist_ok=True)
    client = sources.HttpClient(timeout=90)
    errors: list[dict] = []
    manifest_path = args.out / "acquisition.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        errors = manifest.get("errors", [])
    else:
        manifest = {"schema": "splot-T0051-acquisition-v1",
                    "retrieved_utc": sources.utc_now(),
                    "caps": {"network_bytes": 8 * 1024 ** 3,
                             "selected_uncompressed_bytes": 8 * 1024 ** 3,
                             "scratch_bytes": 20 * 1024 ** 3,
                             "archive_bytes": 2 * 1024 ** 3},
                    "sources": {}, "errors": errors}
    manifest["updated_utc"] = sources.utc_now()
    requested = [name.strip() for name in args.include.split(",") if name.strip()]
    for name in requested:
        cap = SOURCE_CAPS.get(name)
        if cap is None:
            errors.append({"source": name, "error": "unknown source"})
            continue
        out = args.items / f"{name}.jsonl"
        tmp = out.with_suffix(".jsonl.tmp")
        if out.exists() and not args.force:
            errors.append({"source": name, "error": "item file exists; use --force"})
            continue
        started = time.time()
        produced = bytes_written = 0
        local_errors: list[dict] = []
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                for item in _source(name, client, args.private, args.ppc_private,
                                    local_errors, cap):
                    handle.write(item.to_json() + "\n")
                    produced += 1
                    bytes_written += item.text_bytes
            tmp.replace(out)
        except Exception as exc:
            local_errors.append({"source": name,
                                 "error": f"{type(exc).__name__}: {exc}"})
            if tmp.exists():
                tmp.unlink()
        errors.extend(local_errors)
        manifest["sources"][name] = {
            "documents": produced, "text_bytes": bytes_written,
            "cap_bytes": cap, "seconds": round(time.time() - started, 1),
            "item_file": out.name,
            "item_file_sha256": sources.sha256(out.read_bytes()) if out.exists() else None,
            "errors": len(local_errors),
        }
        print(json.dumps(manifest["sources"][name], sort_keys=True), flush=True)
    manifest["network_bytes_read"] = manifest.get("network_bytes_read", 0) + client.bytes_read
    manifest["requests"] = manifest.get("requests", 0) + client.requests
    (args.out / "acquisition.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (args.out / "source-errors.json").write_text(
        json.dumps(errors, indent=2, sort_keys=True) + "\n")
    return 0


def _load_items(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield prov.SourceItem.from_json(line)


def build(args) -> int:
    available = {}
    language_bytes = {"pl": 0, "en": 0, "code": 0, "mixed": 0}
    for name in BUILD_ORDER:
        path = args.items / f"{name}.jsonl"
        if not path.exists():
            continue
        counts = {"documents": 0, "bytes": 0}
        for item in _load_items(path):
            counts["documents"] += 1
            counts["bytes"] += item.text_bytes
            language_bytes[item.language] = language_bytes.get(item.language, 0) + item.text_bytes
        available[name] = counts
    en_bytes = language_bytes["en"]
    # Natural-language budget only; code is reported separately.
    pl_budget = int(en_bytes * 1.0)
    state = {"pl": 0, "skipped_pl": 0, "skipped_pl_bytes": 0}

    def stream():
        for name in BUILD_ORDER:
            path = args.items / f"{name}.jsonl"
            if not path.exists():
                continue
            for item in _load_items(path):
                if item.language == "pl":
                    if state["pl"] + item.text_bytes > pl_budget:
                        state["skipped_pl"] += 1
                        state["skipped_pl_bytes"] += item.text_bytes
                        continue
                    state["pl"] += item.text_bytes
                yield item

    summary = prov.build(stream(), args.out, max_bytes=args.max_bytes,
                         dedup_path=args.private / "dedup.sqlite",
                         coverage_every=500)
    summary["selection"] = {
        "pl_budget_bytes": pl_budget,
        "pl_used_bytes": state["pl"],
        "pl_skipped_documents": state["skipped_pl"],
        "pl_skipped_bytes": state["skipped_pl_bytes"],
        "available": available,
        "language_bytes_before_selection": language_bytes,
    }
    (args.out / "build-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n")
    gate = prov.coverage_gate(summary["coverage"], min_tokens=10_000_000,
                              bytes_per_token=3.5)
    (args.out / "coverage-gate.json").write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"coverage": summary["coverage"], "gate": gate,
                      "selection": summary["selection"]}, indent=2, sort_keys=True))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--items", type=Path)
    parser.add_argument("--stage", choices=("acquire", "build"), required=True)
    parser.add_argument("--include", default=",".join(SOURCE_CAPS))
    parser.add_argument("--max-bytes", type=int, default=180 * 1024 * 1024)
    parser.add_argument("--ppc-private", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    args.items = args.items or (args.private / "items")
    args.private.mkdir(parents=True, exist_ok=True)
    if args.stage == "acquire":
        args.out.mkdir(parents=True, exist_ok=True)
        return acquire(args)
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
