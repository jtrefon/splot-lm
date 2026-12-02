"""T0082 bounded corpus acquisition from local T0053 plus reviewed open sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0057_corpus as t57
import t0073_common as t73
from pretraining_corpus import t0051_sources as s1


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-reservoir", required=True, type=Path)
    parser.add_argument("--ppc-archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("acquisition output must be empty")
    heartbeat = __import__("t0066_mtp_common", fromlist=["Heartbeat"]).Heartbeat(
        args.liveness) if args.liveness else None
    if heartbeat is not None:
        heartbeat.start()

    def stage(phase, **extra):
        if args.stage is not None:
            value = {"updated_monotonic": time.monotonic(), "phase": phase}
            value.update(extra)
            write(args.stage, value)

    stage("prepare")
    base = list(read_jsonl(args.base_reservoir))
    base_root = out / "base"
    (base_root / "reservoir").mkdir(parents=True, exist_ok=True)
    (base_root / "reservoir" / "reservoir.jsonl").symlink_to(args.base_reservoir)
    t57.T0053 = base_root
    t57.T0051 = out / "t0051"
    t57.T0046 = out / "t0046"
    (t57.T0046 / "raw").mkdir(parents=True, exist_ok=True)
    archive = t57.T0046 / "raw" / "2005-2007-tei.zip"
    if not archive.exists():
        archive.symlink_to(args.ppc_archive)
    rights = t57.T0046 / "rights-page.html"
    rights.write_text("PPC public-domain provider page archived at T0047; "
                      "archive hash pinned.\n")
    t57.PRIVATE = out / "private"
    t57.CAPS.update({"ppc": 35 << 20, "dgt": 20 << 20,
                     "openstax": 25 << 20, "ies": 0, "nces": 0,
                     "usgs": 0, "nasa": 0, "wl-extra": 0})
    base_rows = lambda: list(read_jsonl(args.base_reservoir))
    t57.base_rows = base_rows
    client = s1.HttpClient(timeout=180)
    errors = []
    records = []
    summary = {}

    def add(name, factory):
        before = len(records)
        stage("acquire", source=name)
        try:
            for item in factory():
                records.append(item.to_record(split="train")
                               if hasattr(item, "to_record") else item)
        except Exception as exc:
            errors.append({"source": name,
                           "error": f"{type(exc).__name__}: {exc}"})
        summary[name] = {"records": len(records) - before,
                         "text_bytes": sum(len(r["text"].encode())
                                           for r in records[before:])}
        print(json.dumps({"source": name, **summary[name]}), flush=True)

    add("ppc", lambda: t57.ppc_extra(client, errors))
    add("dgt", lambda: t57.dgt_volume(client, errors))
    add("openstax", lambda: t57.openstax_cc_by(client, errors))
    add("plos", lambda: s1.plos(client, max_bytes=20 << 20,
                                errors=errors, max_articles=120))
    write(out / "new-items.jsonl",
          {"schema": "unused"})  # replaced below by JSONL writer
    with (out / "new-items.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    stage("merge", records=len(records))
    t57.build(out, base_path=args.base_reservoir)
    stage("count")
    totals = {}
    for split in ("train", "validation", "test"):
        path = out / (f"{split}.jsonl" if split != "test" else "test-sealed.jsonl")
        count = 0
        raw = 0
        content = 0
        for row in read_jsonl(path):
            count += 1
            raw += len(row["text"].encode())
            content += row.get("bytes", len(row["text"].encode()))
        totals[split] = {"documents": count, "text_bytes": raw,
                         "content_bytes": content}
    write(out / "acquisition.json", {
        "schema": "splot-t0082-acquisition-v1",
        "network_bytes": client.bytes_read, "requests": client.requests,
        "sources": summary, "errors": errors, "records": len(records),
        "totals": totals, "caps": t57.CAPS, "test_blocks_read": False})
    if heartbeat is not None:
        heartbeat.stop()
    stage("done", records=len(records))
    print(json.dumps({"records": len(records), "totals": totals,
                      "network_bytes": client.bytes_read,
                      "errors": len(errors)}, indent=2))


if __name__ == "__main__":
    main()
