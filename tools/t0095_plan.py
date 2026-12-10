"""Build the compact T0095 2B-exposure plan and block index.

The builder scans immutable block pages, records per-block content/NTP/A2/byte
counts, and emits a seeded multi-epoch order that reaches the frozen content
target exactly.  The last slot may truncate one block; all other slots select
whole packed blocks.  Only NumPy arrays and aggregate summaries are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0095_schedule as schedule


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iter_block_records(view):
    for page in view.block_pages:
        if page.split != "train":
            continue
        raw = (view.root / page.path).read_bytes()
        if schedule.sha_bytes(raw) != page.sha256:
            raise schedule.ScheduleError("block page hash mismatch")
        for line in raw.splitlines():
            yield json.loads(line)


def build_index(stream_specs, out):
    streams = [schedule.StreamView(
        spec["root"], spec["manifest_sha256"],
        suffix_final=spec.get("suffix_final", False)) for spec in stream_specs]
    offsets = []
    total = 0
    for view in streams:
        offsets.append((total, total + view.blocks))
        total += view.blocks
    content = np.zeros(total, dtype=np.uint16)
    ntp = np.zeros(total, dtype=np.uint16)
    a2 = np.zeros(total, dtype=np.uint16)
    byte_count = np.zeros(total, dtype=np.uint32)
    languages = []
    domains = []
    lang_code = {}
    domain_code = {}
    language_codes = np.zeros(total, dtype=np.uint16)
    domain_codes = np.zeros(total, dtype=np.uint16)
    counters = Counter()
    cursor = 0
    per_stream = []
    for stream_index, view in enumerate(streams):
        start = cursor
        for record in iter_block_records(view):
            if int(record["block_id"]) != cursor - start:
                raise schedule.ScheduleError(
                    "train block ids are not contiguous within the stream")
            take_total = int(record["content_tokens"])
            refs = record["documents"]
            bytes_total = sum(int(ref["text_bytes"]) for ref in refs)
            a2_total = 0
            for ref in refs:
                count = int(ref["count"])
                a2_total += count if view.is_final(ref) else max(0, count - 1)
            content[cursor] = take_total
            ntp[cursor] = int(record["ntp_labels"])
            a2[cursor] = a2_total
            byte_count[cursor] = bytes_total
            language = record["language"]
            domain = record["domain"]
            if language not in lang_code:
                lang_code[language] = len(languages)
                languages.append(language)
            if domain not in domain_code:
                domain_code[domain] = len(domains)
                domains.append(domain)
            language_codes[cursor] = lang_code[language]
            domain_codes[cursor] = domain_code[domain]
            counters["blocks"] += 1
            counters["content_tokens"] += take_total
            counters["ntp_labels"] += int(record["ntp_labels"])
            counters["a2_labels"] += a2_total
            counters["content_bytes"] += bytes_total
            cursor += 1
        per_stream.append({
            "stream_index": stream_index,
            "blocks": cursor - start,
            "content_tokens": int(content[start:cursor].sum()),
            "ntp_labels": int(ntp[start:cursor].sum()),
            "a2_labels": int(a2[start:cursor].sum()),
            "content_bytes": int(byte_count[start:cursor].sum()),
        })
        if cursor - start != view.blocks:
            raise schedule.ScheduleError("block index count mismatch")
    if cursor != total:
        raise schedule.ScheduleError("global block index count mismatch")
    arrays = {
        "content": content, "ntp": ntp, "a2": a2, "bytes": byte_count,
        "language": language_codes, "domain": domain_codes,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, array in arrays.items():
        np.save(out / f"index-{name}.npy", array)
    index = {
        "schema": schedule.INDEX_SCHEMA,
        "blocks": total,
        "streams": stream_specs,
        "stream_offsets": offsets,
        "languages": languages,
        "domains": domains,
        "counts": {
            "blocks": int(counters["blocks"]),
            "content_tokens": int(counters["content_tokens"]),
            "ntp_labels": int(counters["ntp_labels"]),
            "a2_labels": int(counters["a2_labels"]),
            "content_bytes": int(counters["content_bytes"]),
            "per_stream": per_stream,
        },
        "array_sha256": {name: sha_file(out / f"index-{name}.npy")
                         for name in arrays},
    }
    write(out / "block-index.json", index)
    return index, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="local plan input with stream roots")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--target", type=int, default=2_000_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-blocks", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--reuse-index", action="store_true")
    args = parser.parse_args()
    spec = load(args.input)
    if args.batch_blocks != 8 or args.accum_steps != 4:
        raise SystemExit("T0095 plan geometry is frozen at B8/A4")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.reuse_index and (out / "block-index.json").exists():
        index = load(out / "block-index.json")
        arrays = {name: np.load(out / f"index-{name}.npy")
                  for name in ("content", "ntp", "a2", "bytes",
                               "language", "domain")}
    else:
        index, arrays = build_index(spec["streams"], out)
    total_blocks = index["blocks"]
    content = arrays["content"]
    ntp = arrays["ntp"]
    a2 = arrays["a2"]
    byte_count = arrays["bytes"]
    if int(content.sum()) < args.target:
        raise SystemExit("unique content is below target; acquisition required")

    token_table, _ = bridge.load_token_table(spec["token_table"], 16384)
    multistream = schedule.MultiStream(spec["streams"])
    order = []
    slot_content = []
    slot_ntp = []
    slot_a2 = []
    slot_bytes = []
    consumed = 0
    final_block = None
    final_take = None
    epochs = 0
    per_epoch = []
    while consumed < args.target:
        rng = np.random.default_rng(args.seed + epochs)
        permutation = rng.permutation(total_blocks)
        epoch_start_consumed = consumed
        epoch_start_slots = len(order)
        for local_index in permutation:
            amount = int(content[local_index])
            if consumed + amount > args.target:
                take = args.target - consumed
                block = schedule.materialize(
                    multistream, int(local_index), len(order), take, token_table)
                order.append(int(local_index))
                slot_content.append(int(block["content_tokens"]))
                slot_ntp.append(int(block["ntp_labels"]))
                slot_a2.append(int(block["a2_labels"]))
                slot_bytes.append(int(block["content_bytes"]))
                consumed += int(block["content_tokens"])
                final_block = int(local_index)
                final_take = int(take)
                break
            order.append(int(local_index))
            slot_content.append(amount)
            slot_ntp.append(int(ntp[local_index]))
            slot_a2.append(int(a2[local_index]))
            slot_bytes.append(int(byte_count[local_index]))
            consumed += amount
            if consumed == args.target:
                break
        per_epoch.append({
            "epoch": epochs,
            "slots": len(order) - epoch_start_slots,
            "content_tokens": consumed - epoch_start_consumed,
        })
        epochs += 1
        if epochs > 100:
            raise SystemExit("plan epoch loop exceeded guard")
        print(json.dumps({"epoch": epochs - 1, "consumed": consumed,
                          "slots": len(order)}, indent=2), flush=True)

    order_array = np.asarray(order, dtype=np.uint32)
    content_array = np.asarray(slot_content, dtype=np.uint16)
    ntp_array = np.asarray(slot_ntp, dtype=np.uint16)
    a2_array = np.asarray(slot_a2, dtype=np.uint16)
    bytes_array = np.asarray(slot_bytes, dtype=np.uint32)
    prefix_content = np.concatenate(
        [[0], np.cumsum(content_array, dtype=np.uint64)]).astype(np.uint64)
    prefix_ntp = np.concatenate(
        [[0], np.cumsum(ntp_array, dtype=np.uint64)]).astype(np.uint64)
    prefix_a2 = np.concatenate(
        [[0], np.cumsum(a2_array, dtype=np.uint64)]).astype(np.uint64)
    prefix_bytes = np.concatenate(
        [[0], np.cumsum(bytes_array, dtype=np.uint64)]).astype(np.uint64)
    if int(prefix_content[-1]) != args.target:
        raise schedule.ScheduleError("plan does not reach the exact target")
    arrays_out = {
        "order": order_array, "content": content_array, "ntp": ntp_array,
        "a2": a2_array, "bytes": bytes_array,
        "prefix-content": prefix_content, "prefix-ntp": prefix_ntp,
        "prefix-a2": prefix_a2, "prefix-bytes": prefix_bytes,
    }
    for name, array in arrays_out.items():
        np.save(out / f"{name}.npy", array)
    streams = []
    for stream_spec, (start, end) in zip(spec["streams"], index["stream_offsets"]):
        streams.append({
            "root": stream_spec["root"],
            "manifest_sha256": stream_spec["manifest_sha256"],
            "suffix_final": bool(stream_spec.get("suffix_final", False)),
            "blocks": end - start,
        })
    meta = {
        "schema": schedule.PLAN_SCHEMA,
        "target_content_tokens": args.target,
        "slots": len(order),
        "epochs": epochs,
        "per_epoch": per_epoch,
        "final_block_id": final_block,
        "final_take": final_take,
        "batch_blocks": args.batch_blocks,
        "accum_steps": args.accum_steps,
        "seed": args.seed,
        "streams": streams,
        "token_table": spec["token_table"],
        "token_table_sha256": sha_file(spec["token_table"]),
        "tokenizer_sha256": sha_file(spec["tokenizer"]),
        "config_sha256": sha_file(spec["config"]),
        "array_sha256": {name: sha_file(out / f"{name}.npy")
                         for name in arrays_out},
        "block_index_sha256": sha_file(out / "block-index.json"),
    }
    meta["plan_sha256"] = sha(meta)
    write(out / "plan.json", meta)
    plan = schedule.T0095Schedule(out)
    summary = plan.summary()
    if summary["content_tokens"] != args.target:
        raise schedule.ScheduleError("schedule summary target mismatch")
    summary["cursors"] = {
        str(target): plan.cursor_at_content(target)
        for target in (100_000_000, 250_000_000, 500_000_000,
                       1_000_000_000, 1_500_000_000, 1_999_000_000, args.target)
        if target <= args.target
    }
    summary["epochs"] = epochs
    summary["per_epoch"] = per_epoch
    summary["final_block_id"] = final_block
    summary["final_take"] = final_take
    summary["plan_sha256"] = meta["plan_sha256"]
    write(out / "plan-summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
