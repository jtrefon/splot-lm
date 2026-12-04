"""Independent ordered-block/position verifier for T0087 attempt-004 plans.

This module deliberately does not import the planner.  It reconstructs every
selected segment from the raw uint16 shards and byte token table, checks the
declared language/domain marginals, block/segment uniqueness and order hash,
and fails closed on any missing, duplicate, truncated or mismatched entry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0089_common as streamlib

TARGET = 100_000_000
LANGUAGES = ("pl", "en")
DOMAINS = ("life_science", "literature", "social_science", "history",
           "physical_science", "math", "education", "geography", "systems",
           "engineering", "general")
NEUTRAL_SOURCES = {"tldr"}
NEUTRAL_DOMAINS = {"systems", "programming"}


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def natural_bytes(raw):
    text = raw.decode("utf-8", "replace")
    if not text:
        return 0
    alpha = sum(char.isalpha() for char in text)
    symbol = sum((not char.isalnum()) and (not char.isspace())
                 for char in text)
    if symbol / len(text) > 0.18 and alpha / len(text) < 0.55:
        return 0
    return len(raw)


class Shards:
    def __init__(self, root, shards):
        self.root = Path(root)
        self.shards = shards
        self.cache = {}

    def tokens(self, ref):
        name = ref["shard"]
        if name not in self.cache:
            data = (self.root / name).read_bytes()
            expected = self.shards[name]
            if len(data) != expected["bytes"]:
                raise ValueError("shard byte length mismatch")
            if hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError("shard SHA-256 mismatch")
            self.cache[name] = data
        data = self.cache[name]
        start = ref["offset"] * 2
        end = start + ref["count"] * 2
        raw = data[start:end]
        if len(raw) != ref["count"] * 2:
            raise ValueError("segment read is truncated")
        return struct.unpack("<" + "H" * ref["count"], raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan = load(args.plan)
    stream = streamlib.IndependentStream.open(args.stream,
                                              args.manifest_sha256)
    table = {}
    table_value = load(args.stream / "token-bytes.json")
    for index, value in enumerate(table_value["token_bytes"]):
        table[index] = bytes.fromhex(value)
    segment_meta = {}
    for page in stream.document_pages:
        if page["split"] != "train":
            continue
        raw = (args.stream / page["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != page["sha256"]:
            raise SystemExit("document page hash mismatch")
        for line in raw.splitlines():
            row = json.loads(line)
            segment_meta[row["segment_id"]] = row
    shards = Shards(args.stream, stream.shards)
    failures = []
    checks = {}

    def check(name, condition, detail=None):
        checks[name] = {"passed": bool(condition),
                        "detail": detail}
        if not condition:
            failures.append(name)

    expected_sha = sha({key: value for key, value in plan.items()
                        if key != "plan_sha256"})
    check("plan_hash", expected_sha == plan.get("plan_sha256"),
          {"expected": expected_sha, "actual": plan.get("plan_sha256")})
    check("schema", plan.get("schema") == "splot-t0087-plan-v2",
          plan.get("schema"))
    check("feasible", plan.get("status") == "feasible")
    check("target", plan.get("target_tokens") == TARGET)
    allocation = plan.get("allocation", {})
    language_total = Counter()
    domain_total = Counter()
    for key, value in allocation.items():
        language, domain = key.split(":", 1)
        language_total[language] += value
        domain_total[domain] += value
    check("local_language_target",
          dict(language_total) == plan.get("language_target"),
          {"actual": dict(language_total),
           "expected": plan.get("language_target")})
    check("local_domain_target",
          dict(domain_total) == plan.get("domain_target"),
          {"actual": dict(domain_total),
           "expected": plan.get("domain_target")})
    check("allocation_total", sum(allocation.values()) == TARGET,
          sum(allocation.values()))

    ordered = plan.get("blocks", [])
    block_ids = []
    segment_ids = []
    language_tokens = Counter()
    domain_tokens = Counter()
    cell_tokens = Counter()
    source_tokens = Counter()
    natural_language = Counter()
    content_bytes = 0
    truncated = 0
    prefix_language = Counter()
    prefix_domain = Counter()
    prefix_total = 0
    prefix_rows = {}
    cuts = {25_000_000, 50_000_000}
    for block_index, block in enumerate(ordered):
        block_id = block.get("block_id")
        block_ids.append(block_id)
        record = stream._block_record(block_id)
        if record["split"] != "train":
            failures.append(f"block_split:{block_id}")
            continue
        by_segment = {row["segment_id"]: row for row in record["documents"]}
        block_tokens = 0
        for item in block.get("segments", []):
            segment_id = item.get("segment_id")
            segment_ids.append(segment_id)
            ref = by_segment.get(segment_id)
            meta = segment_meta.get(segment_id)
            if ref is None or meta is None:
                failures.append(f"segment_missing:{block_id}:{segment_id}")
                continue
            if item.get("language") != meta["language"]:
                failures.append(f"language_mismatch:{segment_id}")
            if item.get("domain") != meta["domain"]:
                failures.append(f"domain_mismatch:{segment_id}")
            if item.get("source_id") != meta["source_id"]:
                failures.append(f"source_mismatch:{segment_id}")
            if item.get("group_id") != record["group_id"]:
                failures.append(f"group_mismatch:{segment_id}")
            take = item.get("take_tokens")
            if type(take) is not int or not 1 <= take <= ref["count"]:
                failures.append(f"take_invalid:{segment_id}")
                continue
            tokens = shards.tokens(ref)
            raw = b"".join(table[token] for token in tokens[:take])
            if hashlib.sha256(raw).hexdigest() != item.get("content_sha256"):
                failures.append(f"content_sha_mismatch:{segment_id}")
            if len(raw) != item.get("text_bytes"):
                failures.append(f"text_bytes_mismatch:{segment_id}")
            natural = (0 if meta["source_id"] in NEUTRAL_SOURCES
                       or meta["domain"] in NEUTRAL_DOMAINS
                       else natural_bytes(raw))
            if natural != item.get("natural_bytes"):
                failures.append(f"natural_bytes_mismatch:{segment_id}")
            if (take != ref["count"]) != bool(item.get("truncated")):
                failures.append(f"truncation_flag_mismatch:{segment_id}")
            if take != ref["count"]:
                truncated += 1
            language = meta["language"]
            domain = meta["domain"]
            language_tokens[language] += take
            domain_tokens[domain] += take
            cell_tokens[f"{language}:{domain}"] += take
            source_tokens[meta["source_id"]] += take
            natural_language[language] += natural
            content_bytes += len(raw)
            block_tokens += take
            prefix_language[language] += take
            prefix_domain[domain] += take
            prefix_total += take
            for cut in sorted(cuts):
                if prefix_total >= cut and cut not in prefix_rows:
                    prefix_rows[cut] = {
                        "actual_tokens": prefix_total,
                        "language": dict(prefix_language),
                        "domain": dict(prefix_domain),
                    }
        if block_tokens != block.get("tokens"):
            failures.append(f"block_token_mismatch:{block_id}")
    check("unique_blocks", len(block_ids) == len(set(block_ids)),
          {"count": len(block_ids), "unique": len(set(block_ids))})
    check("unique_segments", len(segment_ids) == len(set(segment_ids)),
          {"count": len(segment_ids), "unique": len(set(segment_ids))})
    check("no_test_blocks", all(block is not None for block in block_ids),
          {"blocks": len(block_ids)})
    total = sum(language_tokens.values())
    check("exact_content_tokens", total == TARGET, total)
    check("language_marginals",
          dict(language_tokens) == plan.get("language_target"),
          {"actual": dict(language_tokens),
           "expected": plan.get("language_target")})
    check("domain_marginals",
          dict(domain_tokens) == plan.get("domain_target"),
          {"actual": dict(domain_tokens),
           "expected": plan.get("domain_target")})
    check("all_cells_declared",
          all(key.split(":")[0] in LANGUAGES and key.split(":")[1] in DOMAINS
              for key in cell_tokens),
          sorted(cell_tokens))
    summary = plan.get("summary", {})
    check("summary_tokens", summary.get("content_tokens") == total,
          {"summary": summary.get("content_tokens"), "actual": total})
    check("summary_bytes", summary.get("content_bytes") == content_bytes,
          {"summary": summary.get("content_bytes"), "actual": content_bytes})
    check("summary_truncated", summary.get("truncated_segments") == truncated,
          {"summary": summary.get("truncated_segments"), "actual": truncated})
    check("summary_language",
          summary.get("language_tokens") == dict(language_tokens))
    check("summary_domain", summary.get("domain_tokens") == dict(domain_tokens))
    check("summary_cells", summary.get("cell_tokens") == dict(cell_tokens))
    check("summary_sources", summary.get("source_tokens") == dict(source_tokens))
    natural_total = sum(natural_language.values())
    expected_pl_share = (natural_language["pl"] / natural_total
                         if natural_total else 0.0)
    check("pl_natural_share",
          abs(summary.get("pl_natural_share", -1) - expected_pl_share) < 1e-12,
          {"summary": summary.get("pl_natural_share"),
           "actual": expected_pl_share})
    block_hash = sha([
        {"block_id": block["block_id"],
         "segments": [{key: item[key] for key in (
             "segment_id", "take_tokens", "language", "domain",
             "content_sha256")} for item in block["segments"]]}
        for block in ordered])
    check("ordered_block_hash",
          block_hash == plan.get("ordered_block_sha256"),
          {"expected": plan.get("ordered_block_sha256"), "actual": block_hash})
    check("cursor_hash", sha(plan.get("cursor", {})) == plan.get("cursor_sha256"))
    for cut in sorted(cuts):
        row = prefix_rows.get(cut)
        if row is None:
            failures.append(f"prefix_missing:{cut}")
            continue
        language_share = {key: row["language"].get(key, 0)
                          / row["actual_tokens"] for key in LANGUAGES}
        domain_share = {key: row["domain"].get(key, 0)
                        / row["actual_tokens"] for key in DOMAINS}
        language_error = max(abs(language_share[key]
                                 - plan["language_target"][key] / TARGET) * 100
                             for key in LANGUAGES)
        domain_error = max(abs(domain_share[key]
                               - plan["domain_share_target"][key]) * 100
                           for key in DOMAINS)
        check(f"prefix_{cut}_within_1pp",
              language_error <= 1.0 and domain_error <= 1.0,
              {"max_language_error_pp": language_error,
               "max_domain_error_pp": domain_error,
               "actual_tokens": row["actual_tokens"]})
    passed = not failures
    result = {
        "schema": "splot-t0087-plan-verification-v2",
        "passed": passed,
        "failures": failures,
        "checks": checks,
        "content_tokens": total,
        "content_bytes": content_bytes,
        "blocks": len(block_ids),
        "segments": len(segment_ids),
        "truncated_segments": truncated,
        "language_tokens": dict(language_tokens),
        "domain_tokens": dict(domain_tokens),
        "cell_tokens": dict(cell_tokens),
        "natural_language_bytes": dict(natural_language),
        "pl_natural_share": expected_pl_share,
        "prefixes": {str(key): value for key, value in prefix_rows.items()},
        "test_text_read": False,
    }
    write(args.out, result)
    print(json.dumps({"passed": passed, "failures": failures,
                      "content_tokens": total, "blocks": len(block_ids),
                      "segments": len(segment_ids)}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
