"""T0087 attempt-004 constrained bilingual 100M block/position planner.

The planner treats language and domain as two marginal constraints and solves
a capacitated transportation problem over actual packed train segments.  It
does not invent a fixed language-by-domain quota: a domain may be supplied by
Polish or English as long as the declared language and domain marginals hold.
Selection is deterministic and segment-exact (at most one causal prefix mask
per cell), and the resulting ordered block schedule is independently verified
from the raw shards by ``t0087_plan_verify.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0089_common as streamlib

TARGET = 100_000_000
LANGUAGE_TARGET = {"pl": 40_000_000, "en": 60_000_000}
DOMAIN_TARGET = {
    "life_science": 0.28,
    "literature": 0.20,
    "social_science": 0.14,
    "history": 0.10,
    "physical_science": 0.08,
    "math": 0.06,
    "education": 0.05,
    "geography": 0.03,
    "systems": 0.03,
    "engineering": 0.01,
    "general": 0.02,
}
DECLARED_LANGUAGES = ("pl", "en")
DECLARED_DOMAINS = tuple(DOMAIN_TARGET)
STEM_DOMAINS = ("math", "physical_science", "systems", "engineering",
                "geography")
STEM_FIRST_DOMAINS = (
    "math", "physical_science", "systems", "engineering", "geography",
    "social_science", "history", "literature", "education", "general",
    "life_science",
)
NEUTRAL_SOURCES = {"tldr"}
NEUTRAL_DOMAINS = {"systems", "programming"}
SCHEMA = "splot-t0087-plan-v2"


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value, *, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    else:
        text = json.dumps(value, indent=2, sort_keys=True,
                          ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(value):
    data = value if isinstance(value, bytes) else canonical(value).encode()
    return hashlib.sha256(data).hexdigest()


def integer_targets(target, shares):
    values = {key: int(target * share) for key, share in shares.items()}
    remainder = target - sum(values.values())
    order = sorted(
        shares,
        key=lambda key: (-(target * shares[key] - int(target * shares[key])),
                         list(shares).index(key)))
    for key in order[:remainder]:
        values[key] += 1
    if sum(values.values()) != target:
        raise ValueError("integer target rounding failed")
    return values


class Edge:
    __slots__ = ("to", "reverse", "capacity", "flow")

    def __init__(self, to, reverse, capacity):
        self.to = to
        self.reverse = reverse
        self.capacity = int(capacity)
        self.flow = 0

    @property
    def remaining(self):
        return self.capacity - self.flow


class Dinic:
    def __init__(self, size):
        self.graph = [[] for _ in range(size)]

    def add_edge(self, source, target, capacity):
        forward = Edge(target, len(self.graph[target]), capacity)
        backward = Edge(source, len(self.graph[source]), 0)
        self.graph[source].append(forward)
        self.graph[target].append(backward)
        return forward

    def _levels(self, source, sink):
        levels = [-1] * len(self.graph)
        levels[source] = 0
        queue = [source]
        for node in queue:
            for edge in self.graph[node]:
                if edge.remaining > 0 and levels[edge.to] < 0:
                    levels[edge.to] = levels[node] + 1
                    queue.append(edge.to)
        return levels

    def _push(self, node, sink, amount, levels, cursor):
        if node == sink:
            return amount
        while cursor[node] < len(self.graph[node]):
            edge = self.graph[node][cursor[node]]
            if edge.remaining > 0 and levels[edge.to] == levels[node] + 1:
                sent = self._push(edge.to, sink,
                                  min(amount, edge.remaining), levels, cursor)
                if sent:
                    edge.flow += sent
                    self.graph[edge.to][edge.reverse].flow -= sent
                    return sent
            cursor[node] += 1
        return 0

    def max_flow(self, source, sink):
        total = 0
        while True:
            levels = self._levels(source, sink)
            if levels[sink] < 0:
                return total
            cursor = [0] * len(self.graph)
            while True:
                sent = self._push(source, sink, 1 << 62, levels, cursor)
                if not sent:
                    break
                total += sent


def transport(capacity, language_target, domain_target, domain_order=None):
    """Solve exact language/domain marginals over cell capacities.

    Returns a feasible allocation and the max-flow diagnostic.  The solver is
    deterministic: languages, domains and edges are inserted in the requested
    order.  ``domain_order`` only changes which feasible joint cell allocation
    is found; the declared marginals remain exact.
    """
    languages = list(language_target)
    domains = list(domain_order or domain_target)
    if set(domains) != set(domain_target):
        raise ValueError("domain order/target mismatch")
    if sum(language_target.values()) != sum(domain_target.values()):
        raise ValueError("language and domain targets differ")
    total_target = sum(domain_target.values())
    source = 0
    language_nodes = {key: 1 + index for index, key in enumerate(languages)}
    domain_nodes = {key: 1 + len(languages) + index
                    for index, key in enumerate(domains)}
    sink = 1 + len(languages) + len(domains)
    graph = Dinic(sink + 1)
    for language in languages:
        graph.add_edge(source, language_nodes[language],
                       language_target[language])
    cell_edges = {}
    for language in languages:
        for domain in domains:
            cell_edges[(language, domain)] = graph.add_edge(
                language_nodes[language], domain_nodes[domain],
                capacity.get((language, domain), 0))
    for domain in domains:
        graph.add_edge(domain_nodes[domain], sink, domain_target[domain])
    achievable = graph.max_flow(source, sink)
    allocation = {(language, domain): cell_edges[(language, domain)].flow
                  for language in languages for domain in domains}
    used_language = {language: sum(allocation[(language, domain)]
                                   for domain in domains)
                     for language in languages}
    used_domain = {domain: sum(allocation[(language, domain)]
                               for language in languages)
                   for domain in domains}
    spare = {(language, domain):
             capacity.get((language, domain), 0) - allocation[(language, domain)]
             for language in languages for domain in domains}
    feasible = achievable == total_target
    return {
        "feasible": feasible,
        "achievable_tokens": achievable,
        "target_tokens": total_target,
        "allocation": allocation,
        "used_language": used_language,
        "used_domain": used_domain,
        "language_deficit": {language: language_target[language]
                             - used_language[language]
                             for language in languages},
        "domain_deficit": {domain: domain_target[domain]
                           - used_domain[domain] for domain in domains},
        "total_shortfall": total_target - achievable,
        "spare": spare,
        "language_target": dict(language_target),
        "domain_target": dict(domain_target),
    }


class ShardCache:
    """Read-only bounded cache of the packed uint16 shards."""

    def __init__(self, root, shards):
        self.root = Path(root)
        self.shards = shards
        self.data = {}

    def tokens(self, ref):
        name = ref["shard"]
        if name not in self.data:
            path = self.root / name
            data = path.read_bytes()
            expected = self.shards[name]
            if len(data) != expected["bytes"]:
                raise ValueError("shard byte length mismatch")
            if hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError("shard SHA-256 mismatch")
            self.data[name] = data
        data = self.data[name]
        count = ref.get("count", ref.get("source_tokens"))
        start = ref["offset"] * 2
        end = start + count * 2
        raw = data[start:end]
        if len(raw) != count * 2:
            raise ValueError("segment read is truncated")
        return struct.unpack("<" + "H" * count, raw)


def natural_bytes(raw):
    """The same conservative natural-language byte rule as the admission oracle."""
    text = raw.decode("utf-8", "replace")
    if not text:
        return 0
    alpha = sum(char.isalpha() for char in text)
    symbol = sum((not char.isalnum()) and (not char.isspace())
                 for char in text)
    ratio = symbol / len(text)
    if ratio > 0.18 and alpha / len(text) < 0.55:
        return 0
    return len(raw)


def segment_prefix_bytes(tokens, table, take):
    return b"".join(table[token] for token in tokens[:take])


def prefer_pl_stem(allocation, capacity, language_target, domain_target):
    """Cycle-shift a feasible flow toward Polish STEM without moving marginals.

    A shift moves PL flow from a donor domain to a STEM domain and moves the
    same amount of EN flow from that STEM domain to an EN recipient with spare
    capacity.  Language and domain row/column sums are preserved exactly.
    """
    allocation = dict(allocation)
    donors = [domain for domain in DECLARED_DOMAINS
              if domain not in STEM_DOMAINS]
    recipients = [domain for domain in DECLARED_DOMAINS
                  if domain not in STEM_DOMAINS]
    shifts = []
    for stem in STEM_DOMAINS:
        while True:
            pl_spare = capacity.get(("pl", stem), 0) - allocation[("pl", stem)]
            if pl_spare <= 0:
                break
            donor = next((domain for domain in donors
                          if allocation[("pl", domain)] > 0
                          and capacity.get(("en", domain), 0)
                          - allocation[("en", domain)] > 0), None)
            if donor is None:
                break
            en_donor = allocation[("en", stem)]
            if en_donor <= 0:
                break
            recipient = donor
            delta = min(pl_spare, allocation[("pl", donor)], en_donor,
                        capacity.get(("en", recipient), 0)
                        - allocation[("en", recipient)])
            if delta <= 0:
                break
            allocation[("pl", donor)] -= delta
            allocation[("pl", stem)] += delta
            allocation[("en", stem)] -= delta
            allocation[("en", recipient)] += delta
            shifts.append({"stem": stem, "pl_donor": donor,
                           "en_recipient": recipient, "tokens": delta})
    return allocation, shifts


def build_inventory(stream, table):
    """Return per-cell segments plus full-corpus marginal diagnostics."""
    segment_rows = {}
    for page in stream.document_pages:
        if page["split"] != "train":
            continue
        raw = (stream.root / page["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != page["sha256"]:
            raise ValueError("document page hash mismatch")
        for line in raw.splitlines():
            row = json.loads(line)
            segment_rows[row["segment_id"]] = row
    cells = defaultdict(list)
    excluded = Counter()
    full_language = Counter()
    full_domain = Counter()
    full_natural_language = Counter()
    full_source = Counter()
    blocks = 0
    segments = 0
    shard_cache = ShardCache(stream.root, stream.shards)
    for block_id in stream.block_ids("train"):
        block = stream._block_record(block_id)
        if block["split"] != "train":
            raise ValueError("non-train block in train inventory")
        blocks += 1
        for ref in block["documents"]:
            meta = segment_rows.get(ref["segment_id"])
            if meta is None:
                raise ValueError("segment lacks a document-page row")
            if (meta["source_id"] is None or meta["domain"] != ref["domain"]
                    or meta["language"] != ref["language"]):
                raise ValueError("segment metadata mismatch")
            language = ref["language"]
            domain = ref["domain"]
            if not isinstance(language, str) or not isinstance(domain, str):
                raise ValueError("segment lacks explicit language/domain")
            tokens = shard_cache.tokens(ref)
            raw = segment_prefix_bytes(tokens, table, len(tokens))
            if hashlib.sha256(raw).hexdigest() != ref["content_sha256"]:
                raise ValueError("segment content hash mismatch")
            if len(raw) != ref["text_bytes"]:
                raise ValueError("segment byte count mismatch")
            natural = (0 if meta["source_id"] in NEUTRAL_SOURCES
                       or domain in NEUTRAL_DOMAINS
                       else natural_bytes(raw))
            full_language[language] += len(tokens)
            full_domain[domain] += len(tokens)
            full_source[meta["source_id"]] += len(tokens)
            if natural:
                full_natural_language[language] += natural
            if language not in DECLARED_LANGUAGES:
                excluded[f"language:{language}"] += len(tokens)
                continue
            if domain not in DOMAIN_TARGET:
                excluded[f"domain:{domain}"] += len(tokens)
                continue
            cells[(language, domain)].append({
                "block_id": block_id,
                "ordinal": ref["ordinal"],
                "segment_id": ref["segment_id"],
                "source_tokens": ref["count"],
                "text_bytes": ref["text_bytes"],
                "content_sha256": ref["content_sha256"],
                "source_id": meta["source_id"],
                "group_id": block["group_id"],
                "language": language,
                "domain": domain,
                "shard": ref["shard"],
                "offset": ref["offset"],
                "natural_bytes": natural,
            })
            segments += 1
    for cell in cells:
        cells[cell].sort(key=lambda row: (row["block_id"], row["ordinal"],
                                          row["segment_id"]))
    capacity = {cell: sum(row["source_tokens"] for row in rows)
                for cell, rows in cells.items()}
    return {
        "cells": cells,
        "capacity": capacity,
        "excluded": dict(excluded),
        "full_language": dict(full_language),
        "full_domain": dict(full_domain),
        "full_natural_language": dict(full_natural_language),
        "full_source": dict(full_source),
        "blocks": blocks,
        "segments": segments,
    }


def select_cell(rows, quota, table, *, cell, shard_cache=None):
    """Select whole segments, then one exact causal prefix for the remainder."""
    if quota < 0:
        raise ValueError("negative quota")
    selected = []
    remaining = quota
    for row in rows:
        if remaining <= 0:
            break
        take = min(remaining, row["source_tokens"])
        item = dict(row)
        item["take_tokens"] = take
        item["truncated"] = take != row["source_tokens"]
        if item["truncated"]:
            # Reconstruct only the one prefix per cell that is not a whole segment.
            if shard_cache is not None:
                tokens = shard_cache.tokens(row)
            else:
                shard_path = Path(cell["root"]) / row["shard"]
                data = shard_path.read_bytes()
                start = row["offset"] * 2
                tokens = struct.unpack(
                    "<" + "H" * row["source_tokens"],
                    data[start:start + row["source_tokens"] * 2])
            raw = segment_prefix_bytes(tokens, table, take)
            item["text_bytes"] = len(raw)
            item["content_sha256"] = hashlib.sha256(raw).hexdigest()
            item["natural_bytes"] = (
                0 if row["source_id"] in NEUTRAL_SOURCES
                or row["domain"] in NEUTRAL_DOMAINS else natural_bytes(raw))
        selected.append(item)
        remaining -= take
    if remaining != 0:
        raise ValueError(f"insufficient capacity for cell {cell['name']}")
    return selected


def order_blocks(selected, quota, target):
    """Deterministic token-deficit fair order; each block appears once."""
    quota = {(tuple(key.split(":")) if isinstance(key, str) else key): value
             for key, value in quota.items()}
    by_block = defaultdict(list)
    for item in selected:
        by_block[item["block_id"]].append(item)
    cell_order = [(language, domain) for language in DECLARED_LANGUAGES
                  for domain in DECLARED_DOMAINS]
    cell_rank = {cell: index for index, cell in enumerate(cell_order)}
    blocks_by_primary = defaultdict(list)
    for block_id, items in by_block.items():
        weights = Counter()
        for item in items:
            weights[(item["language"], item["domain"])] += item["take_tokens"]
        primary = min(weights, key=lambda cell: (-weights[cell],
                                                 cell_rank[cell]))
        blocks_by_primary[primary].append(block_id)
    for cell in blocks_by_primary:
        blocks_by_primary[cell].sort()
    cursor = {cell: 0 for cell in blocks_by_primary}
    served = Counter()
    served_total = 0
    ordered = []
    total_blocks = sum(len(rows) for rows in blocks_by_primary.values())
    typical = max(1, target // max(1, total_blocks))
    while True:
        candidates = [cell for cell in cell_order
                      if cursor.get(cell, 0) < len(blocks_by_primary.get(cell, []))]
        if not candidates:
            break
        cell = max(candidates, key=lambda value: (
            (served_total + typical) * quota.get(value, 0) / target
            - served[value], -cell_rank[value]))
        block_id = blocks_by_primary[cell][cursor[cell]]
        cursor[cell] += 1
        items = sorted(by_block[block_id],
                       key=lambda row: (row["ordinal"], row["segment_id"]))
        tokens = sum(item["take_tokens"] for item in items)
        entry = {
            "block_id": block_id,
            "tokens": tokens,
            "segments": items,
        }
        ordered.append(entry)
        for item in items:
            served[(item["language"], item["domain"])] += item["take_tokens"]
        served_total += tokens
    if served_total != target:
        raise ValueError("ordered selection does not sum to target")
    return ordered, cell_order


def prefix_shares(ordered, target, language_target, domain_target, cut):
    selected = []
    total = 0
    for block in ordered:
        if total >= cut:
            break
        selected.append(block)
        total += block["tokens"]
    language = Counter()
    domain = Counter()
    for block in selected:
        for item in block["segments"]:
            language[item["language"]] += item["take_tokens"]
            domain[item["domain"]] += item["take_tokens"]
    language_share = {key: language[key] / total for key in language_target}
    domain_share = {key: domain[key] / total for key in domain_target}
    language_error = max(abs(language_share[key]
                             - language_target[key] / sum(language_target.values()))
                         for key in language_target) * 100
    domain_error = max(abs(domain_share[key] - domain_target[key])
                       for key in domain_target) * 100
    return {
        "cut_tokens": cut,
        "actual_tokens": total,
        "overshoot_tokens": total - cut,
        "language_tokens": dict(language),
        "domain_tokens": dict(domain),
        "language_share": language_share,
        "domain_share": domain_share,
        "max_language_error_pp": language_error,
        "max_domain_error_pp": domain_error,
        "within_1pp": language_error <= 1.0 and domain_error <= 1.0,
    }


def summarize(plan):
    language = Counter()
    domain = Counter()
    cell = Counter()
    source = Counter()
    natural_language = Counter()
    content_bytes = 0
    truncated = 0
    blocks = len(plan["blocks"])
    segments = 0
    for block in plan["blocks"]:
        for item in block["segments"]:
            tokens = item["take_tokens"]
            language[item["language"]] += tokens
            domain[item["domain"]] += tokens
            cell[f"{item['language']}:{item['domain']}"] += tokens
            source[item["source_id"]] += tokens
            natural_language[item["language"]] += item["natural_bytes"]
            content_bytes += item["text_bytes"]
            segments += 1
            if item["truncated"]:
                truncated += 1
    total = sum(language.values())
    language_share = {key: language[key] / total for key in LANGUAGE_TARGET}
    domain_share = {key: domain[key] / total for key in DOMAIN_TARGET}
    language_error = max(abs(language_share[key]
                             - LANGUAGE_TARGET[key] / total) * 100
                         for key in LANGUAGE_TARGET)
    domain_error = max(abs(domain_share[key] - DOMAIN_TARGET[key]) * 100
                       for key in DOMAIN_TARGET)
    natural_total = sum(natural_language.values())
    return {
        "blocks": blocks,
        "segments": segments,
        "truncated_segments": truncated,
        "content_tokens": total,
        "content_bytes": content_bytes,
        "language_tokens": dict(language),
        "domain_tokens": dict(domain),
        "cell_tokens": dict(cell),
        "source_tokens": dict(source),
        "natural_language_bytes": dict(natural_language),
        "pl_natural_share": (natural_language["pl"] / natural_total
                             if natural_total else 0.0),
        "language_share": language_share,
        "domain_share": domain_share,
        "max_language_error_pp": language_error,
        "max_domain_error_pp": domain_error,
        "exact_target": total == plan["target_tokens"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-infeasible", action="store_true")
    parser.add_argument("--allocation-order", default="declared",
                        choices=("declared", "stem-first"))
    args = parser.parse_args()
    stream = streamlib.IndependentStream.open(args.stream,
                                              args.manifest_sha256)
    table, _ = bridge.load_token_table(args.stream / "token-bytes.json", 16384)
    inventory = build_inventory(stream, table)
    domain_target = integer_targets(TARGET, DOMAIN_TARGET)
    language_target = dict(LANGUAGE_TARGET)
    domain_order = (STEM_FIRST_DOMAINS if args.allocation_order == "stem-first"
                    else None)
    solved = transport(inventory["capacity"], language_target, domain_target,
                       domain_order=domain_order)
    stem_shifts = []
    if args.allocation_order == "stem-first":
        allocation, stem_shifts = prefer_pl_stem(
            solved["allocation"], inventory["capacity"], language_target,
            domain_target)
        solved["allocation"] = allocation
        solved["used_language"] = {
            language: sum(allocation[(language, domain)]
                          for domain in domain_target)
            for language in language_target}
        solved["used_domain"] = {
            domain: sum(allocation[(language, domain)]
                        for language in language_target)
            for domain in domain_target}
        solved["spare"] = {
            (language, domain): inventory["capacity"].get((language, domain), 0)
            - allocation[(language, domain)]
            for language in language_target for domain in domain_target}
    base = {
        "schema": SCHEMA,
        "target_tokens": TARGET,
        "language_target": language_target,
        "domain_target": domain_target,
        "domain_share_target": DOMAIN_TARGET,
        "allocation_order": args.allocation_order,
        "stem_shifts": stem_shifts,
        "capacities": {f"{language}:{domain}": value
                       for (language, domain), value in sorted(
                           inventory["capacity"].items())},
        "full_corpus": {
            "content_tokens": sum(inventory["full_language"].values()),
            "language_tokens": inventory["full_language"],
            "domain_tokens": inventory["full_domain"],
            "natural_language_bytes": inventory["full_natural_language"],
            "source_tokens": inventory["full_source"],
            "excluded": inventory["excluded"],
            "blocks": inventory["blocks"],
            "segments": inventory["segments"],
        },
        "transport": {
            "feasible": solved["feasible"],
            "achievable_tokens": solved["achievable_tokens"],
            "total_shortfall": solved["total_shortfall"],
            "language_deficit": solved["language_deficit"],
            "domain_deficit": solved["domain_deficit"],
            "allocation": {f"{language}:{domain}": value
                           for (language, domain), value in sorted(
                               solved["allocation"].items())},
        },
        "training_performed": False,
        "test_blocks_read": False,
    }
    if not solved["feasible"]:
        base["status"] = "infeasible"
        base["deficits"] = {
            "language": solved["language_deficit"],
            "domain": solved["domain_deficit"],
            "total_shortfall": solved["total_shortfall"],
            "spare": {f"{language}:{domain}": value
                      for (language, domain), value in sorted(
                          solved["spare"].items()) if value},
        }
        base["plan_sha256"] = sha(base)
        write(args.out / "plan.json", base, compact=True)
        write(args.out / "plan-summary.json", {
            "schema": "splot-t0087-plan-summary-v2",
            "status": "infeasible",
            "target_tokens": TARGET,
            "deficits": base["deficits"],
            "plan_sha256": base["plan_sha256"],
            "training_performed": False,
        })
        print(json.dumps(base["deficits"], indent=2, sort_keys=True))
        return 0 if args.allow_infeasible else 2
    selected = []
    prefix_cache = ShardCache(args.stream, stream.shards)
    for (language, domain) in ((language, domain)
                               for language in DECLARED_LANGUAGES
                               for domain in DECLARED_DOMAINS):
        quota = solved["allocation"].get((language, domain), 0)
        if not quota:
            continue
        rows = inventory["cells"].get((language, domain), [])
        if not rows:
            raise SystemExit(f"missing cell rows for {language}:{domain}")
        cell = {"name": f"{language}:{domain}", "root": args.stream}
        selected.extend(select_cell(rows, quota, table, cell=cell,
                                    shard_cache=prefix_cache))
    ordered, cell_order = order_blocks(selected, solved["allocation"], TARGET)
    plan = dict(base)
    plan.update({
        "schema": SCHEMA,
        "status": "feasible",
        "allocation": {f"{language}:{domain}": value
                       for (language, domain), value in solved["allocation"].items()},
        "cell_order": [f"{language}:{domain}"
                       for language, domain in cell_order],
        "blocks": ordered,
        "selection_rule": (
            "Transportation allocation over declared language and domain "
            "marginals; deterministic per-cell whole segments plus one exact "
            "causal prefix; token-deficit fair block order; no replacement."),
        "label_mask_rule": (
            "A truncated segment takes its first take_tokens content positions; "
            "labels after that prefix are ignored (terminal causal mask)."),
        "cursor": {
            "start_block_index": 0,
            "start_token_offset": 0,
            "restart": "resume from the ordered block index and token offset; "
                       "recompute the plan hash before reading",
        },
    })
    plan["summary"] = summarize(plan)
    plan["prefixes"] = {
        str(cut): prefix_shares(ordered, TARGET, LANGUAGE_TARGET,
                                DOMAIN_TARGET, cut)
        for cut in (25_000_000, 50_000_000)
    }
    plan["ordered_block_sha256"] = sha([
        {"block_id": block["block_id"],
         "segments": [{key: item[key] for key in (
             "segment_id", "take_tokens", "language", "domain",
             "content_sha256")} for item in block["segments"]]}
        for block in ordered])
    plan["cursor_sha256"] = sha(plan["cursor"])
    plan["plan_sha256"] = sha({key: value for key, value in plan.items()
                               if key != "plan_sha256"})
    write(args.out / "plan.json", plan, compact=True)
    summary = {
        "schema": "splot-t0087-plan-summary-v2",
        "status": "feasible",
        "target_tokens": TARGET,
        "plan_sha256": plan["plan_sha256"],
        "ordered_block_sha256": plan["ordered_block_sha256"],
        "cursor_sha256": plan["cursor_sha256"],
        "summary": plan["summary"],
        "prefixes": plan["prefixes"],
        "transport": plan["transport"],
        "full_corpus": plan["full_corpus"],
        "training_performed": False,
    }
    write(args.out / "plan-summary.json", summary)
    print(json.dumps({
        "status": "feasible",
        "plan_sha256": plan["plan_sha256"],
        "summary": plan["summary"],
        "prefixes": {key: {"within_1pp": value["within_1pp"],
                           "max_domain_error_pp": value["max_domain_error_pp"],
                           "max_language_error_pp": value["max_language_error_pp"]}
                     for key, value in plan["prefixes"].items()},
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
