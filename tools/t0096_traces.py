#!/usr/bin/env python3
"""T0096 physical retention arms over the T0094 adversarial traces.

The trace generator and full-prefix reference are reused unchanged from
T0094/001.  This module adds:

* a full BF16 reference cache (quality reference, not budget-matched),
* a qualified mixed INT8/BF16 reference cache (T0093 layout),
* precision-first arms with an exact retained-byte cap, and
* matched-computed Quest resident and page/token controls.

All budgets are fractions of the qualified mixed INT8/BF16 physical layout at
the same length, including per-token metadata and scales.  Transient single
page re-encode scratch is reported separately from the retained KV cap.
"""
from __future__ import annotations

import math
import time

import torch

from splot.retention import RetentionCache, retained_gqa_attention
from t0094_traces import (LANES, _probe_full, lane_token_bytes, make_trace,
                          run_reference)
from t0096_policy import ARMS, PrecisionArm, apply_precision_budget, arm_for

def _build_cache(owner, lane, page_size, codebook=None):
    from splot.long_context import E4M3Codebook
    return RetentionCache(
        owner, lane["spec"]["k_dtype"], kv_heads=2, head_dim=64, device="cpu",
        page_size=page_size, codebook=codebook or E4M3Codebook("cpu"),
        group_size=64, scale_dtype="float16",
        k_dtype=lane["spec"]["k_dtype"], v_dtype=lane["spec"]["v_dtype"],
        store_bounds=False)


def lane_bf16_token_bytes(_lane) -> int:
    return 2 * (2 * 64 * 2) + 16


def total_mixed_bytes(length: int) -> int:
    return sum(lane_token_bytes(lane) for lane in LANES) * length


def total_bf16_bytes(length: int) -> int:
    return sum(lane_bf16_token_bytes(lane) for lane in LANES) * length


def lane_budget(length: int, fraction: float, lane_index: int) -> int:
    total = total_mixed_bytes(length)
    share = lane_token_bytes(LANES[lane_index])
    return int(fraction * total * share / sum(
        lane_token_bytes(item) for item in LANES))


def run_full_bf16_reference(trace):
    owner = object()
    bf16_lanes = [{"keys": lane["keys"], "values": lane["values"],
                   "spec": {**lane["spec"], "k_dtype": "bf16",
                            "v_dtype": "bf16"}}
                  for lane in trace["lanes"]]
    caches = [_build_cache(owner, lane, 128) for lane in bf16_lanes]
    probes = {}
    started = time.perf_counter()
    for start in range(0, trace["length"], trace["chunk_size"]):
        end = min(start + trace["chunk_size"], trace["length"])
        positions = torch.arange(start, end)
        documents = trace["documents"][start:end]
        for lane_index, cache in enumerate(caches):
            lane = bf16_lanes[lane_index]
            cache.append(lane["keys"][start:end], lane["values"][start:end],
                         positions, documents)
        if end in trace["probes"]:
            position = end
            document = int(trace["documents"][position])
            for lane_index, cache in enumerate(caches):
                out, probs, k_pos, k_doc = _probe_full(
                    cache, trace["queries"][position], position, document,
                    read_end=end)
                probes.setdefault(lane_index, {})[position] = {
                    "y": out, "probs": probs, "positions": k_pos,
                    "documents": k_doc}
    return {"probes": probes, "seconds": time.perf_counter() - started,
            "caches": caches, "tier": "bf16",
            "resident_bytes": sum(cache.resident_bytes() for cache in caches)}


def _registry_update(registry, caches, cache_keys, page_size, length):
    for lane_index, cache in enumerate(caches):
        for page in cache.pages:
            if page.evicted:
                continue
            exposures = max(float(page.stats.get("exposures", 0.0)), 1e-9)
            if float(page.stats.get("mass", 0.0)) / exposures > \
                    2.0 / max(length, 1):
                if page.positions[page.live].numel() == 0:
                    continue
                for bucket in torch.unique(
                        page.positions[page.live] // page_size).tolist():
                    registry.setdefault(int(bucket), set()).add(
                        cache_keys[lane_index])
    if len(registry) > 4096:
        for bucket in sorted(registry)[:-4096]:
            del registry[bucket]


def run_precision_arm(trace, arm_name: str, fraction: float, *, page_size=128,
                      config=None, seed: int = 0, probe_hook=None,
                      full_bytes: int | None = None):
    """Run one matched physical arm and return per-probe retained sets."""
    if arm_name not in ARMS:
        raise ValueError("unknown precision arm")
    arm = arm_for(arm_name)
    owner = object()
    caches = [_build_cache(owner, lane, page_size)
              for lane in trace["lanes"]]
    registry = {}
    cache_keys = [lane["spec"]["key"] for lane in trace["lanes"]]
    caps = [lane_budget(trace["length"], fraction, index)
            for index in range(len(caches))]
    probe_data = {}
    decisions = 0
    selection_seconds = 0.0
    attended_keys = []
    records = []
    resident_max = [0 for _ in caches]
    peak_max = [0 for _ in caches]
    inadmissible = []
    evicted = 0
    demoted = 0
    compacted = 0
    blocked = None
    started_run = time.perf_counter()
    for start in range(0, trace["length"], trace["chunk_size"]):
        end = min(start + trace["chunk_size"], trace["length"])
        positions = torch.arange(start, end)
        documents = trace["documents"][start:end]
        for lane_index, cache in enumerate(caches):
            lane = trace["lanes"][lane_index]
            cache.append(lane["keys"][start:end], lane["values"][start:end],
                         positions, documents)
            retained_gqa_attention(
                trace["queries"][start:end], cache, positions, documents,
                torch.ones(end - start, dtype=torch.bool),
                query_indices=positions, query_tile=trace["chunk_size"],
                key_tile=2048, collect_stats=True, decay=0.5 ** (
                    (end - start) / (config.half_life if config else 512.0)))
        _registry_update(registry, caches, cache_keys, page_size,
                         trace["length"])
        for lane_index, cache in enumerate(caches):
            def recurrence(page, index=lane_index):
                positions_live = page.positions[page.live]
                if positions_live.numel() == 0:
                    return 0.0
                buckets = torch.unique(positions_live // page_size).tolist()
                if not buckets:
                    return 0.0
                values = [(len(registry.get(int(bucket), ())) - 1)
                          / (len(caches) - 1) for bucket in buckets]
                return float(sum(values) / len(values))
            started = time.perf_counter()
            try:
                record = apply_precision_budget(
                    cache, caps[lane_index], arm, config=config,
                    stream_seed=seed, decision=decisions,
                    cache_key=cache_keys[lane_index],
                    recurrence_fn=recurrence)
            except Exception as exc:
                blocked = type(exc).__name__ + ": " + str(exc)
                break
            selection_seconds += time.perf_counter() - started
            decisions += 1
            records.append(record)
            resident_max[lane_index] = max(
                resident_max[lane_index], int(record["resident_after"]))
            peak_max[lane_index] = max(
                peak_max[lane_index],
                int(record.get("peak_kv_bytes_after", 0)))
            evicted += len(record.get("evicted_pages", []))
            demoted += len(record.get("demoted_pages", []))
            compacted += len(record.get("token_compacted_pages", []))
            if not record.get("admissible", False) or not record.get(
                    "within_cap", True):
                inadmissible.append({
                    "decision": end, "lane": lane_index,
                    "reason": record.get("reason"),
                    "resident_after": record.get("resident_after"),
                    "cap_bytes": caps[lane_index]})
        if blocked:
            break
        if end in trace["probes"]:
            position = end
            for lane_index, cache in enumerate(caches):
                live = torch.zeros(trace["length"], dtype=torch.bool)
                live[cache.retained_positions()] = True
                y_arm = retained_gqa_attention(
                    trace["queries"][position:position + 1], cache,
                    torch.tensor([position]),
                    trace["documents"][position:position + 1],
                    torch.ones(1, dtype=torch.bool),
                    query_indices=torch.tensor([position]),
                    query_tile=1, key_tile=2048)
                probe_data.setdefault(position, {})[lane_index] = {
                    "y": y_arm[0], "live": live,
                    "retained_tokens": int(live.sum()),
                    "resident_bytes": int(cache.resident_bytes()),
                    "cap_bytes": int(caps[lane_index]),
                    "pages": len(cache.pages)}
                attended_keys.append(int(live.sum()))
                if probe_hook is not None:
                    probe_hook(lane_index, position, cache, y_arm[0])
    return {"probes": probe_data, "cache_keys": cache_keys, "caps": caps,
            "decisions": decisions, "evicted_pages": evicted,
            "demoted_pages": demoted, "token_compacted_pages": compacted,
            "selection_seconds": selection_seconds, "arm": arm.name,
            "mode": arm.mode, "prefill_seconds": time.perf_counter()
            - started_run, "blocked": blocked, "attended_keys": attended_keys,
            "records": records, "resident_max_by_lane": resident_max,
            "peak_kv_bytes_max_by_lane": peak_max,
            "resident_max": max(resident_max),
            "peak_kv_bytes_max": max(peak_max),
            "within_cap": all(resident_max[index] <= caps[index]
                              for index in range(len(caps))),
            "cap_max": max(caps),
            "inadmissible_decisions": inadmissible,
            "admissible_all": not inadmissible and blocked is None,
            "page_size": page_size, "fraction": fraction,
            "budget_basis": "qualified_mixed_int8_bf16",
            "full_mixed_bytes": total_mixed_bytes(trace["length"]),
            "full_bf16_bytes": total_bf16_bytes(trace["length"])}


def run_quest_resident(trace, fraction: float, *, page_size=128):
    """Full-storage matched-compute reference; never a memory-saving arm."""
    from t0094_traces import run_quest_resident as base
    return base(trace, fraction, page_size=page_size)


def evaluate(trace, reference, arm, policy, fraction):
    from t0094_traces import evaluate as base
    rows = base(trace, reference, arm, policy, fraction)
    for row in rows:
        row["budget_basis"] = arm.get("budget_basis")
        row["peak_kv_bytes_max"] = arm.get("peak_kv_bytes_max")
        row["demoted_pages_total"] = arm.get("demoted_pages")
        row["token_compacted_pages_total"] = arm.get("token_compacted_pages")
        row["inadmissible_decisions"] = arm.get("inadmissible_decisions", [])
        row["admissible_all"] = arm.get("admissible_all", False)
        row["within_cap"] = arm.get("within_cap", False)
    return rows


def aggregate(rows):
    from t0094_traces import aggregate as base
    return base(rows)
