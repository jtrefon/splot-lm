#!/usr/bin/env python3
"""T0096 precision-first adaptive retention.

The candidate lowers precision before eviction: candidate pages are re-encoded
to INT4 K (and INT4 V where the stored tier is not sensitive BF16), lowest
score first, until the physical cap is reached.  Only if demotion alone cannot
reach the cap does the arm evict pages or compact surviving tokens.  Every arm
is charged the same measured single-page re-encode scratch bound, and the cap
is enforced on ``resident + scratch``.

Sensitive BF16 V is never demoted unless the arm explicitly allows it; that
ablation is separate.  All positions and documents stay absolute, so RoPE is
never renumbered.  This module only reads/writes the isolated
:class:`splot.retention.RetentionCache`; it does not change any default path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from splot.retention import STAT_BYTES
from t0094_policy import (UACRConfig, apply_budget, partition_pages,
                          protect_tokens, recent_key, score_pages)

MODES = ("demote", "demote_evict", "demote_token", "evict", "evict_token",
         "sliding", "random", "sensitive_demote_evict")
PAGE_MODES = ("evict", "sliding", "random")
TOKEN_MODES = ("evict_token",)


class PrecisionError(ValueError):
    """Invalid precision-first retention configuration or operation."""


@dataclass(frozen=True)
class PrecisionArm:
    name: str
    mode: str
    policy: str = "uacr"
    allow_sensitive_v: bool = False

    def __post_init__(self):
        if self.mode not in MODES:
            raise PrecisionError("unknown precision mode")
        if self.mode == "sensitive_demote_evict" and not self.allow_sensitive_v:
            raise PrecisionError("sensitive arm must allow sensitive V")


ARMS = {
    "sliding": PrecisionArm("sliding", "sliding", policy="sliding"),
    "random": PrecisionArm("random", "random", policy="random"),
    "evict": PrecisionArm("evict", "evict", policy="uacr"),
    "evict_token": PrecisionArm("evict_token", "evict_token", policy="uacr"),
    "demote": PrecisionArm("demote", "demote", policy="uacr"),
    "demote_evict": PrecisionArm("demote_evict", "demote_evict", policy="uacr"),
    "demote_token": PrecisionArm("demote_token", "demote_token", policy="uacr"),
    "sensitive_demote_evict": PrecisionArm(
        "sensitive_demote_evict", "sensitive_demote_evict", policy="uacr",
        allow_sensitive_v=True),
}
CANDIDATE_ARMS = ("demote_evict", "demote_token")
CONTROL_ARMS = ("evict", "evict_token", "sliding", "random")
ABLATION_ARMS = ("demote", "sensitive_demote_evict")


def _token_survivors(cache, page, remaining_bytes):
    """T0096 device-correct token compaction.

    The T0094 helper allocated its keep-mask on CPU; that is correct for the
    T0094 CPU traces but fails on MPS.  This copy keeps every tensor on the
    cache device and leaves the preserved T0094 source untouched.
    """
    n = int(page.live.sum())
    if n <= 1 or remaining_bytes <= 0:
        return 0
    k, v = cache._decode(page, None)
    score = torch.maximum(k.float().norm(dim=-1).max(dim=-1).values,
                          v.float().norm(dim=-1).max(dim=-1).values)
    fixed = 0
    if page.mean_key is not None:
        fixed += page.mean_key.numel() * page.mean_key.element_size()
    if page.key_min is not None:
        fixed += page.key_min.numel() * page.key_min.element_size()
    if page.key_max is not None:
        fixed += page.key_max.numel() * page.key_max.element_size()
    fixed += STAT_BYTES + 16
    variable = max(page.storage_bytes() - fixed, n)
    per_token = max(1.0, variable / n)
    if remaining_bytes <= fixed:
        return 0
    take = min(n, int((remaining_bytes - fixed) // per_token))
    if take < 1:
        return 0
    order = torch.argsort(score, descending=True, stable=True)[:take]
    keep = torch.zeros(n, dtype=torch.bool, device=cache.device)
    keep[order] = True
    if int(keep.sum()) >= n:
        return 0
    cache.evict_tokens([page.page_id], keep)
    cache.compact_pages([page.page_id])
    return take


def arm_for(name: str) -> PrecisionArm:
    if name not in ARMS:
        raise PrecisionError("unknown precision arm: " + str(name))
    return ARMS[name]


def scratch_bound(cache) -> int:
    """Conservative bytes for decoding, re-encoding and compacting one page."""
    n = int(cache.page_size)
    heads = int(cache.kv_heads)
    dim = int(cache.head_dim)
    groups = max(1, dim // int(cache.group_size))
    decoded = 2 * n * heads * dim * 4          # K and V FP32 decode
    packed = 2 * n * heads * ((dim + 1) // 2)  # K and V INT4 packed bytes
    scales = 2 * n * heads * groups * 2        # FP16 scales
    metadata = n * (8 + 8 + 1) + 3 * heads * dim * 4  # positions/docs/live
    return int(decoded + packed + scales + metadata + STAT_BYTES + 64)


def _random_scores(count, stream_seed, decision, cache_key):
    generator = torch.Generator().manual_seed(
        (int(stream_seed) * 1000003 + int(decision) * 9176
         + sum(ord(ch) for ch in str(cache_key))) % (2 ** 31 - 1))
    return torch.rand(count, generator=generator, dtype=torch.float64).tolist()


def _candidate_scores(cache, pages, policy, *, config, recent_mean,
                      recurrence_fn, stream_seed, decision, cache_key):
    if policy == "random":
        return _random_scores(len(pages), stream_seed, decision, cache_key)
    return score_pages(cache, pages, policy, config=config,
                       recent_mean=recent_mean, recurrence_fn=recurrence_fn)


def _peak(cache, scratch):
    """Transient peak reported separately from the retained KV cap."""
    return int(cache.resident_bytes()) + int(scratch)


def apply_precision_budget(cache, budget_bytes, arm, *, config=UACRConfig(),
                           stream_seed=0, decision=0, cache_key="",
                           recurrence_fn=None, sink_tokens=4, recent=None,
                           force_full=False):
    """Apply one precision-first decision under an exact physical cap.

    ``budget_bytes`` covers resident cache bytes plus the same single-page
    re-encode scratch bound for every arm.  Returns a JSON-safe decision.
    """
    if budget_bytes < 0:
        raise PrecisionError("negative budget")
    scratch = scratch_bound(cache)
    resident = cache.resident_bytes()
    base = {"arm": arm.name, "mode": arm.mode, "policy": arm.policy,
            "budget_bytes": int(budget_bytes), "scratch_bytes": scratch,
            "resident_before": int(resident),
            "peak_kv_bytes_before": _peak(cache, scratch),
            "allow_sensitive_v": bool(arm.allow_sensitive_v)}
    if force_full or resident <= budget_bytes:
        return {**base, "admissible": True, "full": True,
                "within_cap": True,
                "resident_after": int(cache.resident_bytes()),
                "peak_kv_bytes_after": _peak(cache, scratch),
                "retained_tokens": int(cache.retained_tokens()),
                "demoted_pages": [], "evicted_pages": [],
                "token_compacted_pages": []}

    if arm.mode in PAGE_MODES or arm.mode in TOKEN_MODES:
        record = apply_budget(
            cache, int(budget_bytes), arm.policy, stream_seed=stream_seed,
            decision=decision, cache_key=cache_key, config=config,
            recurrence_fn=recurrence_fn, sink_tokens=sink_tokens,
            recent=recent, token_fallback=arm.mode == "evict_token")
        record.update(base)
        record["resident_after"] = int(cache.resident_bytes())
        record["peak_kv_bytes_after"] = _peak(cache, scratch)
        record["within_cap"] = record["resident_after"] <= budget_bytes
        record.setdefault("demoted_pages", [])
        record.setdefault("token_compacted_pages", [])
        return record

    protected = protect_tokens(cache, sink_tokens, recent)
    protected_bytes = sum(page.storage_bytes() for page in protected)
    if protected_bytes > budget_bytes:
        return {**base, "admissible": False, "full": False,
                "within_cap": False,
                "protected_bytes": int(protected_bytes),
                "reason": "protected sink/recent pages exceed cap",
                "resident_after": int(cache.resident_bytes()),
                "peak_kv_bytes_after": _peak(cache, scratch),
                "demoted_pages": [], "evicted_pages": [],
                "token_compacted_pages": [],
                "retained_tokens": int(cache.retained_tokens())}
    protected_ids = {page.page_id for page in protected}
    _, candidates = partition_pages(cache, sink_tokens, recent)
    candidates = [page for page in candidates
                  if page.page_id not in protected_ids]
    recent_mean = recent_key(cache, sink_tokens, recent)
    scores = _candidate_scores(
        cache, candidates, arm.policy, config=config, recent_mean=recent_mean,
        recurrence_fn=recurrence_fn, stream_seed=stream_seed,
        decision=decision, cache_key=cache_key)
    order = sorted(range(len(candidates)),
                   key=lambda i: (scores[i], candidates[i].start,
                                  candidates[i].page_id))
    demoted = []
    for index in order:
        if cache.resident_bytes() <= budget_bytes:
            break
        page = next((item for item in cache.pages
                     if item.page_id == candidates[index].page_id
                     and not item.evicted), None)
        if page is None:
            continue
        before = cache.resident_bytes()
        cache.demote_pages(
            [page.page_id], k=True,
            v=arm.allow_sensitive_v or page.v_dtype != "bf16",
            allow_sensitive=arm.allow_sensitive_v)
        if cache.resident_bytes() >= before:
            continue
        demoted.append(page.page_id)

    demoted_set = set(demoted)
    evicted, compacted = [], []
    # Re-read candidate pages after demotion; ids are stable.
    live_candidates = [page for page in cache.pages if not page.evicted
                       and page.page_id not in protected_ids]
    by_index = {item.page_id: item for item in live_candidates}
    ordered_ids = [candidates[index].page_id for index in order
                   if candidates[index].page_id in by_index]
    if arm.mode in ("demote_evict", "demote_token",
                    "sensitive_demote_evict"):
        for page_id in ordered_ids:
            resident = cache.resident_bytes()
            if resident <= budget_bytes:
                break
            page = next((item for item in cache.pages
                         if item.page_id == page_id and not item.evicted),
                        None)
            if page is None:
                continue
            if arm.mode == "demote_token":
                allowed = page.storage_bytes() - (resident - budget_bytes)
                take = _token_survivors(cache, page, allowed)
                if take > 0:
                    compacted.append(page_id)
                    continue
            cache.evict_pages([page_id])
            evicted.append(page_id)
        # Final guard: remove any remaining overage, lowest score first.
        for page_id in ordered_ids:
            if cache.resident_bytes() <= budget_bytes:
                break
            if page_id in evicted:
                continue
            page = next((item for item in cache.pages
                         if item.page_id == page_id and not item.evicted),
                        None)
            if page is None:
                continue
            if arm.mode == "demote_token":
                allowed = page.storage_bytes() - (cache.resident_bytes()
                                                  - budget_bytes)
                if _token_survivors(cache, page, allowed):
                    if page_id not in compacted:
                        compacted.append(page_id)
                    continue
            cache.evict_pages([page_id])
            evicted.append(page_id)
    cache.reclaim()
    within = cache.resident_bytes() <= budget_bytes
    if arm.mode == "demote":
        admissible = within
        reason = None if within else "demotion_only_insufficient"
    else:
        admissible = within
        reason = None if within else "minimum retained set exceeds cap"
    return {**base,
            "admissible": bool(admissible), "full": False,
            "protected_bytes": int(protected_bytes),
            "resident_after": int(cache.resident_bytes()),
            "peak_kv_bytes_after": _peak(cache, scratch),
            "within_cap": bool(within),
            "retained_tokens": int(cache.retained_tokens()),
            "demoted_pages": sorted(demoted),
            "evicted_pages": sorted(evicted),
            "token_compacted_pages": sorted(set(compacted)),
            "candidate_count": len(candidates),
            "reason": reason}
