#!/usr/bin/env python3
"""T0094 retention policies: age, random, H2O-like, Quest-derived and UACR.

Policies only see online-available per-page statistics produced by retained
attention.  Full future attention is never an input.  The Quest-derived arm
uses the last observed query bound and is explicitly a derived control, not
the published Quest policy (which retains full storage).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from splot.retention import STAT_BYTES

POLICIES = ("sliding", "random", "h2o_like", "quest_evict", "uacr")
SINK_TOKENS = 4
RECENT_FRACTION = 1.0 / 16.0
RECENT_MIN = 32
RECENT_MAX = 256


@dataclass(frozen=True)
class UACRConfig:
    a_value: float = 0.5
    b_uncertainty: float = 0.25
    c_recent: float = 0.5
    d_recurrence: float = 0.25
    e_salience: float = 0.5
    half_life: float = 512.0

    def as_tuple(self):
        return (self.a_value, self.b_uncertainty, self.c_recent,
                self.d_recurrence, self.e_salience, self.half_life)


DEFAULT_CONFIG = UACRConfig()
CALIBRATION_GRID = [
    UACRConfig(a, b, c, d, e)
    for a in (0.0, 0.5, 1.0)
    for b in (0.0, 0.25)
    for c in (0.0, 0.5)
    for d in (0.0, 0.25)
    for e in (0.0, 0.5, 1.0)
]


def recent_tokens(length: int) -> int:
    value = int(round(length * RECENT_FRACTION))
    return max(RECENT_MIN, min(RECENT_MAX, value))


def decay_for(route_interval: int, half_life: float) -> float:
    if route_interval <= 0:
        raise ValueError("route interval must be positive")
    return float(0.5 ** (route_interval / half_life))


def _z(values):
    tensor = torch.tensor(values, dtype=torch.float64)
    if tensor.numel() == 0:
        return tensor
    mean = tensor.mean()
    std = tensor.std(unbiased=False)
    if float(std) < 1e-12:
        return torch.zeros_like(tensor)
    return (tensor - mean) / std


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().float()
    b = b.flatten().float()
    denom = float(a.norm() * b.norm())
    if denom < 1e-12:
        return 0.0
    return float(torch.dot(a, b) / denom)


def partition_pages(cache, sink_tokens=SINK_TOKENS, recent=None):
    """Return ``(protected, candidates)`` using absolute positions only."""
    if recent is None:
        recent = recent_tokens(cache.length)
    protected, candidates = [], []
    for page in cache.pages:
        if page.evicted:
            continue
        positions = page.positions[page.live]
        if positions.numel() == 0:
            continue
        if bool((positions < sink_tokens).any()) \
                or bool((positions >= cache.length - recent).any()):
            protected.append(page)
        else:
            candidates.append(page)
    return protected, candidates


def protect_tokens(cache, sink_tokens=SINK_TOKENS, recent=None):
    """Split protected sink/recent tokens from adjacent candidate tokens."""
    if recent is None:
        recent = recent_tokens(cache.length)
    protected, _ = partition_pages(cache, sink_tokens, recent)
    changed = []
    for page in protected:
        positions = page.positions
        keep = ((positions < sink_tokens)
                | (positions >= cache.length - recent)) & page.live
        drop = page.live & ~keep
        if bool(drop.any()) and bool(keep.any()):
            cache.split_off(page.page_id, drop)
            changed.append(page.page_id)
        elif bool(keep.any()) and int(keep.sum()) < int(page.live.sum()):
            cache.evict_tokens([page.page_id], keep)
            changed.append(page.page_id)
    if changed:
        cache.compact_pages(changed)
    return partition_pages(cache, sink_tokens, recent)[0]


def recent_key(cache, sink_tokens=SINK_TOKENS, recent=None):
    if recent is None:
        recent = recent_tokens(cache.length)
    total = 0
    acc = None
    for page in cache.pages:
        if page.evicted or page.mean_key is None:
            continue
        positions = page.positions[page.live]
        if positions.numel() == 0:
            continue
        weight = int((positions >= cache.length - recent).sum())
        if weight == 0:
            continue
        total += weight
        contribution = page.mean_key.float() * weight
        acc = contribution if acc is None else acc + contribution
    if acc is None or total == 0:
        return None
    return acc / total


def page_features(cache, page, recent_mean=None, recurrence=0.0):
    stats = page.stats
    exposures = max(float(stats.get("exposures", 0.0)), 1e-9)
    mass = float(stats.get("mass", 0.0)) / exposures
    value = float(stats.get("value", 0.0)) / exposures
    uncertainty = float(stats.get("var", 0.0))
    recency = 0.0
    if recent_mean is not None and page.mean_key is not None:
        recency = _cosine(page.mean_key, recent_mean)
    return {"mass": mass, "value": value, "uncertainty": uncertainty,
            "recency": recency, "recurrence": float(recurrence),
            "salience": max(float(page.key_norm_max),
                            float(page.value_norm_max))}


def score_pages(cache, pages, policy, *, config=DEFAULT_CONFIG,
                recent_mean=None, recurrence_fn=None):
    if policy == "sliding":
        return [float(page.start) for page in pages]
    if policy == "random":
        raise ValueError("random scores require an explicit generator")
    if policy == "h2o_like":
        return [float(page.stats.get("mass", 0.0))
                / max(float(page.stats.get("exposures", 0.0)), 1e-9)
                for page in pages]
    if policy == "quest_evict":
        return [float(page.stats.get("bound", 0.0)) for page in pages]
    if policy != "uacr":
        raise ValueError("unknown policy")
    features = []
    for page in pages:
        recurrence = 0.0 if recurrence_fn is None else recurrence_fn(page)
        features.append(page_features(cache, page, recent_mean, recurrence))
    mass = _z([item["mass"] for item in features])
    value = _z([item["value"] for item in features])
    uncertainty = _z([item["uncertainty"] for item in features])
    recency = _z([item["recency"] for item in features])
    recurrence = _z([item["recurrence"] for item in features])
    salience = _z([item["salience"] for item in features])
    score = mass + config.a_value * value \
        + config.b_uncertainty * uncertainty \
        + config.c_recent * recency \
        + config.d_recurrence * recurrence \
        + config.e_salience * salience
    return [float(item) for item in score]


def apply_budget(cache, budget_bytes, policy, *, stream_seed=0,
                 decision=0, cache_key="", config=DEFAULT_CONFIG,
                 recurrence_fn=None, sink_tokens=SINK_TOKENS,
                 recent=None, routing_interval=256, force_full=False,
                 collect_scores=False, token_fallback=False):
    """Protect sinks/recent, score candidates and evict to the byte cap.

    Returns a small JSON-safe decision record.  ``budget_bytes`` is the exact
    physical cap for this cache.  If protected pages alone exceed it the
    decision is inadmissible and no eviction is substituted.
    """
    resident = cache.resident_bytes()
    if force_full or budget_bytes >= resident:
        return {"policy": policy, "admissible": True, "full": True,
                "budget_bytes": int(budget_bytes),
                "resident_before": int(resident),
                "resident_after": int(cache.resident_bytes()),
                "retained_tokens": int(cache.retained_tokens()),
                "evicted_pages": [], "scores": {}}
    protected = protect_tokens(cache, sink_tokens, recent)
    protected_bytes = sum(page.storage_bytes() for page in protected)
    if protected_bytes > budget_bytes:
        return {"policy": policy, "admissible": False, "full": False,
                "budget_bytes": int(budget_bytes),
                "protected_bytes": int(protected_bytes),
                "resident_before": int(resident),
                "resident_after": int(cache.resident_bytes()),
                "retained_tokens": int(cache.retained_tokens()),
                "reason": "protected sink/recent pages exceed cap",
                "evicted_pages": [], "scores": {}}
    _, candidates = partition_pages(cache, sink_tokens, recent)
    candidates = [page for page in candidates if page.page_id
                  not in {item.page_id for item in protected}]
    recent_mean = recent_key(cache, sink_tokens, recent)
    if policy == "random":
        generator = torch.Generator().manual_seed(
            (int(stream_seed) * 1000003 + int(decision) * 9176
             + sum(ord(ch) for ch in str(cache_key))) % (2 ** 31 - 1))
        scores = torch.rand(len(candidates), generator=generator,
                            dtype=torch.float64).tolist()
    else:
        scores = score_pages(cache, candidates, policy, config=config,
                             recent_mean=recent_mean,
                             recurrence_fn=recurrence_fn)
    order = sorted(range(len(candidates)),
                   key=lambda i: (-scores[i], candidates[i].start,
                                  candidates[i].page_id))
    remaining = budget_bytes - protected_bytes
    kept, evicted = [], []
    token_compacted = []
    used = 0
    for index in order:
        page = candidates[index]
        size = page.storage_bytes()
        if used + size <= remaining:
            kept.append(page.page_id)
            used += size
        elif token_fallback and remaining - used > 0:
            take = _token_survivors(cache, page, remaining - used)
            if take > 0:
                kept.append(page.page_id)
                token_compacted.append(page.page_id)
                used += page.storage_bytes()
            else:
                evicted.append(page.page_id)
        else:
            evicted.append(page.page_id)
    if evicted:
        cache.evict_pages(evicted)
    while cache.resident_bytes() > budget_bytes and kept:
        victim = kept[-1]
        page = next((item for item in cache.pages
                     if item.page_id == victim and not item.evicted), None)
        reduced = False
        if page is not None and token_fallback:
            reduced = _reduce_page(
                cache, page, cache.resident_bytes() - budget_bytes)
        if reduced:
            continue
        kept.pop()
        cache.evict_pages([victim])
        evicted.append(victim)
    if token_compacted:
        token_compacted = [page_id for page_id in token_compacted
                           if page_id in kept]
    cache.reclaim()
    record = {
        "policy": policy,
        "admissible": True,
        "full": False,
        "budget_bytes": int(budget_bytes),
        "protected_bytes": int(protected_bytes),
        "resident_before": int(resident),
        "resident_after": int(cache.resident_bytes()),
        "retained_tokens": int(cache.retained_tokens()),
        "evicted_pages": list(evicted),
        "kept_pages": list(kept),
        "token_compacted_pages": list(token_compacted),
        "candidate_count": len(candidates),
    }
    if collect_scores:
        record["scores"] = {
            str(page.page_id): float(score)
            for page, score in zip(candidates, scores)}
        record["features"] = {
            str(page.page_id): page_features(
                cache, page, recent_mean,
                0.0 if recurrence_fn is None else recurrence_fn(page))
            for page in candidates}
    return record


def page_bound(cache, query: torch.Tensor, page_ids=None):
    """Quest-style upper bound from stored min/max keys.

    ``query`` is ``[Q, q_heads, D]`` post-RoPE.  Returns a dict page_id ->
    score.  This is only used by the Quest-derived/resident controls.
    """
    if not cache.store_bounds:
        raise ValueError("Quest bound requires store_bounds=True")
    heads = cache.kv_heads
    q_heads = query.shape[1]
    group = q_heads // heads
    d = cache.head_dim
    q = query.float().reshape(query.shape[0], heads, group, d)
    selected = [page for page in cache.pages
                if not page.evicted and page.key_min is not None
                and (page_ids is None or page.page_id in page_ids)]
    if not selected:
        return {}
    mins = torch.stack([page.key_min.float() for page in selected], dim=0)
    maxs = torch.stack([page.key_max.float() for page in selected], dim=0)
    # [pages, heads, d]; query [Q, heads, group, d]
    mins = mins.permute(1, 0, 2)
    maxs = maxs.permute(1, 0, 2)
    q_flat = q.reshape(q.shape[0], heads, group, d).permute(1, 0, 2, 3).reshape(
        heads, q.shape[0] * group, d)
    left = torch.einsum("hmd,hpd->hmp", q_flat, mins)
    right = torch.einsum("hmd,hpd->hmp", q_flat, maxs)
    upper = torch.maximum(left, right).amax(dim=1).mean(dim=0) / math.sqrt(d)
    return {page.page_id: float(upper[index])
            for index, page in enumerate(selected)}


def apply_demotion(cache, budget_bytes, policy, *, config=DEFAULT_CONFIG,
                   recurrence_fn=None, sink_tokens=SINK_TOKENS,
                   recent=None, stream_seed=0, decision=0, cache_key="",
                   allow_sensitive=False):
    """Protect sinks/recent and demote the lowest-scoring candidate pages.

    K is always demoted to INT4.  V is demoted only when the page is not the
    sensitive BF16 V tier; otherwise V stays at its stored precision.
    """
    resident = cache.resident_bytes()
    if budget_bytes >= resident:
        return {"policy": policy, "admissible": True, "full": True,
                "budget_bytes": int(budget_bytes),
                "resident_before": int(resident),
                "resident_after": int(resident),
                "demoted_pages": [], "retained_tokens": int(
                    cache.retained_tokens())}
    protected = protect_tokens(cache, sink_tokens, recent)
    protected_bytes = sum(page.storage_bytes() for page in protected)
    if protected_bytes > budget_bytes:
        return {"policy": policy, "admissible": False, "full": False,
                "budget_bytes": int(budget_bytes),
                "protected_bytes": int(protected_bytes),
                "resident_before": int(resident),
                "resident_after": int(cache.resident_bytes()),
                "demoted_pages": [], "retained_tokens": int(
                    cache.retained_tokens()),
                "reason": "protected sink/recent pages exceed cap"}
    _, candidates = partition_pages(cache, sink_tokens, recent)
    protected_ids = {page.page_id for page in protected}
    candidates = [page for page in candidates
                  if page.page_id not in protected_ids]
    recent_mean = recent_key(cache, sink_tokens, recent)
    if policy == "random_demote":
        generator = torch.Generator().manual_seed(
            (int(stream_seed) * 1000003 + int(decision) * 9176
             + sum(ord(ch) for ch in str(cache_key))) % (2 ** 31 - 1))
        scores = torch.rand(len(candidates), generator=generator,
                            dtype=torch.float64).tolist()
    else:
        scores = score_pages(cache, candidates, policy, config=config,
                             recent_mean=recent_mean,
                             recurrence_fn=recurrence_fn)
    order = sorted(range(len(candidates)),
                   key=lambda i: (scores[i], candidates[i].start,
                                  candidates[i].page_id))
    demoted = []
    for index in order:
        if cache.resident_bytes() <= budget_bytes:
            break
        page = candidates[index]
        cache.demote_pages(
            [page.page_id], k=True,
            v=allow_sensitive or page.v_dtype != "bf16",
            allow_sensitive=allow_sensitive)
        demoted.append(page.page_id)
    cache.reclaim()
    over = cache.resident_bytes() > budget_bytes
    return {"policy": policy, "admissible": not over, "full": False,
            "budget_bytes": int(budget_bytes),
            "protected_bytes": int(protected_bytes),
            "resident_before": int(resident),
            "resident_after": int(cache.resident_bytes()),
            "demoted_pages": demoted,
            "resident_over_cap": bool(over),
            "retained_tokens": int(cache.retained_tokens())}


def _token_survivors(cache, page, remaining_bytes):
    """Keep the highest-salience tokens of one page under a partial budget."""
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
    keep = torch.zeros(n, dtype=torch.bool)
    keep[order] = True
    if int(keep.sum()) >= n:
        return 0
    cache.evict_tokens([page.page_id], keep)
    cache.compact_pages([page.page_id])
    return take


def _reduce_page(cache, page, over_bytes):
    """Drop the lowest-salience tokens from one kept page to remove overage."""
    n = int(page.live.sum())
    if n <= 1 or over_bytes <= 0:
        return False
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
    drop = min(n - 1, int(math.ceil(over_bytes / per_token)))
    if drop <= 0:
        return False
    target = n - drop
    if fixed + target * per_token > page.storage_bytes():
        return False
    order = torch.argsort(score, descending=True, stable=True)[:target]
    keep = torch.zeros(n, dtype=torch.bool)
    keep[order] = True
    cache.evict_tokens([page.page_id], keep)
    cache.compact_pages([page.page_id])
    return True
