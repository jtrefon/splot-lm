#!/usr/bin/env python3
"""T0094 bounded synthetic adversarial retention traces and CPU driver.

The trace engine uses the actual :class:`splot.retention.RetentionCache` and
retained tiled attention with the qualified mixed-INT8 layout.  Full exact
attention is computed only at predeclared probe queries and is used solely as
an offline label.  Online policies never receive future queries or future
attention.

Lane layout mirrors three of the six T0093 GQA caches: P/0/0 (K INT8, V BF16),
C/1/0 and Q/2/0 (K/V INT8), FP16 scales and group 64.
"""
from __future__ import annotations

import math
import time

import torch

from splot.retention import RetentionCache, retained_gqa_attention

KV_HEADS = 2
Q_HEADS = 6
HEAD_DIM = 64
GROUP = 64
PAGE_SIZE = 128
CHUNK_SIZE = 512
VOCAB = 256
ROUTE_CLASSES = 8

FAMILIES = ("delayed_rare_key", "topic_switch_aba", "repeated_distractors",
            "near_duplicates", "sink_recency", "multi_document",
            "cross_topic_composition")

LANES = (
    {"key": "P/0/0", "k_dtype": "int8", "v_dtype": "bf16"},
    {"key": "C/1/0", "k_dtype": "int8", "v_dtype": "int8"},
    {"key": "Q/2/0", "k_dtype": "int8", "v_dtype": "int8"},
)


def lane_token_bytes(lane) -> int:
    def itemsize(dtype):
        return 2 if dtype == "bf16" else 1
    k = KV_HEADS * HEAD_DIM * itemsize(lane["k_dtype"])
    v = KV_HEADS * HEAD_DIM * itemsize(lane["v_dtype"])
    scales = 0
    if lane["k_dtype"] not in ("bf16", "fp32"):
        scales += KV_HEADS * (HEAD_DIM // GROUP) * 2
    if lane["v_dtype"] not in ("bf16", "fp32"):
        scales += KV_HEADS * (HEAD_DIM // GROUP) * 2
    return k + v + scales + 16


def lane_budget(length: int, fraction: float, lane_index: int) -> int:
    total = sum(lane_token_bytes(lane) for lane in LANES) * length
    share = lane_token_bytes(LANES[lane_index])
    return int(fraction * total * share / sum(
        lane_token_bytes(item) for item in LANES))


def _unit(generator, heads=KV_HEADS, dim=HEAD_DIM):
    value = torch.randn(heads, dim, generator=generator, dtype=torch.float32)
    return value / value.norm(dim=-1, keepdim=True)


def _project(values, generator):
    """Stable random V projection per KV head."""
    outputs = []
    for head in range(values.shape[1]):
        matrix = torch.randn(HEAD_DIM, HEAD_DIM, generator=generator,
                             dtype=torch.float32) / math.sqrt(HEAD_DIM)
        outputs.append(values[:, head, :] @ matrix)
    return torch.stack(outputs, dim=1)


def _probes(length: int, chunk_size: int):
    fractions = (0.20, 0.35, 0.50, 0.65, 0.80, 0.95)
    probes = []
    for fraction in fractions:
        end = int(math.ceil(fraction * length / chunk_size) * chunk_size)
        if chunk_size <= end < length:
            probes.append(end)
    return sorted(set(probes))


def query_from_direction(direction, scale):
    """Map per-KV-head directions to the GQA query-head grouping."""
    repeats = Q_HEADS // KV_HEADS
    return direction.repeat_interleave(repeats, dim=0) * scale


def _write_direction(keys, start, stop, direction, generator, scale,
                     noise=0.15):
    count = stop - start
    if count <= 0:
        return
    base = direction.unsqueeze(0).expand(count, KV_HEADS, HEAD_DIM) * scale
    jitter = torch.randn(count, KV_HEADS, HEAD_DIM, generator=generator,
                         dtype=torch.float32) * noise
    keys[start:stop] = base + jitter


def make_trace(family: str, length: int, seed: int, chunk_size: int = CHUNK_SIZE):
    if family not in FAMILIES:
        raise ValueError("unknown trace family")
    chunk_size = min(chunk_size, 256 if length <= 1024 else 512)
    if length < 4 * chunk_size:
        raise ValueError("trace length must cover at least four chunks")
    generator = torch.Generator().manual_seed(
        (int(seed) * 1_000_003 + int(length) * 97 + FAMILIES.index(family))
        % (2 ** 31 - 1))
    chunk_size = min(chunk_size, 256 if length <= 1024 else 512)
    documents = torch.zeros(length, dtype=torch.long)
    if family == "multi_document":
        third = length // 3
        documents[third:2 * third] = 1
        documents[2 * third:] = 2
    probes = _probes(length, chunk_size)
    plant_positions = []
    probe_plants: dict[int, list[int]] = {}
    keys = torch.randn(length, KV_HEADS, HEAD_DIM, generator=generator,
                       dtype=torch.float32) * 0.35
    queries = torch.randn(length, Q_HEADS, HEAD_DIM, generator=generator,
                          dtype=torch.float32) * 0.35

    def plate(position, direction, scale=10.0, jitter=0.08):
        keys[position] = direction * scale + torch.randn(
            KV_HEADS, HEAD_DIM, generator=generator,
            dtype=torch.float32) * jitter
        plant_positions.append(position)
        return position

    if family == "delayed_rare_key":
        plant = plate(int(0.35 * length), _unit(generator))
        target = probes[-1]
        queries[target] = query_from_direction(
            plant_direction(keys[plant]), 10.0)
        probe_plants[target] = [plant]
    elif family == "topic_switch_aba":
        direction_a = _unit(generator)
        direction_b = _unit(generator)
        _write_direction(keys, int(0.04 * length), int(0.18 * length),
                         direction_a, generator, 0.5)
        _write_direction(keys, int(0.22 * length), int(0.55 * length),
                         direction_b, generator, 0.5)
        _write_direction(keys, int(0.62 * length), int(0.76 * length),
                         direction_a, generator, 0.5)
        plant = plate(int(0.15 * length), direction_a)
        target = probes[-1]
        queries[target] = query_from_direction(direction_a, 10.0)
        probe_plants[target] = [plant]
    elif family == "repeated_distractors":
        duplicate = _unit(generator)
        true_offset = _unit(generator) * 0.35
        positions = torch.linspace(int(0.05 * length), int(0.75 * length),
                                   steps=48).long().tolist()
        for position in positions:
            keys[int(position)] = (duplicate + torch.randn(
                KV_HEADS, HEAD_DIM, generator=generator,
                dtype=torch.float32) * 0.03) * 8.0
        true_position = int(0.30 * length)
        keys[true_position] = (duplicate + true_offset) * 16.0
        plant_positions.append(true_position)
        target = probes[-1]
        queries[target] = query_from_direction(
            (duplicate + true_offset) / (duplicate + true_offset).norm(
                dim=-1, keepdim=True), 12.0)
        probe_plants[target] = [true_position]
    elif family == "near_duplicates":
        base = _unit(generator)
        positions = torch.linspace(int(0.18 * length), int(0.42 * length),
                                   steps=32).long().tolist()
        for position in positions:
            keys[int(position)] = (base + torch.randn(
                KV_HEADS, HEAD_DIM, generator=generator,
                dtype=torch.float32) * 0.02) * 8.5
        true_position = int(0.30 * length)
        variant = _unit(generator)
        keys[true_position] = (base * 0.85 + variant * 0.35) * 16.0
        plant_positions.append(true_position)
        target = probes[-1]
        mixed = base * 0.85 + variant * 0.35
        queries[target] = query_from_direction(
            mixed / mixed.norm(dim=-1, keepdim=True), 12.0)
        probe_plants[target] = [true_position]
    elif family == "sink_recency":
        plant = plate(2, _unit(generator), scale=10.0)
        for position in range(int(0.80 * length), length, 7):
            keys[position] = _unit(generator) * 0.8
        target = probes[-1]
        queries[target] = query_from_direction(
            plant_direction(keys[plant]), 10.0)
        probe_plants[target] = [plant]
    elif family == "multi_document":
        third = length // 3
        plant = plate(third + int(0.10 * third), _unit(generator))
        # High-similarity decoy in the earlier document must stay masked.
        keys[third - 1 - int(0.10 * third)] = keys[plant].clone()
        start = third
        stop = 2 * third
        candidates = [probe for probe in probes if start <= probe < stop]
        target = candidates[-1]
        queries[target] = query_from_direction(
            plant_direction(keys[plant]), 10.0)
        probe_plants[target] = [plant]
    else:  # cross_topic_composition
        direction_a = _unit(generator)
        direction_b = _unit(generator)
        plant_a = plate(int(0.15 * length), direction_a, scale=8.0)
        plant_b = plate(int(0.55 * length), direction_b, scale=8.0)
        target = probes[-1]
        combined = (direction_a + direction_b)
        combined = combined / combined.norm(dim=-1, keepdim=True)
        queries[target] = query_from_direction(combined, 14.0)
        probe_plants[target] = [plant_a, plant_b]

    values = _project(keys, generator) + torch.randn(
        length, KV_HEADS, HEAD_DIM, generator=generator,
        dtype=torch.float32) * 0.05
    lanes = []
    for lane_index, lane in enumerate(LANES):
        noise = 0.04 * lane_index
        lane_keys = keys + torch.randn(
            length, KV_HEADS, HEAD_DIM, generator=generator,
            dtype=torch.float32) * noise
        lane_values = _project(lane_keys, generator) + torch.randn(
            length, KV_HEADS, HEAD_DIM, generator=generator,
            dtype=torch.float32) * 0.05
        lanes.append({"keys": lane_keys, "values": lane_values,
                      "spec": lane})
    logits_matrix = torch.randn(HEAD_DIM, VOCAB, generator=generator,
                                dtype=torch.float32) / math.sqrt(HEAD_DIM)
    route_matrix = torch.randn(HEAD_DIM, ROUTE_CLASSES, generator=generator,
                               dtype=torch.float32) / math.sqrt(HEAD_DIM)
    return {
        "family": family, "length": length, "seed": seed,
        "chunk_size": chunk_size, "page_size": PAGE_SIZE,
        "documents": documents, "queries": queries,
        "probes": probes, "probe_plants": probe_plants,
        "plant_positions": sorted(set(plant_positions)),
        "lanes": lanes, "logits_matrix": logits_matrix,
        "route_matrix": route_matrix,
    }


def plant_direction(key_row):
    return key_row / key_row.norm(dim=-1, keepdim=True)


def _cache(owner, lane, page_size=PAGE_SIZE, store_bounds=False,
           store_stats=True):
    from splot.long_context import E4M3Codebook
    return RetentionCache(
        owner, lane["spec"]["k_dtype"], kv_heads=KV_HEADS,
        head_dim=HEAD_DIM, device="cpu", page_size=page_size,
        codebook=E4M3Codebook("cpu"), group_size=GROUP,
        scale_dtype="float16", k_dtype=lane["spec"]["k_dtype"],
        v_dtype=lane["spec"]["v_dtype"], store_bounds=store_bounds)


def _probe_full(cache, q_row, position, document, read_end):
    """Exact full-cache attention and probabilities for one probe row.

    The cache must contain tokens ``[0, read_end)``; the query is at
    ``position == read_end`` so it sees the same prefix as the retained arm.
    """
    k, v, k_pos, k_doc = cache.read(0, read_end)
    group = Q_HEADS // KV_HEADS
    q = q_row.float()
    if q.ndim == 2:
        q = q.unsqueeze(0)
    k_flat = k.float().transpose(0, 1).unsqueeze(1).expand(
        KV_HEADS, group, k.shape[0], HEAD_DIM).reshape(
            KV_HEADS * group, k.shape[0], HEAD_DIM)
    v_flat = v.float().transpose(0, 1).unsqueeze(1).expand(
        KV_HEADS, group, v.shape[0], HEAD_DIM).reshape(
            KV_HEADS * group, v.shape[0], HEAD_DIM)
    q_flat = q.transpose(0, 1).reshape(KV_HEADS * group, 1, HEAD_DIM)
    scores = torch.bmm(q_flat, k_flat.transpose(1, 2)) / math.sqrt(HEAD_DIM)
    allowed = ((k_pos[None, :] <= position)
               & (k_doc[None, :] == document))
    scores = scores.masked_fill(~allowed[None], -1e30)
    probs = torch.softmax(scores, dim=-1)
    probs = probs * allowed[None].to(probs.dtype)
    out = torch.bmm(probs, v_flat).reshape(
        KV_HEADS, group, HEAD_DIM).reshape(Q_HEADS, HEAD_DIM)
    return out, probs.reshape(Q_HEADS, k.shape[0]), k_pos, k_doc


def run_reference(trace):
    owner = object()
    caches = [_cache(owner, lane, store_bounds=True) for lane in trace["lanes"]]
    probes = {}
    started = time.perf_counter()
    for start in range(0, trace["length"], trace["chunk_size"]):
        end = min(start + trace["chunk_size"], trace["length"])
        for lane_index, cache in enumerate(caches):
            lane = trace["lanes"][lane_index]
            positions = torch.arange(start, end)
            documents = trace["documents"][start:end]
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
            "caches": caches}


def _metrics(y_arm, y_full, probs_full, k_pos, k_doc, live_mask, query_document,
             probe_plants, logits_matrix, route_matrix):
    diff = y_arm - y_full
    nrmse = float(diff.norm() / max(float(y_full.norm()), 1e-9))
    cosines = torch.nn.functional.cosine_similarity(
        y_arm, y_full, dim=-1, eps=1e-8)
    logits_arm = y_arm @ logits_matrix
    logits_full = y_full @ logits_matrix
    logit_nrmse = float((logits_arm - logits_full).norm()
                        / max(float(logits_full.norm()), 1e-9))
    logit_cos = float(torch.nn.functional.cosine_similarity(
        logits_arm.flatten(), logits_full.flatten(), dim=0, eps=1e-8))
    route_arm = (y_arm @ route_matrix).topk(2, dim=-1).indices
    route_full = (y_full @ route_matrix).topk(2, dim=-1).indices
    flips = sum(len(set(route_arm[i].tolist())
                    & set(route_full[i].tolist())) < 2
                for i in range(Q_HEADS))
    omitted = ~live_mask[k_pos]
    fmm = (probs_full * omitted[None, :].to(probs_full.dtype)).sum(-1)
    doc_bad = k_doc != query_document
    cross_doc = float((probs_full * doc_bad[None, :].to(
        probs_full.dtype)).sum(-1).max())
    recall_values = [bool(live_mask[position].item())
                     for position in probe_plants]
    return {
        "nrmse": nrmse,
        "cosine_min": float(cosines.min()),
        "logit_nrmse": logit_nrmse,
        "logit_cosine": logit_cos,
        "route_flip": flips / Q_HEADS,
        "fmm_mean": float(fmm.mean()),
        "fmm_p95": float(torch.quantile(fmm.double(), 0.95)),
        "fmm_worst": float(fmm.max()),
        "cross_doc_mass": cross_doc,
        "planted_recall": (sum(recall_values) / len(recall_values)
                           if recall_values else None),
    }


def run_arm(trace, policy: str, fraction: float, *, page_size=PAGE_SIZE,
            config=None, seed: int = 0, mode: str = "evict",
            probe_hook=None):
    from splot.retention import RetentionError
    from t0094_policy import apply_budget, apply_demotion, decay_for

    owner = object()
    store_bounds = policy in ("quest_evict", "quest_resident")
    caches = [_cache(owner, lane, page_size=page_size,
                     store_bounds=store_bounds) for lane in trace["lanes"]]
    registry = {}
    cache_keys = [lane["spec"]["key"] for lane in trace["lanes"]]
    caps = [lane_budget(trace["length"], fraction, index)
            for index in range(len(caches))]
    probe_data = {}
    decisions = 0
    evicted_pages = 0
    selection_seconds = 0.0
    attended_keys = []
    steps = []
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
            decay = decay_for(end - start,
                              config.half_life if config else 512.0)
            retained_gqa_attention(
                trace["queries"][start:end], cache, positions, documents,
                torch.ones(end - start, dtype=torch.bool),
                query_indices=positions, query_tile=trace["chunk_size"],
                key_tile=2048, collect_stats=True, decay=decay)
        for lane_index, cache in enumerate(caches):
            for page in cache.pages:
                if page.evicted:
                    continue
                exposures = max(float(page.stats.get("exposures", 0.0)), 1e-9)
                if float(page.stats.get("mass", 0.0)) / exposures > \
                        2.0 / max(trace["length"], 1):
                    if page.positions[page.live].numel() == 0:
                        continue
                    for bucket in torch.unique(
                            page.positions[page.live] // page_size).tolist():
                        registry.setdefault(int(bucket), set()).add(
                            cache_keys[lane_index])
            if len(registry) > 4096:
                for bucket in sorted(registry)[:-4096]:
                    del registry[bucket]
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
            scoring = policy.replace("_demote", "").replace("_token", "")
            try:
                if mode == "demote":
                    record = apply_demotion(
                        cache, caps[lane_index], scoring, config=config,
                        recurrence_fn=recurrence, stream_seed=seed,
                        decision=decisions,
                        cache_key=cache_keys[lane_index],
                        allow_sensitive=True)
                else:
                    record = apply_budget(
                        cache, caps[lane_index], scoring, stream_seed=seed,
                        decision=decisions, cache_key=cache_keys[lane_index],
                        config=config, recurrence_fn=recurrence,
                        routing_interval=end - start,
                        token_fallback=policy.endswith("_token"))
            except RetentionError as exc:
                blocked = str(exc)
                break
            selection_seconds += time.perf_counter() - started
            decisions += 1
            evicted_pages += len(record.get("evicted_pages", []))
            steps.append(record)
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
            "decisions": decisions, "evicted_pages": evicted_pages,
            "selection_seconds": selection_seconds, "mode": mode,
            "prefill_seconds": time.perf_counter() - started_run,
            "blocked": blocked, "attended_keys": attended_keys,
            "steps": steps, "page_size": page_size}


def run_quest_resident(trace, fraction: float, *, page_size=PAGE_SIZE):
    from t0094_policy import page_bound
    owner = object()
    caches = [_cache(owner, lane, page_size=page_size, store_bounds=True)
              for lane in trace["lanes"]]
    probe_data = {}
    selection_seconds = 0.0
    attended = []
    for start in range(0, trace["length"], trace["chunk_size"]):
        end = min(start + trace["chunk_size"], trace["length"])
        positions = torch.arange(start, end)
        documents = trace["documents"][start:end]
        for lane_index, cache in enumerate(caches):
            lane = trace["lanes"][lane_index]
            cache.append(lane["keys"][start:end], lane["values"][start:end],
                         positions, documents)
        if end in trace["probes"]:
            position = end
            for lane_index, cache in enumerate(caches):
                q_row = trace["queries"][position:position + 1]
                started = time.perf_counter()
                bounds = page_bound(cache, q_row)
                order = sorted(bounds, key=lambda pid: (-bounds[pid], pid))
                by_id = {page.page_id: page for page in cache.pages}
                selected, tokens = set(), 0
                limit = int(fraction * trace["length"])
                for pid in order:
                    size = by_id[pid].retained
                    if tokens + size > limit:
                        continue
                    selected.add(pid)
                    tokens += size
                selection_seconds += time.perf_counter() - started
                y = retained_gqa_attention(
                    q_row, cache, torch.tensor([position]),
                    trace["documents"][position:position + 1],
                    torch.ones(1, dtype=torch.bool),
                    query_indices=torch.tensor([position]), query_tile=1,
                    key_tile=2048, page_filter=selected)
                live = torch.zeros(trace["length"], dtype=torch.bool)
                for pid in selected:
                    page = by_id[pid]
                    live[page.positions[page.live]] = True
                probe_data.setdefault(position, {})[lane_index] = {
                    "y": y[0], "live": live, "retained_tokens": int(live.sum()),
                    "resident_bytes": int(cache.resident_bytes()),
                    "cap_bytes": int(cache.resident_bytes()), "pages": len(cache.pages)}
                attended.append(int(live.sum()))
    return {"probes": probe_data, "selection_seconds": selection_seconds,
            "attended_keys": attended, "caps": None, "page_size": page_size,
            "decisions": len(trace["probes"]) * len(caches),
            "evicted_pages": 0, "blocked": None, "steps": []}


def evaluate(trace, reference, arm, policy, fraction):
    rows = []
    for position, lanes in arm["probes"].items():
        for lane_index, item in lanes.items():
            probe = reference["probes"][lane_index][position]
            metrics = _metrics(
                item["y"], probe["y"], probe["probs"], probe["positions"],
                probe["documents"], item["live"], int(trace["documents"][position]),
                trace["probe_plants"].get(position, []),
                trace["logits_matrix"], trace["route_matrix"])
            metrics.update({
                "family": trace["family"], "length": trace["length"],
                "seed": trace["seed"], "lane": lane_index,
                "position": position, "policy": policy,
                "fraction": fraction, "page_size": arm.get("page_size"),
                "retained_tokens": item["retained_tokens"],
                "informativeness": bool(trace["probe_plants"].get(position)),
            })
            rows.append(metrics)
    return rows


def aggregate(rows):
    planted = [row for row in rows if row["informativeness"]]
    informative = planted or rows
    scores = [row["fmm_mean"] for row in informative]
    ordered = sorted(scores)
    p95 = ordered[min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered)) - 1))]
    recalls = [row["planted_recall"] for row in informative
               if row["planted_recall"] is not None]
    return {
        "rows": len(rows),
        "informative_rows": len(informative),
        "fmm_mean": sum(scores) / len(scores),
        "fmm_p95": p95,
        "fmm_worst": max(scores),
        "output_nrmse_mean": sum(row["nrmse"] for row in informative)
        / len(informative),
        "output_nrmse_worst": max(row["nrmse"] for row in informative),
        "cosine_min": min(row["cosine_min"] for row in informative),
        "logit_nrmse_mean": sum(row["logit_nrmse"] for row in informative)
        / len(informative),
        "logit_nrmse_worst": max(row["logit_nrmse"] for row in informative),
        "logit_cosine_min": min(row["logit_cosine"] for row in informative),
        "route_flip_mean": sum(row["route_flip"] for row in informative)
        / len(informative),
        "planted_recall": (sum(recalls) / len(recalls)) if recalls else None,
        "cross_doc_mass_worst": max(row["cross_doc_mass"] for row in rows),
    }
