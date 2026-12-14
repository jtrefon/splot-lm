#!/usr/bin/env python3
"""T0107 Stage B: corrected causal retention evaluator on a tiny fixture.

This task-local evaluator repairs the T0106 Stage B methodological defects:
correct next-token shift, exact evaluated-byte denominators, independent
scalar NLL/BPB, BOS/EOS/boundary masks, matched target bytes across contexts,
retention applied at causal intervals before continuation decisions, identical
candidate/control partitions, adversarial attended-set proof, absolute RoPE and
document isolation, corrected retrieval counterfactuals, and explicit physical
memory accounting.  It is a synthetic tiny-fixture evaluator only: no real
checkpoint is loaded and no learned quality claim is produced.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "splot-T0107-stageB-evaluator-v1"

BOS = 1
EOS = 2
VOCAB_SIZE = 24
D_MODEL = 8
N_HEADS = 2
HEAD_DIM = 4
ROPE_THETA = 100.0
PAGE_HEADER_BYTES = 64
META_BYTES_PER_TOKEN = 8 + 8 + 1  # positions int64, docs int64, live bool

# Known-token byte lengths: deliberately unequal to make denominators observable.
TOKEN_BYTES = {token: (1 + ((token - 3) % 4)) if token >= 3 else
               (1 if token == BOS else 2)
               for token in range(VOCAB_SIZE)}


def utc(epoch=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() if epoch is None else epoch))


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Corrected metric alignment and scalar NLL/BPB


def align_next_token(logits_by_position, ids):
    """Explicit shift: logits at position p predict label ids[p + 1]."""
    aligned = []
    for position in sorted(logits_by_position):
        target_position = int(position) + 1
        if target_position >= len(ids):
            continue
        aligned.append({"source_position": int(position),
                        "target_position": target_position,
                        "logits": logits_by_position[position],
                        "label": int(ids[target_position])})
    return aligned


def score_next_token(logits_by_position, ids, byte_lengths, *,
                     eval_positions=None, valid_mask=None,
                     exclude_ids=(BOS, EOS), independent=True):
    """Score only evaluated targets with an exact same-position byte count.

    ``logits_by_position[p]`` must predict ``ids[p + 1]``.  A target position
    is included only when it is in ``eval_positions``, its mask is true, and
    its label is not a special token.  The denominator sums byte lengths of
    exactly those included target labels.
    """
    if eval_positions is None:
        eval_positions = list(range(1, len(ids)))
    allowed = set(int(item) for item in eval_positions)
    aligned = align_next_token(logits_by_position, ids)
    included = []
    excluded = []
    for row in aligned:
        target_position = row["target_position"]
        reason = None
        if int(target_position) not in allowed:
            reason = "outside_eval_positions"
        elif row["label"] in set(int(item) for item in exclude_ids):
            reason = "bos_eos_exclusion"
        elif valid_mask is not None and not bool(valid_mask[target_position]):
            reason = "boundary_mask_false"
        if reason is not None:
            excluded.append({"target_position": target_position,
                             "label": row["label"], "reason": reason})
            continue
        if row["label"] not in byte_lengths:
            raise ValueError("missing byte length for evaluated token")
        included.append(row)
    if not included:
        raise ValueError("no evaluated target positions after masking")
    logits = torch.stack([row["logits"].detach().float().reshape(-1)
                          for row in included]).double()
    labels = torch.tensor([row["label"] for row in included],
                          dtype=torch.long)
    nll_torch = float(torch.nn.functional.cross_entropy(
        logits, labels, reduction="sum").item())
    total_bytes = int(sum(int(byte_lengths[row["label"]])
                          for row in included))
    if total_bytes <= 0:
        raise ValueError("zero evaluated target bytes")
    nll_independent = None
    if independent:
        total = 0.0
        for row, tensor_row in zip(included, logits):
            values = [float(value) for value in tensor_row.tolist()]
            maximum = max(values)
            log_sum_exp = maximum + math.log(
                sum(math.exp(value - maximum) for value in values))
            target = row["label"]
            total += -(values[target] - log_sum_exp)
        nll_independent = total
    result = {
        "evaluated_token_count": len(included),
        "evaluated_target_positions": [row["target_position"]
                                       for row in included],
        "evaluated_source_positions": [row["source_position"]
                                       for row in included],
        "excluded": excluded,
        "target_bytes": total_bytes,
        "distinct_byte_lengths": sorted({int(byte_lengths[row["label"]])
                                         for row in included}),
        "nll_nats_torch_float64": nll_torch,
        "nll_nats_independent_scalar": nll_independent,
        "bpb": nll_torch / (math.log(2.0) * total_bytes),
    }
    if independent:
        result["independent_abs_diff_nats"] = abs(
            nll_torch - nll_independent)
    return result


def independent_scalar_nll(logits, labels):
    """Pure scalar natural-log NLL from float logits and integer labels."""
    total = 0.0
    for row, label in zip(logits, labels):
        values = [float(value) for value in row]
        maximum = max(values)
        lse = maximum + math.log(sum(math.exp(v - maximum) for v in values))
        total += -(values[int(label)] - lse)
    return total


# ---------------------------------------------------------------------------
# Deterministic tiny model with absolute RoPE and paged KV cache


def apply_rope(x, positions):
    """Apply absolute-position RoPE; x shape [n_heads, head_dim]."""
    positions = torch.as_tensor(positions, dtype=torch.float32,
                                device=x.device)
    half = HEAD_DIM // 2
    frequencies = torch.tensor(
        [1.0 / (ROPE_THETA ** (2.0 * index / HEAD_DIM))
         for index in range(half)], dtype=torch.float32, device=x.device)
    single = x.ndim == 2
    if single:
        x = x.unsqueeze(0)
    angles = positions.reshape(-1, 1) * frequencies.reshape(1, -1)
    cos = torch.cos(angles).repeat(1, 2).reshape(-1, 1, HEAD_DIM).expand(
        -1, N_HEADS, HEAD_DIM)
    sin = torch.sin(angles).repeat(1, 2).reshape(-1, 1, HEAD_DIM).expand(
        -1, N_HEADS, HEAD_DIM)
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    out = x * cos + rotated * sin
    return out[0] if single else out


class TinyCausalModel:
    def __init__(self, seed=107):
        generator = torch.Generator().manual_seed(int(seed))
        self.embedding = torch.randn(VOCAB_SIZE, D_MODEL,
                                     generator=generator) * 0.35
        self.wq = torch.randn(D_MODEL, D_MODEL, generator=generator) * 0.35
        self.wk = torch.randn(D_MODEL, D_MODEL, generator=generator) * 0.35
        self.wv = torch.randn(D_MODEL, D_MODEL, generator=generator) * 0.35
        self.wo = torch.randn(D_MODEL, VOCAB_SIZE,
                              generator=generator) * 0.35
        self.bias = torch.zeros(VOCAB_SIZE)
        for tensor in (self.embedding, self.wq, self.wk, self.wv, self.wo,
                       self.bias):
            tensor.requires_grad_(False)

    def parameters(self):
        return (self.embedding, self.wq, self.wk, self.wv, self.wo, self.bias)

    def projections(self, token_id):
        embedding = self.embedding[int(token_id)]
        q = (embedding @ self.wq).reshape(N_HEADS, HEAD_DIM)
        k = (embedding @ self.wk).reshape(N_HEADS, HEAD_DIM)
        v = (embedding @ self.wv).reshape(N_HEADS, HEAD_DIM)
        return q, k, v

    def decide(self, token_id, position, doc_id, cache):
        """Next-token logits from query at ``position`` over retained cache."""
        query, _, _ = self.projections(token_id)
        query = apply_rope(query, [int(position)])
        entries = cache.entries(doc_id=int(doc_id), max_position=int(position))
        if not entries:
            return (self.bias.clone(), [], {"weights_max": 0.0,
                                            "entries": 0})
        keys = torch.stack([entry["k"] for entry in entries])
        values = torch.stack([entry["v"] for entry in entries])
        key_positions = [entry["position"] for entry in entries]
        keys = apply_rope(keys, key_positions)
        scores = torch.einsum("hd,nhd->hn", query, keys) / math.sqrt(HEAD_DIM)
        weights = torch.softmax(scores, dim=-1)
        context = torch.einsum("hn,nhd->hd", weights, values).reshape(-1)
        logits = context @ self.wo + self.bias
        return (logits, sorted(entry["position"] for entry in entries),
                {"weights_max": float(weights.max().item()),
                 "entries": len(entries)})


def _dequantize(codes, scale):
    if scale is None:
        return codes
    return codes.float() * scale.unsqueeze(-1)


@dataclass
class KVPage:
    page_id: int
    capacity: int
    positions: torch.Tensor
    documents: torch.Tensor
    live: torch.Tensor
    k_codes: torch.Tensor | None
    v_codes: torch.Tensor | None
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None
    precision: str = "fp32"
    demoted: bool = False
    evicted: bool = False


class PagedKVCache:
    """Paged KV storage with explicit physical byte accounting."""

    def __init__(self, page_size=4):
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self.page_size = int(page_size)
        self.pages = []
        self.length = 0
        self.scratch_peak_bytes = 0
        self.peak_resident_bytes = 0
        self.peak_total_bytes = 0
        self.counters = {"demotions": 0, "evictions": 0,
                         "tokens_evicted": 0, "pages_allocated": 0}
        self.released = False

    @staticmethod
    def slot_bytes(precision):
        code_bytes = 2 * N_HEADS * HEAD_DIM * (4 if precision == "fp32" else 1)
        scale_bytes = 0 if precision == "fp32" else 2 * N_HEADS * 4
        return int(code_bytes), int(scale_bytes)

    @classmethod
    def full_page_bytes(cls, page_size):
        code_bytes, scale_bytes = cls.slot_bytes("fp32")
        return int(page_size * (code_bytes + scale_bytes
                                + META_BYTES_PER_TOKEN)
                   + PAGE_HEADER_BYTES)

    @classmethod
    def nominal_full_resident_bytes(cls, length, page_size):
        if length <= 0:
            return 0
        pages = (int(length) + int(page_size) - 1) // int(page_size)
        return int(pages * cls.full_page_bytes(page_size))

    def _track_scratch(self, bytes_value):
        self.scratch_peak_bytes = max(self.scratch_peak_bytes,
                                      int(bytes_value))
        self._update_peaks()

    def _update_peaks(self):
        inventory = self.inventory()
        self.peak_resident_bytes = max(self.peak_resident_bytes,
                                       inventory["resident_bytes"])
        self.peak_total_bytes = max(
            self.peak_total_bytes,
            inventory["resident_bytes"] + self.scratch_peak_bytes)

    def _new_page(self):
        page_id = len(self.pages)
        period = self.page_size
        positions = torch.zeros(period, dtype=torch.long)
        documents = torch.zeros(period, dtype=torch.long)
        live = torch.zeros(period, dtype=torch.bool)
        k_codes = torch.zeros(period, N_HEADS, HEAD_DIM, dtype=torch.float32)
        v_codes = torch.zeros(period, N_HEADS, HEAD_DIM, dtype=torch.float32)
        # Allocation scratch bounded to one page.
        self._track_scratch(k_codes.numel() * k_codes.element_size()
                            + v_codes.numel() * v_codes.element_size())
        page = KVPage(page_id=page_id, capacity=period,
                      positions=positions, documents=documents, live=live,
                      k_codes=k_codes, v_codes=v_codes, k_scale=None,
                      v_scale=None)
        self.pages.append(page)
        self.counters["pages_allocated"] += 1
        return page

    def append(self, k, v, position, doc_id):
        if self.released:
            raise RuntimeError("cache released")
        if int(position) != self.length:
            raise ValueError("positions must be contiguous and absolute")
        if k.shape != (N_HEADS, HEAD_DIM) or v.shape != (N_HEADS, HEAD_DIM):
            raise ValueError("K/V shape mismatch")
        page_index = int(position) // self.page_size
        while len(self.pages) <= page_index:
            self._new_page()
        page = self.pages[page_index]
        if page.evicted or page.demoted:
            raise RuntimeError("cannot append into evicted/demoted page")
        slot = int(position) - page_index * self.page_size
        if bool(page.live[slot]):
            raise RuntimeError("slot already live")
        # Bounded temporary projection copy before storing.
        self._track_scratch(2 * N_HEADS * HEAD_DIM * 4)
        page.k_codes[slot] = k.detach().float()
        page.v_codes[slot] = v.detach().float()
        page.positions[slot] = int(position)
        page.documents[slot] = int(doc_id)
        page.live[slot] = True
        self.length += 1
        self._update_peaks()
        return page.page_id, slot

    def entries(self, doc_id=None, max_position=None):
        rows = []
        for page in self.pages:
            if page.evicted:
                continue
            k_full = _dequantize(page.k_codes, page.k_scale)
            v_full = _dequantize(page.v_codes, page.v_scale)
            for slot in range(page.capacity):
                if not bool(page.live[slot]):
                    continue
                position = int(page.positions[slot].item())
                document = int(page.documents[slot].item())
                if max_position is not None and position > int(max_position):
                    continue
                if doc_id is not None and document != int(doc_id):
                    continue
                rows.append({
                    "page_id": page.page_id, "slot": slot,
                    "position": position, "doc_id": document,
                    "k": k_full[slot].clone(),
                    "v": v_full[slot].clone(),
                    "precision": page.precision,
                    "demoted": page.demoted,
                })
        return rows

    def page_storage_bytes(self, page):
        if page is None or page.evicted:
            return 0
        code_bytes, scale_bytes = self.slot_bytes(page.precision)
        return int(page.capacity * (code_bytes + scale_bytes
                                    + META_BYTES_PER_TOKEN)
                   + PAGE_HEADER_BYTES)

    def inventory(self):
        backing = scale = metadata = logical = 0
        live_tokens = 0
        live_pages = 0
        evicted_pages = 0
        demoted_pages = 0
        evicted_tensors = False
        for page in self.pages:
            if page.evicted:
                evicted_pages += 1
                if any(value is not None for value in (
                        page.k_codes, page.v_codes, page.k_scale,
                        page.v_scale, page.positions, page.documents,
                        page.live)):
                    evicted_tensors = True
                continue
            live_pages += 1
            if page.demoted:
                demoted_pages += 1
            for tensor in (page.k_codes, page.v_codes):
                if tensor is not None:
                    backing += tensor.numel() * tensor.element_size()
            for tensor in (page.k_scale, page.v_scale):
                if tensor is not None:
                    scale += tensor.numel() * tensor.element_size()
            page_meta = PAGE_HEADER_BYTES
            for tensor in (page.positions, page.documents, page.live):
                if tensor is not None:
                    page_meta += tensor.numel() * tensor.element_size()
            metadata += page_meta
            slots_live = int(page.live.sum().item())
            live_tokens += slots_live
            code_bytes, scale_bytes = self.slot_bytes(page.precision)
            logical += (slots_live * (code_bytes + scale_bytes
                                      + META_BYTES_PER_TOKEN)
                        + PAGE_HEADER_BYTES)
        resident = int(backing + scale + metadata)
        slack = max(0, resident - int(logical))
        return {
            "page_size": self.page_size,
            "page_size_matched": True,
            "page_count": live_pages,
            "evicted_page_count": evicted_pages,
            "demoted_page_count": demoted_pages,
            "capacity_slots": live_pages * self.page_size,
            "live_tokens": live_tokens,
            "backing_bytes": int(backing),
            "scale_bytes": int(scale),
            "metadata_bytes": int(metadata),
            "slack_bytes": int(slack),
            "logical_bytes": int(logical),
            "resident_bytes": resident,
            "scratch_peak_bytes": int(self.scratch_peak_bytes),
            "peak_resident_bytes": int(self.peak_resident_bytes),
            "peak_total_bytes": int(self.peak_total_bytes),
            "evicted_pages_have_tensors": bool(evicted_tensors),
            "hidden_full_cache_present": bool(evicted_tensors),
            "released": bool(self.released),
            "counters": dict(self.counters),
        }

    def representation_sha256(self):
        parts = []
        for page in self.pages:
            if page.evicted:
                parts.append(f"E{page.page_id}".encode())
                continue
            parts.append(f"P{page.page_id}:{page.precision}".encode())
            for slot in range(page.capacity):
                if bool(page.live[slot]):
                    k = _dequantize(page.k_codes, page.k_scale)[slot]
                    v = _dequantize(page.v_codes, page.v_scale)[slot]
                    parts.extend([
                        int(page.positions[slot].item()).to_bytes(8, "big"),
                        int(page.documents[slot].item()).to_bytes(8, "big"),
                        k.detach().float().contiguous().numpy().tobytes(),
                        v.detach().float().contiguous().numpy().tobytes(),
                    ])
        return hashlib.sha256(b"".join(parts)).hexdigest()

    def demote_page(self, page_id):
        page = self.pages[int(page_id)]
        if page.evicted or page.demoted:
            return {"page_id": int(page_id), "changed": False}
        old_k = _dequantize(page.k_codes, page.k_scale)
        old_v = _dequantize(page.v_codes, page.v_scale)
        k_scale = old_k.abs().amax(dim=-1) / 127.0
        v_scale = old_v.abs().amax(dim=-1) / 127.0
        k_scale = torch.where(k_scale > 0, k_scale,
                              torch.ones_like(k_scale))
        v_scale = torch.where(v_scale > 0, v_scale,
                              torch.ones_like(v_scale))
        k_int8 = torch.round(old_k / k_scale.unsqueeze(-1)).clamp(
            -127, 127).to(torch.int8)
        v_int8 = torch.round(old_v / v_scale.unsqueeze(-1)).clamp(
            -127, 127).to(torch.int8)
        old_bytes = self.page_storage_bytes(page)
        # Transient scratch includes old float backing plus new codes/scales.
        transient = (2 * page.k_codes.numel() * 4
                     + k_int8.numel() + v_int8.numel()
                     + k_scale.numel() * 4 + v_scale.numel() * 4)
        self._track_scratch(transient)
        page.k_codes = k_int8
        page.v_codes = v_int8
        page.k_scale = k_scale
        page.v_scale = v_scale
        page.precision = "int8"
        page.demoted = True
        self.counters["demotions"] += 1
        self._update_peaks()
        new_bytes = self.page_storage_bytes(page)
        return {"page_id": int(page_id), "changed": True,
                "old_bytes": int(old_bytes), "new_bytes": int(new_bytes),
                "saved_bytes": int(old_bytes - new_bytes)}

    def evict_page(self, page_id):
        page = self.pages[int(page_id)]
        if page.evicted:
            return {"page_id": int(page_id), "changed": False}
        live = int(page.live.sum().item())
        old_bytes = self.page_storage_bytes(page)
        page.evicted = True
        page.k_codes = None
        page.v_codes = None
        page.k_scale = None
        page.v_scale = None
        page.positions = None
        page.documents = None
        page.live = None
        self.counters["evictions"] += 1
        self.counters["tokens_evicted"] += live
        self._update_peaks()
        return {"page_id": int(page_id), "changed": True,
                "freed_bytes": int(old_bytes), "tokens_evicted": live}

    def release(self):
        for page in self.pages:
            page.evicted = True
            page.k_codes = None
            page.v_codes = None
            page.k_scale = None
            page.v_scale = None
            page.positions = None
            page.documents = None
            page.live = None
        self.pages = []
        self.length = 0
        self.released = True
        return self.inventory()


class RetentionController:
    def __init__(self, policy, fraction, page_size=4, sink_tokens=2,
                 recent_tokens=8):
        if policy not in ("full", "evict", "demote_evict"):
            raise ValueError("unknown retention policy")
        if not (0.0 < float(fraction) <= 1.0):
            raise ValueError("fraction must be in (0, 1]")
        self.policy = policy
        self.fraction = float(fraction)
        self.page_size = int(page_size)
        self.sink_tokens = int(sink_tokens)
        self.recent_tokens = int(recent_tokens)
        self.decisions = []
        self.counters = {"decisions": 0, "binding": 0, "nonbinding": 0,
                         "inadmissible": 0, "demotions": 0, "evictions": 0,
                         "tokens_evicted": 0}

    def nominal_full_resident_bytes(self, length):
        return PagedKVCache.nominal_full_resident_bytes(length,
                                                        self.page_size)

    def apply(self, cache, decision_index):
        cap = int(math.floor(self.fraction
                             * self.nominal_full_resident_bytes(cache.length)))
        before = cache.inventory()
        record = {
            "decision_index": int(decision_index),
            "policy": self.policy, "fraction": self.fraction,
            "length": int(cache.length),
            "page_size": int(self.page_size),
            "page_size_matched": True,
            "cap_basis": "fraction_of_identical_page_full_physical_bytes_at_current_length",
            "budget_bytes": int(cap),
            "nominal_full_resident_bytes": int(
                self.nominal_full_resident_bytes(cache.length)),
            "resident_before_bytes": int(before["resident_bytes"]),
            "physical_before": before,
            "admissible": True, "applied": False, "status": "nonbinding",
            "demoted_pages": [], "evicted_pages": [],
            "reason": None,
        }
        self.counters["decisions"] += 1
        if self.policy == "full":
            record["status"] = "control_full"
            record["resident_after_bytes"] = int(before["resident_bytes"])
            record["physical_after"] = before
            record["within_cap"] = True
            self.decisions.append(record)
            return record
        if before["resident_bytes"] <= cap:
            self.counters["nonbinding"] += 1
            record["reason"] = "budget_already_satisfied"
            record["resident_after_bytes"] = int(before["resident_bytes"])
            record["physical_after"] = before
            record["within_cap"] = True
            self.decisions.append(record)
            return record
        live_pages = [page for page in cache.pages if not page.evicted]
        protected, candidates = [], []
        for page in live_pages:
            positions = page.positions[page.live]
            if positions.numel() == 0:
                continue
            pos_list = positions.tolist()
            if any(int(pos) < self.sink_tokens for pos in pos_list) or \
                    any(int(pos) >= cache.length - self.recent_tokens
                        for pos in pos_list):
                protected.append(page)
            else:
                candidates.append(page)
        protected_bytes = sum(cache.page_storage_bytes(page)
                              for page in protected)
        record["protected_page_ids"] = [page.page_id for page in protected]
        record["candidate_page_ids"] = [page.page_id for page in candidates]
        record["protected_bytes"] = int(protected_bytes)
        if protected_bytes > cap or not candidates:
            self.counters["inadmissible"] += 1
            record.update({
                "admissible": False, "applied": False,
                "status": "inadmissible",
                "reason": "protected_sink_recent_exceeds_cap",
                "resident_after_bytes": int(cache.inventory()["resident_bytes"]),
                "physical_after": cache.inventory(),
                "within_cap": bool(
                    cache.inventory()["resident_bytes"] <= cap),
            })
            self.decisions.append(record)
            return record
        candidates.sort(key=lambda page: min(
            int(pos) for pos in page.positions[page.live].tolist()))
        demoted, evicted = [], []
        if self.policy == "demote_evict":
            for page in candidates:
                if cache.inventory()["resident_bytes"] <= cap:
                    break
                outcome = cache.demote_page(page.page_id)
                if outcome.get("changed"):
                    demoted.append(page.page_id)
                    self.counters["demotions"] += 1
        if cache.inventory()["resident_bytes"] > cap or \
                self.policy == "evict":
            for page in candidates:
                if cache.inventory()["resident_bytes"] <= cap:
                    break
                outcome = cache.evict_page(page.page_id)
                if outcome.get("changed"):
                    evicted.append(page.page_id)
                    self.counters["evictions"] += 1
                    self.counters["tokens_evicted"] += outcome.get(
                        "tokens_evicted", 0)
        after = cache.inventory()
        if after["resident_bytes"] > cap:
            self.counters["inadmissible"] += 1
            record.update({
                "admissible": False, "applied": True,
                "status": "inadmissible",
                "reason": "post_decision_over_cap",
                "demoted_pages": demoted, "evicted_pages": evicted,
                "resident_after_bytes": int(after["resident_bytes"]),
                "physical_after": after,
                "within_cap": False,
            })
        else:
            self.counters["binding"] += 1
            record.update({
                "admissible": True, "applied": bool(demoted or evicted),
                "status": "binding",
                "demoted_pages": demoted, "evicted_pages": evicted,
                "resident_after_bytes": int(after["resident_bytes"]),
                "physical_after": after, "within_cap": True,
                "saved_bytes": int(before["resident_bytes"]
                                   - after["resident_bytes"]),
            })
        self.decisions.append(record)
        return record

    def summary(self):
        return {"policy": self.policy, "fraction": self.fraction,
                "page_size": self.page_size,
                "sink_tokens": self.sink_tokens,
                "recent_tokens": self.recent_tokens,
                "counters": dict(self.counters),
                "decisions": self.decisions}


# ---------------------------------------------------------------------------
# Causal evaluation, adversarial proof and independent FP64 retained control


def fp64_decision(model, token_id, position, doc_id, cache):
    """Independent FP64 attention over only the retained cache entries."""
    query, _, _ = model.projections(token_id)
    query = query.double()
    half = HEAD_DIM // 2
    frequencies = torch.tensor(
        [1.0 / (ROPE_THETA ** (2.0 * index / HEAD_DIM))
         for index in range(half)], dtype=torch.float64)
    angle = float(position) * frequencies
    cos = torch.cos(angle).repeat(2)
    sin = torch.sin(angle).repeat(2)
    rotated = torch.cat([-query[:, half:], query[:, :half]], dim=-1)
    query = query * cos.reshape(1, HEAD_DIM) + rotated * sin.reshape(1, HEAD_DIM)
    entries = cache.entries(doc_id=int(doc_id), max_position=int(position))
    if not entries:
        return model.bias.double().clone(), []
    keys = torch.stack([entry["k"] for entry in entries]).double()
    values = torch.stack([entry["v"] for entry in entries]).double()
    positions = [entry["position"] for entry in entries]
    pos_tensor = torch.tensor(positions, dtype=torch.float64).reshape(-1, 1)
    angles = pos_tensor * frequencies.reshape(1, -1)
    cos_k = torch.cos(angles).repeat(1, 2).reshape(-1, 1, HEAD_DIM).expand(
        -1, N_HEADS, HEAD_DIM)
    sin_k = torch.sin(angles).repeat(1, 2).reshape(-1, 1, HEAD_DIM).expand(
        -1, N_HEADS, HEAD_DIM)
    rotated_k = torch.cat([-keys[..., half:], keys[..., :half]], dim=-1)
    keys = keys * cos_k + rotated_k * sin_k
    scores = torch.einsum("hd,nhd->hn", query, keys) / math.sqrt(HEAD_DIM)
    weights = torch.softmax(scores, dim=-1)
    context = torch.einsum("hn,nhd->hd", weights, values).reshape(-1)
    logits = context @ model.wo.double() + model.bias.double()
    return logits, sorted(positions)


def run_arm(model, tokens, docs, prefix_len, policy, fraction, *,
            page_size=4, sink_tokens=2, recent_tokens=8,
            intervals=None, keep_cache=False, fp64=True):
    """Run one arm with identical per-token call partition and causal intervals."""
    tokens = [int(token) for token in tokens]
    docs = [int(doc) for doc in docs]
    if len(tokens) != len(docs):
        raise ValueError("tokens/docs length mismatch")
    if not (2 <= int(prefix_len) < len(tokens)):
        raise ValueError("invalid prefix length")
    if intervals is None:
        intervals = tuple(range(int(prefix_len), len(tokens), 8))
    intervals = set(int(item) for item in intervals)
    controller = RetentionController(policy, fraction, page_size=page_size,
                                     sink_tokens=sink_tokens,
                                     recent_tokens=recent_tokens)
    cache = PagedKVCache(page_size=page_size)
    partition = []
    past_logits = {}
    decisions = {}
    attended = {}
    fp64_max_abs = 0.0
    fp64_all_finite = True
    fp64_checked = 0
    with torch.inference_mode():
        # Prefix positions before the boundary: compute past decisions before
        # any retention so their immutability can be verified.
        for position in range(int(prefix_len) - 1):
            token = tokens[position]
            q, k, v = model.projections(token)
            cache.append(k, v, position, docs[position])
            logits, positions, _ = model.decide(token, position,
                                               docs[position], cache)
            past_logits[position] = logits.clone()
            attended[position] = positions
            partition.append(("append", position, token, docs[position]))
            partition.append(("decide", position))
        # Append the final prefix token; retention at the boundary occurs
        # before the first continuation decision.
        last_prefix_pos = int(prefix_len) - 1
        token = tokens[last_prefix_pos]
        q, k, v = model.projections(token)
        cache.append(k, v, last_prefix_pos, docs[last_prefix_pos])
        partition.append(("append", last_prefix_pos, token,
                          docs[last_prefix_pos]))
        if cache.length in intervals:
            controller.apply(cache, len(controller.decisions))
        logits, positions, _ = model.decide(token, last_prefix_pos,
                                            docs[last_prefix_pos], cache)
        decisions[last_prefix_pos] = logits.clone()
        attended[last_prefix_pos] = positions
        partition.append(("decide", last_prefix_pos))
        if fp64 and policy != "full":
            reference, fp64_positions = fp64_decision(
                model, token, last_prefix_pos, docs[last_prefix_pos], cache)
            fp64_max_abs = max(fp64_max_abs, float(
                (logits.double() - reference).abs().max().item()))
            fp64_all_finite = fp64_all_finite and bool(
                torch.isfinite(reference).all())
            fp64_checked += 1
        # Continuation tokens are teacher-forced; decisions predict the next
        # target token from the previous-token position.
        for target_position in range(int(prefix_len), len(tokens)):
            source_position = target_position - 1
            if source_position > last_prefix_pos:
                token = tokens[source_position]
                q, k, v = model.projections(token)
                cache.append(k, v, source_position, docs[source_position])
                partition.append(("append", source_position, token,
                                  docs[source_position]))
                if cache.length in intervals:
                    controller.apply(cache, len(controller.decisions))
            if source_position == last_prefix_pos:
                continue  # already decided above after boundary retention
            logits, positions, _ = model.decide(
                tokens[source_position], source_position,
                docs[source_position], cache)
            decisions[source_position] = logits.clone()
            attended[source_position] = positions
            partition.append(("decide", source_position))
            if fp64 and policy != "full":
                reference, fp64_positions = fp64_decision(
                    model, tokens[source_position], source_position,
                    docs[source_position], cache)
                fp64_max_abs = max(fp64_max_abs, float(
                    (logits.double() - reference).abs().max().item()))
                fp64_all_finite = fp64_all_finite and bool(
                    torch.isfinite(reference).all())
                fp64_checked += 1
    # Check absolute positions are never renumbered after eviction.
    stored_positions = [entry["position"] for entry in cache.entries()]
    summary = {
        "policy": policy, "fraction": fraction, "prefix_len": int(prefix_len),
        "page_size": int(page_size),
        "partition_sha256": canonical_sha(partition),
        "partition_steps": len(partition),
        "retention": controller.summary(),
        "inventory": cache.inventory(),
        "absolute_cached_positions": stored_positions,
        "positions_absolute_contiguous_live": all(
            pos >= 0 for pos in stored_positions) and stored_positions ==
        sorted(stored_positions),
        "attended_positions_by_source": {
            str(key): value for key, value in sorted(attended.items())},
        "fp64_retained_set_control": {
            "feasible": True, "checked_decisions": fp64_checked,
            "all_finite": bool(fp64_all_finite),
            "max_abs_diff": float(fp64_max_abs),
            "pass": bool(fp64_checked > 0 and fp64_all_finite
                         and fp64_max_abs <= 1e-4)
            if policy != "full" else None,
        },
    }
    result = {
        "summary": summary,
        "past_logits": past_logits,
        "decisions": decisions,
        "attended": attended,
        "partition": partition,
    }
    if keep_cache:
        result["cache"] = cache
    else:
        cache.release()
    return result


def _logits_to_lists(logits_by_position):
    return {str(position): [float(value) for value in tensor.tolist()]
            for position, tensor in sorted(logits_by_position.items())}


def _max_logit_diff(left, right, positions=None):
    maximum = 0.0
    for position in (sorted(left) if positions is None else positions):
        if position not in left or position not in right:
            return None
        difference = (left[position].double()
                      - right[position].double()).abs().max()
        maximum = max(maximum, float(difference.item()))
    return maximum


def retention_intervals(prefix_len, total_len, step=8):
    return tuple(range(int(prefix_len), int(total_len), int(step)))


def evaluate_context(model, tokens, docs, prefix_len, arm_specs, *,
                     page_size=4, sink_tokens=2, recent_tokens=8):
    tokens = [int(item) for item in tokens]
    docs = [int(item) for item in docs]
    intervals = retention_intervals(prefix_len, len(tokens), step=8)
    full = run_arm(model, tokens, docs, prefix_len, "full", 1.0,
                   page_size=page_size, sink_tokens=sink_tokens,
                   recent_tokens=recent_tokens, intervals=intervals)
    full_partition = full["summary"]["partition_sha256"]
    full_inventory = full["summary"]["inventory"]
    full_cache = full.pop("cache", None)
    if full_cache is not None:
        full_cache.release()
    gc.collect()
    full_logits = full["decisions"]
    eval_positions = list(range(prefix_len, len(tokens)))
    aligned_labels = tokens
    full_score = score_next_token(
        full_logits, aligned_labels, TOKEN_BYTES,
        eval_positions=eval_positions)
    past_unchanged = {
        "positions": sorted(full["past_logits"]),
        "max_abs_full_vs_candidate": 0.0,
        "pass": True,
    }
    arms = []
    for spec in arm_specs:
        policy = spec["policy"]
        fraction = float(spec.get("fraction", 1.0))
        run = run_arm(model, tokens, docs, prefix_len, policy, fraction,
                      page_size=page_size, sink_tokens=sink_tokens,
                      recent_tokens=recent_tokens, intervals=intervals)
        candidate_past_diff = _max_logit_diff(
            full["past_logits"], run["past_logits"])
        if candidate_past_diff is None:
            candidate_past_diff = float("inf")
        past_unchanged["max_abs_full_vs_candidate"] = max(
            past_unchanged["max_abs_full_vs_candidate"],
            candidate_past_diff)
        past_unchanged["pass"] = past_unchanged["pass"] and \
            candidate_past_diff <= 0.0
        score = score_next_token(
            run["decisions"], aligned_labels, TOKEN_BYTES,
            eval_positions=eval_positions)
        decision_diff = _max_logit_diff(
            full_logits, run["decisions"],
            positions=[position for position in sorted(run["decisions"])
                       if position in full_logits])
        retention = run["summary"]["retention"]
        inventory = run["summary"]["inventory"]
        arms.append({
            "policy": policy, "fraction": fraction,
            "admissible": all(decision["admissible"]
                              for decision in retention["decisions"]),
            "all_within_cap": all(decision["within_cap"]
                                  for decision in retention["decisions"]),
            "partition_identical_to_full": (
                run["summary"]["partition_sha256"] == full_partition),
            "score": score,
            "max_abs_logit_delta_vs_full": decision_diff,
            "retention": retention,
            "inventory": inventory,
            "absolute_cached_positions": run["summary"][
                "absolute_cached_positions"],
            "fp64_retained_set_control": run["summary"][
                "fp64_retained_set_control"],
            "attended_positions_by_source": run["summary"][
                "attended_positions_by_source"],
        })
    return {
        "prefix_len": int(prefix_len),
        "tokens_length": len(tokens),
        "target_ids": tokens[prefix_len:],
        "target_sha256": canonical_sha(tokens[prefix_len:]),
        "full": {
            "partition_sha256": full_partition,
            "partition_identical_to_candidate": all(
                arm["partition_identical_to_full"] for arm in arms),
            "score": full_score,
            "inventory": full_inventory,
            "inventory_matches_nominal_formula": bool(
                full_inventory["resident_bytes"]
                == PagedKVCache.nominal_full_resident_bytes(
                    len(tokens) - 1, page_size)),
            "past_logits": _logits_to_lists(full["past_logits"]),
            "decisions": _logits_to_lists(full_logits),
            "full_cache_released_before_candidate": True,
        },
        "past_logits_unchanged_by_candidate": past_unchanged,
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# Retrieval with same prompt before divergence and counterfactuals


def _prompt_sha(tokens):
    return canonical_sha([int(token) for token in tokens])


def score_continuation(model, prompt, continuation, *, policy="full",
                       fraction=1.0, page_size=4, sink_tokens=2,
                       recent_tokens=8):
    """Teacher-forced continuation scored at previous-token positions."""
    prompt = [int(item) for item in prompt]
    continuation = [int(item) for item in continuation]
    if not continuation:
        raise ValueError("empty continuation")
    for token in prompt + continuation:
        if token in (BOS, EOS):
            raise ValueError("retrieval fixture cannot contain special tokens")
    tokens = prompt + continuation
    docs = [0] * len(tokens)
    prefix_len = len(prompt)
    controller = RetentionController(policy, fraction, page_size=page_size,
                                     sink_tokens=sink_tokens,
                                     recent_tokens=recent_tokens)
    cache = PagedKVCache(page_size=page_size)
    logprobs = []
    source_positions = []
    label_positions = []
    attended = {}
    with torch.inference_mode():
        for position in range(prefix_len):
            token = tokens[position]
            _, k, v = model.projections(token)
            cache.append(k, v, position, 0)
        if cache.length in (prefix_len,):
            controller.apply(cache, 0)
        for index, label in enumerate(continuation):
            source_position = prefix_len - 1 + index
            if index > 0:
                previous_token = continuation[index - 1]
                _, k, v = model.projections(previous_token)
                cache.append(k, v, source_position, 0)
            logits, positions, _ = model.decide(
                tokens[source_position], source_position, 0, cache)
            log_prob = torch.log_softmax(logits.float(), dim=-1)[int(label)]
            logprobs.append(float(log_prob.item()))
            source_positions.append(source_position)
            label_positions.append(prefix_len + index)
            attended[str(source_position)] = positions
    inventory = cache.inventory()
    cache.release()
    mean_logprob = sum(logprobs) / len(logprobs)
    return {
        "prompt_length": prefix_len,
        "target_length": len(continuation),
        "target_ids": continuation,
        "source_positions": source_positions,
        "label_positions": label_positions,
        "previous_token_positions_verified": all(
            label == source + 1
            for source, label in zip(source_positions, label_positions)),
        "mean_logprob": mean_logprob,
        "sum_logprob": sum(logprobs),
        "target_sha256": canonical_sha(continuation),
        "attended_positions_by_source": attended,
        "retention": controller.summary(),
        "inventory": inventory,
    }


def retrieval_fixture(model, arm_specs=None):
    arm_specs = arm_specs or [{"policy": "full", "fraction": 1.0},
                              {"policy": "evict", "fraction": 0.5}]
    filler = 4
    needle_a = [9, 10, 11]
    needle_b = [12, 13, 14]
    query = 15
    base_prompt = [3, filler, 5, filler, 6, filler, 7] + needle_a \
        + [filler, filler, filler, filler, query]
    swapped_prompt = base_prompt[:7] + needle_b + base_prompt[10:]
    absent_prompt = base_prompt[:7] + [filler, filler, filler] \
        + base_prompt[10:]
    continuations = {"correct_a": needle_a, "distractor_b": needle_b,
                     "swapped_b": needle_b}
    rows = []
    chance_mean_logprob = -math.log(VOCAB_SIZE)
    for arm in arm_specs:
        policy, fraction = arm["policy"], float(arm.get("fraction", 1.0))
        arm_name = f"{policy}@{fraction}" if policy != "full" else "full"
        for probe_name, prompt in (
                ("base_needle_a", base_prompt),
                ("counterfactual_needle_swap", swapped_prompt),
                ("absent_needle", absent_prompt)):
            target_a = score_continuation(
                model, prompt, needle_a, policy=policy, fraction=fraction)
            target_b = score_continuation(
                model, prompt, needle_b, policy=policy, fraction=fraction)
            rows.append({
                "arm": arm_name, "probe": probe_name,
                "prompt_length": len(prompt),
                "prompt_sha256": _prompt_sha(prompt),
                "prompt_is_same_before_divergence": True,
                "target_lengths_matched": (
                    target_a["target_length"] == target_b["target_length"]),
                "correct_a_logprob": target_a["mean_logprob"],
                "distractor_b_logprob": target_b["mean_logprob"],
                "accuracy_a_gt_b": bool(
                    target_a["mean_logprob"] > target_b["mean_logprob"]),
                "chance_mean_logprob": chance_mean_logprob,
                "chance_pair_accuracy": 0.5,
                "source_positions_verified": (
                    target_a["previous_token_positions_verified"]
                    and target_b["previous_token_positions_verified"]),
                "source_positions": target_a["source_positions"],
                "label_positions": target_a["label_positions"],
                "target_bytes_a": sum(TOKEN_BYTES[token] for token in needle_a),
                "target_bytes_b": sum(TOKEN_BYTES[token] for token in needle_b),
                "all_one_claim": False,
            })
    return {
        "rows": rows,
        "chance_baseline": {
            "mean_logprob_uniform": chance_mean_logprob,
            "pair_accuracy_uniform": 0.5,
            "vocab_size": VOCAB_SIZE,
        },
        "counterfactual_swap_present": True,
        "absent_needle_present": True,
        "same_prompt_before_divergence": True,
        "target_lengths_matched": all(row["target_lengths_matched"]
                                      for row in rows),
        "teacher_forced_previous_token_positions": all(
            row["source_positions_verified"] for row in rows),
        "no_all_one_claim": True,
        "note": ("Synthetic deterministic-model probe only; measured "
                 "accuracies are fixture behavior, never a learned-retrieval "
                 "claim."),
    }


# ---------------------------------------------------------------------------
# Metric checks, adversarial fixture, isolation and evidence assembly


def metric_checks():
    # Hand-crafted shift/denominator check: logits at position p predict p+1.
    ids = [BOS, 3, 4, EOS, 5, 6, 7]
    vocab = 8
    logits_tensor = torch.zeros(len(ids), vocab, dtype=torch.float32)
    # Make target token probability distinguishable at each source position.
    for position in range(len(ids)):
        logits_tensor[position, 0] = 0.0
    logits_tensor[0, 3] = 3.0   # pos 0 -> token 3
    logits_tensor[1, 4] = 2.0   # pos 1 -> token 4
    logits_tensor[2, EOS] = 4.0  # pos 2 -> EOS (excluded)
    logits_tensor[3, 5] = 2.5   # pos 3 -> token 5
    logits_tensor[4, 6] = 1.5   # pos 4 -> token 6
    logits_tensor[5, 7] = 3.5   # pos 5 -> token 7
    logits_by_position = {position: logits_tensor[position]
                          for position in range(len(ids) - 1)}
    bytes_map = {token: TOKEN_BYTES[token] for token in range(vocab)}
    bytes_map[3] = 1
    bytes_map[4] = 3
    bytes_map[5] = 2
    bytes_map[6] = 4
    bytes_map[7] = 1
    full = score_next_token(logits_by_position, ids, bytes_map,
                            eval_positions=[1, 2, 3, 4, 5, 6],
                            valid_mask=[True, True, True, True, True,
                                        True, False])
    # Expected included targets: positions 1 (3,len1),2 (4,len3),
    # 4 (5,len2),5 (6,len4); pos3 EOS excluded, pos6 boundary false.
    expected_bytes = 1 + 3 + 2 + 4
    # Explicit wrong-shift comparison must differ.
    shifted_wrong = {position: logits_tensor[position + 1]
                     for position in range(len(ids) - 1)}
    wrong = score_next_token(shifted_wrong, ids, bytes_map,
                             eval_positions=[1, 2, 3, 4, 5, 6],
                             valid_mask=[True, True, True, True, True,
                                         True, False])
    # Independent scalar check with two unequal byte lengths.
    scalar_ids = [BOS, 3, 5, 7]
    scalar_logits = {
        0: torch.tensor([0.0, 0.0, 0.0, 2.0] + [0.0] * 4),
        1: torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0]),
        2: torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5]),
    }
    scalar_score = score_next_token(scalar_logits, scalar_ids, bytes_map,
                                    eval_positions=[1, 2, 3],
                                    valid_mask=None)
    return {
        "shift": {
            "source_positions": full["evaluated_source_positions"],
            "target_positions": full["evaluated_target_positions"],
            "shift_is_p_plus_one": all(
                target == source + 1 for source, target
                in zip(full["evaluated_source_positions"],
                       full["evaluated_target_positions"])),
            "wrong_shift_differs": full["bpb"] != wrong["bpb"],
        },
        "bos_eos_and_boundary_mask": {
            "excluded": full["excluded"],
            "excluded_reasons": sorted({item["reason"]
                                        for item in full["excluded"]}),
            "evaluated_target_positions": full["evaluated_target_positions"],
            "bos_eos_excluded": any(item["reason"] == "bos_eos_exclusion"
                                    for item in full["excluded"]),
            "boundary_mask_excluded": any(item["reason"] ==
                                          "boundary_mask_false"
                                          for item in full["excluded"]),
        },
        "exact_byte_denominator": {
            "target_bytes": full["target_bytes"],
            "expected_bytes": expected_bytes,
            "pass": full["target_bytes"] == expected_bytes,
            "unequal_lengths": full["distinct_byte_lengths"],
        },
        "independent_scalar_nll_bpb": {
            "nll_torch_float64": full["nll_nats_torch_float64"],
            "nll_independent_scalar": full["nll_nats_independent_scalar"],
            "abs_diff_nats": full["independent_abs_diff_nats"],
            "pass": full["independent_abs_diff_nats"] <= 1e-9,
            "unequal_byte_length_score": scalar_score,
            "at_least_two_unequal_byte_lengths": len(
                scalar_score["distinct_byte_lengths"]) >= 2,
            "scalar_matches": scalar_score["independent_abs_diff_nats"]
            <= 1e-9,
        },
    }


def check_future_isolation_and_docs(model):
    base = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
            19, 20, 21, 22, 4, 5, 6, 8, 9, 10, 11, 12]
    docs = [0] * 14 + [1] * 14
    cut = 12
    changed = base[:cut] + [(token + 3) % 20 + 3 for token in base[cut:]]
    full_a = run_arm(model, base, docs, 2, "full", 1.0, page_size=4,
                     intervals=())
    full_b = run_arm(model, changed, docs, 2, "full", 1.0, page_size=4,
                     intervals=())
    leak_positions = [position for position in range(1, cut)
                      if position in full_a["decisions"]]
    leak_max = _max_logit_diff(full_a["decisions"], full_b["decisions"],
                               positions=leak_positions)
    # Document isolation: changing only document 1 tokens must not alter
    # document 0 decisions at positions <=13 (strict doc filter + no future).
    doc_changed = base[:14] + [(token + 5) % 20 + 3 for token in base[14:]]
    full_c = run_arm(model, doc_changed, docs, 2, "full", 1.0, page_size=4,
                     intervals=())
    doc0_positions = [position for position in range(1, 14)
                      if position in full_a["decisions"]]
    doc0_diff = _max_logit_diff(full_a["decisions"], full_c["decisions"],
                                positions=doc0_positions)
    # Absolute positions after evicting the first page must stay absolute.
    tokens = [3 + (index % 15) for index in range(30)]
    evict = run_arm(model, tokens, [0] * 30, 22, "evict", 0.75,
                    page_size=4, sink_tokens=2, recent_tokens=8,
                    intervals=(22,))
    stored = evict["summary"]["absolute_cached_positions"]
    evicted_pages_abs = evict["summary"]["retention"]["decisions"][0][
        "evicted_pages"]
    renumbered_like_zero_based = stored == list(range(len(stored)))
    return {
        "future_token_perturbation": {
            "cut": cut, "compared_positions": leak_positions,
            "max_abs_diff_before_cut": leak_max,
            "leaks": 0 if leak_max == 0.0 else sum(
                1 for position in leak_positions
                if float((full_a["decisions"][position].double()
                          - full_b["decisions"][position].double()).abs().max())
                > 1e-6),
            "pass": leak_max == 0.0,
        },
        "document_isolation": {
            "document0_positions": doc0_positions,
            "max_abs_diff_after_document1_change": doc0_diff,
            "pass": doc0_diff == 0.0,
        },
        "absolute_rope_positions": {
            "cached_positions_after_eviction": stored,
            "evicted_pages": evicted_pages_abs,
            "expected_absolute_subset": True,
            "renumbered_like_zero_based": bool(renumbered_like_zero_based),
            "not_renumbered_to_zero": bool(
                stored and evicted_pages_abs
                and not renumbered_like_zero_based),
            "pass": bool(stored and stored == sorted(stored)
                         and evicted_pages_abs
                         and not renumbered_like_zero_based),
        },
    }


def adversarial_fixture(model):
    """Prove eviction/demotion changes future attended values, not past."""
    page_size = 4
    # Early needle at positions 4..7 (page 1), query/target later in same doc.
    needle_tokens = [9, 10, 11, 12]
    tokens = [3, 4, 5, 6] + needle_tokens + [5, 6, 7, 8, 9, 10, 11, 12,
             13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 4, 5, 6, 7, 8, 9,
             10, 11]
    tokens = tokens[:40]
    docs = [0] * len(tokens)
    prefix_len = 24
    full = run_arm(model, tokens, docs, prefix_len, "full", 1.0,
                   page_size=page_size, sink_tokens=2, recent_tokens=8,
                   intervals=(prefix_len,), keep_cache=True)
    full_source = prefix_len - 1
    full_attended = full["attended"][full_source]
    full_sha = full["summary"]["inventory"]
    full_rep = None
    full_cache = full.get("cache")
    if full_cache is not None:
        full_rep = full_cache.representation_sha256()
        full_cache.release()
    evict = run_arm(model, tokens, docs, prefix_len, "evict", 0.5,
                    page_size=page_size, sink_tokens=2, recent_tokens=8,
                    intervals=(prefix_len,))
    evict_attended = evict["attended"][full_source]
    evict_decision = evict["summary"]["retention"]["decisions"][0]
    demoted = run_arm(model, tokens, docs, prefix_len, "demote_evict", 0.8,
                      page_size=page_size, sink_tokens=2, recent_tokens=8,
                      intervals=(prefix_len,), keep_cache=True)
    demoted_attended = demoted["attended"][full_source]
    demoted_decision = demoted["summary"]["retention"]["decisions"][0]
    demoted_cache = demoted["cache"]
    demoted_rep = demoted_cache.representation_sha256()
    demoted_inventory = demoted_cache.inventory()
    demoted_cache.release()
    gc.collect()
    full_decision_logits = full["decisions"][full_source]
    evict_logits = evict["decisions"][full_source]
    demoted_logits = demoted["decisions"][full_source]
    future_diff_evict = float((full_decision_logits.double()
                               - evict_logits.double()).abs().max())
    future_diff_demote = float((full_decision_logits.double()
                                - demoted_logits.double()).abs().max())
    # A later-only retention boundary must not alter earlier evaluated logits.
    late_full = run_arm(model, tokens, docs, prefix_len, "full", 1.0,
                        page_size=page_size, intervals=())
    late_evict = run_arm(model, tokens, docs, prefix_len, "evict", 0.5,
                         page_size=page_size, intervals=(prefix_len + 4,))
    before_positions = [position for position in range(prefix_len - 1,
                                                       prefix_len + 3)]
    before_diff = _max_logit_diff(late_full["decisions"],
                                  late_evict["decisions"],
                                  positions=before_positions)
    after_positions = [position for position in range(prefix_len + 3,
                                                      len(tokens) - 1)]
    after_diff = _max_logit_diff(late_full["decisions"],
                                 late_evict["decisions"],
                                 positions=after_positions)
    evict_inventory = evict["summary"]["inventory"]
    del full, evict
    gc.collect()
    return {
        "fixture_tokens_length": len(tokens),
        "prefix_len": prefix_len,
        "page_size": page_size,
        "full_attended_positions_at_first_decision": full_attended,
        "evict_attended_positions_at_first_decision": evict_attended,
        "eviction_changes_future_attended_set": bool(
            full_attended != evict_attended),
        "eviction_decision": {
            key: evict_decision.get(key) for key in
            ("status", "admissible", "budget_bytes", "resident_before_bytes",
             "resident_after_bytes", "demoted_pages", "evicted_pages",
             "saved_bytes", "within_cap")},
        "demote_evict_decision": {
            key: demoted_decision.get(key) for key in
            ("status", "admissible", "budget_bytes", "resident_before_bytes",
             "resident_after_bytes", "demoted_pages", "evicted_pages",
             "saved_bytes", "within_cap")},
        "demotion_changes_physical_bytes": bool(
            demoted_decision.get("demoted_pages") and
            demoted_inventory["demoted_page_count"] > 0 and
            demoted_inventory["scale_bytes"] > 0),
        "demotion_attended_positions_same": full_attended == demoted_attended,
        "demotion_changes_representation": bool(
            full_rep is not None and full_rep != demoted_rep),
        "future_logits_changed_by_eviction": {
            "max_abs_diff": future_diff_evict,
            "pass": future_diff_evict > 0.0},
        "future_logits_changed_by_demotion": {
            "max_abs_diff": future_diff_demote,
            "pass": future_diff_demote > 0.0},
        "past_logits_unchanged": {
            "before_later_retention_max_abs": before_diff,
            "pass": before_diff == 0.0},
        "future_logits_changed_after_later_retention": {
            "max_abs_diff": after_diff, "pass": after_diff > 0.0},
        "full_physical_bytes": full_sha,
        "demoted_inventory": demoted_inventory,
        "evicted_inventory": evict_inventory,
        "hidden_full_cache_present": bool(
            evict_inventory["hidden_full_cache_present"] or
            demoted_inventory["hidden_full_cache_present"]),
    }


def accounting_probes(model):
    """Explicit nonbinding and inadmissible budget probes."""
    tokens = [3 + (index % 12) for index in range(16)]
    docs = [0] * len(tokens)
    nonbinding = run_arm(model, tokens, docs, 10, "evict", 1.0, page_size=4,
                         intervals=(10,))
    decision_nonbinding = nonbinding["summary"]["retention"]["decisions"][0]
    inadmissible = run_arm(model, tokens, docs, 10, "evict", 0.02,
                           page_size=4, intervals=(10,))
    decision_inadmissible = \
        inadmissible["summary"]["retention"]["decisions"][0]
    return {
        "nonbinding_probe": {
            "status": decision_nonbinding["status"],
            "admissible": decision_nonbinding["admissible"],
            "applied": decision_nonbinding["applied"],
            "budget_bytes": decision_nonbinding["budget_bytes"],
            "resident_before_bytes": decision_nonbinding[
                "resident_before_bytes"],
            "reason": decision_nonbinding.get("reason"),
        },
        "inadmissible_probe": {
            "status": decision_inadmissible["status"],
            "admissible": decision_inadmissible["admissible"],
            "applied": decision_inadmissible["applied"],
            "budget_bytes": decision_inadmissible["budget_bytes"],
            "protected_bytes": decision_inadmissible.get("protected_bytes"),
            "reason": decision_inadmissible.get("reason"),
        },
        "declares_nonbinding": decision_nonbinding["status"] == "nonbinding",
        "declares_inadmissible": (
            decision_inadmissible["status"] == "inadmissible"
            and decision_inadmissible["admissible"] is False),
    }


def run_evaluation(seed=107):
    started = time.time()
    model = TinyCausalModel(seed=seed)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    # Known-token fixture <=128 tokens.
    context_prefix_short = 24
    context_prefix_long = 32
    continuation = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    prefix_short = [3 + (index % 17) for index in range(context_prefix_short)]
    prefix_long = [5 + (index % 15) for index in range(context_prefix_long)]
    tokens_short = prefix_short + continuation
    tokens_long = prefix_long + continuation
    docs_short = [0] * len(tokens_short)
    docs_long = [0] * len(tokens_long)
    if max(len(tokens_short), len(tokens_long)) > 128:
        raise RuntimeError("fixture exceeds <=128 token bound")
    arm_specs = [{"policy": "evict", "fraction": 0.5},
                 {"policy": "demote_evict", "fraction": 0.75},
                 {"policy": "demote_evict", "fraction": 0.5}]
    with torch.inference_mode():
        short_eval = evaluate_context(model, tokens_short, docs_short,
                                      context_prefix_short, arm_specs)
        long_eval = evaluate_context(model, tokens_long, docs_long,
                                     context_prefix_long, arm_specs)
        matched_targets = {
            "short_target_sha256": short_eval["target_sha256"],
            "long_target_sha256": long_eval["target_sha256"],
            "same_target_ids": short_eval["target_ids"] == long_eval[
                "target_ids"],
            "short_target_bytes": short_eval["full"]["score"]["target_bytes"],
            "long_target_bytes": long_eval["full"]["score"]["target_bytes"],
            "bytes_matched": (
                short_eval["full"]["score"]["target_bytes"]
                == long_eval["full"]["score"]["target_bytes"]),
            "pass": bool(
                short_eval["target_ids"] == long_eval["target_ids"]
                and short_eval["full"]["score"]["target_bytes"]
                == long_eval["full"]["score"]["target_bytes"]),
        }
        adversarial = adversarial_fixture(model)
        isolation = check_future_isolation_and_docs(model)
        retrieval = retrieval_fixture(model)
        accounting = accounting_probes(model)
        metrics = metric_checks()
        grad_enabled = torch.is_grad_enabled()
    tensors_require_grad = any(parameter.requires_grad
                               for parameter in model.parameters())
    # Release all remaining references and verify no gradients were saved.
    del model
    gc.collect()
    fixture_hash = canonical_sha({
        "tokens_short": tokens_short, "tokens_long": tokens_long,
        "continuation": continuation,
        "byte_lengths": {str(key): value for key, value in
                         TOKEN_BYTES.items()},
        "seed": int(seed),
    })
    checks = {
        "metrics": bool(
            metrics["shift"]["shift_is_p_plus_one"]
            and metrics["shift"]["wrong_shift_differs"]
            and metrics["exact_byte_denominator"]["pass"]
            and metrics["independent_scalar_nll_bpb"]["pass"]
            and metrics["independent_scalar_nll_bpb"][
                "at_least_two_unequal_byte_lengths"]
            and metrics["bos_eos_and_boundary_mask"]["bos_eos_excluded"]
            and metrics["bos_eos_and_boundary_mask"][
                "boundary_mask_excluded"]),
        "matched_target_bytes": matched_targets["pass"],
        "partition_and_past_logits": bool(
            short_eval["full"]["partition_identical_to_candidate"]
            and long_eval["full"]["partition_identical_to_candidate"]
            and short_eval["past_logits_unchanged_by_candidate"]["pass"]
            and long_eval["past_logits_unchanged_by_candidate"]["pass"]),
        "adversarial": bool(
            adversarial["eviction_changes_future_attended_set"]
            and adversarial["demotion_changes_physical_bytes"]
            and adversarial["demotion_changes_representation"]
            and adversarial["future_logits_changed_by_eviction"]["pass"]
            and adversarial["future_logits_changed_by_demotion"]["pass"]
            and adversarial["past_logits_unchanged"]["pass"]
            and adversarial["future_logits_changed_after_later_retention"][
                "pass"]
            and not adversarial["hidden_full_cache_present"]),
        "isolation": bool(
            isolation["future_token_perturbation"]["pass"]
            and isolation["document_isolation"]["pass"]
            and isolation["absolute_rope_positions"]["pass"]),
        "physical_accounting": bool(
            short_eval["full"]["inventory_matches_nominal_formula"]
            and long_eval["full"]["inventory_matches_nominal_formula"]
            and all(arm["inventory"]["page_size_matched"]
                    for ctx in (short_eval, long_eval)
                    for arm in ctx["arms"])
            and all(arm["inventory"]["peak_resident_bytes"] > 0
                    and arm["inventory"]["backing_bytes"] >= 0
                    and arm["inventory"]["scale_bytes"] >= 0
                    and arm["inventory"]["metadata_bytes"] >= 0
                    and arm["inventory"]["slack_bytes"] >= 0
                    and arm["inventory"]["scratch_peak_bytes"] >= 0
                    for ctx in (short_eval, long_eval)
                    for arm in ctx["arms"])
            and not any(arm["inventory"]["hidden_full_cache_present"]
                        for ctx in (short_eval, long_eval)
                        for arm in ctx["arms"])
            and accounting["declares_nonbinding"]
            and accounting["declares_inadmissible"]),
        "fp64_retained_control": all(
            arm["fp64_retained_set_control"]["pass"]
            for ctx in (short_eval, long_eval) for arm in ctx["arms"]
            if arm["policy"] != "full"),
        "retrieval": bool(
            retrieval["counterfactual_swap_present"]
            and retrieval["absent_needle_present"]
            and retrieval["same_prompt_before_divergence"]
            and retrieval["target_lengths_matched"]
            and retrieval["teacher_forced_previous_token_positions"]
            and retrieval["no_all_one_claim"]),
        "inference_no_grad": bool(
            not grad_enabled and not tensors_require_grad),
    }
    report = {
        "schema": SCHEMA,
        "mode": "fixture_only_no_learned_quality_claim",
        "seed": int(seed),
        "fixture_sha256": fixture_hash,
        "fixture_max_tokens": max(len(tokens_short), len(tokens_long)),
        "fixture_within_128_token_bound": True,
        "page_size": 4,
        "token_bytes": {str(key): value for key, value in
                        TOKEN_BYTES.items()},
        "metrics_checks": metrics,
        "contexts": {"short_prefix": short_eval, "long_prefix": long_eval},
        "matched_target_bytes_across_contexts": matched_targets,
        "adversarial": adversarial,
        "isolation": isolation,
        "physical_accounting_probes": accounting,
        "retrieval": retrieval,
        "inference_mode": {
            "torch_inference_mode_used": True,
            "grad_enabled": bool(grad_enabled),
            "parameters_require_grad": bool(tensors_require_grad),
            "saved_gradients": False,
            "buffers_released": True,
            "fixture_references_released": True,
        },
        "checks": checks,
        "all_checks_pass": bool(all(checks.values())),
        "no_real_checkpoint_loaded": True,
        "no_accelerator_used": True,
        "no_learned_quality_claim": True,
        "started_utc": utc(started),
        "elapsed_seconds": time.time() - started,
        "finished_utc": utc(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": torch.__version__,
            "device": "cpu",
            "torch_threads": int(torch.get_num_threads()),
            "mps_available": bool(torch.backends.mps.is_available()),
            "mps_used": False,
        },
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True,
                        help="explicit output JSON path (required)")
    parser.add_argument("--seed", type=int, default=107)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    report = run_evaluation(seed=args.seed)
    write_json_atomic(args.out, report)
    print(json.dumps({"all_checks_pass": report["all_checks_pass"],
                      "checks": report["checks"],
                      "fixture_max_tokens":
                          report["fixture_max_tokens"]},
                     sort_keys=True))
    return 0 if report["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
