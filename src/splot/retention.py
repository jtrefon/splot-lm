"""Opt-in utility-adaptive KV retention for long-context research (T0094).

This module is an isolated experimental backend.  It does not change the
default ``SPLOTLM`` forward, cache ABI, training path or the T0093
``long_context`` implementation.  It reuses the T0093 codec and attention
algebra without modifying them.

Design:

* a :class:`RetentionCache` stores the same packed K/V codes as
  :class:`splot.long_context.PackedKVCache`, but in independently allocated
  pages.  A page keeps the *absolute* token positions and documents; eviction
  never renumbers RoPE positions and never moves surviving tokens.
* a whole page can be evicted, or individual tokens can be marked dead and
  later compacted into a smaller allocation.  Physical bytes are the tensor
  bytes actually retained by live or pinned pages; evicted pages are freed on
  ``reclaim`` once no snapshot pins them.
* pages can be demoted to INT4 (K and/or V) by re-encoding the stored values
  into half-width packed codes.  BF16 V is treated as sensitive and requires
  an explicit ``allow_sensitive`` arm.
* :func:`retained_gqa_attention` mirrors the T0093 tiled online-softmax
  algebra but iterates absolute-position tiles and gathers the retained tokens
  of each tile.  With zero eviction it reproduces the baseline attention
  exactly.
* :class:`RetentionRunner` subclasses :class:`LongContextRunner` and swaps
  only the GQA cache and attention call.  GDN recurrence, pass identity,
  snapshots and rollback remain the parent implementation.

All statistics are bounded per live page: a mean key, optional min/max key
bounds, and a small fixed set of scalars.  No attention matrix is stored.
"""
from __future__ import annotations

import bisect
import math
import time
import uuid
from dataclasses import dataclass, field

import torch

from .dense import GQA
from .gdn import GatedDeltaNet
from .long_context import (DEFAULT_GROUP_SIZE, DEFAULT_QUERY_TILE,
                           DEFAULT_KEY_TILE, E4M3Codebook, LongContextError,
                           LongContextRunner, PackedKVCache, _dequantize_one,
                           _pack_int4, _quantize_one, _scale_dtype,
                           _unpack_int4, dequantize_kv, quantize_kv)

SUPPORTED_TIERS = ("int4", "int8", "bf16", "fp32")
STAT_KEYS = ("mass", "value", "exposures", "ema_share", "var", "last_hit")
STAT_BYTES = 8 * len(STAT_KEYS)


class RetentionError(LongContextError):
    """Invalid retention configuration, state or operation."""


@dataclass
class RetentionPage:
    page_id: int
    slot: int
    positions: torch.Tensor
    documents: torch.Tensor
    k_codes: torch.Tensor
    v_codes: torch.Tensor
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None
    k_dtype: str
    v_dtype: str
    live: torch.Tensor
    evicted: bool = False
    evict_epoch: int = -1
    pin_count: int = 0
    mean_key: torch.Tensor | None = None
    key_min: torch.Tensor | None = None
    key_max: torch.Tensor | None = None
    key_norm_max: float = 0.0
    value_norm_max: float = 0.0
    stats: dict = field(default_factory=dict)
    copied_bytes: int = 0

    @property
    def start(self) -> int:
        if self.positions.numel() == 0:
            return 0
        return int(self.positions[0])

    @property
    def end(self) -> int:
        if self.positions.numel() == 0:
            return 0
        return int(self.positions[-1]) + 1

    @property
    def retained(self) -> int:
        return int(self.live.sum())

    def storage_bytes(self) -> int:
        total = 0
        for tensor in (self.k_codes, self.v_codes, self.k_scale, self.v_scale,
                       self.positions, self.documents, self.live):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        if self.mean_key is not None:
            total += self.mean_key.numel() * self.mean_key.element_size()
        if self.key_min is not None:
            total += self.key_min.numel() * self.key_min.element_size()
        if self.key_max is not None:
            total += self.key_max.numel() * self.key_max.element_size()
        return total + STAT_BYTES + 16

    def logical_bytes(self) -> int:
        """Bytes of live codes, scales and metadata without capacity slack."""
        n = self.retained
        total = 0
        for tensor in (self.k_codes, self.v_codes):
            if tensor is not None:
                total += (tensor.numel() // max(self.positions.numel(), 1)) * n \
                    * tensor.element_size()
        for tensor in (self.k_scale, self.v_scale):
            if tensor is not None:
                total += (tensor.numel() // max(self.positions.numel(), 1)) * n \
                    * tensor.element_size()
        total += 16 * n
        return total


class RetentionMark:
    """Pinned snapshot of a retention cache."""

    def __init__(self, cache, length, generation, page_ids, live, evicted):
        self.mark_id = uuid.uuid4().hex
        self.lineage = cache.lineage
        self.length = length
        self.generation = generation
        self.page_ids = page_ids
        self.live = live
        self.evicted = evicted
        self.released = False


class RetentionCache:
    """Independently allocated paged KV cache with retention operations."""

    def __init__(self, owner, dtype: str, *, kv_heads: int, head_dim: int,
                 device, page_size: int = 128,
                 codebook: E4M3Codebook | None = None,
                 group_size: int | None = None,
                 scale_dtype="float16", k_dtype: str | None = None,
                 v_dtype: str | None = None, store_bounds: bool = False,
                 explicit_positions: bool = True):
        if dtype not in SUPPORTED_TIERS:
            raise RetentionError("unsupported cache dtype")
        self.k_dtype = dtype if k_dtype is None else k_dtype
        self.v_dtype = dtype if v_dtype is None else v_dtype
        if self.k_dtype not in SUPPORTED_TIERS \
                or self.v_dtype not in SUPPORTED_TIERS:
            raise RetentionError("unsupported cache dtype")
        if type(kv_heads) is not int or kv_heads <= 0:
            raise RetentionError("invalid KV head count")
        if type(head_dim) is not int or head_dim <= 0:
            raise RetentionError("invalid head dimension")
        if "int4" in (self.k_dtype, self.v_dtype) and head_dim % 2:
            raise RetentionError("INT4 requires an even head dimension")
        if type(page_size) is not int or page_size <= 0:
            raise RetentionError("invalid page size")
        if group_size is None:
            group_size = min(DEFAULT_GROUP_SIZE, head_dim)
        if type(group_size) is not int or group_size <= 0 \
                or head_dim % group_size:
            raise RetentionError("invalid scale group size")
        self.owner = owner
        self.dtype = dtype
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.page_size = page_size
        self.group_size = group_size
        self.scale_dtype = _scale_dtype(scale_dtype)
        self.explicit_positions = bool(explicit_positions)
        self.store_bounds = bool(store_bounds)
        self.codebook = codebook or E4M3Codebook(self.device)
        if self.codebook.table.device != self.device:
            self.codebook.to(self.device)
        self.pages: list[RetentionPage] = []
        self.length = 0
        self.lineage = uuid.uuid4().hex
        self._generation = 0
        self._next_page_id = 0
        self._next_slot = 0
        self._epoch = 0
        self._marks: dict[str, RetentionMark] = {}
        self._reclaimed_pages = 0
        self._reclaimed_tokens = 0
        self._copied_bytes = 0
        self._copy_seconds = 0.0
        self.stats = {"append_calls": 0, "append_seconds": 0.0,
                      "read_calls": 0, "pages_read": 0,
                      "evicted_pages": 0, "evicted_tokens": 0,
                      "compacted_pages": 0, "demoted_pages": 0,
                      "reclaimed_pages": 0, "reclaimed_tokens": 0,
                      "copy_bytes": 0, "copy_seconds": 0.0}

    # ------------------------------------------------------------------ meta
    @property
    def code_width(self) -> int:
        return self.head_dim // 2 if self.k_dtype == "int4" else self.head_dim

    def _code_itemsize(self, dtype: str) -> int:
        if dtype == "fp32":
            return 4
        if dtype == "bf16":
            return 2
        return 1

    def _page_code_bytes(self, page: RetentionPage) -> tuple[int, int]:
        k = page.k_codes.numel() * page.k_codes.element_size()
        v = page.v_codes.numel() * page.v_codes.element_size()
        return k, v

    def validate(self, owner=None):
        if owner is not None and owner is not self.owner:
            raise RetentionError("cache owner mismatch")
        expected = 0
        for page in self.pages:
            if page.evicted:
                continue
            if page.positions.numel() == 0:
                raise RetentionError("live page without positions")
            if not bool((page.live).any()):
                raise RetentionError("live page without retained tokens")
            first = int(page.positions[0])
            last = int(page.positions[-1])
            if first < expected:
                raise RetentionError("cache pages overlap or reorder")
            expected = last + 1
            if int((page.positions[1:] <= page.positions[:-1]).any()) \
                    if page.positions.numel() > 1 else False:
                raise RetentionError("page positions not increasing")
        if self.length < expected:
            raise RetentionError("cache length below page extent")

    # ----------------------------------------------------------------- write
    def append(self, k: torch.Tensor, v: torch.Tensor,
               positions: torch.Tensor, documents: torch.Tensor):
        started = time.perf_counter()
        self.validate()
        if k.shape != v.shape or k.ndim != 3:
            raise RetentionError("K/V shape mismatch")
        if k.shape[1:] != (self.kv_heads, self.head_dim):
            raise RetentionError("K/V head shape mismatch")
        if k.device != self.device or v.device != self.device:
            raise RetentionError("K/V device mismatch")
        n = k.shape[0]
        if positions.numel() != n or documents.numel() != n:
            raise RetentionError("cache metadata length mismatch")
        expected = torch.arange(self.length, self.length + n,
                                dtype=positions.dtype, device=positions.device)
        if not torch.equal(positions, expected):
            raise RetentionError("retention cache requires contiguous positions")
        offset = 0
        while offset < n:
            take = min(self.page_size, n - offset)
            sl = slice(offset, offset + take)
            k_codes, v_codes, k_scale, v_scale = quantize_kv(
                k[sl], v[sl], self.dtype, self.codebook,
                group_size=self.group_size, scale_dtype=self.scale_dtype,
                k_dtype=self.k_dtype, v_dtype=self.v_dtype)
            page = RetentionPage(
                page_id=self._next_page_id, slot=self._next_slot,
                positions=positions[sl].clone(),
                documents=documents[sl].clone(),
                k_codes=k_codes, v_codes=v_codes, k_scale=k_scale,
                v_scale=v_scale, k_dtype=self.k_dtype,
                v_dtype=self.v_dtype,
                live=torch.ones(take, dtype=torch.bool, device=self.device))
            self._next_page_id += 1
            self._next_slot += 1
            self._refresh_summaries(page)
            for key in STAT_KEYS:
                page.stats[key] = 0.0
            self.pages.append(page)
            self.length += take
            offset += take
        self._generation += 1
        self.stats["append_calls"] += 1
        self.stats["append_seconds"] += time.perf_counter() - started

    def _refresh_summaries(self, page: RetentionPage):
        k = self._decode_side(page, "k", None)
        v = self._decode_side(page, "v", None)
        page.mean_key = k.mean(dim=0).to(torch.float32)
        page.key_norm_max = float(k.detach().norm(dim=-1).max())
        page.value_norm_max = float(v.detach().norm(dim=-1).max())
        if self.store_bounds:
            page.key_min = k.min(dim=0).values.to(torch.float16)
            page.key_max = k.max(dim=0).values.to(torch.float16)
        else:
            page.key_min = None
            page.key_max = None

    def _decode_side(self, page: RetentionPage, side: str, index):
        if side == "k":
            codes, scale, dtype = page.k_codes, page.k_scale, page.k_dtype
        else:
            codes, scale, dtype = page.v_codes, page.v_scale, page.v_dtype
        if index is not None:
            codes = codes.index_select(0, index)
            if scale is not None:
                scale = scale.index_select(0, index)
        return _dequantize_one(codes, scale, dtype, self.codebook,
                               self.head_dim, self.group_size)

    def _decode(self, page: RetentionPage, index=None):
        return (self._decode_side(page, "k", index),
                self._decode_side(page, "v", index))

    # ------------------------------------------------------------------ read
    def _overlapping(self, start: int, end: int, page_filter=None):
        located = []
        for page in self.pages:
            if page.evicted:
                continue
            if page_filter is not None and page.page_id not in page_filter:
                continue
            if page.end <= start:
                continue
            if page.start >= end:
                break
            mask = (page.positions >= start) & (page.positions < end) & page.live
            index = mask.nonzero().flatten()
            if index.numel():
                located.append((page, index))
        return located

    def read(self, start: int, end: int, page_filter=None):
        if not 0 <= start <= end <= self.length:
            raise RetentionError("cache read range invalid")
        self.stats["read_calls"] += 1
        located = self._overlapping(start, end, page_filter)
        if not located:
            empty = torch.zeros((0, self.kv_heads, self.head_dim),
                                dtype=torch.float32, device=self.device)
            return (empty, empty,
                    torch.zeros(0, dtype=torch.long, device=self.device),
                    torch.zeros(0, dtype=torch.long, device=self.device))
        k_parts, v_parts, pos_parts, doc_parts = [], [], [], []
        for page, index in located:
            k, v = self._decode(page, index)
            k_parts.append(k)
            v_parts.append(v)
            pos_parts.append(page.positions.index_select(0, index))
            doc_parts.append(page.documents.index_select(0, index))
            self.stats["pages_read"] += 1
        return (torch.cat(k_parts, dim=0), torch.cat(v_parts, dim=0),
                torch.cat(pos_parts, dim=0), torch.cat(doc_parts, dim=0))

    def read_segments(self, start: int, end: int):
        located = self._overlapping(start, end)
        if not located:
            return None, []
        k_parts, v_parts, pos_parts, doc_parts = [], [], [], []
        segments = []
        offset = 0
        for page, index in located:
            k, v = self._decode(page, index)
            count = index.numel()
            k_parts.append(k)
            v_parts.append(v)
            pos_parts.append(page.positions.index_select(0, index))
            doc_parts.append(page.documents.index_select(0, index))
            segments.append((page, offset, offset + count))
            offset += count
            self.stats["pages_read"] += 1
        return (torch.cat(k_parts, dim=0), torch.cat(v_parts, dim=0),
                torch.cat(pos_parts, dim=0), torch.cat(doc_parts, dim=0)), segments

    def retained_positions(self) -> torch.Tensor:
        parts = [page.positions[page.live] for page in self.pages
                 if not page.evicted]
        if not parts:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        return torch.cat(parts)

    def retained_tokens(self) -> int:
        return int(sum(page.retained for page in self.pages if not page.evicted))

    # -------------------------------------------------------------- retention
    def mark(self) -> RetentionMark:
        self.validate()
        for page in self.pages:
            page.pin_count += 1
        mark = RetentionMark(
            self, self.length, self._generation,
            tuple(page.page_id for page in self.pages),
            {page.page_id: page.live.clone() for page in self.pages},
            {page.page_id: page.evicted for page in self.pages})
        self._marks[mark.mark_id] = mark
        self._epoch += 1
        return mark

    def release(self, mark: RetentionMark):
        if not isinstance(mark, RetentionMark):
            raise RetentionError("invalid cache mark")
        if mark.mark_id not in self._marks:
            raise RetentionError("mark already released")
        del self._marks[mark.mark_id]
        for page in self.pages:
            if page.page_id in mark.page_ids:
                page.pin_count = max(0, page.pin_count - 1)
        mark.released = True
        self._epoch += 1

    def rollback(self, mark: RetentionMark):
        if not isinstance(mark, RetentionMark) or mark.lineage != self.lineage:
            raise RetentionError("cache mark lineage mismatch")
        if mark.mark_id not in self._marks:
            raise RetentionError("cannot roll back a released mark")
        if mark.generation > self._generation:
            raise RetentionError("cache mark from future generation")
        if mark.length > self.length:
            raise RetentionError("invalid cache mark length")
        index = {page.page_id: page for page in self.pages}
        for page_id in mark.page_ids:
            if page_id not in index:
                raise RetentionError("pinned page was reclaimed")
        self.pages = [page for page in self.pages
                      if page.page_id in mark.page_ids]
        for page in self.pages:
            page.live = mark.live[page.page_id].clone()
            page.evicted = mark.evicted[page.page_id]
            if page.evicted:
                page.evict_epoch = self._epoch
        self.length = mark.length
        self._generation += 1
        self.release(mark)

    def evict_pages(self, page_ids):
        if not page_ids:
            return 0
        wanted = set(page_ids)
        removed = 0
        removed_tokens = 0
        for page in self.pages:
            if page.page_id in wanted and not page.evicted:
                removed_tokens += page.retained
                page.evicted = True
                page.live.zero_()
                page.evict_epoch = self._epoch
                removed += 1
        self.stats["evicted_pages"] += removed
        self.stats["evicted_tokens"] += removed_tokens
        self._generation += 1
        return removed

    def evict_tokens(self, page_ids, token_mask=None):
        """Mark individual tokens dead inside the given pages."""
        wanted = set(page_ids)
        removed = 0
        for page in self.pages:
            if page.page_id not in wanted or page.evicted:
                continue
            if token_mask is None:
                continue
            live = page.live & token_mask
            removed += int(page.live.sum()) - int(live.sum())
            page.live = live
        self._generation += 1
        return removed

    def reclaim(self):
        """Free evicted pages that are not pinned by an active snapshot."""
        if any(page.pin_count > 0 for page in self.pages):
            return 0
        keep, freed = [], 0
        for page in self.pages:
            if page.evicted:
                self._reclaimed_tokens += int(page.positions.numel())
                freed += 1
                self._reclaimed_pages += 1
            else:
                keep.append(page)
        self.pages = keep
        self.stats["reclaimed_pages"] += freed
        self._generation += 1
        return freed

    def compact_pages(self, page_ids):
        """Drop dead tokens and shrink the retained allocation."""
        wanted = set(page_ids)
        compacted = 0
        for page in self.pages:
            if page.page_id not in wanted or page.evicted:
                continue
            if page.live.all():
                continue
            index = page.live.nonzero().flatten()
            if index.numel() == page.positions.numel():
                continue
            started = time.perf_counter()
            before = page.storage_bytes()
            page.k_codes = page.k_codes.index_select(0, index).contiguous()
            page.v_codes = page.v_codes.index_select(0, index).contiguous()
            if page.k_scale is not None:
                page.k_scale = page.k_scale.index_select(0, index).contiguous()
            if page.v_scale is not None:
                page.v_scale = page.v_scale.index_select(0, index).contiguous()
            page.positions = page.positions.index_select(0, index).contiguous()
            page.documents = page.documents.index_select(0, index).contiguous()
            page.live = torch.ones(index.numel(), dtype=torch.bool,
                                   device=self.device)
            self._refresh_summaries(page)
            page.copied_bytes += before + page.storage_bytes()
            self._copied_bytes += before + page.storage_bytes()
            self._copy_seconds += time.perf_counter() - started
            compacted += 1
        self.stats["compacted_pages"] += compacted
        self.stats["copy_bytes"] = self._copied_bytes
        self.stats["copy_seconds"] = self._copy_seconds
        if compacted:
            self._generation += 1
        return compacted

    def demote_pages(self, page_ids, *, k: bool = True, v: bool = True,
                     allow_sensitive: bool = False):
        """Re-encode page K and/or V from stored values into INT4 codes."""
        wanted = set(page_ids)
        demoted = 0
        for page in self.pages:
            if page.page_id not in wanted or page.evicted:
                continue
            if v and page.v_dtype == "bf16" and not allow_sensitive:
                raise RetentionError(
                    "refusing to demote sensitive BF16 V without explicit arm")
            if not k and not v:
                continue
            started = time.perf_counter()
            before = page.storage_bytes()
            k_values = self._decode_side(page, "k", None)
            v_values = self._decode_side(page, "v", None)
            if k and page.k_dtype != "int4":
                new_codes, new_scale = _quantize_one(
                    k_values.float(), "int4", self.codebook, self.group_size,
                    self.scale_dtype)
                old_bytes = page.k_codes.numel() * page.k_codes.element_size()
                page.k_codes = new_codes
                page.k_scale = new_scale
                page.k_dtype = "int4"
                self._copied_bytes += old_bytes + new_codes.numel() \
                    * new_codes.element_size()
            if v and page.v_dtype != "int4":
                new_codes, new_scale = _quantize_one(
                    v_values.float(), "int4", self.codebook, self.group_size,
                    self.scale_dtype)
                old_bytes = page.v_codes.numel() * page.v_codes.element_size()
                page.v_codes = new_codes
                page.v_scale = new_scale
                page.v_dtype = "int4"
                self._copied_bytes += old_bytes + new_codes.numel() \
                    * new_codes.element_size()
            self._refresh_summaries(page)
            page.copied_bytes += before + page.storage_bytes()
            self._copy_seconds += time.perf_counter() - started
            self.stats["demoted_pages"] += 1
            demoted += 1
        self.stats["copy_bytes"] = self._copied_bytes
        self.stats["copy_seconds"] = self._copy_seconds
        if demoted:
            self._generation += 1
        return demoted

    def split_off(self, page_id: int, mask: torch.Tensor):
        """Split a page into consecutive runs, moving ``mask`` tokens out.

        Every resulting page keeps a contiguous absolute-position run, so the
        page list stays sorted and retained reads stay in position order.
        """
        page = next((item for item in self.pages
                     if item.page_id == page_id and not item.evicted), None)
        if page is None:
            raise RetentionError("split page not found")
        if mask.numel() != page.positions.numel():
            raise RetentionError("split mask length mismatch")
        mask = (mask & page.live).to(torch.bool)
        if not bool(mask.any()) or bool(mask.all()):
            raise RetentionError("split must leave two nonempty parts")
        started = time.perf_counter()
        before = page.storage_bytes()
        positions = page.positions
        source = {
            "positions": page.positions,
            "documents": page.documents,
            "k_codes": page.k_codes,
            "v_codes": page.v_codes,
            "k_scale": page.k_scale,
            "v_scale": page.v_scale,
            "k_dtype": page.k_dtype,
            "v_dtype": page.v_dtype,
        }
        change = torch.ones(positions.numel(), dtype=torch.bool,
                            device=self.device)
        if positions.numel() > 1:
            change[1:] = (positions[1:] != positions[:-1] + 1) \
                | (mask[1:] != mask[:-1])
        starts = change.nonzero().flatten().tolist() + [positions.numel()]
        runs = [(starts[index], starts[index + 1], bool(mask[starts[index]]))
                for index in range(len(starts) - 1)]
        original_id = page.page_id
        built = []
        for run_index, (lo, hi, moved) in enumerate(runs):
            index = torch.arange(lo, hi, device=self.device)
            if run_index == 0:
                target = page
            else:
                target = RetentionPage(
                    page_id=self._next_page_id, slot=self._next_slot,
                    positions=source["positions"].index_select(0, index).contiguous(),
                    documents=source["documents"].index_select(0, index).contiguous(),
                    k_codes=source["k_codes"].index_select(0, index).contiguous(),
                    v_codes=source["v_codes"].index_select(0, index).contiguous(),
                    k_scale=(None if source["k_scale"] is None else
                             source["k_scale"].index_select(0, index).contiguous()),
                    v_scale=(None if source["v_scale"] is None else
                             source["v_scale"].index_select(0, index).contiguous()),
                    k_dtype=source["k_dtype"], v_dtype=source["v_dtype"],
                    live=torch.ones(index.numel(), dtype=torch.bool,
                                    device=self.device))
                self._next_page_id += 1
                self._next_slot += 1
                for key in STAT_KEYS:
                    target.stats[key] = 0.0
            if run_index == 0:
                target.k_codes = source["k_codes"].index_select(0, index).contiguous()
                target.v_codes = source["v_codes"].index_select(0, index).contiguous()
                if source["k_scale"] is not None:
                    target.k_scale = source["k_scale"].index_select(0, index).contiguous()
                if source["v_scale"] is not None:
                    target.v_scale = source["v_scale"].index_select(0, index).contiguous()
                target.positions = source["positions"].index_select(0, index).contiguous()
                target.documents = source["documents"].index_select(0, index).contiguous()
                target.live = torch.ones(index.numel(), dtype=torch.bool,
                                         device=self.device)
            self._refresh_summaries(target)
            built.append((target, moved, index.numel()))
        self.pages = [item for item in self.pages
                      if item.page_id != original_id] + [item[0] for item in built]
        self.pages.sort(key=lambda item: item.start)
        copied = before + sum(item[0].storage_bytes() for item in built)
        self._copied_bytes += copied
        self._copy_seconds += time.perf_counter() - started
        page.copied_bytes += copied
        self.stats["copy_bytes"] = self._copied_bytes
        self.stats["copy_seconds"] = self._copy_seconds
        self.stats["split_pages"] = self.stats.get("split_pages", 0) + 1
        self._generation += 1
        return [item[0] for item in built if item[1]]

    def truncate(self, length: int):
        if type(length) is not int or not 0 <= length <= self.length:
            raise RetentionError("invalid truncate length")
        for page in self.pages:
            if page.evicted:
                continue
            keep = page.positions < length
            if not bool(keep.any()):
                page.evicted = True
                page.live.zero_()
                page.evict_epoch = self._epoch
                continue
            if not bool(keep.all()):
                index = keep.nonzero().flatten()
                page.k_codes = page.k_codes.index_select(0, index).contiguous()
                page.v_codes = page.v_codes.index_select(0, index).contiguous()
                if page.k_scale is not None:
                    page.k_scale = page.k_scale.index_select(0, index).contiguous()
                if page.v_scale is not None:
                    page.v_scale = page.v_scale.index_select(0, index).contiguous()
                page.positions = page.positions.index_select(0, index)
                page.documents = page.documents.index_select(0, index)
                page.live = torch.ones(index.numel(), dtype=torch.bool,
                                       device=self.device)
                self._refresh_summaries(page)
        self.length = length
        self._generation += 1

    # ------------------------------------------------------------- accounting
    def memory_bytes(self) -> int:
        return int(sum(page.storage_bytes() for page in self.pages))

    def resident_bytes(self) -> int:
        return int(sum(page.storage_bytes() for page in self.pages
                       if not page.evicted))

    def logical_bytes(self) -> int:
        return int(sum(page.logical_bytes() for page in self.pages
                       if not page.evicted))

    def slack_bytes(self) -> int:
        return self.resident_bytes() - self.logical_bytes()

    def breakdown(self) -> dict:
        codes = scales = metadata = summaries = tombstones = 0
        for page in self.pages:
            if page.evicted:
                tombstones += page.storage_bytes()
                continue
            codes += page.k_codes.numel() * page.k_codes.element_size()
            codes += page.v_codes.numel() * page.v_codes.element_size()
            for tensor in (page.k_scale, page.v_scale):
                if tensor is not None:
                    scales += tensor.numel() * tensor.element_size()
            metadata += page.positions.numel() * page.positions.element_size()
            metadata += page.documents.numel() * page.documents.element_size()
            metadata += page.live.numel() * page.live.element_size()
            if page.mean_key is not None:
                summaries += page.mean_key.numel() * page.mean_key.element_size()
            if page.key_min is not None:
                summaries += page.key_min.numel() * page.key_min.element_size()
            if page.key_max is not None:
                summaries += page.key_max.numel() * page.key_max.element_size()
            summaries += STAT_BYTES + 16
        total = codes + scales + metadata + summaries + tombstones
        return {"codes_bytes": codes, "scales_bytes": scales,
                "metadata_bytes": metadata, "summary_bytes": summaries,
                "tombstone_bytes": tombstones, "total_bytes": total,
                "resident_bytes": self.resident_bytes(),
                "logical_bytes": self.logical_bytes(),
                "slack_bytes": self.slack_bytes(),
                "pages": len(self.pages), "retained_tokens": self.retained_tokens()}

    def inventory(self) -> dict:
        return {
            "dtype": self.dtype, "k_dtype": self.k_dtype,
            "v_dtype": self.v_dtype, "length": self.length,
            "retained_tokens": self.retained_tokens(),
            "pages": len(self.pages), "page_size": self.page_size,
            "kv_heads": self.kv_heads, "head_dim": self.head_dim,
            "group_size": self.group_size,
            "scale_dtype": str(self.scale_dtype).replace("torch.", ""),
            "memory_bytes": self.memory_bytes(),
            "resident_bytes": self.resident_bytes(),
            "logical_bytes": self.logical_bytes(),
            "slack_bytes": self.slack_bytes(),
            "generation": self._generation, "lineage": self.lineage,
            "marks": len(self._marks),
            "stats": dict(self.stats),
        }


def retained_gqa_attention(q: torch.Tensor, cache: RetentionCache,
                           query_positions: torch.Tensor,
                           query_documents: torch.Tensor,
                           query_valid: torch.Tensor, *,
                           query_indices: torch.Tensor | None = None,
                           query_tile: int = DEFAULT_QUERY_TILE,
                           key_tile: int = DEFAULT_KEY_TILE,
                           collect_stats: bool = False,
                           decay: float = 1.0,
                           page_filter=None):
    """Tiled online-softmax GQA over retained absolute-position tiles.

    Mirrors :func:`splot.long_context.tiled_gqa_attention` algebra.  The query
    and key positions are absolute token positions, so eviction never changes
    RoPE or causal semantics.  With zero eviction the result is the baseline.
    """
    if q.ndim != 3 or q.shape[0] != query_positions.numel():
        raise RetentionError("query shape mismatch")
    if query_documents.numel() != q.shape[0] \
            or query_valid.numel() != q.shape[0]:
        raise RetentionError("query metadata mismatch")
    if query_indices is None:
        query_indices = query_positions
    if query_indices.numel() != q.shape[0]:
        raise RetentionError("query index metadata mismatch")
    if q.shape[1] % cache.kv_heads:
        raise RetentionError("query/KV head mismatch")
    if type(query_tile) is not int or query_tile <= 0 \
            or type(key_tile) is not int or key_tile <= 0:
        raise RetentionError("invalid tile size")
    group = q.shape[1] // cache.kv_heads
    d = q.shape[-1]
    if d != cache.head_dim:
        raise RetentionError("query head dimension mismatch")
    out = torch.zeros_like(q, dtype=torch.float32)
    scale = 1.0 / math.sqrt(d)
    total = q.shape[0]
    for q_start in range(0, total, query_tile):
        q_end = min(q_start + query_tile, total)
        q_block = q[q_start:q_end].float().transpose(0, 1).reshape(
            cache.kv_heads, group, q_end - q_start, d)
        q_idx = query_indices[q_start:q_end]
        q_doc = query_documents[q_start:q_end]
        q_ok = query_valid[q_start:q_end]
        m = torch.full((cache.kv_heads, group, q_end - q_start),
                       -1e30, dtype=torch.float32, device=q.device)
        l = torch.zeros_like(m)
        acc = torch.zeros((cache.kv_heads, group, q_end - q_start, d),
                          dtype=torch.float32, device=q.device)
        if int(q_idx.min().item()) < 0:
            raise RetentionError("query index negative")
        key_end = min(int(q_idx.max().item()) + 1, cache.length)
        page_mass: dict[int, float] = {}
        page_value: dict[int, float] = {}
        page_bound_acc: dict[int, float] = {}
        total_mass = 0.0
        for k_start in range(0, key_end, key_tile):
            k_stop = min(k_start + key_tile, key_end)
            k, v, k_pos, k_doc = cache.read(k_start, k_stop, page_filter)
            if k.shape[0] == 0:
                continue
            k_flat = k.float().transpose(0, 1).unsqueeze(1).expand(
                cache.kv_heads, group, k.shape[0], d).reshape(
                    cache.kv_heads * group, k.shape[0], d)
            v_flat = v.float().transpose(0, 1).unsqueeze(1).expand(
                cache.kv_heads, group, k.shape[0], d).reshape(
                    cache.kv_heads * group, k.shape[0], d)
            q_flat = q_block.reshape(cache.kv_heads * group,
                                     q_end - q_start, d)
            scores = torch.bmm(q_flat, k_flat.transpose(1, 2)) * scale
            scores = scores.reshape(cache.kv_heads, group,
                                    q_end - q_start, k.shape[0])
            allowed = ((k_pos[None, :] <= q_idx[:, None])
                       & (k_doc[None, :] == q_doc[:, None]))
            scores = scores.masked_fill(~allowed[None, None], -1e30)
            tile_max = scores.amax(-1)
            probs = torch.softmax(scores, dim=-1)
            row_allowed = allowed.any(-1)[None, None, :, None]
            probs = probs * row_allowed.to(probs.dtype)
            if collect_stats:
                located = cache._overlapping(k_start, k_stop, page_filter)
                offset = 0
                v_norm = v.float().norm(dim=-1).mean(dim=1)
                q_head_mean = q_block.float().mean(dim=(1, 2))
                for page, index in located:
                    count = index.numel()
                    segment = probs[:, :, :, offset:offset + count]
                    mass = float(segment.mean(dim=0).sum().item())
                    value = float((segment * v_norm[offset:offset + count]
                                   .view(1, 1, -1)).mean(dim=0).sum().item())
                    page_mass[page.page_id] = page_mass.get(page.page_id, 0.0) \
                        + mass
                    page_value[page.page_id] = page_value.get(
                        page.page_id, 0.0) + value
                    if page.key_min is not None:
                        upper = torch.maximum(
                            q_head_mean * page.key_min.float(),
                            q_head_mean * page.key_max.float()).sum(-1).mean()
                        page_bound_acc[page.page_id] = page_bound_acc.get(
                            page.page_id, 0.0) + float(upper) / math.sqrt(d)
                    total_mass += mass
                    offset += count
            tile_sum = torch.exp(torch.logsumexp(scores, dim=-1) - tile_max)
            tile_sum = tile_sum * row_allowed.squeeze(-1).to(tile_sum.dtype)
            new_max = torch.maximum(m, tile_max)
            alpha = torch.exp(m - new_max)
            beta = torch.exp(tile_max - new_max)
            l = l * alpha + tile_sum * beta
            contribution = torch.bmm(
                probs.reshape(cache.kv_heads * group, q_end - q_start,
                              k.shape[0]),
                v_flat).reshape(cache.kv_heads, group, q_end - q_start, d)
            acc = acc * alpha.unsqueeze(-1) \
                + contribution * (beta * tile_sum).unsqueeze(-1)
            m = new_max
        result = acc / l.clamp_min(1e-30).unsqueeze(-1)
        result = torch.where(l.unsqueeze(-1) > 0, result,
                             torch.zeros_like(result))
        result = result.reshape(cache.kv_heads, group,
                                q_end - q_start, d)
        result = result.reshape(cache.kv_heads * group,
                                q_end - q_start, d).transpose(0, 1)
        result = torch.where(q_ok[:, None, None], result,
                             torch.zeros_like(result))
        out[q_start:q_end] = result
        if collect_stats and page_mass:
            by_id = {page.page_id: page for page in cache.pages}
            inv = 1.0 / max(total_mass, 1e-30)
            for page_id, mass in page_mass.items():
                page = by_id.get(page_id)
                if page is None or page.evicted:
                    continue
                stats = page.stats
                stats["mass"] = decay * stats.get("mass", 0.0) + mass
                stats["value"] = decay * stats.get("value", 0.0) \
                    + page_value.get(page_id, 0.0)
                stats["bound"] = decay * stats.get("bound", 0.0) \
                    + page_bound_acc.get(page_id, 0.0)
                stats["exposures"] = decay * stats.get("exposures", 0.0) + 1.0
                share = mass * inv
                ema = stats.get("ema_share", 0.0)
                stats["ema_share"] = decay * ema + (1.0 - decay) * share
                stats["var"] = decay * stats.get("var", 0.0) \
                    + (1.0 - decay) * (share - ema) ** 2
                stats["last_hit"] = 1.0
    return out.to(q.dtype)


class RetentionRunner(LongContextRunner):
    """LongContextRunner with retention caches and optional retention hooks."""

    def __init__(self, model, *, retention_page_size: int = 128,
                 store_bounds: bool = False, retention_hook=None, **kwargs):
        self.retention_page_size = int(retention_page_size)
        self.store_bounds = bool(store_bounds)
        self.retention_hook = retention_hook
        self.retention_registry: dict[int, list] = {}
        super().__init__(model, **kwargs)

    def _build_caches(self):
        c = self.model.config
        keys = ([("P", 0, i) for i in range(c.prelude)]
                + [("C", r, i) for r in range(1, c.default_loops + 1)
                   for i in range(c.core)]
                + [("Q", c.default_loops, i) for i in range(c.coda)])
        for key in keys:
            stage, _, index = key
            block = (self.model.prelude[index] if stage == "P"
                     else self.model.core[index] if stage == "C"
                     else self.model.coda[index])
            attn = block.attn
            if isinstance(attn, GatedDeltaNet):
                self.gdn_states[key] = None
                continue
            if not isinstance(attn, GQA):
                raise RetentionError("unexpected block attention type")
            k_dtype, v_dtype = self.layer_kv_dtypes.get(
                key, (self.k_dtype, self.v_dtype))
            self.caches[key] = RetentionCache(
                self._owner, self.dtype, kv_heads=attn.c.kv_heads,
                head_dim=attn.c.head_dim, device=self.device,
                page_size=self.retention_page_size, codebook=self.codebook,
                group_size=self.group_size, scale_dtype=self.scale_dtype,
                k_dtype=k_dtype, v_dtype=v_dtype,
                store_bounds=self.store_bounds)

    def _block_forward(self, block, x, positions, documents, valid, key,
                       plans, *, pass_id, dense=False, capture=None):
        attn = block.attn
        self._trace_event("block_in", key, x, positions[0], documents[0])
        if isinstance(attn, GQA):
            cache = self.caches.get(key)
            if cache is None:
                raise RetentionError("missing GQA cache")
            self.counters["attention_output_calls"] += 1
            n = x.shape[1]
            u = block.n1(x)[0]
            q = self.rope_fn(attn.q(u).view(n, attn.c.q_heads,
                                            attn.c.head_dim).transpose(0, 1),
                             positions[0], attn.c.rope_theta).transpose(0, 1)
            k = self.rope_fn(attn.k(u).view(n, attn.c.kv_heads,
                                            attn.c.head_dim).transpose(0, 1),
                             positions[0], attn.c.rope_theta).transpose(0, 1)
            v = attn.v(u).view(n, attn.c.kv_heads, attn.c.head_dim)
            cache.append(k, v, positions[0], documents[0])
            query_indices = torch.arange(cache.length - n, cache.length,
                                         device=x.device)
            y = retained_gqa_attention(
                q, cache, positions[0], documents[0], valid[0],
                query_indices=query_indices, query_tile=self.query_tile,
                key_tile=self.key_tile)
            if capture is not None and str(key) in capture.get("layers", set()):
                wanted = capture.get("positions", set())
                rows = [i for i, value in enumerate(
                    positions[0].detach().cpu().tolist()) if value in wanted]
                if rows:
                    index = torch.tensor(rows, dtype=torch.long,
                                         device=x.device)
                    item = capture.setdefault("data", {}).setdefault(
                        str(key), {"q": [], "y": [], "positions": [],
                                   "indices": [], "documents": [],
                                   "route": []})
                    item["q"].append(q.index_select(0, index).detach().float().cpu())
                    item["y"].append(y.index_select(0, index).detach().float().cpu())
                    item["positions"].append(
                        positions[0].detach().cpu().index_select(0, index.cpu()))
                    item["indices"].append(
                        query_indices.detach().cpu().index_select(0, index.cpu()))
                    item["documents"].append(
                        documents[0].detach().cpu().index_select(0, index.cpu()))
            y_heads = y
            y = y_heads.reshape(n, -1)
            if attn.output_gate is not None:
                y = y * attn.output_gate(u).sigmoid()
            y = attn.o(y)
            x = x + y.unsqueeze(0)
        elif isinstance(attn, GatedDeltaNet):
            y = self._gdn_forward(block, block.n1(x)[0], key, plans)
            x = x + y.unsqueeze(0)
        else:
            raise RetentionError("unexpected block attention type")
        self._trace_event("mixer_out", key, x, positions[0], documents[0])
        u = block.n2(x)[0]
        if hasattr(block, "moe"):
            ffn, route = block.moe(u.unsqueeze(0), valid, pass_id=pass_id)
            ffn = ffn[0]
            self._trace_event("route", key, route, positions[0], documents[0])
            if capture is not None and str(key) in capture.get("layers", set()):
                item = capture.setdefault("data", {}).get(str(key))
                if item is not None:
                    item.setdefault("route", []).append({
                        "chosen": route.selected.detach().cpu(),
                        "weight": route.weights.detach().float().cpu(),
                    })
        else:
            ffn = block.down(torch.nn.functional.silu(block.gate(u))
                             * block.up(u))
        self._trace_event("ffn_out", key, ffn.unsqueeze(0), positions[0],
                          documents[0])
        out = x + ffn.unsqueeze(0)
        self._trace_event("block_out", key, out, positions[0], documents[0])
        return out

    def prefill(self, input_ids, document_ids, position_ids, valid, *,
                chunk_size: int = 2048, project_all=False,
                project_positions=None, dense=False, progress=None,
                capture=None, retention_hook=None):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise RetentionError("prefill requires B1")
        total = input_ids.shape[1]
        if total == 0 or any(value.shape != input_ids.shape for value in
                             (document_ids, position_ids, valid)):
            raise RetentionError("invalid prefill shape")
        if not bool(valid.all()):
            raise RetentionError("long-context prefill requires all-valid")
        if self.length != 0:
            raise RetentionError("prefill requires an empty runner")
        hook = retention_hook if retention_hook is not None \
            else self.retention_hook
        logits = None
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            last = end == total
            chunk_logits = self._run_chunk(
                input_ids[:, start:end], document_ids[:, start:end],
                position_ids[:, start:end], valid[:, start:end],
                project=last, project_all=project_all,
                project_positions=project_positions, dense=dense,
                capture=capture)
            self.length = end
            if last:
                logits = chunk_logits
            if progress is not None:
                progress(end, total, self)
            if hook is not None:
                hook(self, end)
        return logits

    def decode(self, token: int, *, position: int, document: int = 0,
               dense=False, capture=None, retention_hook=None):
        if type(token) is not int or not 0 <= token < self.model.config.dense.vocab_size:
            raise RetentionError("invalid decode token")
        if type(position) is not int or position < 0:
            raise RetentionError("invalid decode position")
        x = torch.tensor([[token]], dtype=torch.long, device=self.device)
        doc = torch.tensor([[document]], dtype=torch.long, device=self.device)
        pos = torch.tensor([[position]], dtype=torch.long, device=self.device)
        valid = torch.ones_like(x, dtype=torch.bool)
        logits = self._run_chunk(x, doc, pos, valid, project=True,
                                 project_all=True, dense=dense,
                                 capture=capture)
        self.length += 1
        hook = retention_hook if retention_hook is not None \
            else self.retention_hook
        if hook is not None:
            hook(self, self.length)
        return logits

    def registry_add(self, cache_key, page):
        positions = page.positions[page.live]
        if positions.numel() == 0:
            return
        step = self.retention_page_size
        for bucket in torch.unique(positions // step).tolist():
            item = self.retention_registry.setdefault(int(bucket), [])
            if cache_key not in item:
                item.append(cache_key)
        limit = max(4096, 4 * self.retention_page_size)
        if len(self.retention_registry) > limit:
            for bucket in sorted(self.retention_registry)[:-limit]:
                del self.retention_registry[bucket]

    def recurrence_for(self, cache_key, page, cache_count):
        positions = page.positions[page.live]
        if positions.numel() == 0 or cache_count <= 1:
            return 0.0
        step = self.retention_page_size
        buckets = torch.unique(positions // step).tolist()
        if not buckets:
            return 0.0
        values = []
        for bucket in buckets:
            keys = self.retention_registry.get(int(bucket), [])
            values.append((len(keys) - 1) / (cache_count - 1))
        return float(sum(values) / len(values))
