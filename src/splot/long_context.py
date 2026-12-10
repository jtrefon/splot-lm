"""Opt-in precision-aware ultra-long context inference for actual SPLOT Nano.

This module is an isolated inference backend.  It never changes the default
``SPLOTLM`` forward, cache ABI or training path.  A caller explicitly constructs
a :class:`LongContextRunner` around an eval-mode FP32 model and receives a
paged packed KV cache plus a streamed two-axis online-softmax attention path.

Storage arms:

* ``fp32`` — unquantized oracle/control (small contexts only);
* ``bf16`` — paged BF16 control;
* ``fp8`` — actual E4M3FN one-byte codes with per-token/head scales;
* ``int8`` — grouped symmetric INT8 with the same scale grouping;
* ``int4`` — conditional grouped symmetric INT4 packed nibbles.

Attention always dequantizes only bounded key/value tiles, accumulates scores,
online max/sum and weighted values in FP32, and never materializes a T x T
score or a monolithic cache concatenation.  The default reference path remains
:class:`splot.dense.GQA` and :class:`splot.recurrent.RecurrentLM`.
"""
from __future__ import annotations

import bisect
import math
import uuid
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .dense import GQA, RowState, _accum, rope, segments
from .gdn import GatedDeltaNet

SUPPORTED_DTYPES = ("fp32", "bf16", "fp8", "int8", "int4")
SCALE_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16,
                "float16": torch.float16}
E4M3_MAX = 448.0
FP8_NAN_CODES = (0x7F, 0xFF)
DEFAULT_PAGE_SIZE = 2048
DEFAULT_QUERY_TILE = 1024
DEFAULT_KEY_TILE = 2048
DEFAULT_CHUNK_SIZE = 2048
DEFAULT_GROUP_SIZE = 64
MAX_CACHE_PAGES = 8192


class LongContextError(ValueError):
    """Invalid long-context configuration, input or cache operation."""


def _e4m3_value(code: int) -> float:
    sign = -1.0 if code & 0x80 else 1.0
    exponent = (code >> 3) & 0xF
    mantissa = code & 0x7
    if exponent == 0:
        return sign * (mantissa / 8.0) * 2.0 ** -6
    if exponent == 15 and mantissa == 7:
        return float("nan")
    return sign * (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)


class E4M3Codebook:
    """Explicit E4M3FN uint8 codec with deterministic RNE quantisation.

    MPS does not implement ``torch.float8_e4m3fn``, so the cache stores one-byte
    codes and a finite 255-entry value table.  Quantisation chooses the nearest
    representable value; exact ties choose the even code (RNE on the mantissa
    LSB).  All zeros are canonicalised to +0.  NaN codes are never produced.
    """

    def __init__(self, device=None):
        pairs = []
        for code in range(256):
            value = _e4m3_value(code)
            if math.isnan(value) or code == 0x80:
                continue
            pairs.append((value, code))
        pairs.sort()
        self.values = torch.tensor([item[0] for item in pairs],
                                   dtype=torch.float32)
        self.codes = torch.tensor([item[1] for item in pairs],
                                  dtype=torch.int64)
        table = torch.full((256,), float("nan"), dtype=torch.float32)
        for value, code in pairs:
            table[code] = value
        self.table = table
        if device is not None:
            self.to(device)

    def to(self, device) -> "E4M3Codebook":
        device = torch.device(device)
        self.values = self.values.to(device)
        self.codes = self.codes.to(device)
        self.table = self.table.to(device)
        return self

    def quantize(self, values: torch.Tensor) -> torch.Tensor:
        if values.dtype != torch.float32:
            values = values.float()
        values = values.clamp(-E4M3_MAX, E4M3_MAX).contiguous()
        index = torch.searchsorted(self.values, values)
        left = (index - 1).clamp(0, self.values.numel() - 1)
        right = index.clamp(0, self.values.numel() - 1)
        left_value = self.values[left]
        right_value = self.values[right]
        left_distance = (values - left_value).abs()
        right_distance = (right_value - values).abs()
        left_code = self.codes[left]
        right_code = self.codes[right]
        choose_right = (right_distance < left_distance) | (
            (right_distance == left_distance)
            & ((right_code % 2 == 0) & (left_code % 2 != 0)))
        selected = torch.where(choose_right, right, left)
        return self.codes[selected].to(torch.uint8)

    def dequantize(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.dtype != torch.uint8:
            codes = codes.to(torch.uint8)
        return self.table[codes.long()]


def _scale_dtype(value) -> torch.dtype:
    if isinstance(value, torch.dtype):
        if value not in SCALE_DTYPES.values():
            raise LongContextError("unsupported scale dtype")
        return value
    if value not in SCALE_DTYPES:
        raise LongContextError("unsupported scale dtype")
    return SCALE_DTYPES[value]


def _scale_group(values: torch.Tensor, qmax: float, group_size: int):
    width = values.shape[-1]
    if type(group_size) is not int or group_size <= 0 \
            or width % group_size:
        raise LongContextError("invalid scale group size")
    grouped = values.reshape(*values.shape[:-1], width // group_size,
                             group_size)
    maximum = grouped.abs().amax(dim=-1)
    return (maximum / qmax).clamp_min(1e-8)


def _quantize_int(values: torch.Tensor, qmax: int, group_size: int):
    scale = _scale_group(values, qmax, group_size)
    expanded = scale.unsqueeze(-1).expand(
        *scale.shape, group_size).reshape(values.shape)
    codes = torch.round(values / expanded).clamp(-qmax, qmax)
    return codes.to(torch.int8), scale


def _expand_scale(scale: torch.Tensor, group_size: int, width: int):
    expanded = scale.float().repeat_interleave(group_size, dim=-1)
    if expanded.shape[-1] != width:
        raise LongContextError("scale width mismatch")
    return expanded


def _pack_int4(codes: torch.Tensor) -> torch.Tensor:
    if codes.shape[-1] % 2:
        raise LongContextError("INT4 group width must be even")
    low = (codes[..., 0::2] & 0xF).to(torch.uint8)
    high = (codes[..., 1::2] & 0xF).to(torch.uint8)
    return low | (high << 4)


def _unpack_int4(codes: torch.Tensor, width: int) -> torch.Tensor:
    low = (codes & 0xF).to(torch.int8)
    high = ((codes >> 4) & 0xF).to(torch.int8)
    out = torch.empty((*codes.shape[:-1], width), dtype=torch.int8,
                      device=codes.device)
    out[..., 0::2] = low
    out[..., 1::2] = high
    # Sign-extend 4-bit two's complement.
    return torch.where(out >= 8, out - 16, out)


def _quantize_one(values: torch.Tensor, dtype: str, codebook: E4M3Codebook,
                  group_size: int, scale_dtype):
    """Quantise one K or V tensor and return ``(codes, scales)``."""
    if dtype == "fp32":
        return values.float(), None
    if dtype == "bf16":
        return values.to(torch.bfloat16), None
    if dtype == "fp8":
        scale = _scale_group(values.float(), E4M3_MAX, group_size)
        codes = codebook.quantize(values.float() / _expand_scale(
            scale, group_size, values.shape[-1]))
        return codes, scale.to(scale_dtype)
    if dtype == "int8":
        codes, scale = _quantize_int(values.float(), 127, group_size)
        return codes, scale.to(scale_dtype)
    if group_size % 2:
        raise LongContextError("INT4 group width must be even")
    codes, scale = _quantize_int(values.float(), 7, group_size)
    return _pack_int4(codes), scale.to(scale_dtype)


def _dequantize_one(codes: torch.Tensor, scale: torch.Tensor | None,
                    dtype: str, codebook: E4M3Codebook, width: int,
                    group_size: int):
    if dtype in ("fp32", "bf16"):
        return codes.float()
    if scale is None:
        raise LongContextError("missing quantisation scales")
    if dtype == "fp8":
        return codebook.dequantize(codes) * _expand_scale(
            scale, group_size, width)
    if dtype == "int8":
        return codes.float() * _expand_scale(scale, group_size, width)
    return _unpack_int4(codes, width).float() * _expand_scale(
        scale, group_size, width)


def quantize_kv(k: torch.Tensor, v: torch.Tensor, dtype: str,
                codebook: E4M3Codebook, group_size: int = DEFAULT_GROUP_SIZE,
                scale_dtype="float32", k_dtype: str | None = None,
                v_dtype: str | None = None):
    """Return packed codes and per-token/head/group scales for K and V.

    ``group_size`` is the number of consecutive head dimensions that share one
    scale.  K and V are quantised independently.  ``scale_dtype`` controls the
    physical scale storage; arithmetic is always performed in FP32.
    ``k_dtype``/``v_dtype`` allow an explicit asymmetric K/V arm; when omitted
    both use ``dtype``.
    """
    if dtype not in SUPPORTED_DTYPES:
        raise LongContextError("unsupported cache dtype")
    k_dtype = dtype if k_dtype is None else k_dtype
    v_dtype = dtype if v_dtype is None else v_dtype
    if k_dtype not in SUPPORTED_DTYPES or v_dtype not in SUPPORTED_DTYPES:
        raise LongContextError("unsupported cache dtype")
    if k.shape != v.shape or k.ndim != 3:
        raise LongContextError("K/V must have matching [T,H,D] shape")
    if not torch.isfinite(k).all() or not torch.isfinite(v).all():
        raise LongContextError("nonfinite K/V")
    if type(group_size) is not int or group_size <= 0 \
            or k.shape[-1] % group_size:
        raise LongContextError("invalid scale group size")
    if "int4" in (k_dtype, v_dtype) and group_size % 2:
        raise LongContextError("INT4 group width must be even")
    scale_dtype = _scale_dtype(scale_dtype)
    k_codes, k_scale = _quantize_one(k, k_dtype, codebook, group_size,
                                     scale_dtype)
    v_codes, v_scale = _quantize_one(v, v_dtype, codebook, group_size,
                                     scale_dtype)
    return k_codes, v_codes, k_scale, v_scale


def dequantize_kv(k_codes: torch.Tensor, v_codes: torch.Tensor,
                  k_scale: torch.Tensor | None,
                  v_scale: torch.Tensor | None, dtype: str,
                  codebook: E4M3Codebook, width: int,
                  group_size: int = DEFAULT_GROUP_SIZE,
                  k_dtype: str | None = None,
                  v_dtype: str | None = None):
    k_dtype = dtype if k_dtype is None else k_dtype
    v_dtype = dtype if v_dtype is None else v_dtype
    return (_dequantize_one(k_codes, k_scale, k_dtype, codebook, width,
                            group_size),
            _dequantize_one(v_codes, v_scale, v_dtype, codebook, width,
                            group_size))


def embedding_forward(embedding, input_ids):
    """Use an optional split-embedding layout without changing defaults."""
    split = getattr(embedding, "forward_split", None)
    if split is not None:
        return split(input_ids)
    return embedding(input_ids)


def embedding_project(embedding, hidden):
    """Use an optional split output projection without changing defaults."""
    split = getattr(embedding, "project_split", None)
    if split is not None:
        return split(hidden)
    return F.linear(hidden, embedding.weight)


@dataclass
class PackedKVPage:
    start: int
    capacity: int
    k_codes: torch.Tensor
    v_codes: torch.Tensor
    k_scale: torch.Tensor | None
    v_scale: torch.Tensor | None
    positions: torch.Tensor | None
    documents: torch.Tensor | None
    length: int = 0


@dataclass(frozen=True)
class CacheMark:
    length: int
    page_lengths: tuple
    generation: int
    lineage: str


class PackedKVCache:
    """Append-only paged packed KV cache for one logical GQA invocation."""

    def __init__(self, owner, dtype: str, *, kv_heads: int, head_dim: int,
                 device, page_size: int = DEFAULT_PAGE_SIZE,
                 codebook: E4M3Codebook | None = None,
                 capacity: int = 0, group_size: int | None = None,
                 scale_dtype="float32", max_pages: int | None = None,
                 k_dtype: str | None = None, v_dtype: str | None = None,
                 implicit_positions: bool = False,
                 implicit_document: int = 0,
                 arena_pages: int = 0):
        if dtype not in SUPPORTED_DTYPES:
            raise LongContextError("unsupported cache dtype")
        self.k_dtype = dtype if k_dtype is None else k_dtype
        self.v_dtype = dtype if v_dtype is None else v_dtype
        if self.k_dtype not in SUPPORTED_DTYPES \
                or self.v_dtype not in SUPPORTED_DTYPES:
            raise LongContextError("unsupported cache dtype")
        if type(kv_heads) is not int or kv_heads <= 0:
            raise LongContextError("invalid KV head count")
        if type(head_dim) is not int or head_dim <= 0:
            raise LongContextError("invalid head dimension")
        if "int4" in (self.k_dtype, self.v_dtype) and head_dim % 2:
            raise LongContextError("INT4 requires an even head dimension")
        if type(page_size) is not int or page_size <= 0:
            raise LongContextError("invalid page size")
        if group_size is None:
            group_size = min(DEFAULT_GROUP_SIZE, head_dim)
        if type(group_size) is not int or group_size <= 0 \
                or head_dim % group_size:
            raise LongContextError("invalid scale group size")
        if capacity < 0:
            raise LongContextError("invalid cache capacity")
        if type(arena_pages) is not int or arena_pages < 0:
            raise LongContextError("invalid arena page count")
        if arena_pages == 1:
            raise LongContextError("arena requires at least two pages")
        if max_pages is not None and (
                type(max_pages) is not int or max_pages <= 0):
            raise LongContextError("invalid cache page bound")
        if capacity:
            needed = (capacity + page_size - 1) // page_size
            if max_pages is None:
                max_pages = max(needed, 1)
            if max_pages < needed:
                raise LongContextError("cache page bound below capacity")
        elif max_pages is None:
            max_pages = MAX_CACHE_PAGES
        self.owner = owner
        self.dtype = dtype
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.page_size = page_size
        self.group_size = group_size
        self.scale_dtype = _scale_dtype(scale_dtype)
        self.codebook = (codebook or E4M3Codebook(self.device))
        if self.codebook.table.device != self.device:
            self.codebook.to(self.device)
        self.capacity = int(capacity)
        self.max_pages = int(max_pages)
        self.implicit_positions = bool(implicit_positions)
        self.implicit_document = implicit_document
        self.pages: list[PackedKVPage] = []
        self._page_starts: list[int] = []
        self._slabs: list[dict] = []
        self.arena_pages = int(arena_pages)
        self.length = 0
        self._generation = 0
        self.lineage = uuid.uuid4().hex
        self.stats = {"read_calls": 0, "pages_visited": 0,
                      "values_dequantized": 0}

    @staticmethod
    def _code_width(dtype: str, head_dim: int) -> int:
        return head_dim // 2 if dtype == "int4" else head_dim

    @property
    def code_width(self) -> int:
        return self._code_width(self.k_dtype, self.head_dim)

    def _empty_codes(self, shape, dtype: str) -> torch.Tensor:
        if dtype == "fp32":
            return torch.zeros(shape, dtype=torch.float32, device=self.device)
        if dtype == "bf16":
            return torch.zeros(shape, dtype=torch.bfloat16, device=self.device)
        if dtype == "int8":
            return torch.zeros(shape, dtype=torch.int8, device=self.device)
        return torch.zeros(shape, dtype=torch.uint8, device=self.device)

    def _new_arena_slab(self, start: int, slots: int) -> dict:
        """Allocate one bounded slab of page slots below the large-pool limit.

        Every tensor in a slab is a single contiguous allocation; pages are
        views into the slab.  This removes the per-page allocator rounding that
        otherwise dominates the MPS driver footprint at long context.
        """
        page = self.page_size
        k_width = self._code_width(self.k_dtype, self.head_dim)
        v_width = self._code_width(self.v_dtype, self.head_dim)
        k = self._empty_codes(
            (slots, page, self.kv_heads, k_width), self.k_dtype)
        v = self._empty_codes(
            (slots, page, self.kv_heads, v_width), self.v_dtype)
        scale_shape = (slots, page, self.kv_heads,
                       self.head_dim // self.group_size)
        ks = (None if self.k_dtype in ("fp32", "bf16") else
              torch.ones(scale_shape, dtype=self.scale_dtype,
                         device=self.device))
        vs = (None if self.v_dtype in ("fp32", "bf16") else
              torch.ones(scale_shape, dtype=self.scale_dtype,
                         device=self.device))
        positions = (None if self.implicit_positions else
                     torch.zeros((slots, page), dtype=torch.long,
                                 device=self.device))
        documents = (None if self.implicit_positions else
                     torch.full((slots, page), -1, dtype=torch.long,
                                device=self.device))
        slab_bytes = k.numel() * k.element_size() \
            + v.numel() * v.element_size()
        if ks is not None:
            slab_bytes += ks.numel() * ks.element_size()
        if vs is not None:
            slab_bytes += vs.numel() * vs.element_size()
        if positions is not None:
            slab_bytes += positions.numel() * positions.element_size()
        if documents is not None:
            slab_bytes += documents.numel() * documents.element_size()
        if slab_bytes > 8 * 1024 * 1024:
            raise LongContextError("arena slab above large-pool threshold")
        slab = {
            "start": start,
            "slots": slots,
            "k": k,
            "v": v,
            "k_scale": ks,
            "v_scale": vs,
            "positions": positions,
            "documents": documents,
        }
        self._slabs.append(slab)
        return slab

    def _new_page(self) -> PackedKVPage:
        if len(self.pages) >= self.max_pages:
            raise LongContextError("cache page bound exceeded")
        capacity = self.page_size
        if self.capacity:
            remaining = self.capacity - self.length
            if remaining <= 0:
                raise LongContextError("cache capacity exceeded")
            capacity = min(capacity, remaining)
        if self.arena_pages:
            page_index = len(self.pages)
            slab = None
            for candidate in self._slabs:
                if candidate["start"] <= page_index \
                        < candidate["start"] + candidate["slots"]:
                    slab = candidate
                    break
            if slab is None:
                slots = min(self.arena_pages,
                            self.max_pages - page_index)
                if slots <= 0:
                    raise LongContextError("cache page bound exceeded")
                slab = self._new_arena_slab(page_index, slots)
            slot = page_index - slab["start"]
            k = slab["k"][slot, :capacity]
            v = slab["v"][slot, :capacity]
            ks = (None if slab["k_scale"] is None
                  else slab["k_scale"][slot, :capacity])
            vs = (None if slab["v_scale"] is None
                  else slab["v_scale"][slot, :capacity])
            positions = (None if slab["positions"] is None
                         else slab["positions"][slot, :capacity])
            documents = (None if slab["documents"] is None
                         else slab["documents"][slot, :capacity])
        else:
            k_shape = (capacity, self.kv_heads,
                       self._code_width(self.k_dtype, self.head_dim))
            v_shape = (capacity, self.kv_heads,
                       self._code_width(self.v_dtype, self.head_dim))
            k = self._empty_codes(k_shape, self.k_dtype)
            v = self._empty_codes(v_shape, self.v_dtype)
            scale_shape = (capacity, self.kv_heads,
                           self.head_dim // self.group_size)
            ks = (None if self.k_dtype in ("fp32", "bf16") else
                  torch.ones(scale_shape, dtype=self.scale_dtype,
                             device=self.device))
            vs = (None if self.v_dtype in ("fp32", "bf16") else
                  torch.ones(scale_shape, dtype=self.scale_dtype,
                             device=self.device))
            positions = (None if self.implicit_positions else
                         torch.zeros(capacity, dtype=torch.long,
                                     device=self.device))
            documents = (None if self.implicit_positions else
                         torch.full((capacity,), -1, dtype=torch.long,
                                    device=self.device))
        page = PackedKVPage(
            start=self.length, capacity=capacity, k_codes=k, v_codes=v,
            k_scale=ks, v_scale=vs,
            positions=positions, documents=documents)
        self.pages.append(page)
        self._page_starts.append(page.start)
        return page

    def validate(self, owner=None):
        if owner is not None and owner is not self.owner:
            raise LongContextError("cache owner mismatch")
        if len(self.pages) > self.max_pages:
            raise LongContextError("cache page bound exceeded")
        total = 0
        expected_start = 0
        for page in self.pages:
            if page.start != expected_start:
                raise LongContextError("cache page start mismatch")
            if page.length < 0 or page.length > page.capacity:
                raise LongContextError("cache page length invalid")
            total += page.length
            expected_start += page.length
        if total != self.length:
            raise LongContextError("cache page length mismatch")
        if self.capacity and self.length > self.capacity:
            raise LongContextError("cache capacity exceeded")

    def append(self, k: torch.Tensor, v: torch.Tensor,
               positions: torch.Tensor, documents: torch.Tensor):
        self.validate()
        if k.shape != v.shape or k.ndim != 3:
            raise LongContextError("K/V shape mismatch")
        if k.shape[1:] != (self.kv_heads, self.head_dim):
            raise LongContextError("K/V head shape mismatch")
        if k.device != self.device or v.device != self.device:
            raise LongContextError("K/V device mismatch")
        if positions.numel() != k.shape[0] or documents.numel() != k.shape[0]:
            raise LongContextError("cache metadata length mismatch")
        if self.capacity and self.length + k.shape[0] > self.capacity:
            raise LongContextError("cache capacity exceeded")
        if self.implicit_positions:
            expected = torch.arange(self.length, self.length + k.shape[0],
                                    dtype=positions.dtype,
                                    device=positions.device)
            if not torch.equal(positions, expected):
                raise LongContextError(
                    "implicit metadata requires contiguous positions")
            document = int(documents[0])
            if not bool((documents == document).all()):
                raise LongContextError(
                    "implicit metadata requires a single document")
            if self.implicit_document is None:
                self.implicit_document = document
            elif document != self.implicit_document:
                raise LongContextError(
                    "implicit metadata document changed")
        offset = 0
        while offset < k.shape[0]:
            page = self.pages[-1] if self.pages else None
            if page is None or page.length >= page.capacity:
                page = self._new_page()
            take = min(page.capacity - page.length, k.shape[0] - offset)
            sl = slice(offset, offset + take)
            k_codes, v_codes, k_scale, v_scale = quantize_kv(
                k[sl], v[sl], self.dtype, self.codebook,
                group_size=self.group_size, scale_dtype=self.scale_dtype,
                k_dtype=self.k_dtype, v_dtype=self.v_dtype)
            page.k_codes[page.length:page.length + take] = k_codes
            page.v_codes[page.length:page.length + take] = v_codes
            if page.k_scale is not None:
                page.k_scale[page.length:page.length + take] = k_scale
            if page.v_scale is not None:
                page.v_scale[page.length:page.length + take] = v_scale
            if not self.implicit_positions:
                page.positions[page.length:page.length + take] = positions[sl]
                page.documents[page.length:page.length + take] = documents[sl]
            page.length += take
            self.length += take
            offset += take
        self._generation += 1

    def read(self, start: int, end: int):
        if not 0 <= start <= end <= self.length:
            raise LongContextError("cache read range invalid")
        if start == end:
            empty = torch.zeros((0, self.kv_heads, self.head_dim),
                                dtype=torch.float32, device=self.device)
            return (empty, empty,
                    torch.zeros(0, dtype=torch.long, device=self.device),
                    torch.zeros(0, dtype=torch.long, device=self.device))
        self.stats["read_calls"] += 1
        index = max(0, bisect.bisect_right(self._page_starts, start) - 1)
        k_parts, v_parts, pos_parts, doc_parts = [], [], [], []
        for page in self.pages[index:]:
            page_end = page.start + page.length
            if page_end <= start:
                continue
            if page.start >= end:
                break
            if page.length < 0 or page.length > page.capacity:
                raise LongContextError("cache page length invalid")
            lo = max(start, page.start) - page.start
            hi = min(end, page_end) - page.start
            if hi <= lo:
                continue
            self.stats["pages_visited"] += 1
            self.stats["values_dequantized"] += (
                hi - lo) * self.kv_heads * self.head_dim
            k, v = dequantize_kv(
                page.k_codes[lo:hi], page.v_codes[lo:hi],
                None if page.k_scale is None else page.k_scale[lo:hi],
                None if page.v_scale is None else page.v_scale[lo:hi],
                self.dtype, self.codebook, self.head_dim,
                group_size=self.group_size,
                k_dtype=self.k_dtype, v_dtype=self.v_dtype)
            k_parts.append(k)
            v_parts.append(v)
            if self.implicit_positions:
                pos_parts.append(torch.arange(
                    page.start + lo, page.start + hi, dtype=torch.long,
                    device=self.device))
                doc_parts.append(torch.full(
                    (hi - lo,), self.implicit_document, dtype=torch.long,
                    device=self.device))
            else:
                pos_parts.append(page.positions[lo:hi])
                doc_parts.append(page.documents[lo:hi])
        if not k_parts:
            raise LongContextError("cache read produced no data")
        return (torch.cat(k_parts, dim=0), torch.cat(v_parts, dim=0),
                torch.cat(pos_parts, dim=0), torch.cat(doc_parts, dim=0))

    def mark(self) -> CacheMark:
        self.validate()
        return CacheMark(self.length, tuple(page.length for page in self.pages),
                         self._generation, self.lineage)

    def rollback(self, mark: CacheMark):
        self.validate()
        if not isinstance(mark, CacheMark):
            raise LongContextError("invalid cache mark")
        if mark.lineage != self.lineage:
            raise LongContextError("cache mark lineage mismatch")
        if mark.generation > self._generation:
            raise LongContextError("cache mark from future generation")
        if mark.length > self.length:
            raise LongContextError("invalid cache mark length")
        if len(mark.page_lengths) > len(self.pages):
            raise LongContextError("cache mark page mismatch")
        if sum(mark.page_lengths) != mark.length:
            raise LongContextError("cache mark length mismatch")
        expected = 0
        for index, length in enumerate(mark.page_lengths):
            page = self.pages[index]
            if page.start != expected:
                raise LongContextError("cache mark page start mismatch")
            if type(length) is not int or length < 0 \
                    or length > page.capacity:
                raise LongContextError("cache mark page length invalid")
            expected += length
        while len(self.pages) > len(mark.page_lengths):
            self.pages.pop()
            self._page_starts.pop()
        for page, length in zip(self.pages, mark.page_lengths):
            page.length = length
        self.length = mark.length
        self._generation += 1

    def truncate(self, length: int):
        self.validate()
        if type(length) is not int or not 0 <= length <= self.length:
            raise LongContextError("invalid truncate length")
        self.rollback(CacheMark(
            length, tuple(min(page.capacity, max(0, length - page.start))
                          for page in self.pages if page.start < length),
            self._generation, self.lineage))

    def _slab_breakdown(self) -> dict:
        codes = scales = metadata = 0
        for slab in self._slabs:
            codes += slab["k"].numel() * slab["k"].element_size()
            codes += slab["v"].numel() * slab["v"].element_size()
            if slab["k_scale"] is not None:
                scales += slab["k_scale"].numel() \
                    * slab["k_scale"].element_size()
            if slab["v_scale"] is not None:
                scales += slab["v_scale"].numel() \
                    * slab["v_scale"].element_size()
            if slab["positions"] is not None:
                metadata += slab["positions"].numel() \
                    * slab["positions"].element_size()
            if slab["documents"] is not None:
                metadata += slab["documents"].numel() \
                    * slab["documents"].element_size()
        return {"codes_bytes": codes, "scales_bytes": scales,
                "metadata_bytes": metadata,
                "total_bytes": codes + scales + metadata}

    def memory_bytes(self) -> int:
        if self.arena_pages:
            return self._slab_breakdown()["total_bytes"]
        total = 0
        for page in self.pages:
            total += page.k_codes.numel() * page.k_codes.element_size()
            total += page.v_codes.numel() * page.v_codes.element_size()
            if page.k_scale is not None:
                total += page.k_scale.numel() * page.k_scale.element_size()
            if page.v_scale is not None:
                total += page.v_scale.numel() * page.v_scale.element_size()
            if page.positions is not None:
                total += page.positions.numel() * page.positions.element_size()
            if page.documents is not None:
                total += page.documents.numel() * page.documents.element_size()
        return total

    @staticmethod
    def _code_itemsize(dtype: str) -> int:
        if dtype == "fp32":
            return 4
        if dtype == "bf16":
            return 2
        return 1

    def logical_bytes(self) -> int:
        """Bytes occupied by live tokens, excluding page/slab slack."""
        scale_itemsize = {torch.float32: 4, torch.float16: 2,
                          torch.bfloat16: 2}[self.scale_dtype]
        total = 0
        for page in self.pages:
            length = page.length
            if length == 0:
                continue
            total += length * self.kv_heads * self._code_width(
                self.k_dtype, self.head_dim) * self._code_itemsize(
                    self.k_dtype)
            total += length * self.kv_heads * self._code_width(
                self.v_dtype, self.head_dim) * self._code_itemsize(
                    self.v_dtype)
            if self.k_dtype not in ("fp32", "bf16"):
                total += length * self.kv_heads * (
                    self.head_dim // self.group_size) * scale_itemsize
            if self.v_dtype not in ("fp32", "bf16"):
                total += length * self.kv_heads * (
                    self.head_dim // self.group_size) * scale_itemsize
            if not self.implicit_positions:
                total += length * 16
        return total

    def slab_slack_bytes(self) -> int:
        return int(self.memory_bytes()) - int(self.logical_bytes())

    def breakdown(self) -> dict:
        if self.arena_pages:
            return self._slab_breakdown()
        codes = scales = metadata = 0
        for page in self.pages:
            codes += page.k_codes.numel() * page.k_codes.element_size()
            codes += page.v_codes.numel() * page.v_codes.element_size()
            if page.k_scale is not None:
                scales += page.k_scale.numel() * page.k_scale.element_size()
            if page.v_scale is not None:
                scales += page.v_scale.numel() * page.v_scale.element_size()
            if page.positions is not None:
                metadata += page.positions.numel() \
                    * page.positions.element_size()
            if page.documents is not None:
                metadata += page.documents.numel() \
                    * page.documents.element_size()
        return {"codes_bytes": codes, "scales_bytes": scales,
                "metadata_bytes": metadata,
                "total_bytes": codes + scales + metadata}

    def inventory(self) -> dict:
        return {
            "dtype": self.dtype,
            "k_dtype": self.k_dtype,
            "v_dtype": self.v_dtype,
            "length": self.length,
            "pages": len(self.pages),
            "page_size": self.page_size,
            "capacity": self.capacity,
            "max_pages": self.max_pages,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "group_size": self.group_size,
            "scale_dtype": str(self.scale_dtype).replace("torch.", ""),
            "implicit_positions": self.implicit_positions,
            "implicit_document": self.implicit_document,
            "arena_pages": self.arena_pages,
            "slabs": len(self._slabs),
            "memory_bytes": self.memory_bytes(),
            "logical_bytes": self.logical_bytes(),
            "slab_slack_bytes": self.slab_slack_bytes(),
            "generation": self._generation,
            "lineage": self.lineage,
            "stats": dict(self.stats),
        }

    def metadata_summary(self) -> dict:
        self.validate()
        if self.length == 0:
            return {"length": 0, "pages": 0, "positions": None,
                    "documents": None}
        if self.implicit_positions:
            return {
                "length": self.length,
                "pages": len(self.pages),
                "position_min": 0,
                "position_max": self.length - 1,
                "document_min": self.implicit_document,
                "document_max": self.implicit_document,
                "position_contiguous": True,
                "implicit": True,
            }
        position_min = None
        position_max = None
        document_min = None
        document_max = None
        contiguous = True
        for page in self.pages:
            length = page.length
            if length == 0:
                continue
            pos = page.positions[:length]
            doc = page.documents[:length]
            lo = int(pos.min())
            hi = int(pos.max())
            position_min = lo if position_min is None else min(position_min, lo)
            position_max = hi if position_max is None else max(position_max, hi)
            lo = int(doc.min())
            hi = int(doc.max())
            document_min = lo if document_min is None else min(document_min, lo)
            document_max = hi if document_max is None else max(document_max, hi)
            if not torch.equal(
                    pos, torch.arange(page.start, page.start + length,
                                      device=pos.device)):
                contiguous = False
        return {
            "length": self.length,
            "pages": len(self.pages),
            "position_min": position_min,
            "position_max": position_max,
            "document_min": document_min,
            "document_max": document_max,
            "position_contiguous": bool(contiguous),
        }


def rope_hp(x: torch.Tensor, positions: torch.Tensor,
            theta: float) -> torch.Tensor:
    """RoPE with explicit float64 range reduction before sin/cos."""
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv = theta ** (-torch.arange(0, x.shape[-1], 2, device=x.device,
                                  dtype=torch.float64) / x.shape[-1])
    angle = positions.to(torch.float64)[:, None] * inv[None, :]
    angle = angle.remainder(2.0 * math.pi)
    a, b = _accum(x[..., 0::2]), _accum(x[..., 1::2])
    return torch.stack((a * angle.cos() - b * angle.sin(),
                        a * angle.sin() + b * angle.cos()),
                       -1).flatten(-2).to(x.dtype)


def _causal_document_mask(query_positions, query_documents,
                          key_positions, key_documents):
    return ((key_positions[None, :] <= query_positions[:, None])
            & (key_documents[None, :] == query_documents[:, None]))


def tiled_gqa_attention(q: torch.Tensor, cache: PackedKVCache,
                        query_positions: torch.Tensor,
                        query_documents: torch.Tensor,
                        query_valid: torch.Tensor, *,
                        query_indices: torch.Tensor | None = None,
                        query_tile: int = DEFAULT_QUERY_TILE,
                        key_tile: int = DEFAULT_KEY_TILE,
                        mask_always: bool = False,
                        inplace_softmax: bool = False,
                        counters: dict | None = None):
    """Two-axis tiled online-softmax GQA over a packed cache.

    ``q`` is ``[Q, q_heads, D]`` after RoPE.  The cache already contains the
    current chunk's K/V.  Only bounded query/key tiles are dequantized.
    ``query_indices`` are absolute cache indices; when omitted they default to
    the query positions (single contiguous document).
    """
    if q.ndim != 3 or q.shape[0] != query_positions.numel():
        raise LongContextError("query shape mismatch")
    if query_documents.numel() != q.shape[0] \
            or query_valid.numel() != q.shape[0]:
        raise LongContextError("query metadata mismatch")
    if query_indices is None:
        query_indices = query_positions
    if query_indices.numel() != q.shape[0]:
        raise LongContextError("query index metadata mismatch")
    if q.shape[1] % cache.kv_heads:
        raise LongContextError("query/KV head mismatch")
    if type(query_tile) is not int or query_tile <= 0 \
            or type(key_tile) is not int or key_tile <= 0:
        raise LongContextError("invalid tile size")
    group = q.shape[1] // cache.kv_heads
    d = q.shape[-1]
    if d != cache.head_dim:
        raise LongContextError("query head dimension mismatch")
    if counters is not None:
        counters["attention_calls"] = counters.get("attention_calls", 0) + 1
    out = torch.zeros_like(q, dtype=torch.float32)
    scale = 1.0 / math.sqrt(d)
    total = q.shape[0]
    for q_start in range(0, total, query_tile):
        q_end = min(q_start + query_tile, total)
        q_block = q[q_start:q_end].float().transpose(0, 1).reshape(
            cache.kv_heads, group, q_end - q_start, d)
        q_pos = query_positions[q_start:q_end]
        q_idx = query_indices[q_start:q_end]
        q_doc = query_documents[q_start:q_end]
        q_ok = query_valid[q_start:q_end]
        m = torch.full((cache.kv_heads, group, q_end - q_start),
                       -1e30, dtype=torch.float32, device=q.device)
        l = torch.zeros_like(m)
        acc = torch.zeros((cache.kv_heads, group, q_end - q_start, d),
                          dtype=torch.float32, device=q.device)
        if int(q_idx.min().item()) < 0:
            raise LongContextError("query index negative")
        key_end = min(int(q_idx.max().item()) + 1, cache.length)
        for k_start in range(0, key_end, key_tile):
            k_stop = min(k_start + key_tile, key_end)
            k, v, k_pos, k_doc = cache.read(k_start, k_stop)
            if counters is not None:
                counters["cache_reads"] = counters.get("cache_reads", 0) + 1
                counters["dequantized_values"] = counters.get(
                    "dequantized_values", 0) + (
                        k_stop - k_start) * cache.kv_heads * d * 2
                counters["max_score_elements"] = max(
                    counters.get("max_score_elements", 0),
                    q.shape[1] * (q_end - q_start) * (k_stop - k_start))
            k = k.float().transpose(0, 1).unsqueeze(1).expand(
                cache.kv_heads, group, k_stop - k_start, d).reshape(
                    cache.kv_heads * group, k_stop - k_start, d)
            v = v.float().transpose(0, 1).unsqueeze(1).expand(
                cache.kv_heads, group, k_stop - k_start, d).reshape(
                    cache.kv_heads * group, k_stop - k_start, d)
            q_flat = q_block.reshape(cache.kv_heads * group,
                                     q_end - q_start, d)
            scores = torch.bmm(q_flat, k.transpose(1, 2)) * scale
            scores = scores.reshape(cache.kv_heads, group,
                                    q_end - q_start, k_stop - k_start)
            need_mask = mask_always or (k_stop > int(q_idx[0].item())) \
                or bool((k_doc != q_doc[0]).any()) \
                or bool((q_doc != q_doc[0]).any())
            if need_mask:
                k_idx = torch.arange(k_start, k_stop, device=q.device)
                allowed = ((k_idx[None, :] <= q_idx[:, None])
                           & (k_doc[None, :] == q_doc[:, None]))
                scores = scores.masked_fill(~allowed[None, None],
                                            -1e30)
                row_allowed = allowed.any(-1)[None, None, :, None]
            else:
                row_allowed = torch.ones(
                    (1, 1, q_end - q_start, 1), dtype=torch.bool,
                    device=q.device)
            tile_max = scores.amax(-1)
            if inplace_softmax:
                # Reuse the score buffer: exp(score - tile_max) is the
                # unnormalised softmax numerator, and its sum is the tile
                # normaliser.  Normalise in place so the accumulated value
                # update keeps the exact same online-softmax algebra as the
                # standard path while avoiding a second T x T allocation and
                # the separate logsumexp pass.
                probs = scores.sub_(tile_max.unsqueeze(-1)).exp_()
                tile_sum = probs.sum(-1)
                probs.div_(tile_sum.unsqueeze(-1).clamp_min(1e-30))
            else:
                probs = torch.softmax(scores, dim=-1)
                tile_sum = torch.exp(torch.logsumexp(scores, dim=-1)
                                     - tile_max)
            if need_mask:
                probs = probs * row_allowed.to(probs.dtype)
                tile_sum = tile_sum * row_allowed.squeeze(-1).to(
                    tile_sum.dtype)
            new_max = torch.maximum(m, tile_max)
            alpha = torch.exp(m - new_max)
            beta = torch.exp(tile_max - new_max)
            l = l * alpha + tile_sum * beta
            v_flat = v.reshape(cache.kv_heads, group,
                               k_stop - k_start, d)
            p_flat = probs.reshape(cache.kv_heads * group,
                                   q_end - q_start, k_stop - k_start)
            contribution = torch.bmm(p_flat, v_flat.reshape(
                cache.kv_heads * group, k_stop - k_start, d)).reshape(
                    cache.kv_heads, group, q_end - q_start, d)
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
    return out.to(q.dtype)


def dense_gqa_attention(q: torch.Tensor, cache: PackedKVCache,
                        query_positions: torch.Tensor,
                        query_documents: torch.Tensor,
                        query_valid: torch.Tensor,
                        query_indices: torch.Tensor | None = None):
    """Explicit dense reference over the dequantized cache (small contexts)."""
    if query_indices is None:
        query_indices = query_positions
    if cache.length == 0 or q.shape[0] == 0:
        return torch.zeros_like(q, dtype=torch.float32)
    k, v, k_pos, k_doc = cache.read(0, cache.length)
    group = q.shape[1] // cache.kv_heads
    k = k.float().transpose(0, 1).repeat_interleave(group, dim=0)
    v = v.float().transpose(0, 1).repeat_interleave(group, dim=0)
    qb = q.float().transpose(0, 1)
    scores = torch.einsum("qtd,qsd->qts", qb, k) / math.sqrt(q.shape[-1])
    k_idx = torch.arange(cache.length, device=q.device)
    allowed = ((k_idx[None, :] <= query_indices[:, None])
               & (k_doc[None, :] == query_documents[:, None]))
    scores = scores.masked_fill(~allowed[None], -1e30)
    probs = torch.softmax(scores, dim=-1)
    probs = probs * allowed[None].to(probs.dtype)
    out = torch.einsum("qts,qsd->qtd", probs, v)
    out = out.transpose(0, 1)
    return torch.where(query_valid[:, None, None], out,
                       torch.zeros_like(out)).to(q.dtype)


def _attention_forward(attn: GQA, x: torch.Tensor, positions: torch.Tensor,
                       documents: torch.Tensor, valid: torch.Tensor,
                       cache: PackedKVCache, *, rope_fn, query_tile: int,
                       key_tile: int, dense: bool = False,
                       inplace_softmax: bool = False,
                       counters: dict | None = None,
                       capture: dict | None = None, layer_key=None):
    """Run one actual GQA module against a packed cache for a valid chunk."""
    c = attn.c
    n = x.shape[0]
    u = x
    q = rope_fn(attn.q(u).view(n, c.q_heads, c.head_dim).transpose(0, 1),
                positions, c.rope_theta).transpose(0, 1)
    k = rope_fn(attn.k(u).view(n, c.kv_heads, c.head_dim).transpose(0, 1),
                positions, c.rope_theta).transpose(0, 1)
    v = attn.v(u).view(n, c.kv_heads, c.head_dim)
    ix = valid.nonzero().flatten()
    if ix.numel() != n:
        # The runner only passes valid tokens; this is a defensive check.
        raise LongContextError("attention chunk contains invalid tokens")
    cache.append(k, v, positions, documents)
    query_indices = torch.arange(cache.length - n, cache.length,
                                 device=x.device)
    if dense:
        y = dense_gqa_attention(q, cache, positions, documents, valid,
                                query_indices=query_indices)
    else:
        y = tiled_gqa_attention(q, cache, positions, documents, valid,
                                query_indices=query_indices,
                                query_tile=query_tile, key_tile=key_tile,
                                inplace_softmax=inplace_softmax,
                                counters=counters)
    y_heads = y
    if capture is not None and layer_key is not None:
        key = str(layer_key)
        if key in capture.get("layers", set()):
            wanted = capture.get("positions", set())
            rows = [index for index, value in enumerate(
                positions.detach().cpu().tolist()) if value in wanted]
            if rows:
                index = torch.tensor(rows, dtype=torch.long,
                                     device=x.device)
                item = capture.setdefault("data", {}).setdefault(
                    key, {"q": [], "y": [], "positions": [],
                          "indices": [], "documents": []})
                item["q"].append(q.index_select(0, index).detach().float().cpu())
                item["y"].append(
                    y_heads.index_select(0, index).detach().float().cpu())
                index_cpu = index.cpu()
                item["positions"].append(
                    positions.detach().cpu()[index_cpu])
                item["indices"].append(
                    query_indices.detach().cpu()[index_cpu])
                item["documents"].append(
                    documents.detach().cpu()[index_cpu])
    y = y_heads.reshape(n, -1)
    if attn.output_gate is not None:
        y = y * attn.output_gate(u).sigmoid()
    return attn.o(y)


def _ffn_forward(block, x: torch.Tensor, valid: torch.Tensor,
                 pass_id: int, sparse: bool):
    u = block.n2(x)
    if sparse:
        y, _ = block.moe(u, valid, pass_id=pass_id)
        return y
    return block.down(F.silu(block.gate(u)) * block.up(u))


class LongContextRunner:
    """Actual SPLOT Nano R2 inference with paged packed KV and GDN state."""

    def __init__(self, model, *, dtype: str = "fp8",
                 page_size: int = DEFAULT_PAGE_SIZE,
                 query_tile: int = DEFAULT_QUERY_TILE,
                 key_tile: int = DEFAULT_KEY_TILE,
                 device=None, rope_hp_enabled: bool = False,
                 capacity: int = 0,
                 group_size: int = DEFAULT_GROUP_SIZE,
                 scale_dtype="float32", max_pages: int | None = None,
                 k_dtype: str | None = None, v_dtype: str | None = None,
                 layer_kv_dtypes: dict | None = None,
                 implicit_positions: bool = False,
                 inplace_softmax: bool = False,
                 arena_pages: int = 0,
                 full_coda: bool = False, trace=None):
        if dtype not in SUPPORTED_DTYPES:
            raise LongContextError("unsupported cache dtype")
        if model.training:
            raise LongContextError("long-context runner requires eval model")
        if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise LongContextError("long-context runner requires FP32 weights")
        c = model.config
        if (c.prelude, c.core, c.coda) != (2, 4, 2):
            raise LongContextError("long-context runner requires 2/4/2")
        if c.default_loops != 2 or c.max_loops < 2:
            raise LongContextError("long-context runner requires R2")
        if c.injection != "none" or c.depth_embedding:
            raise LongContextError("long-context runner requires I0/S0")
        if c.gdn_algorithm != "chunk64":
            raise LongContextError("long-context runner requires chunk64 GDN")
        self.model = model
        self.dtype = dtype
        self.page_size = page_size
        self.query_tile = query_tile
        self.key_tile = key_tile
        parameter_device = next(model.parameters()).device
        if device is None:
            self.device = parameter_device
        else:
            requested = torch.device(device)
            if requested.type != parameter_device.type or (
                    requested.index is not None
                    and requested.index != parameter_device.index):
                raise LongContextError("runner device does not match model")
            self.device = parameter_device
        self.rope_fn = rope_hp if rope_hp_enabled else rope
        self.codebook = E4M3Codebook(self.device)
        self.capacity = int(capacity)
        self.group_size = group_size
        self.scale_dtype = _scale_dtype(scale_dtype)
        self.max_pages = max_pages
        self.k_dtype = dtype if k_dtype is None else k_dtype
        self.v_dtype = dtype if v_dtype is None else v_dtype
        if self.k_dtype not in SUPPORTED_DTYPES \
                or self.v_dtype not in SUPPORTED_DTYPES:
            raise LongContextError("unsupported cache dtype")
        self.layer_kv_dtypes = {}
        for key, value in (layer_kv_dtypes or {}).items():
            canonical = key if isinstance(key, tuple) else tuple(
                int(part) if part.isdigit() else part
                for part in str(key).replace("/", ":").split(":"))
            if len(canonical) != 3:
                raise LongContextError("invalid layer dtype key")
            if isinstance(value, dict):
                pair = (value.get("k_dtype", self.k_dtype),
                        value.get("v_dtype", self.v_dtype))
            elif isinstance(value, (tuple, list)) and len(value) == 2:
                pair = (value[0], value[1])
            elif isinstance(value, str):
                pair = (value, value)
            else:
                raise LongContextError("invalid layer dtype policy")
            self.layer_kv_dtypes[canonical] = pair
        self.implicit_positions = bool(implicit_positions)
        self.inplace_softmax = bool(inplace_softmax)
        self.arena_pages = int(arena_pages)
        if self.arena_pages and self.arena_pages < 2:
            raise LongContextError("arena requires at least two pages")
        self.full_coda = bool(full_coda)
        self.trace = trace
        self._implicit_document = None
        self.counters = {
            "chunks": 0, "tokens_processed": 0, "attention_calls": 0,
            "cache_reads": 0, "dequantized_values": 0,
            "max_score_elements": 0, "coda_full_calls": 0,
            "coda_kv_only_calls": 0, "attention_output_calls": 0,
            "skipped_output_computations": 0,
        }
        self.caches: dict = {}
        self.gdn_states: dict = {}
        self.row_state = None
        self.length = 0
        self._owner = object()
        self._build_caches()

    def _trace_event(self, kind, key, payload, positions=None,
                     documents=None):
        if self.trace is not None:
            self.trace(kind, key, payload, positions, documents)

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
                raise LongContextError("unexpected block attention type")
            k_dtype, v_dtype = self.layer_kv_dtypes.get(
                key, (self.k_dtype, self.v_dtype))
            self.caches[key] = PackedKVCache(
                self._owner, self.dtype, kv_heads=attn.c.kv_heads,
                head_dim=attn.c.head_dim, device=self.device,
                page_size=self.page_size, codebook=self.codebook,
                capacity=self.capacity, group_size=self.group_size,
                scale_dtype=self.scale_dtype, max_pages=self.max_pages,
                k_dtype=k_dtype, v_dtype=v_dtype,
                implicit_positions=self.implicit_positions,
                implicit_document=None,
                arena_pages=self.arena_pages)

    def _gdn_keys(self):
        return list(self.gdn_states)

    def _run_chunk(self, input_ids, document_ids, position_ids, valid, *,
                   project: bool, project_all: bool = False,
                   project_positions=None, dense: bool = False,
                   capture: dict | None = None):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise LongContextError("long-context runner requires B1")
        n = input_ids.shape[1]
        if n == 0 or any(value.shape != input_ids.shape for value in
                         (document_ids, position_ids, valid)):
            raise LongContextError("invalid chunk shape")
        if any(value.dtype != torch.long for value in
               (input_ids, document_ids, position_ids)) \
                or valid.dtype != torch.bool:
            raise LongContextError("invalid chunk dtype")
        if any(value.device != self.device for value in
               (input_ids, document_ids, position_ids, valid)):
            raise LongContextError("chunk device mismatch")
        if not bool(valid.all()):
            raise LongContextError("runner chunks must contain only valid tokens")
        if self.implicit_positions:
            document = int(document_ids[0, 0])
            if not bool((document_ids == document).all()):
                raise LongContextError(
                    "implicit metadata requires a single document")
            expected = torch.arange(self.length, self.length + n,
                                    dtype=position_ids.dtype,
                                    device=position_ids.device)[None, :]
            if not torch.equal(position_ids, expected):
                raise LongContextError(
                    "implicit metadata requires contiguous positions")
            if self._implicit_document is None:
                self._implicit_document = document
            elif document != self._implicit_document:
                raise LongContextError(
                    "implicit metadata document changed")
        self.counters["chunks"] += 1
        self.counters["tokens_processed"] += n
        plans, rows = segments(document_ids, position_ids, valid,
                               (self.row_state,))
        c = self.model.config
        x = embedding_forward(self.model.embedding, input_ids)
        for index, block in enumerate(self.model.prelude):
            key = ("P", 0, index)
            x = self._block_forward(block, x, position_ids, document_ids,
                                    valid, key, plans, pass_id=1,
                                    dense=dense, capture=capture)
        x = self.model._prelude_residual(x, valid)
        z = x
        h = z
        logits = None
        for r in range(1, c.default_loops + 1):
            if r > 1:
                a = c.injection_strength / r
                if c.injection == "additive":
                    h = h + a * z
                elif c.injection == "convex":
                    h = (1 - a) * h + a * z
            if self.model.depth is not None:
                h = h + self.model.depth[r - 1]
            pass_id = r if self.model.pass_routers == 2 else 1
            for index, block in enumerate(self.model.core):
                key = ("C", r, index)
                h = self._block_forward(block, h, position_ids,
                                        document_ids, valid, key, plans,
                                        pass_id=pass_id, dense=dense,
                                        capture=capture)
            if r == c.default_loops:
                coda_h = h
                for index, block in enumerate(self.model.coda):
                    key = ("Q", r, index)
                    # The last coda block can be K/V-only for intermediate
                    # chunks because no later block consumes its attention
                    # output.  Earlier coda blocks feed the next block and
                    # must run fully so their K/V is computed from the same
                    # hidden state as the reference.
                    if project or self.full_coda \
                            or index < len(self.model.coda) - 1:
                        coda_h = self._block_forward(
                            block, coda_h, position_ids, document_ids,
                            valid, key, plans, pass_id=pass_id,
                            dense=dense, capture=capture)
                        self.counters["coda_full_calls"] += 1
                    else:
                        self._coda_kv_only(block, coda_h, position_ids,
                                           document_ids, valid, key,
                                           capture=capture)
                        self.counters["coda_kv_only_calls"] += 1
                        self.counters["skipped_output_computations"] += 1
                if project:
                    if project_all:
                        logits = embedding_project(
                            self.model.embedding, self.model.norm(coda_h))
                        logits = logits.masked_fill(~valid[..., None], 0)
                    elif project_positions is not None:
                        index = torch.tensor(project_positions,
                                             dtype=torch.long,
                                             device=self.device)
                        selected = coda_h.index_select(1, index)
                        logits = embedding_project(
                            self.model.embedding, self.model.norm(selected))
                    else:
                        selected = coda_h[:, -1:]
                        logits = embedding_project(
                            self.model.embedding, self.model.norm(selected))
        self.row_state = rows[0]
        return logits

    def _block_forward(self, block, x, positions, documents, valid, key,
                       plans, *, pass_id, dense=False, capture=None):
        attn = block.attn
        self._trace_event("block_in", key, x, positions[0], documents[0])
        if isinstance(attn, GQA):
            cache = self.caches.get(key)
            if cache is None:
                raise LongContextError("missing GQA cache")
            self.counters["attention_output_calls"] += 1
            y = _attention_forward(
                attn, block.n1(x)[0], positions[0], documents[0],
                valid[0], cache, rope_fn=self.rope_fn,
                query_tile=self.query_tile, key_tile=self.key_tile,
                dense=dense, inplace_softmax=self.inplace_softmax,
                counters=self.counters, capture=capture,
                layer_key=key)
            mixer = y.unsqueeze(0)
            x = x + mixer
        elif isinstance(attn, GatedDeltaNet):
            y = self._gdn_forward(block, block.n1(x)[0], key, plans)
            mixer = y.unsqueeze(0)
            x = x + mixer
        else:
            raise LongContextError("unexpected block attention type")
        self._trace_event("mixer_out", key, mixer, positions[0],
                          documents[0])
        u = block.n2(x)[0]
        if hasattr(block, "moe"):
            ffn, route = block.moe(u.unsqueeze(0), valid, pass_id=pass_id)
            ffn = ffn[0]
            self._trace_event("route", key, route, positions[0],
                              documents[0])
        else:
            ffn = block.down(F.silu(block.gate(u)) * block.up(u))
        self._trace_event("ffn_out", key, ffn.unsqueeze(0), positions[0],
                          documents[0])
        out = x + ffn.unsqueeze(0)
        self._trace_event("block_out", key, out, positions[0], documents[0])
        return out

    def _gdn_forward(self, block, h, key, plans):
        out = torch.zeros_like(h)
        previous = self.gdn_states.get(key)
        for indices, continuing in plans[0]:
            ix = torch.tensor(indices, device=h.device)
            if continuing and previous is None:
                raise LongContextError("missing GDN prefix state")
            y, previous = block.attn.run(h[ix],
                                         previous if continuing else None)
            out[ix] = y
        self.gdn_states[key] = previous
        self._trace_event("gdn_state", key, previous)
        return out

    def _coda_kv_only(self, block, h, positions, documents, valid, key,
                      capture=None):
        attn = block.attn
        if not isinstance(attn, GQA):
            raise LongContextError("expected GQA coda block")
        cache = self.caches.get(key)
        n = h.shape[1]
        u = block.n1(h)[0]
        k = self.rope_fn(attn.k(u).view(n, attn.c.kv_heads,
                                        attn.c.head_dim).transpose(0, 1),
                         positions[0], attn.c.rope_theta).transpose(0, 1)
        v = attn.v(u).view(n, attn.c.kv_heads, attn.c.head_dim)
        cache.append(k, v, positions[0], documents[0])
        if capture is None or str(key) not in capture.get("layers", set()):
            return
        wanted = capture.get("positions", set())
        rows = [index for index, value in enumerate(
            positions[0].detach().cpu().tolist()) if value in wanted]
        if not rows:
            return
        index = torch.tensor(rows, dtype=torch.long, device=h.device)
        q = self.rope_fn(attn.q(u).view(n, attn.c.q_heads,
                                        attn.c.head_dim).transpose(0, 1),
                         positions[0], attn.c.rope_theta).transpose(0, 1)
        query_indices = torch.arange(cache.length - n, cache.length,
                                     device=h.device)
        y = tiled_gqa_attention(
            q.index_select(0, index), cache,
            positions[0].index_select(0, index),
            documents[0].index_select(0, index),
            valid[0].index_select(0, index),
            query_indices=query_indices.index_select(0, index),
            query_tile=self.query_tile, key_tile=self.key_tile,
            inplace_softmax=self.inplace_softmax,
            counters=self.counters)
        item = capture.setdefault("data", {}).setdefault(
            str(key), {"q": [], "y": [], "positions": [],
                       "indices": [], "documents": []})
        item["q"].append(q.index_select(0, index).detach().float().cpu())
        item["y"].append(y.detach().float().cpu())
        item["positions"].append(
            positions[0].detach().cpu().index_select(0, index.cpu()))
        item["indices"].append(
            query_indices.detach().cpu().index_select(0, index.cpu()))
        item["documents"].append(
            documents[0].detach().cpu().index_select(0, index.cpu()))

    def prefill(self, input_ids, document_ids, position_ids, valid, *,
                chunk_size: int = DEFAULT_CHUNK_SIZE, project_all=False,
                project_positions=None, dense=False, progress=None,
                capture: dict | None = None):
        """Process a contiguous [1,T] batch and return final logits or None."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise LongContextError("prefill requires B1")
        total = input_ids.shape[1]
        if total == 0 or any(value.shape != input_ids.shape for value in
                             (document_ids, position_ids, valid)):
            raise LongContextError("invalid prefill shape")
        if type(chunk_size) is not int or chunk_size <= 0:
            raise LongContextError("invalid chunk size")
        if not bool(valid.all()):
            raise LongContextError("long-context prefill requires all-valid")
        if self.length != 0:
            raise LongContextError("prefill requires an empty runner")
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
        return logits

    def decode(self, token: int, *, position: int, document: int = 0,
               dense=False, capture=None):
        if type(token) is not int or not 0 <= token < self.model.config.dense.vocab_size:
            raise LongContextError("invalid decode token")
        if type(position) is not int or position < 0:
            raise LongContextError("invalid decode position")
        x = torch.tensor([[token]], dtype=torch.long, device=self.device)
        doc = torch.tensor([[document]], dtype=torch.long, device=self.device)
        pos = torch.tensor([[position]], dtype=torch.long, device=self.device)
        valid = torch.ones_like(x, dtype=torch.bool)
        logits = self._run_chunk(x, doc, pos, valid, project=True,
                                 project_all=True, dense=dense,
                                 capture=capture)
        self.length += 1
        return logits

    def snapshot(self):
        return {
            "length": self.length,
            "row_state": self.row_state,
            "marks": {key: cache.mark() for key, cache in self.caches.items()},
            "gdn": {key: None if state is None else
                    (state[0].clone(), state[1].clone())
                    for key, state in self.gdn_states.items()},
        }

    def restore(self, snapshot):
        if not isinstance(snapshot, dict) or set(snapshot) != {
                "length", "row_state", "marks", "gdn"}:
            raise LongContextError("invalid runner snapshot")
        for key, mark in snapshot["marks"].items():
            if key not in self.caches:
                raise LongContextError("snapshot cache mismatch")
            self.caches[key].rollback(mark)
        for key, state in snapshot["gdn"].items():
            if key not in self.gdn_states:
                raise LongContextError("snapshot GDN mismatch")
            self.gdn_states[key] = None if state is None else (
                state[0].clone(), state[1].clone())
        self.row_state = snapshot["row_state"]
        self.length = snapshot["length"]

    def inventory(self):
        caches = {str(key): cache.inventory()
                  for key, cache in self.caches.items()}
        return {
            "dtype": self.dtype,
            "k_dtype": self.k_dtype,
            "v_dtype": self.v_dtype,
            "length": self.length,
            "device": str(self.device),
            "page_size": self.page_size,
            "query_tile": self.query_tile,
            "key_tile": self.key_tile,
            "group_size": self.group_size,
            "scale_dtype": str(self.scale_dtype).replace("torch.", ""),
            "capacity": self.capacity,
            "implicit_positions": self.implicit_positions,
            "inplace_softmax": self.inplace_softmax,
            "arena_pages": self.arena_pages,
            "layer_kv_dtypes": {"/".join(map(str, key)): list(value)
                                for key, value in
                                self.layer_kv_dtypes.items()},
            "full_coda": self.full_coda,
            "caches": caches,
            "cache_bytes": sum(item["memory_bytes"]
                               for item in caches.values()),
            "counters": dict(self.counters),
            "gdn_states": {str(key): state is not None
                           for key, state in self.gdn_states.items()},
        }

    def cache_bytes(self) -> int:
        return sum(cache.memory_bytes() for cache in self.caches.values())

    def cache_breakdown(self) -> dict:
        totals = {"codes_bytes": 0, "scales_bytes": 0,
                  "metadata_bytes": 0, "total_bytes": 0}
        per_cache = {}
        for key, cache in self.caches.items():
            item = cache.breakdown()
            per_cache["/".join(map(str, key))] = item
            for name in totals:
                totals[name] += item[name]
        return {"totals": totals, "caches": per_cache}
