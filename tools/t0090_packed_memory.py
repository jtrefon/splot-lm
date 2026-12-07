"""T0090/008 packed conditional-memory rows: isolated candidate prototype.

P0 keeps the actual M0 FP32 table.  P1 stores one symmetric INT8 code per
element; P2 stores signed INT4 codes physically nibble-packed.  Both use one
FP32 scale per (order, head, row) and deterministic ties-to-even rounding.
The candidate gathers only requested rows from a versioned serialized file;
no full decoded table is materialized on the operational path.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import torch

MAGIC = b"SPM1"
VERSION = 1
MODE_TO_CODE = {"fp32": 0, "int8": 1, "int4": 2}
CODE_TO_MODE = {value: key for key, value in MODE_TO_CODE.items()}
HEADER = struct.Struct("<4sHBHHIIQQ")
DIGEST_BYTES = 32
HEADER_BYTES = HEADER.size + DIGEST_BYTES
QMAX = {"int8": 127, "int4": 7}
ADDRESS_ORDERS = (2, 3)


class PackedFormatError(ValueError):
    """Raised when a serialized packed table is malformed or unsafe."""


@dataclass(frozen=True)
class TableMeta:
    mode: str
    orders: int
    heads: int
    rows: int
    row_dim: int
    payload_bytes: int
    scale_bytes: int
    digest: str
    file_bytes: int
    row_bytes: int
    count: int


@dataclass(frozen=True)
class EncodedTable:
    data: bytes
    meta: TableMeta
    clamped_codes: int
    scale_min: float | None
    scale_max: float | None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


def _validate_mode(mode: str) -> int:
    if mode not in MODE_TO_CODE:
        raise PackedFormatError("unknown mode")
    return MODE_TO_CODE[mode]


def _validate_table(table: torch.Tensor, mode: str):
    _validate_mode(mode)
    if not torch.is_tensor(table):
        raise PackedFormatError("table must be a tensor")
    if table.ndim != 4:
        raise PackedFormatError("table must be 4-D (orders, heads, rows, row_dim)")
    if table.dtype != torch.float32:
        raise PackedFormatError("table must be FP32")
    if any(int(size) <= 0 for size in table.shape):
        raise PackedFormatError("table dimensions must be positive")
    table = table.detach().cpu().contiguous()
    if not bool(torch.isfinite(table).all()):
        raise PackedFormatError("table must be finite")
    return table


def _row_bytes(mode: str, row_dim: int) -> int:
    if mode == "fp32":
        return row_dim * 4
    if mode == "int8":
        return row_dim
    return (row_dim + 1) // 2


def _expected_sizes(mode: str, count: int, row_dim: int):
    scales = 0 if mode == "fp32" else count * 4
    payload = count * _row_bytes(mode, row_dim)
    return scales, payload


def _pack_header(mode: str, orders: int, heads: int, rows: int, row_dim: int,
                 payload_bytes: int, scale_bytes: int) -> bytes:
    return HEADER.pack(MAGIC, VERSION, MODE_TO_CODE[mode], orders, heads,
                       rows, row_dim, payload_bytes, scale_bytes)


def _make_meta(mode: str, orders: int, heads: int, rows: int, row_dim: int,
               payload_bytes: int, scale_bytes: int, digest: bytes) -> TableMeta:
    count = orders * heads * rows
    return TableMeta(
        mode=mode, orders=orders, heads=heads, rows=rows, row_dim=row_dim,
        payload_bytes=payload_bytes, scale_bytes=scale_bytes,
        digest=digest.hex(), file_bytes=HEADER_BYTES + scale_bytes + payload_bytes,
        row_bytes=_row_bytes(mode, row_dim), count=count)


def encode_table(table: torch.Tensor, mode: str) -> EncodedTable:
    """Serialize an FP32 table into the strict versioned envelope."""
    table = _validate_table(table, mode)
    orders, heads, rows, row_dim = (int(size) for size in table.shape)
    count = orders * heads * rows
    flat = table.reshape(count, row_dim)
    clamped = 0
    scale_min = scale_max = None
    if mode == "fp32":
        scales = b""
        payload = flat.numpy().tobytes()
    else:
        qmax = QMAX[mode]
        flat64 = flat.to(torch.float64)
        maximum = flat64.abs().amax(dim=1)
        scales64 = torch.where(
            maximum == 0.0, torch.ones_like(maximum), maximum / qmax)
        scales_t = scales64.to(torch.float32)
        if not bool(torch.isfinite(scales_t).all()) \
                or not bool((scales_t > 0.0).all()):
            raise PackedFormatError("invalid row scale")
        ratios = flat64 / scales_t.double().unsqueeze(1)
        rounded = torch.round(ratios)
        clamped = int(((rounded > qmax) | (rounded < -qmax)).sum())
        codes = rounded.clamp(-qmax, qmax).to(torch.int64)
        scales = scales_t.numpy().tobytes()
        scale_min = float(scales_t.min())
        scale_max = float(scales_t.max())
        if mode == "int8":
            payload = codes.to(torch.int8).numpy().tobytes()
        else:
            nibbles = codes & 0xF
            if row_dim % 2:
                nibbles = torch.cat(
                    (nibbles, torch.zeros((count, 1), dtype=torch.int64)), dim=1)
            pairs = nibbles.reshape(count, -1, 2)
            packed = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).to(torch.uint8)
            payload = packed.numpy().tobytes()
    scale_bytes, expected_payload = _expected_sizes(mode, count, row_dim)
    if len(scales) != scale_bytes or len(payload) != expected_payload:
        raise PackedFormatError("encoded size mismatch")
    header = _pack_header(mode, orders, heads, rows, row_dim,
                          len(payload), len(scales))
    digest = hashlib.sha256(header + scales + payload).digest()
    meta = _make_meta(mode, orders, heads, rows, row_dim,
                      len(payload), len(scales), digest)
    return EncodedTable(header + digest + scales + payload, meta, clamped,
                        scale_min, scale_max)


def _parse_header(data: bytes):
    if len(data) < HEADER.size:
        raise PackedFormatError("truncated header")
    (magic, version, mode_code, orders, heads, rows, row_dim,
     payload_bytes, scale_bytes) = HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise PackedFormatError("bad magic")
    if version != VERSION:
        raise PackedFormatError("bad version")
    if mode_code not in CODE_TO_MODE:
        raise PackedFormatError("bad mode")
    if min(orders, heads, rows, row_dim) <= 0:
        raise PackedFormatError("invalid shape")
    mode = CODE_TO_MODE[mode_code]
    count = orders * heads * rows
    expected_scales, expected_payload = _expected_sizes(mode, count, row_dim)
    if scale_bytes != expected_scales:
        raise PackedFormatError("scale length mismatch")
    if payload_bytes != expected_payload:
        raise PackedFormatError("payload length mismatch")
    return (mode, orders, heads, rows, row_dim, payload_bytes, scale_bytes)


def parse_table(data: bytes) -> TableMeta:
    """Validate the full envelope, digest, scales and every serialized code."""
    mode, orders, heads, rows, row_dim, payload_bytes, scale_bytes = \
        _parse_header(data)
    if len(data) != HEADER_BYTES + scale_bytes + payload_bytes:
        raise PackedFormatError("file length or trailing bytes mismatch")
    digest = data[HEADER.size:HEADER_BYTES]
    actual = hashlib.sha256(data[:HEADER.size] + data[HEADER_BYTES:]).digest()
    if actual != digest:
        raise PackedFormatError("digest mismatch")
    count = orders * heads * rows
    if scale_bytes:
        scales = struct.unpack_from(f"<{count}f", data, HEADER_BYTES)
        if any(not math.isfinite(value) or value <= 0.0 for value in scales):
            raise PackedFormatError("invalid serialized row scale")
    payload = data[HEADER_BYTES + scale_bytes:]
    if mode == "fp32":
        values = torch.frombuffer(bytearray(payload), dtype=torch.float32)
        if not bool(torch.isfinite(values).all()):
            raise PackedFormatError("nonfinite FP32 table value")
    elif mode == "int8":
        values = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        if bool((values == 0x80).any()):
            raise PackedFormatError("int8 -128 is unused")
    else:
        values = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        invalid = (((values & 0xF) == 8) | ((values >> 4) == 8))
        if bool(invalid.any()):
            raise PackedFormatError("int4 -8 is unused")
        if row_dim % 2 and bool((values[((row_dim + 1) // 2) - 1::(row_dim + 1) // 2] >> 4).any()):
            raise PackedFormatError("nonzero odd-width padding nibble")
    return _make_meta(mode, orders, heads, rows, row_dim,
                      payload_bytes, scale_bytes, digest)


def _decode_row(payload: bytes, mode: str, row_dim: int,
                scale: float | None) -> torch.Tensor:
    if mode == "fp32":
        values = torch.frombuffer(bytearray(payload), dtype=torch.float32).clone()
        if values.numel() != row_dim:
            raise PackedFormatError("fp32 row length mismatch")
        return values
    if mode == "int8":
        codes = torch.frombuffer(bytearray(payload), dtype=torch.int8)
        if codes.numel() != row_dim:
            raise PackedFormatError("int8 row length mismatch")
        codes = codes.to(torch.int64)
        if bool((codes == -128).any()):
            raise PackedFormatError("int8 -128 is unused")
    else:
        raw = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        if raw.numel() != (row_dim + 1) // 2:
            raise PackedFormatError("int4 row length mismatch")
        raw = raw.to(torch.int64)
        interleaved = torch.stack((raw & 0xF, raw >> 4), dim=1).reshape(-1)
        codes = interleaved[:row_dim]
        if row_dim % 2 and int(interleaved[row_dim]) != 0:
            raise PackedFormatError("nonzero odd-width padding nibble")
        if bool((codes == 8).any()):
            raise PackedFormatError("int4 -8 is unused")
        codes = torch.where(codes <= 7, codes, codes - 16)
    if scale is None or not math.isfinite(scale) or scale <= 0.0:
        raise PackedFormatError("missing or invalid scale")
    return (codes.to(torch.float64) * float(scale)).to(torch.float32)


def _validate_requests(requests, orders: int, heads: int, rows: int):
    unique = []
    for item in requests:
        if not isinstance(item, tuple) or len(item) != 3 \
                or any(type(value) is not int for value in item):
            raise PackedFormatError("request must be (order, head, row) integers")
        order, head, row = item
        if not (0 <= order < orders and 0 <= head < heads and 0 <= row < rows):
            raise PackedFormatError("request row out of bounds")
        unique.append(item)
    return sorted(set(unique))


def _gather_accounting(meta: TableMeta, requests, unique) -> dict:
    return {
        "requests": len(list(requests)),
        "unique_rows": len(unique),
        "repeated_requests": len(list(requests)) - len(unique),
        "scale_bytes_read": 0 if meta.mode == "fp32" else 4 * len(unique),
        "payload_bytes_read": meta.row_bytes * len(unique),
        "bytes_read": (0 if meta.mode == "fp32" else 4 * len(unique))
        + meta.row_bytes * len(unique),
        "temp_dequant_bytes": 4 * meta.row_dim * len(unique),
        "row_bytes": meta.row_bytes,
    }


class PackedTable:
    """In-memory strict envelope with selected-row decoding only."""

    def __init__(self, data: bytes):
        self.data = bytes(data)
        self.meta = parse_table(self.data)
        self.scale_base = HEADER_BYTES
        self.payload_base = HEADER_BYTES + self.meta.scale_bytes

    def gather(self, requests):
        meta = self.meta
        requests = list(requests)
        unique = _validate_requests(
            requests, meta.orders, meta.heads, meta.rows)
        decoded = {}
        scales = None
        if meta.scale_bytes:
            scales = struct.unpack_from(f"<{meta.count}f", self.data,
                                        self.scale_base)
        for order, head, row in unique:
            flat = (order * meta.heads + head) * meta.rows + row
            scale = None if scales is None else scales[flat]
            start = self.payload_base + flat * meta.row_bytes
            payload = self.data[start:start + meta.row_bytes]
            decoded[(order, head, row)] = _decode_row(
                payload, meta.mode, meta.row_dim, scale)
        return decoded, _gather_accounting(meta, requests, unique)

    def materialize(self) -> torch.Tensor:
        """Bounded full dequantized oracle; never used by the adapter."""
        meta = self.meta
        flat = torch.empty((meta.count, meta.row_dim), dtype=torch.float32)
        scales = None
        if meta.scale_bytes:
            scales = struct.unpack_from(f"<{meta.count}f", self.data,
                                        self.scale_base)
        for index in range(meta.count):
            start = self.payload_base + index * meta.row_bytes
            payload = self.data[start:start + meta.row_bytes]
            flat[index] = _decode_row(
                payload, meta.mode, meta.row_dim,
                None if scales is None else scales[index])
        return flat.reshape(meta.orders, meta.heads, meta.rows, meta.row_dim)


class PackedTableFile:
    """File-backed envelope that preads only requested row payloads/scales."""

    def __init__(self, path, *, verify_digest: bool = True):
        self.path = Path(path)
        self._fd = None
        self._fd = os.open(self.path, os.O_RDONLY)
        try:
            self._size = os.fstat(self._fd).st_size
            self._init_meta(verify_digest)
        except Exception:
            os.close(self._fd)
            self._fd = None
            raise

    def _pread_exact(self, length: int, offset: int) -> bytes:
        chunks = []
        remaining = length
        position = offset
        while remaining:
            chunk = os.pread(self._fd, remaining, position)
            if not chunk:
                raise PackedFormatError("truncated packed table")
            chunks.append(chunk)
            position += len(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _init_meta(self, verify_digest: bool):
        if self._size < HEADER_BYTES:
            raise PackedFormatError("truncated header")
        header = self._pread_exact(HEADER.size, 0)
        mode, orders, heads, rows, row_dim, payload_bytes, scale_bytes = \
            _parse_header(header)
        expected = HEADER_BYTES + scale_bytes + payload_bytes
        if self._size != expected:
            raise PackedFormatError("file length or trailing bytes mismatch")
        digest = self._pread_exact(DIGEST_BYTES, HEADER.size)
        count = orders * heads * rows
        hasher = hashlib.sha256(header)
        if scale_bytes:
            scales_data = self._pread_exact(scale_bytes, HEADER_BYTES)
            scales = struct.unpack_from(f"<{count}f", scales_data, 0)
            if any(not math.isfinite(value) or value <= 0.0 for value in scales):
                raise PackedFormatError("invalid serialized row scale")
            hasher.update(scales_data)
        payload_base = HEADER_BYTES + scale_bytes
        remaining = payload_bytes
        offset = 0
        while remaining:
            chunk = self._pread_exact(
                min(1024 * 1024, remaining), payload_base + offset)
            hasher.update(chunk)
            if mode == "int8":
                values = torch.frombuffer(bytearray(chunk), dtype=torch.uint8)
                if bool((values == 0x80).any()):
                    raise PackedFormatError("int8 -128 is unused")
            elif mode == "int4":
                values = torch.frombuffer(bytearray(chunk), dtype=torch.uint8)
                invalid = (((values & 0xF) == 8) | ((values >> 4) == 8))
                if bool(invalid.any()):
                    raise PackedFormatError("int4 -8 is unused")
                if row_dim % 2:
                    stride = (row_dim + 1) // 2
                    first_padding = (stride - 1 - offset) % stride
                    if bool((values[first_padding::stride] >> 4).any()):
                        raise PackedFormatError("nonzero odd-width padding nibble")
            else:
                values = torch.frombuffer(bytearray(chunk), dtype=torch.float32)
                if not bool(torch.isfinite(values).all()):
                    raise PackedFormatError("nonfinite FP32 table value")
            offset += len(chunk)
            remaining -= len(chunk)
        if verify_digest and hasher.digest() != digest:
            raise PackedFormatError("digest mismatch")
        self.meta = _make_meta(
            mode, orders, heads, rows, row_dim, payload_bytes, scale_bytes,
            digest)
        self.scale_base = HEADER_BYTES
        self.payload_base = payload_base

    def gather(self, requests):
        if self._fd is None:
            raise PackedFormatError("packed table file is closed")
        meta = self.meta
        requests = list(requests)
        unique = _validate_requests(
            requests, meta.orders, meta.heads, meta.rows)
        decoded = {}
        for order, head, row in unique:
            flat = (order * meta.heads + head) * meta.rows + row
            scale = None
            if meta.scale_bytes:
                scale_data = self._pread_exact(4, self.scale_base + flat * 4)
                scale = struct.unpack("<f", scale_data)[0]
            start = self.payload_base + flat * meta.row_bytes
            payload = self._pread_exact(meta.row_bytes, start)
            decoded[(order, head, row)] = _decode_row(
                payload, meta.mode, meta.row_dim, scale)
        return decoded, _gather_accounting(meta, requests, unique)

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class PackedConditionalMemory:
    """Inference adapter over the actual M0 modules with packed row storage."""

    def __init__(self, module, table, mode: str):
        _validate_mode(mode)
        self.module = module
        self.table = table
        self.mode = mode
        self.orders = len(module.config.orders)
        self.heads = module.config.heads
        self.rows = module.config.rows
        self.row_dim = module.config.row_dim
        meta = table.meta
        if (meta.mode != mode or meta.orders != self.orders
                or meta.heads != self.heads or meta.rows != self.rows
                or meta.row_dim != self.row_dim):
            raise PackedFormatError("packed table does not match the module")
        self.last_accounting = None

    def forward(self, hidden, rows, valid=None, *, trace=False):
        module = self.module
        if hidden.ndim != 3 or hidden.shape[-1] != module.config.d:
            raise ValueError("hidden shape must [B,T,d]")
        expected = (hidden.shape[0], hidden.shape[1], self.orders, self.heads)
        if tuple(rows.shape) != expected:
            raise ValueError("rows shape mismatch")
        if valid is None:
            valid = rows >= 0
        if tuple(valid.shape) != expected or valid.dtype != torch.bool:
            raise ValueError("valid mask mismatch")
        if rows.dtype != torch.int64 or valid.device != hidden.device \
                or rows.device != hidden.device:
            raise ValueError("rows/valid dtype or device mismatch")
        if bool(torch.any(valid & ((rows < 0) | (rows >= self.rows)))):
            raise ValueError("valid row out of bounds")
        selected = {}
        requests = []
        for order_index in range(self.orders):
            for head in range(self.heads):
                mask = valid[..., order_index, head]
                row_ids = rows[..., order_index, head]
                selected_ids = torch.unique(row_ids[mask], sorted=True)
                selected[(order_index, head)] = (selected_ids, mask, row_ids)
                requests.extend(
                    (order_index, head, int(row))
                    for row in selected_ids.tolist())
        gathered, accounting = self.table.gather(requests)
        self.last_accounting = accounting
        parts = []
        for order_index in range(self.orders):
            for head in range(self.heads):
                selected_ids, mask, row_ids = selected[(order_index, head)]
                if selected_ids.numel():
                    stacked = torch.stack(
                        [gathered[(order_index, head, int(row))]
                         for row in selected_ids.tolist()])
                    inverse = torch.zeros_like(row_ids)
                    inverse[mask] = torch.searchsorted(
                        selected_ids, row_ids[mask])
                    part = stacked[inverse] * mask.unsqueeze(-1)
                else:
                    part = hidden.new_zeros(
                        (*hidden.shape[:2], self.row_dim))
                parts.append(part)
        e = torch.cat(parts, dim=-1)
        u = module.W_mem(e)
        gate = torch.sigmoid(module.W_gate(torch.cat((hidden, u), dim=-1)))
        output = hidden + gate * u
        if trace:
            return output, u, gate, accounting
        return output


@torch.no_grad()
def reference_components(module, table, hidden, rows, valid=None):
    """Full-table FP32 oracle for u/gate residuals; not the candidate path."""
    if valid is None:
        valid = rows >= 0
    parts = []
    orders = len(module.config.orders)
    heads = module.config.heads
    for order_index in range(orders):
        for head in range(heads):
            mask = valid[..., order_index, head]
            row_ids = rows[..., order_index, head]
            selected_ids = torch.unique(row_ids[mask], sorted=True)
            if selected_ids.numel():
                gathered = table[order_index, head].index_select(
                    0, selected_ids)
                inverse = torch.zeros_like(row_ids)
                inverse[mask] = torch.searchsorted(
                    selected_ids, row_ids[mask])
                part = gathered[inverse] * mask.unsqueeze(-1)
            else:
                part = hidden.new_zeros(
                    (*hidden.shape[:2], module.config.row_dim))
            parts.append(part)
    e = torch.cat(parts, dim=-1)
    u = module.W_mem(e)
    gate = torch.sigmoid(module.W_gate(torch.cat((hidden, u), dim=-1)))
    return {"output": hidden + gate * u, "u": u, "gate": gate, "e": e}


# -- deterministic fixtures -------------------------------------------------

CONTENT_IDS = tuple(range(8, 64))
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SPECIAL_IDS = tuple(range(8))


def memory_config(*, rows: int, seed: int = 0) -> "MemoryConfig":
    from splot.conditional_memory import MemoryConfig
    return MemoryConfig(
        d=384, orders=ADDRESS_ORDERS, heads=4, rows=rows, row_dim=32,
        init_std=0.02, seed=seed, vocab_size=64, special_ids=SPECIAL_IDS,
        bos_id=BOS_ID, eos_id=EOS_ID)


def _fill_document(tokens, documents, positions, valid, doc, sequence):
    for position, token in enumerate(sequence):
        tokens.append(token)
        documents.append(doc)
        positions.append(position)
        valid.append(True)


def _authored_row(sequences, width: int):
    tokens, documents, positions, valid = [], [], [], []
    for doc, sequence in sequences:
        _fill_document(tokens, documents, positions, valid, doc, sequence)
    while len(tokens) < width:
        tokens.append(PAD_ID)
        documents.append(-1)
        positions.append(0)
        valid.append(False)
    if len(tokens) != width:
        raise ValueError("authored document exceeds fixture width")
    return tokens, documents, positions, valid


def build_address_fixture(kind: str, *, batch: int = 2, width: int = 20):
    """Deterministic authored token/doc/position/valid tensors."""
    if kind == "main":
        doc0 = (BOS_ID, 10, 11, 12, 10, 11, 12, EOS_ID)
        doc1 = (BOS_ID, 10, 11, 12, 10, 11, 12, EOS_ID)
        doc2 = (BOS_ID, 20, 21, 20, 21, 22, EOS_ID)
    elif kind == "no_alias":
        doc0 = (BOS_ID, 10, 11, 12, 13, 14, 15, 16, EOS_ID)
        doc1 = (BOS_ID, 30, 31, 32, 33, 34, 35, 36, EOS_ID)
        doc2 = (BOS_ID, 20, 21, 22, 23, 24, 25, 26, EOS_ID)
    elif kind == "changed_future":
        doc0 = (BOS_ID, 10, 11, 12, 10, 11, 40, EOS_ID)
        doc1 = (BOS_ID, 10, 11, 12, 10, 11, 12, EOS_ID)
        doc2 = (BOS_ID, 20, 21, 20, 21, 22, EOS_ID)
    else:
        raise ValueError("unknown fixture kind")
    if batch != 2:
        raise ValueError("this authored fixture is fixed at batch two")
    row0 = _authored_row(((0, doc0), (1, doc1)), width)
    row1 = _authored_row(((2, doc2),), width)
    rows = (row0, row1)
    return {
        "input_ids": torch.tensor(
            [row[0] for row in rows], dtype=torch.long),
        "document_ids": torch.tensor(
            [row[1] for row in rows], dtype=torch.long),
        "position_ids": torch.tensor(
            [row[2] for row in rows], dtype=torch.long),
        "valid": torch.tensor(
            [row[3] for row in rows], dtype=torch.bool),
    }


def address_plan(config, fixture):
    from splot.conditional_memory import CausalMemoryAddresser
    addresser = CausalMemoryAddresser(config)
    batch = int(fixture["input_ids"].shape[0])
    return addresser.advance_tensors(
        fixture["input_ids"], fixture["document_ids"],
        fixture["position_ids"], fixture["valid"],
        previous=(None,) * batch)


def build_table(seed: int, rows: int, distribution: str,
                *, row_dim: int = 32, heads: int = 4) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed * 1009 + 17)
    shape = (len(ADDRESS_ORDERS), heads, rows, row_dim)
    if distribution == "normal":
        return torch.randn(shape, generator=generator) * 0.02
    if distribution == "zero":
        return torch.zeros(shape)
    if distribution == "constant":
        return torch.full(shape, 0.25)
    if distribution == "small_dynamic":
        return torch.randn(shape, generator=generator) * 1e-6
    if distribution == "large_dynamic":
        return torch.randn(shape, generator=generator) * 1e4
    if distribution == "outlier":
        table = torch.randn(shape, generator=generator) * 0.02
        table[0, 0, 0, 0] = 5.0
        table[0, 1, 1, 3] = -7.0
        table[1, 1, rows - 1, row_dim - 1] = 100.0
        return table
    if distribution == "ties_int4":
        pattern = torch.tensor(
            [-6.5, -5.5, -4.5, -3.5, -2.5, -1.5, -0.5, 0.5,
             1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.0, 0.0])
        row = pattern.repeat((row_dim + 15) // 16)[:row_dim]
        return row.repeat(len(ADDRESS_ORDERS), heads, rows, 1).clone()
    if distribution == "ties_int8":
        pattern = torch.tensor(
            [-126.5, -125.5, -124.5, -123.5, -122.5, -121.5, -120.5,
             -119.5, 119.5, 120.5, 121.5, 122.5, 123.5, 124.5, 125.5,
             126.5, 127.0, 0.0])
        row = pattern.repeat((row_dim + 17) // 18)[:row_dim]
        return row.repeat(len(ADDRESS_ORDERS), heads, rows, 1).clone()
    if distribution == "saturation":
        row = torch.tensor(
            [-1000.0, 1000.0, -500.0, 500.0, -1.0, 1.0, 0.0, 0.0])
        row = row.repeat((row_dim + 7) // 8)[:row_dim]
        return row.repeat(len(ADDRESS_ORDERS), heads, rows, 1).clone()
    if distribution == "invalid":
        table = torch.randn(shape, generator=generator) * 0.02
        table[0, 0, 0, 0] = float("nan")
        table[0, 1, 1, 1] = float("inf")
        return table
    raise ValueError("unknown table distribution")
