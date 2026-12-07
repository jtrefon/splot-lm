"""Independent scalar codec reference for T0090/008 packed memory rows.

This module deliberately does not import the candidate implementation or
torch.  It re-derives the per-row scale, ties-to-even rounding, nibble order,
strict decode checks and serialized digest from the reviewed task text so the
candidate can be compared byte-for-byte and value-for-value.
"""
from __future__ import annotations

import hashlib
import math
import struct

MAGIC = b"SPM1"
VERSION = 1
MODE_TO_CODE = {"fp32": 0, "int8": 1, "int4": 2}
CODE_TO_MODE = {value: key for key, value in MODE_TO_CODE.items()}
HEADER = struct.Struct("<4sHBHHIIQQ")
DIGEST_BYTES = 32
HEADER_BYTES = HEADER.size + DIGEST_BYTES
QMAX = {"int8": 127, "int4": 7}


class CodecError(ValueError):
    """Raised when a scalar codec input or payload is invalid."""


def f32(value: float) -> float:
    """Round a Python float to IEEE-754 binary32, returned as a float."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def round_ties_even(value: float) -> int:
    """Deterministic nearest-integer rounding with ties to even."""
    if not math.isfinite(value):
        raise CodecError("nonfinite quantized ratio")
    lower = math.floor(value)
    fraction = value - lower
    if fraction < 0.5:
        return lower
    if fraction > 0.5:
        return lower + 1
    return lower if lower % 2 == 0 else lower + 1


def row_scale(values, mode: str) -> float:
    """Canonical per-row FP32 scale; zero rows use the positive scale 1.0."""
    if mode not in QMAX:
        raise CodecError("mode is not quantized")
    rounded = [f32(value) for value in values]
    if any(not math.isfinite(value) for value in rounded):
        raise CodecError("nonfinite table value")
    maximum = max(abs(value) for value in rounded)
    if maximum == 0.0:
        return 1.0
    scale = f32(maximum / QMAX[mode])
    if not (math.isfinite(scale) and scale > 0.0):
        raise CodecError("invalid row scale")
    return scale


def quantize_row(values, mode: str):
    """Return (scale, codes, clamped_count) for one FP32 row."""
    rounded = [f32(value) for value in values]
    scale = row_scale(rounded, mode)
    qmax = QMAX[mode]
    codes = []
    clamped = 0
    for value in rounded:
        code = round_ties_even(value / scale)
        if code > qmax:
            code = qmax
            clamped += 1
        elif code < -qmax:
            code = -qmax
            clamped += 1
        codes.append(code)
    return scale, codes, clamped


def pack_codes(codes, mode: str, row_dim: int) -> bytes:
    """Pack signed codes exactly; INT4 uses low nibble first and zero padding."""
    if len(codes) != row_dim:
        raise CodecError("code count does not match row width")
    if mode == "int8":
        if any(type(code) is not int or not -127 <= code <= 127
               for code in codes):
            raise CodecError("int8 code outside -127..127")
        return bytes(code & 0xFF for code in codes)
    if mode == "int4":
        if any(type(code) is not int or not -7 <= code <= 7
               for code in codes):
            raise CodecError("int4 code outside -7..7")
        packed = bytearray()
        for index in range(0, row_dim, 2):
            low = codes[index] & 0xF
            high = (codes[index + 1] & 0xF) if index + 1 < row_dim else 0
            packed.append(low | (high << 4))
        return bytes(packed)
    raise CodecError("pack_codes requires int8 or int4")


def unpack_codes(payload: bytes, mode: str, row_dim: int):
    """Strictly unpack codes; reject -128, -8 and nonzero odd padding."""
    if mode == "int8":
        if len(payload) != row_dim:
            raise CodecError("int8 payload length mismatch")
        codes = [byte - 256 if byte >= 128 else byte for byte in payload]
        if any(code == -128 for code in codes):
            raise CodecError("int8 -128 is unused")
        return codes
    if mode == "int4":
        expected = (row_dim + 1) // 2
        if len(payload) != expected:
            raise CodecError("int4 payload length mismatch")
        codes = []
        for byte in payload:
            for raw in (byte & 0xF, byte >> 4):
                if len(codes) >= row_dim:
                    if raw != 0:
                        raise CodecError("nonzero odd-width padding nibble")
                    break
                if raw == 8:
                    raise CodecError("int4 -8 is unused")
                codes.append(raw if raw <= 7 else raw - 16)
        return codes
    raise CodecError("unpack_codes requires int8 or int4")


def dequantize_codes(codes, scale: float):
    """Return FP32-rounded values for integer codes and one FP32 scale."""
    return [f32(code * scale) for code in codes]


def dequantize_row(payload: bytes, scale: float, mode: str, row_dim: int):
    return dequantize_codes(unpack_codes(payload, mode, row_dim), scale)


def encode_table_scalar(table, mode: str) -> bytes:
    """Serialize a nested [orders][heads][rows][row_dim] table independently."""
    orders = len(table)
    heads = len(table[0])
    rows = len(table[0][0])
    row_dim = len(table[0][0][0])
    if mode == "fp32":
        payload = bytearray()
        for order in table:
            for head in order:
                for row in head:
                    if len(row) != row_dim:
                        raise CodecError("ragged scalar table")
                    for value in row:
                        payload.extend(struct.pack("<f", f32(value)))
        scales = b""
    elif mode in QMAX:
        scale_bytes = bytearray()
        payload = bytearray()
        for order in table:
            for head in order:
                for row in head:
                    if len(row) != row_dim:
                        raise CodecError("ragged scalar table")
                    scale, codes, _ = quantize_row(row, mode)
                    scale_bytes.extend(struct.pack("<f", scale))
                    payload.extend(pack_codes(codes, mode, row_dim))
        scales = bytes(scale_bytes)
    else:
        raise CodecError("unknown mode")
    header = HEADER.pack(
        MAGIC, VERSION, MODE_TO_CODE[mode], orders, heads, rows, row_dim,
        len(payload), len(scales))
    digest = hashlib.sha256(header + scales + bytes(payload)).digest()
    return header + digest + scales + bytes(payload)


def parse_scalar(data: bytes) -> dict:
    """Validate the strict envelope without decoding unrequested rows."""
    if len(data) < HEADER_BYTES:
        raise CodecError("truncated header")
    (magic, version, mode_code, orders, heads, rows, row_dim,
     payload_bytes, scale_bytes) = HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise CodecError("bad magic")
    if version != VERSION:
        raise CodecError("bad version")
    if mode_code not in CODE_TO_MODE:
        raise CodecError("bad mode")
    mode = CODE_TO_MODE[mode_code]
    if min(orders, heads, rows, row_dim) <= 0:
        raise CodecError("bad shape")
    count = orders * heads * rows
    expected_scales = 0 if mode == "fp32" else count * 4
    if mode == "fp32":
        expected_payload = count * row_dim * 4
    elif mode == "int8":
        expected_payload = count * row_dim
    else:
        expected_payload = count * ((row_dim + 1) // 2)
    if scale_bytes != expected_scales or payload_bytes != expected_payload:
        raise CodecError("declared lengths do not match the shape")
    if len(data) != HEADER_BYTES + scale_bytes + payload_bytes:
        raise CodecError("payload length or trailing bytes mismatch")
    digest = hashlib.sha256(
        data[:HEADER.size] + data[HEADER_BYTES:]).digest()
    if digest != data[HEADER.size:HEADER_BYTES]:
        raise CodecError("digest mismatch")
    scales = []
    if scale_bytes:
        scales = list(struct.unpack_from(f"<{count}f", data, HEADER_BYTES))
        if any(not math.isfinite(value) or value <= 0.0 for value in scales):
            raise CodecError("nonfinite or nonpositive row scale")
    return {
        "mode": mode, "orders": orders, "heads": heads, "rows": rows,
        "row_dim": row_dim, "count": count, "payload_bytes": payload_bytes,
        "scale_bytes": scale_bytes, "scales": scales,
    }


def decode_selected_scalar(data: bytes, requests) -> dict:
    """Decode only requested (order, head, row) rows with the scalar oracle."""
    meta = parse_scalar(data)
    orders, heads, rows = meta["orders"], meta["heads"], meta["rows"]
    row_dim = meta["row_dim"]
    mode = meta["mode"]
    row_bytes = (row_dim * 4 if mode == "fp32"
                 else row_dim if mode == "int8" else (row_dim + 1) // 2)
    scale_base = HEADER_BYTES
    payload_base = HEADER_BYTES + meta["scale_bytes"]
    unique = sorted(set(requests))
    decoded = {}
    for order, head, row in unique:
        if (type(order) is not int or type(head) is not int
                or type(row) is not int):
            raise CodecError("request entries must be integers")
        if not (0 <= order < orders and 0 <= head < heads
                and 0 <= row < rows):
            raise CodecError("request row out of bounds")
        flat = (order * heads + head) * rows + row
        payload = data[payload_base + flat * row_bytes:
                       payload_base + (flat + 1) * row_bytes]
        if mode == "fp32":
            values = list(struct.unpack(f"<{row_dim}f", payload))
        else:
            scale = meta["scales"][flat]
            values = dequantize_row(payload, scale, mode, row_dim)
        decoded[(order, head, row)] = values
    return {"rows": decoded, "unique_rows": len(unique), "meta": meta}
