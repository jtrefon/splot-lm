"""Independent Python/FP64 oracle for T0093 packed KV and GQA attention.

This module imports neither ``torch`` nor ``splot``.  It re-derives the E4M3FN
codebook, integer codecs, RoPE and dense causal GQA attention from first
principles so the candidate packed/tiled implementation can be checked without
calling its own arithmetic.
"""
from __future__ import annotations

import math
import struct


class OracleError(ValueError):
    pass


def e4m3_value(code: int) -> float:
    sign = -1.0 if code & 0x80 else 1.0
    exponent = (code >> 3) & 0xF
    mantissa = code & 0x7
    if exponent == 0:
        return sign * (mantissa / 8.0) * 2.0 ** -6
    if exponent == 15 and mantissa == 7:
        return float("nan")
    return sign * (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)


class E4M3Codebook:
    def __init__(self):
        pairs = []
        for code in range(256):
            value = e4m3_value(code)
            if math.isnan(value) or code == 0x80:
                continue
            pairs.append((value, code))
        pairs.sort()
        self.pairs = tuple(pairs)
        self.values = tuple(item[0] for item in pairs)
        self.codes = tuple(item[1] for item in pairs)
        self.table = {code: value for value, code in pairs}

    def encode(self, value: float) -> int:
        if not math.isfinite(value):
            raise OracleError("nonfinite FP8 input")
        value = max(-448.0, min(448.0, value))
        # Binary search for the nearest representable value.
        lo, hi = 0, len(self.values) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.values[mid] < value:
                lo = mid + 1
            else:
                hi = mid
        right = lo
        left = max(0, right - 1)
        right = min(len(self.values) - 1, right)
        left_value, right_value = self.values[left], self.values[right]
        left_code, right_code = self.codes[left], self.codes[right]
        left_distance = abs(value - left_value)
        right_distance = abs(right_value - value)
        if right_distance < left_distance:
            return right_code
        if left_distance < right_distance:
            return left_code
        # Exact tie: choose the even code (RNE on the mantissa LSB).
        return right_code if right_code % 2 == 0 else left_code

    def decode(self, code: int) -> float:
        if code not in self.table:
            raise OracleError("NaN/negative-zero FP8 code")
        return self.table[code]


def _groups(row, group_size):
    if group_size <= 0 or len(row) % group_size:
        raise OracleError("invalid group size")
    for start in range(0, len(row), group_size):
        yield row[start:start + group_size]


def quantize_fp8(values, qmax=448.0, group_size=64):
    """Return (codes, scales) with one scale per last-axis group."""
    codebook = E4M3Codebook()
    codes = []
    scales = []
    for row in values:
        row_codes = []
        row_scales = []
        for group in _groups(row, group_size):
            maximum = max((abs(value) for value in group), default=0.0)
            scale = max(maximum / qmax, 1e-8)
            row_scales.append(scale)
            row_codes.extend(codebook.encode(value / scale)
                             for value in group)
        scales.append(row_scales)
        codes.append(row_codes)
    return codes, scales


def dequantize_fp8(codes, scales, group_size=64):
    codebook = E4M3Codebook()
    out = []
    for row, row_scales in zip(codes, scales):
        values = []
        for index, group in enumerate(_groups(row, group_size)):
            values.extend(codebook.decode(code) * row_scales[index]
                          for code in group)
        out.append(values)
    return out


def quantize_int(values, qmax, group_size=64):
    codes = []
    scales = []
    for row in values:
        row_codes = []
        row_scales = []
        for group in _groups(row, group_size):
            maximum = max((abs(value) for value in group), default=0.0)
            scale = max(maximum / qmax, 1e-8)
            row_scales.append(scale)
            row_codes.extend(
                max(-qmax, min(qmax, int(round(value / scale))))
                for value in group)
        scales.append(row_scales)
        codes.append(row_codes)
    return codes, scales


def dequantize_int(codes, scales, group_size=64):
    out = []
    for row, row_scales in zip(codes, scales):
        values = []
        for index, group in enumerate(_groups(row, group_size)):
            values.extend(code * row_scales[index] for code in group)
        out.append(values)
    return out


def pack_int4(values):
    flat = [max(-8, min(7, value)) & 0xF for row in values for value in row]
    if len(flat) % 2:
        raise OracleError("INT4 width must be even")
    return [(flat[index] | (flat[index + 1] << 4))
            for index in range(0, len(flat), 2)]


def unpack_int4(packed, width):
    values = []
    for byte in packed:
        low = byte & 0xF
        high = (byte >> 4) & 0xF
        values.append(low - 16 if low >= 8 else low)
        values.append(high - 16 if high >= 8 else high)
    return [values[index:index + width]
            for index in range(0, len(values), width)]


def rope_fp64(x, positions, theta):
    """x: [heads, time, dim] -> rotated FP64 lists."""
    heads = len(x)
    time = len(x[0]) if heads else 0
    dim = len(x[0][0]) if heads and time else 0
    inv = [theta ** (-2.0 * index / dim) for index in range(dim // 2)]
    out = [[[0.0] * dim for _ in range(time)] for _ in range(heads)]
    for head in range(heads):
        for t in range(time):
            position = float(positions[t])
            for pair in range(dim // 2):
                angle = position * inv[pair]
                cosine = math.cos(angle)
                sine = math.sin(angle)
                a = x[head][t][2 * pair]
                b = x[head][t][2 * pair + 1]
                out[head][t][2 * pair] = a * cosine - b * sine
                out[head][t][2 * pair + 1] = a * sine + b * cosine
    return out


def dense_gqa_attention(q, k, v, query_positions, query_documents,
                        key_positions, key_documents, valid=None,
                        query_indices=None):
    """Dense FP64 causal/document-masked GQA.

    q: [Q, q_heads, D]; k/v: [T, kv_heads, D].  Returns [Q, q_heads, D].
    """
    if len(q) == 0:
        return []
    q_heads = len(q[0])
    kv_heads = len(k[0]) if k else 0
    if kv_heads == 0 or q_heads % kv_heads:
        raise OracleError("invalid GQA head counts")
    group = q_heads // kv_heads
    dim = len(q[0][0])
    if query_indices is None:
        query_indices = query_positions
    if valid is None:
        valid = [True] * len(q)
    out = []
    scale = 1.0 / math.sqrt(dim)
    for qi in range(len(q)):
        if not valid[qi]:
            out.append([[0.0] * dim for _ in range(q_heads)])
            continue
        row = []
        for head in range(q_heads):
            kv_head = head // group
            scores = []
            indices = []
            for ki in range(len(k)):
                if query_indices[qi] < ki:
                    continue
                if query_documents[qi] != key_documents[ki]:
                    continue
                if key_positions[ki] > query_positions[qi]:
                    continue
                score = 0.0
                qrow = q[qi][head]
                krow = k[ki][kv_head]
                for d in range(dim):
                    score += qrow[d] * krow[d]
                scores.append(score * scale)
                indices.append(ki)
            if not scores:
                row.append([0.0] * dim)
                continue
            maximum = max(scores)
            weights = [math.exp(value - maximum) for value in scores]
            total = sum(weights)
            weights = [value / total for value in weights]
            value = [0.0] * dim
            for weight, ki in zip(weights, indices):
                vrow = v[ki][kv_head]
                for d in range(dim):
                    value[d] += weight * vrow[d]
            row.append(value)
        out.append(row)
    return out
