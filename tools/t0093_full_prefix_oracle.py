#!/usr/bin/env python3
"""Independent streamed FP64 full-prefix attention oracle for T0093.

This module deliberately imports neither ``torch`` nor ``splot``.  The caller
streams raw stored pages as NumPy arrays; :func:`decode_codes` reconstructs the
packed values from the integer codes and scales, and :func:`attention`
evaluates every stored key/value in the prefix with an explicit causal mask and
a stable online softmax in float64.

The oracle is independent of the candidate cache reader, codec and tiled
attention.  It is intentionally too slow for model inference; CPU bounded
tiles are acceptable for an oracle only.
"""
from __future__ import annotations

import math

import numpy as np

from t0093_oracle import E4M3Codebook


class OracleError(ValueError):
    pass


def _fp8_table() -> np.ndarray:
    codebook = E4M3Codebook()
    table = np.zeros(256, dtype=np.float64)
    for code, value in codebook.table.items():
        table[code] = value
    return table


FP8_TABLE = _fp8_table()
ATTENTION_NRMSE_MAX = 0.10
ATTENTION_COSINE_MIN = 0.99


def _expand_scale(scale, group_size: int, width: int) -> np.ndarray:
    if scale is None:
        raise OracleError("missing quantisation scale")
    scale = np.asarray(scale, dtype=np.float64)
    if scale.ndim != 3:
        raise OracleError("scale must be [T, H, G]")
    if width % group_size:
        raise OracleError("group size does not divide the head width")
    if scale.shape[-1] != width // group_size:
        raise OracleError("scale group count mismatch")
    return np.repeat(scale, group_size, axis=-1)


def _unpack_int4(codes: np.ndarray, width: int) -> np.ndarray:
    codes = np.asarray(codes).astype(np.uint8)
    low = (codes & 0x0F).astype(np.int16)
    high = ((codes >> 4) & 0x0F).astype(np.int16)
    out = np.empty((*codes.shape[:-1], width), dtype=np.int16)
    out[..., 0::2] = low
    out[..., 1::2] = high
    return np.where(out >= 8, out - 16, out).astype(np.float64)


def decode_codes(codes, scale, dtype: str, group_size: int,
                 width: int) -> np.ndarray:
    """Independently reconstruct stored values from codes and scales.

    ``codes`` is the raw stored array.  For BF16/FP32 the caller passes the
    stored values (BF16 is widened exactly to float32 first).  Arithmetic is
    float64 throughout.
    """
    codes = np.asarray(codes)
    if dtype == "fp32":
        return codes.astype(np.float64)
    if dtype == "bf16":
        return codes.astype(np.float64)
    if dtype == "int8":
        if codes.shape[-1] != width:
            raise OracleError("INT8 code width mismatch")
        return codes.astype(np.float64) * _expand_scale(
            scale, group_size, width)
    if dtype == "fp8":
        if codes.shape[-1] != width:
            raise OracleError("FP8 code width mismatch")
        values = FP8_TABLE[codes.astype(np.int16) & 0xFF]
        return values * _expand_scale(scale, group_size, width)
    if dtype == "int4":
        if codes.shape[-1] * 2 != width:
            raise OracleError("INT4 packed width mismatch")
        return _unpack_int4(codes, width) * _expand_scale(
            scale, group_size, width)
    raise OracleError(f"unsupported oracle dtype: {dtype}")


def attention(q, tiles, query_positions, query_indices, query_documents,
              *, progress=None):
    """Full-prefix causal/document-masked GQA in FP64.

    ``q`` is ``[Q, q_heads, D]`` after RoPE.  ``tiles`` yields
    ``(start, k, v, key_positions, key_documents)`` with already-decoded
    float64 arrays ``[T, kv_heads, D]``.  Every yielded key is considered; the
    explicit mask excludes only future or cross-document keys.  Returns
    ``(output, stats)``.
    """
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 3:
        raise OracleError("q must be [Q, H, D]")
    query_positions = np.asarray(query_positions, dtype=np.int64)
    query_indices = np.asarray(query_indices, dtype=np.int64)
    query_documents = np.asarray(query_documents, dtype=np.int64)
    samples, q_heads, dim = q.shape
    if samples == 0:
        return np.zeros_like(q), {"tiles": 0, "keys_scanned": 0,
                                  "keys_used": [0] * samples,
                                  "future_keys_excluded": [0] * samples,
                                  "max_key_position": None}
    if not (query_positions.shape == query_indices.shape
            == query_documents.shape == (samples,)):
        raise OracleError("query metadata shape mismatch")
    if np.any(query_indices < 0):
        raise OracleError("negative query index")
    m = np.full((samples, q_heads), -np.inf, dtype=np.float64)
    l = np.zeros((samples, q_heads), dtype=np.float64)
    acc = np.zeros((samples, q_heads, dim), dtype=np.float64)
    keys_used = np.zeros(samples, dtype=np.int64)
    future_excluded = np.zeros(samples, dtype=np.int64)
    keys_scanned = 0
    max_key_position = None
    tile_count = 0
    scale = 1.0 / math.sqrt(dim)
    for start, k, v, key_positions, key_documents in tiles:
        k = np.asarray(k, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        if k.ndim != 3 or v.shape != k.shape:
            raise OracleError("key/value tile shape mismatch")
        keys = k.shape[0]
        if keys == 0:
            continue
        kv_heads = k.shape[1]
        if k.shape[2] != dim or q_heads % kv_heads:
            raise OracleError("GQA head shape mismatch")
        if key_positions.shape != (keys,) or key_documents.shape != (keys,):
            raise OracleError("key metadata shape mismatch")
        start = int(start)
        if start < 0 or np.any(key_positions < 0):
            raise OracleError("negative key position")
        keys_scanned += keys
        tile_count += 1
        group = q_heads // kv_heads
        head_index = np.repeat(np.arange(kv_heads), group)
        k_expanded = k[:, head_index, :]
        v_expanded = v[:, head_index, :]
        key_index = np.arange(start, start + keys, dtype=np.int64)
        scores = np.einsum("qhd,thd->qht", q, k_expanded,
                           optimize=True) * scale
        causal = (key_index[None, :] <= query_indices[:, None]) \
            & (key_positions[None, :] <= query_positions[:, None])
        same_document = key_documents[None, :] == query_documents[:, None]
        allowed = causal & same_document
        future = (key_index[None, :] > query_indices[:, None]) \
            | (key_positions[None, :] > query_positions[:, None]) \
            | (key_documents[None, :] != query_documents[:, None])
        future_excluded += future.sum(axis=1)
        keys_used += allowed.sum(axis=1)
        if max_key_position is None:
            max_key_position = int(key_positions.max())
        else:
            max_key_position = max(max_key_position,
                                   int(key_positions.max()))
        scores = np.where(allowed[:, None, :], scores, -np.inf)
        tile_max = scores.max(axis=-1)
        new_max = np.maximum(m, tile_max)
        finite = np.isfinite(new_max)
        alpha = np.where(finite, np.exp(m - new_max), 0.0)
        probs = np.where(allowed[:, None, :] & finite[..., None],
                         np.exp(scores - new_max[..., None]), 0.0)
        l = l * alpha + probs.sum(axis=-1)
        acc = acc * alpha[..., None] + np.einsum(
            "qht,thd->qhd", probs, v_expanded, optimize=True)
        m = new_max
        if progress is not None:
            progress(tile_count, keys_scanned)
    output = np.where(l[..., None] > 0, acc / np.maximum(l, 1e-30)[..., None],
                      np.zeros_like(acc))
    stats = {
        "tiles": tile_count,
        "keys_scanned": keys_scanned,
        "keys_used": [int(value) for value in keys_used],
        "future_keys_excluded": [int(value) for value in future_excluded],
        "max_key_position": max_key_position,
    }
    return output, stats


def error_metrics(reference, candidate):
    """Paired FP64/FP32 attention error with the reviewed /003 gates."""
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape:
        raise OracleError("attention comparison shape mismatch")
    difference = candidate - reference
    denominator = float(np.sqrt(np.mean(reference ** 2)) + 1e-8)
    nrmse = float(np.sqrt(np.mean(difference ** 2)) / denominator)
    max_abs = float(np.max(np.abs(difference))) if difference.size else 0.0
    finite = bool(np.isfinite(candidate).all())
    q_samples, q_heads, _ = reference.shape
    per_head = []
    for head in range(q_heads):
        left = reference[:, head, :].reshape(-1)
        right = candidate[:, head, :].reshape(-1)
        left_norm = float(np.linalg.norm(left))
        right_norm = float(np.linalg.norm(right))
        if left_norm == 0.0 or right_norm == 0.0:
            per_head.append(None)
        else:
            per_head.append(float(np.dot(left, right)
                                  / (left_norm * right_norm)))
    positions = []
    for index in range(q_samples):
        left = reference[index]
        right = candidate[index]
        row_difference = right - left
        row_denominator = float(np.sqrt(np.mean(left ** 2)) + 1e-8)
        row_nrmse = float(np.sqrt(np.mean(row_difference ** 2))
                          / row_denominator)
        row_cosines = []
        for head in range(q_heads):
            a = left[head].reshape(-1)
            b = right[head].reshape(-1)
            an = float(np.linalg.norm(a))
            bn = float(np.linalg.norm(b))
            if an == 0.0 and bn == 0.0:
                row_cosines.append(1.0)
            elif an == 0.0 or bn == 0.0:
                row_cosines.append(0.0)
            else:
                row_cosines.append(float(np.dot(a, b) / (an * bn)))
        positions.append({
            "position_index": index,
            "normalized_rmse": row_nrmse,
            "min_cosine": min(row_cosines),
        })
    nonzero = [value for value in per_head if value is not None]
    min_cosine = min(nonzero) if nonzero else None
    position_min = min((item["min_cosine"] for item in positions),
                       default=None)
    position_worst = max((item["normalized_rmse"] for item in positions),
                         default=None)
    passed = bool(
        finite
        and nrmse <= ATTENTION_NRMSE_MAX
        and position_worst is not None
        and position_worst <= ATTENTION_NRMSE_MAX
        and min_cosine is not None
        and min_cosine >= ATTENTION_COSINE_MIN
        and position_min is not None
        and position_min >= ATTENTION_COSINE_MIN)
    return {
        "normalized_rmse": nrmse,
        "max_abs": max_abs,
        "min_cosine": min_cosine,
        "mean_cosine": (sum(nonzero) / len(nonzero)) if nonzero else None,
        "per_head_cosine": per_head,
        "zero_heads": len(per_head) - len(nonzero),
        "heads": len(per_head),
        "positions": positions,
        "position_worst_nrmse": position_worst,
        "position_min_cosine": position_min,
        "finite": finite,
        "attention_nrmse_max": ATTENTION_NRMSE_MAX,
        "attention_cosine_min": ATTENTION_COSINE_MIN,
        "passed": passed,
    }
