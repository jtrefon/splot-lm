#!/usr/bin/env python3
"""Bridge from a live packed cache to the independent FP64 oracle.

No candidate dequantiser, cache reader or attention function is called here.
Raw stored codes/scales and metadata are copied page by page, independently
reconstructed by :mod:`t0093_full_prefix_oracle`, and compared with the
captured runtime attention outputs.
"""
from __future__ import annotations

import numpy as np

from t0093_full_prefix_oracle import (OracleError, attention, decode_codes,
                                      error_metrics)


def _stored_values(tensor, dtype: str) -> np.ndarray:
    value = tensor.detach()
    if dtype == "bf16":
        return value.float().cpu().numpy()
    if dtype == "fp32":
        return value.float().cpu().numpy()
    return value.cpu().numpy()


def _decode_page(cache, page):
    length = page.length
    if length == 0:
        return None
    width = cache.head_dim
    k = decode_codes(
        _stored_values(page.k_codes[:length], cache.k_dtype),
        None if page.k_scale is None else
        page.k_scale[:length].cpu().numpy(),
        cache.k_dtype, cache.group_size, width)
    v = decode_codes(
        _stored_values(page.v_codes[:length], cache.v_dtype),
        None if page.v_scale is None else
        page.v_scale[:length].cpu().numpy(),
        cache.v_dtype, cache.group_size, width)
    if cache.implicit_positions:
        positions = np.arange(page.start, page.start + length,
                              dtype=np.int64)
        documents = np.full(length, int(cache.implicit_document),
                            dtype=np.int64)
    else:
        positions = page.positions[:length].cpu().numpy().astype(np.int64)
        documents = page.documents[:length].cpu().numpy().astype(np.int64)
    return {
        "start": page.start,
        "k": k.astype(np.float64),
        "v": v.astype(np.float64),
        "positions": positions,
        "documents": documents,
    }


def iter_page_tiles(cache):
    for page in cache.pages:
        tile = _decode_page(cache, page)
        if tile is not None:
            yield (tile["start"], tile["k"], tile["v"], tile["positions"],
                   tile["documents"])


def run_cache_oracle(cache, q_rows, query_positions, query_indices,
                     query_documents, reference_y, *, progress=None):
    """Validate one live cache against the independent full-prefix oracle."""
    q = np.asarray(q_rows, dtype=np.float64)
    positions = np.asarray(query_positions, dtype=np.int64)
    indices = np.asarray(query_indices, dtype=np.int64)
    documents = np.asarray(query_documents, dtype=np.int64)
    reference = np.asarray(reference_y, dtype=np.float64)
    if q.shape[0] != reference.shape[0] or q.shape[1] != reference.shape[1]:
        raise OracleError("capture shape mismatch")
    output, stats = attention(
        q, iter_page_tiles(cache), positions, indices, documents,
        progress=progress)
    metrics = error_metrics(reference, output)
    length = int(cache.length)
    dt = int(indices[0]) + 1 if indices.size else 0
    exact_key_counts = all(
        int(used) == int(index) + 1
        for used, index in zip(stats["keys_used"], indices))
    expected_keys = all(
        int(index) < length for index in indices)
    result = {
        "schema": "splot-T0093-full-prefix-oracle-v1",
        "dtype": cache.dtype,
        "k_dtype": cache.k_dtype,
        "v_dtype": cache.v_dtype,
        "group_size": cache.group_size,
        "scale_dtype": str(cache.scale_dtype).replace("torch.", ""),
        "cache_length": length,
        "sampled_queries": int(q.shape[0]),
        "query_positions": [int(value) for value in positions],
        "query_indices": [int(value) for value in indices],
        "query_documents": [int(value) for value in documents],
        "full_prefix": True,
        "keys_scanned": int(stats["keys_scanned"]),
        "keys_used": stats["keys_used"],
        "future_keys_excluded": stats["future_keys_excluded"],
        "max_key_position": stats["max_key_position"],
        "exact_prefix_key_counts": bool(exact_key_counts),
        "queries_within_cache": bool(expected_keys),
        "tiles": int(stats["tiles"]),
        "physical_bytes": int(cache.memory_bytes()),
        "logical_bytes": int(cache.logical_bytes()),
        "slab_slack_bytes": int(cache.slab_slack_bytes()),
        "attention": metrics,
        "passed": bool(metrics["passed"] and exact_key_counts
                       and expected_keys),
    }
    return result


def _capture_rows(capture, key):
    item = capture["data"][key]
    return (
        item["q"][0] if len(item["q"]) == 1 else
        __import__("torch").cat(item["q"], 0),
        item["y"][0] if len(item["y"]) == 1 else
        __import__("torch").cat(item["y"], 0),
        item["positions"][0] if len(item["positions"]) == 1 else
        __import__("torch").cat(item["positions"], 0),
        item["indices"][0] if len(item["indices"]) == 1 else
        __import__("torch").cat(item["indices"], 0),
        item["documents"][0] if len(item["documents"]) == 1 else
        __import__("torch").cat(item["documents"], 0),
    )


def run_capture_oracle(runner, capture, *, progress=None):
    """Run the full-prefix oracle for every captured GQA cache."""
    cache_map = {str(key): key for key in runner.caches}
    per_cache = {}
    for index, key in enumerate(sorted(capture.get("data", {}))):
        if key not in cache_map:
            raise OracleError(f"capture cache missing: {key}")
        q, y, positions, indices, documents = _capture_rows(capture, key)
        per_cache[key] = run_cache_oracle(
            runner.caches[cache_map[key]],
            q.cpu().numpy(), positions.cpu().numpy(), indices.cpu().numpy(),
            documents.cpu().numpy(), y.cpu().numpy(),
            progress=(None if progress is None else
                      (lambda done, total, key=key, index=index:
                       progress(index, done, total, key))))
    values = list(per_cache.values())
    worst = max((item["attention"]["normalized_rmse"] for item in values),
                default=None)
    min_cosine = min(
        (item["attention"]["min_cosine"] for item in values
         if item["attention"]["min_cosine"] is not None), default=None)
    return {
        "schema": "splot-T0093-full-prefix-capture-v1",
        "caches": per_cache,
        "cache_count": len(per_cache),
        "worst_attention_nrmse": worst,
        "min_attention_cosine": min_cosine,
        "all_full_prefix_key_counts": all(
            item["exact_prefix_key_counts"] for item in values),
        "passed": bool(values) and all(item["passed"] for item in values),
    }


def verify_policy(runner, expected: dict, expected_length: int | None = None):
    """Prove the live runner uses the frozen policy, not a proxy or override."""
    expected_layer = {
        str(key): tuple(value)
        for key, value in (expected.get("layer_kv_dtypes") or {}).items()}
    caches = {}
    mismatches = []
    for key, cache in sorted(runner.caches.items(), key=lambda item: str(item[0])):
        name = "/".join(map(str, key))
        expected_k = expected.get("k_dtype") or expected["dtype"]
        expected_v = expected.get("v_dtype") or expected["dtype"]
        if name in expected_layer:
            expected_k, expected_v = expected_layer[name]
        item = {
            "k_dtype": cache.k_dtype,
            "v_dtype": cache.v_dtype,
            "expected_k_dtype": expected_k,
            "expected_v_dtype": expected_v,
            "group_size": cache.group_size,
            "scale_dtype": str(cache.scale_dtype).replace("torch.", ""),
            "length": cache.length,
            "physical_bytes": int(cache.memory_bytes()),
            "logical_bytes": int(cache.logical_bytes()),
            "slab_slack_bytes": int(cache.slab_slack_bytes()),
            "pages": len(cache.pages),
            "slabs": len(cache._slabs),
        }
        caches[name] = item
        if cache.k_dtype != expected_k or cache.v_dtype != expected_v:
            mismatches.append(f"{name}: dtype {cache.k_dtype}/{cache.v_dtype}"
                              f" != {expected_k}/{expected_v}")
        if cache.group_size != expected["group_size"]:
            mismatches.append(f"{name}: group {cache.group_size}")
        if str(cache.scale_dtype).replace("torch.", "") != \
                str(expected["scale_dtype"]):
            mismatches.append(f"{name}: scale {cache.scale_dtype}")
        if expected_length is not None and cache.length != expected_length:
            mismatches.append(f"{name}: length {cache.length}")
    if runner.dtype != expected["dtype"]:
        mismatches.append(f"runner dtype {runner.dtype}")
    if runner.group_size != expected["group_size"]:
        mismatches.append(f"runner group {runner.group_size}")
    return {
        "schema": "splot-T0093-policy-verification-v1",
        "policy": expected,
        "runner_dtype": runner.dtype,
        "runner_k_dtype": runner.k_dtype,
        "runner_v_dtype": runner.v_dtype,
        "runner_group_size": runner.group_size,
        "runner_scale_dtype": str(runner.scale_dtype).replace("torch.", ""),
        "runner_layer_kv_dtypes": {
            "/".join(map(str, key)): list(value)
            for key, value in runner.layer_kv_dtypes.items()},
        "caches": caches,
        "expected_length": expected_length,
        "mismatches": mismatches,
        "all_passed": not mismatches,
    }
