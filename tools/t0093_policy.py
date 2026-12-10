#!/usr/bin/env python3
"""T0093 frozen codec policy used by the fidelity and capacity lanes.

The policy is the codec that passed every predeclared 4K/16K paired-fidelity
cell in attempt-004.  It is kept in one place so the fidelity worker and the
actual long-context frontier cannot silently drift apart.
"""
from __future__ import annotations

QUALIFIED_ARM = "int8_v64_p00p01v"
DIAGNOSTIC_ARM = "fp8g64"

QUALIFIED_SPEC = {
    "dtype": "int8",
    "group_size": 64,
    "scale_dtype": "float16",
    "layer_kv_dtypes": {
        "P/0/0": ["int8", "bf16"],
        "P/0/1": ["int8", "bf16"],
    },
}

DIAGNOSTIC_SPEC = {
    "dtype": "fp8",
    "group_size": 64,
    "scale_dtype": "float32",
}


def spec_for_arm(arm: str) -> dict:
    if arm == QUALIFIED_ARM:
        return {key: value for key, value in QUALIFIED_SPEC.items()}
    if arm == DIAGNOSTIC_ARM:
        return {key: value for key, value in DIAGNOSTIC_SPEC.items()}
    raise KeyError(f"unknown T0093 policy arm: {arm}")


def runner_kwargs(spec: dict) -> dict:
    """Translate a policy spec into ``LongContextRunner`` keyword arguments."""
    return {
        "dtype": spec["dtype"],
        "group_size": spec["group_size"],
        "scale_dtype": spec["scale_dtype"],
        "k_dtype": spec.get("k_dtype"),
        "v_dtype": spec.get("v_dtype"),
        "layer_kv_dtypes": spec.get("layer_kv_dtypes"),
    }
