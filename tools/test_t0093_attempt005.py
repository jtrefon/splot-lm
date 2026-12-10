#!/usr/bin/env python3
"""Focused tests for T0093 attempt-005 label, policy and oracle semantics."""
from __future__ import annotations

import unittest

import torch

from splot.long_context import (E4M3Codebook, PackedKVCache,
                                LongContextRunner, tiled_gqa_attention)
from t0093_assemble import _frontier_evidence
from t0093_fidelity_study import engineering_diagnostic
from t0093_frontier import _build_model
from t0093_policy import QUALIFIED_ARM, QUALIFIED_SPEC
from t0093_stored_oracle import run_cache_oracle, verify_policy


class LabelSemanticsTests(unittest.TestCase):
    def test_qualified_int8_does_not_qualify_fp8_capacity(self):
        matrix = {
            "qualified_arms": [QUALIFIED_ARM],
            "selection": {"arm": QUALIFIED_ARM, "label": "QUALIFIED"},
            "gate": {"status": "passed"},
        }
        diagnostic = engineering_diagnostic(matrix)
        self.assertEqual(diagnostic["label"], "UNQUALIFIED-FIDELITY")
        self.assertEqual(diagnostic["selected_arm"], "fp8g64")
        self.assertEqual(diagnostic["fidelity_selection"]["arm"],
                         QUALIFIED_ARM)
        self.assertIn("not a qualified", diagnostic["frontier_claim"])

    def test_capacity_arm_label_follows_its_own_qualification(self):
        matrix = {
            "qualified_arms": ["fp8g64", QUALIFIED_ARM],
            "selection": {"arm": "fp8g64", "label": "QUALIFIED"},
            "gate": {"status": "passed"},
        }
        diagnostic = engineering_diagnostic(matrix)
        self.assertEqual(diagnostic["label"], "QUALIFIED")

    def test_qualified_max_requires_a_policy_run(self):
        merged = {
            "fp8": {
                "dtype": "fp8",
                "rungs": [{
                    "rung": 1048576, "status": "passed", "dtype": "fp8",
                    "fidelity_arm": "fp8g64", "oracle_passed": True,
                }],
            }
        }
        evidence = _frontier_evidence(
            merged, {"fp8": 1048576}, [{"status": "completed"}], {},
            [QUALIFIED_ARM], frontier_diagnostic_arm="fp8g64")
        self.assertEqual(evidence["qualified_max"], 0)
        self.assertEqual(evidence["diagnostic_max"], 1048576)
        self.assertEqual(evidence["diagnostic_label"],
                         "UNQUALIFIED-FIDELITY")
        self.assertEqual(evidence["status"], "blocked")

        merged["int8"] = {
            "dtype": "int8",
            "rungs": [{
                "rung": 1048576, "status": "passed", "dtype": "int8",
                "fidelity_arm": QUALIFIED_ARM, "oracle_passed": True,
            }],
        }
        evidence = _frontier_evidence(
            merged, {"fp8": 1048576, "int8": 1048576},
            [{"status": "completed"}], {}, [QUALIFIED_ARM],
            frontier_diagnostic_arm="fp8g64")
        self.assertEqual(evidence["qualified_max"], 1048576)
        self.assertEqual(evidence["oracle_validated_max"], 1048576)
        self.assertEqual(evidence["status"], "passed")


class StoredOracleTests(unittest.TestCase):
    def test_full_prefix_oracle_matches_runtime_mixed_policy(self):
        codebook = E4M3Codebook("cpu")
        torch.manual_seed(31)
        length, heads, dim = 37, 2, 64
        k = torch.randn(length, heads, dim)
        v = torch.randn(length, heads, dim)
        cache = PackedKVCache(
            object(), "int8", kv_heads=heads, head_dim=dim, device="cpu",
            page_size=8, capacity=length, codebook=codebook, group_size=64,
            scale_dtype="float16", k_dtype="int8", v_dtype="bf16",
            implicit_positions=True)
        cache.append(k, v, torch.arange(length),
                     torch.zeros(length, dtype=torch.long))
        torch.manual_seed(32)
        q = torch.randn(length, 6, dim)
        positions = torch.arange(length)
        documents = torch.zeros(length, dtype=torch.long)
        valid = torch.ones(length, dtype=torch.bool)
        runtime = tiled_gqa_attention(
            q, cache, positions, documents, valid,
            query_indices=positions, query_tile=8, key_tile=8)
        result = run_cache_oracle(
            cache, q.numpy(), positions.numpy(), positions.numpy(),
            documents.numpy(), runtime.numpy())
        self.assertTrue(result["passed"], result)
        self.assertLess(result["attention"]["normalized_rmse"], 1e-6)
        self.assertTrue(result["exact_prefix_key_counts"])
        self.assertEqual(result["keys_used"],
                         list(range(1, length + 1)))
        self.assertEqual(result["keys_scanned"], length)

    def test_verify_policy_and_slab_accounting(self):
        model, _, _, _ = _build_model("cpu", model_seed=42)
        runner = LongContextRunner(
            model, dtype="int8", page_size=8, query_tile=8, key_tile=8,
            device="cpu", capacity=16, group_size=64,
            scale_dtype="float16", k_dtype="int8", v_dtype="int8",
            layer_kv_dtypes={"P/0/0": ["int8", "bf16"],
                             "P/0/1": ["int8", "bf16"]},
            implicit_positions=True, arena_pages=4)
        check = verify_policy(runner, QUALIFIED_SPEC)
        self.assertTrue(check["all_passed"], check["mismatches"])
        self.assertEqual(check["caches"]["P/0/0"]["v_dtype"], "bf16")
        self.assertEqual(check["caches"]["C/1/3"]["v_dtype"], "int8")
        cache = runner.caches[("P", 0, 0)]
        torch.manual_seed(33)
        k = torch.randn(8, 2, 64)
        v = torch.randn(8, 2, 64)
        cache.append(k, v, torch.arange(8), torch.zeros(8, dtype=torch.long))
        self.assertEqual(cache.inventory()["slab_slack_bytes"],
                         cache.slab_slack_bytes())
        self.assertGreater(cache.memory_bytes(), cache.logical_bytes())


if __name__ == "__main__":
    unittest.main()
