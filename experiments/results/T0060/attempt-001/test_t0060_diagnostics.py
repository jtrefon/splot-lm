"""Known-route fixtures for T0060 load-preserving controls."""
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TOOLS))

import torch

import t0060_diagnostics as diag
from splot.moe import SparseFFN


def block(block_id, group):
    documents = [
        {"segment_id": f"{group}-a", "ordinal": 0, "count": 2},
        {"segment_id": f"{group}-b", "ordinal": 1, "count": 2},
    ]
    return {
        "block_id": block_id, "group_id": group,
        "documents": documents,
        "input_ids": list(range(8)) + [0] * 504,
        "document_ids": [0] * 4 + [1] * 4 + [-1] * 504,
        "position_ids": list(range(8)) + [0] * 504,
        "valid": [True] * 8 + [False] * 504,
        "control_mask": [False] * 8 + [True] * 504,
        "token_byte_lengths": [1] * 8 + [0] * 504,
        "token_byte_offsets": list(range(8)) + [-1] * 504,
        "labels": {1: [-100] * 512},
        "content_tokens": 4, "valid_tokens": 8,
    }


META = {}
for group in ("group:1", "group:2"):
    for suffix in ("a", "b"):
        META[f"{group}-{suffix}"] = {
            "doc_id": f"{group}-{suffix}", "source_id": "fixture",
            "group_id": f"{group}-source", "domain": "systems",
            "language": "en",
        }


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(7)
        self.moe = SparseFFN(8, 16, experts=4, topk=2)


class LoadPreservingTests(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.blocks = [block(0, "group:1"), block(1, "group:2")]
        self.x = torch.randn(2, 512, 8, generator=torch.Generator().manual_seed(3))
        self.valid = torch.zeros(2, 512, dtype=torch.bool)
        self.valid[:, :8] = True

    def test_identity_is_exact_and_parameters_unchanged(self):
        before = {name: value.clone() for name, value in
                  self.model.state_dict().items()}
        with torch.no_grad():
            expected, expected_route = self.model.moe(self.x, self.valid)
            with diag.LoadPreserving(self.model, -1) as hook:
                hook.meta = META
                hook.set_batch(self.blocks)
                actual, actual_route = self.model.moe(self.x, self.valid)
        self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(torch.equal(expected_route.selected, actual_route.selected))
        self.assertTrue(torch.equal(expected_route.probabilities,
                                    actual_route.probabilities))
        self.assertTrue(torch.equal(expected_route.weights, actual_route.weights))
        self.assertEqual(hook.stats["tokens"], 16)
        self.assertEqual(hook.stats["assignments"], 32)
        self.assertTrue(hook.stats["counts_equal"])
        self.assertTrue(hook.stats["topk_multiset_equal"])
        self.assertTrue(hook.stats["weights_moved_exactly"])
        self.assertTrue(hook.stats["weights_normalized"])
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))

    def test_group_permutation_preserves_load_and_is_deterministic(self):
        with torch.no_grad():
            base, _ = self.model.moe(self.x, self.valid)
            with diag.LoadPreserving(self.model, 0, stratum="group") as hook:
                hook.meta = META
                hook.set_batch(self.blocks)
                first, first_route = self.model.moe(self.x, self.valid)
            with diag.LoadPreserving(self.model, 0, stratum="group") as hook2:
                hook2.meta = META
                hook2.set_batch(self.blocks)
                second, second_route = self.model.moe(self.x, self.valid)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first_route.selected, second_route.selected))
        self.assertEqual(hook.stats["tokens"], 16)
        self.assertEqual(hook.stats["assignments"], 32)
        self.assertEqual(hook.stats["strata"], 2)
        self.assertEqual(hook.stats["permuted_strata"], 2)
        self.assertEqual(hook.stats["tokens_permuted"], 16)
        self.assertTrue(hook.stats["counts_equal"])
        self.assertTrue(hook.stats["topk_multiset_equal"])
        self.assertTrue(hook.stats["weights_moved_exactly"])
        self.assertFalse(torch.equal(base, first))

    def test_position_stratified_reports_singletons(self):
        with torch.no_grad():
            with diag.LoadPreserving(self.model, 0,
                                     stratum="group_position") as hook:
                hook.meta = META
                hook.set_batch(self.blocks)
                self.model.moe(self.x, self.valid)
        self.assertEqual(hook.stats["strata"], 16)
        self.assertEqual(hook.stats["tokens_permuted"] + hook.stats["tokens_singleton"],
                         hook.stats["tokens"])
        self.assertTrue(hook.stats["counts_equal"])
        self.assertTrue(hook.stats["topk_multiset_equal"])


if __name__ == "__main__":
    unittest.main()
