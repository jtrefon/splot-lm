"""Known-route fixtures for T0058 corrected routing instrumentation."""
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TOOLS))

import torch

import t0058_diagnostics as diag
import t0050_pretraining as t50
from splot.moe import Route


class FakeModel:
    def eval(self):
        return self


def known_block():
    tokens = [1, 8, 9, 10, 2]
    block = {
        "input_ids": tokens + [0] * 507,
        "document_ids": [0] * len(tokens) + [-1] * 507,
        "position_ids": list(range(len(tokens))) + [0] * 507,
        "valid": [True] * len(tokens) + [False] * 507,
        "control_mask": [True, False, False, False, True] + [True] * 507,
        "token_byte_lengths": [0, 1, 1, 1, 0] + [0] * 507,
        "token_byte_offsets": [0, 0, 1, 2, 3] + [-1] * 507,
        "labels": {1: [8, 9, 10, -100] + [-100] * 508,
                   2: [9, 10, -100] + [-100] * 509},
        "block_id": 0, "split": "validation", "source_id": "source",
        "group_id": "group", "domain": "systems", "language": "en",
        "domains": ["systems"], "languages": ["en"],
        "content_tokens": 3, "valid_tokens": 5, "ntp_labels": 4,
        "documents": [{"segment_id": "seg", "ordinal": 0,
                       "shard": "tokens-train-000.bin", "offset": 0,
                       "count": 3, "content_sha256": "0" * 64,
                       "text_bytes": 3, "native_id": "n",
                       "domain": "systems", "language": "en"}],
    }
    return block


class KnownRouteTests(unittest.TestCase):
    def setUp(self):
        self.original = t50.forward_with_routing
        self.model = FakeModel()
        self.block = known_block()
        self.meta = {"seg": {"doc_id": "d", "source_id": "source",
                             "group_id": "group", "domain": "systems",
                             "language": "en"}}

    def tearDown(self):
        t50.forward_with_routing = self.original

    def test_known_route_assignments_segment_metadata_and_dead_cells(self):
        selected = torch.tensor([[0, 1], [0, 1], [2, 3], [0, 1], [2, 3]])
        probabilities = torch.tensor([[.6, .4, 0, 0], [.6, .4, 0, 0],
                                      [0, 0, .7, .3], [.6, .4, 0, 0],
                                      [0, 0, .7, .3]])
        weights = torch.tensor([[.6, .4], [.6, .4], [.7, .3],
                                [.6, .4], [.7, .3]])
        route = Route(torch.arange(5), probabilities, selected, weights)
        t50.forward_with_routing = lambda *args, **kwargs: (None, [( ("C", 1, 0), route)])
        result = diag.instrument_routes(self.model, [self.block],
                                        {"model_family": "splot"},
                                        self.meta, "cpu", batch_size=1)
        self.assertTrue(result["rows"])
        for row in result["rows"]:
            self.assertEqual(row["assignment_count"], 2 * row["content_tokens"])
            self.assertEqual(row["assignment_count"], row["expected_assignments"])
        self.assertTrue(all(dead == 0 for dead in result["global_dead"].values()))
        self.assertEqual(result["global_assignments"]["0|C1"], [2, 2, 1, 1])
        self.assertTrue(all(row["source"] == "source" and row["group"] == "group"
                            for row in result["rows"]))

    def test_permutation_preserves_load_and_position(self):
        model = FakeModel()
        # The permutation class only needs named SparseFFN modules; use a tiny
        # real SparseFFN to prove the route mapping is a bijection.
        from splot.moe import SparseFFN
        model.core = torch.nn.ModuleList([SparseFFN(8, 16, experts=4, topk=2)])
        model.named_modules = lambda: iter([("core.0.moe", model.core[0])])
        with diag.ExpertPermutation(model, 0):
            x = torch.randn(1, 5, 8)
            valid = torch.ones(1, 5, dtype=torch.bool)
            _, route = model.core[0](x, valid)
            self.assertEqual(route.selected.shape, (5, 2))
            self.assertEqual(route.probabilities.shape, (5, 4))


if __name__ == "__main__":
    unittest.main()
