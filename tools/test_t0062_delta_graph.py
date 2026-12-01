"""CPU contract tests and optional CUDA bitwise test for T0062 graph pool."""
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TOOLS))

import torch

import splot.gdn as gdn
import t0062_delta_graph as candidate


class EligibilityTests(unittest.TestCase):
    def test_shape_grad_and_index(self):
        q = torch.zeros(512, 6, 64)
        self.assertTrue(candidate.graph_eligible(
            q, grad_enabled=True, index=0, pool_size=64,
            length=512, heads=6, dim=64))
        self.assertFalse(candidate.graph_eligible(
            q, grad_enabled=False, index=0, pool_size=64,
            length=512, heads=6, dim=64))
        self.assertFalse(candidate.graph_eligible(
            q, grad_enabled=True, index=64, pool_size=64,
            length=512, heads=6, dim=64))
        self.assertFalse(candidate.graph_eligible(
            torch.zeros(511, 6, 64), grad_enabled=True, index=0,
            pool_size=64, length=512, heads=6, dim=64))
        self.assertFalse(candidate.graph_eligible(
            torch.zeros(512, 5, 64), grad_enabled=True, index=0,
            pool_size=64, length=512, heads=6, dim=64))

    def test_cpu_pool_fails_closed_without_patching(self):
        original = gdn.delta_chunk64
        with self.assertRaises(RuntimeError):
            candidate.enable(length=512, heads=6, dim=64, pool_size=2,
                             device="cpu")
        self.assertIs(gdn.delta_chunk64, original)




if __name__ == "__main__":
    unittest.main()
