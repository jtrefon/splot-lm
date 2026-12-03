"""T0087 packing helpers and adversarial family/duplicate fixture tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0087_pack as pack
from corpus_bridge_v4 import _normalized_hash, _simhash64


class PackTests(unittest.TestCase):
    def test_transitive_cross_split_chain_is_quarantined(self):
        edges = [
            ("key:a", "train-1", "train"),
            ("key:b", "train-1", "train"),
            ("key:b", "val-1", "validation"),
            ("key:c", "val-1", "validation"),
            ("key:d", "train-2", "train"),
            ("key:e", "val-2", "validation"),
        ]
        quarantined, components = pack.resolve_family_components(edges)
        self.assertEqual(components, 3)
        self.assertIn("train-1", quarantined)
        self.assertIn("val-1", quarantined)
        self.assertNotIn("train-2", quarantined)
        self.assertNotIn("val-2", quarantined)

    def test_clean_family_components_are_not_quarantined(self):
        edges = [
            ("author:1", "train-1", "train"),
            ("work:1", "train-1", "train"),
            ("author:2", "val-1", "validation"),
            ("work:2", "val-1", "validation"),
        ]
        quarantined, components = pack.resolve_family_components(edges)
        self.assertEqual(quarantined, [])
        self.assertEqual(components, 2)

    def test_normalized_and_near_duplicate_fixtures(self):
        text = "The quick brown fox jumps over the lazy dog. " * 20
        self.assertEqual(_normalized_hash(text),
                         _normalized_hash(text.upper()))
        near = text + " One extra sentence."
        far = "Completely different mathematics and stars. " * 20
        left = _simhash64(text)
        self.assertLess((left ^ _simhash64(near)).bit_count(),
                        (left ^ _simhash64(far)).bit_count())


if __name__ == "__main__":
    unittest.main()
