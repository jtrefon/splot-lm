"""CPU checks for T0073 identity, configuration and matched-plan helpers."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0073_common as common


class T0073PreflightTests(unittest.TestCase):
    def test_duplicate_json_key_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "value.json"
            path.write_text('{"a": 1, "a": 2}')
            with self.assertRaises(ValueError):
                common.strict_load(path)

    def test_config_only_injection_differs(self):
        base = ROOT / "experiments/configs/T0060/config-S-seed42.json"
        i0 = common.derive_config(base, 43, "I0")
        i1 = common.derive_config(base, 43, "I1")
        self.assertEqual(i0["training"]["seed"], 43)
        self.assertEqual(i0["training"]["mode"], "A2")
        self.assertEqual(i0["training"]["depth_weight"], .25)
        self.assertEqual(i0["training"]["offset_weight"], .25)
        self.assertEqual(i0["training"]["balance_weight"], .01)
        self.assertEqual(i0["recurrence"]["injection"], "none")
        self.assertEqual(i1["recurrence"]["injection"], "convex")
        self.assertEqual(i1["recurrence"]["injection_strength"], .20)

        def diff(a, b, path=""):
            out = []
            if isinstance(a, dict) and isinstance(b, dict):
                self.assertEqual(set(a), set(b))
                for key in sorted(a):
                    out += diff(a[key], b[key], f"{path}.{key}" if path else key)
            elif a != b:
                out.append(path)
            return out

        self.assertEqual(set(diff(i0, i1)),
                         {"recurrence.injection",
                          "recurrence.injection_strength"})

    def test_plan_summary_counts_repeats(self):
        plan = [{"step": 0, "block_ids": [1, 2], "content": 10,
                 "content_after": 10},
                {"step": 1, "block_ids": [2, 3], "content": 10,
                 "content_after": 20}]
        summary = common.plan_summary(plan, 20)
        self.assertEqual(summary["unique_blocks"], 3)
        self.assertEqual(summary["repeated_blocks"], 1)
        self.assertEqual(summary["block_uses"], 4)

    def test_panel_pins_are_distinct(self):
        self.assertNotEqual(common.PANEL_RAW, common.PANEL_CANON)
        self.assertEqual(len(common.PANEL_RAW), 64)
        self.assertEqual(len(common.PANEL_CANON), 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
