"""T0089 analysis and resource-accounting unit tests."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import t0089_analysis as analysis
import t0089_common as common


class AnalysisTests(unittest.TestCase):
    def test_pooled_and_raw_group_units(self):
        doc = {
            "g1": {
                "content": {"nll_sum_nats": 10.0, "bytes": 20, "count": 4,
                            "nats_per_byte": 0.5,
                            "bits_per_byte": 0.5 / math.log(2.0),
                            "accuracy": 0.5},
                "eos": {"nll_sum_nats": 1.0, "bytes": 0, "count": 1,
                        "nats_per_byte": None, "bits_per_byte": None,
                        "accuracy": 1.0},
            },
            "g2": {
                "content": {"nll_sum_nats": 30.0, "bytes": 20, "count": 4,
                            "nats_per_byte": 1.5,
                            "bits_per_byte": 1.5 / math.log(2.0),
                            "accuracy": 0.5},
                "eos": {"nll_sum_nats": 3.0, "bytes": 0, "count": 1,
                        "nats_per_byte": None, "bits_per_byte": None,
                        "accuracy": 1.0},
            },
        }
        pooled = analysis.pooled(doc)
        self.assertEqual(pooled["bytes"], 40)
        self.assertAlmostEqual(pooled["nats_per_byte"], 1.0)
        self.assertAlmostEqual(pooled["bits_per_byte"], 1.0 / math.log(2.0))
        raw = analysis.raw_groups(doc)
        self.assertEqual(len(raw), 2)
        self.assertEqual(raw[0]["content"]["nll_sum"], 10.0)
        self.assertEqual(raw[0]["eos"]["count"], 1)

    def test_resource_attribution_marks_discarded_p(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            eval_root = root / "eval"
            eval_root.mkdir()
            (eval_root / "full-eval-summary.json").write_text(json.dumps({
                "scored_blocks": 1,
                "checkpoints": {"P-12000000": {
                    "master": {"seconds": 1.0, "peak_allocated_bytes": 10,
                               "peak_reserved_bytes": 20},
                    "deployed": {"seconds": 2.0, "peak_allocated_bytes": 11,
                                 "peak_reserved_bytes": 21},
                }},
            }))
            rows = [
                {"event": "launch", "pid": 1, "pgid": 1,
                 "limits": {"deadline_s": 3600}},
                {"event": "stop", "elapsed_s": 3600.0,
                 "reason": "deadline", "exit_code": -15, "status": "terminated",
                 "samples": 1, "max_owned_gpu_bytes": 100,
                 "max_owned_rss_bytes": 1000},
                {"event": "launch", "pid": 2, "pgid": 2,
                 "limits": {"deadline_s": 3600}},
                {"event": "stop", "elapsed_s": 120.0,
                 "reason": "exit_0", "exit_code": 0, "status": "completed",
                 "samples": 1, "max_owned_gpu_bytes": 150,
                 "max_owned_rss_bytes": 1500},
                {"event": "launch", "pid": 3, "pgid": 3,
                 "limits": {"deadline_s": 3600}},
                {"event": "stop", "elapsed_s": 3600.0,
                 "reason": "deadline", "exit_code": -15, "status": "terminated",
                 "samples": 1, "max_owned_gpu_bytes": 180,
                 "max_owned_rss_bytes": 1800},
                {"event": "launch", "pid": 4, "pgid": 4,
                 "limits": {"deadline_s": 3600}},
                {"event": "stop", "elapsed_s": 120.0,
                 "reason": "exit_0", "exit_code": 0, "status": "completed",
                 "samples": 1, "max_owned_gpu_bytes": 200,
                 "max_owned_rss_bytes": 2000},
            ]
            for arm in ("P", "F", "L"):
                with (root / f"{arm}.supervisor.jsonl").open("w") as handle:
                    for row in rows:
                        handle.write(json.dumps(row) + "\n")
                (root / "arms" / arm).mkdir(parents=True)
                (root / "arms" / arm / "run.json").write_text(json.dumps({
                    "wall_seconds": 120.0,
                    "peak_allocated_bytes": 5,
                    "peak_reserved_bytes": 6,
                }))
            attempt1 = root / "attempt1"
            attempt1.mkdir()
            result = analysis.resource_accounting(root, eval_root, attempt1)
            p = result["arms"]["P"]
            self.assertEqual(len(p["discarded_segments"]), 2)
            self.assertEqual(len(p["final_segments"]), 2)
            self.assertEqual(p["full_arm_wall_lower_bound_s"], 3720.0)
            self.assertEqual(p["training_peak_owned_gpu_bytes"], 200)
            self.assertEqual(p["watchdog_seconds"], 3600)
            self.assertEqual(result["evaluation"]["P-12000000"]["blocks"], 1)


if __name__ == "__main__":
    unittest.main()
