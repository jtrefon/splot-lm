"""CPU checks for T0072 trace contract and atomic residency replay."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import t0072_profile as profile


INVENTORY = [{"pool": 0, "expert": e, "bytes": 10} for e in range(8)]


def event(seq, request, phase, assignments, pool=0, depth=1):
    return {"seq": seq, "request": request, "phase": phase, "pool": pool,
            "depth": depth, "assignments": assignments,
            "logical_tokens": len(assignments)}


class ReplayTests(unittest.TestCase):
    def test_atomic_pair_hits_misses_and_evictions(self):
        events = [event(0, 0, "decode", [[0, 1]]),
                  event(1, 0, "decode", [[0, 1]]),
                  event(2, 0, "decode", [[2, 3]])]
        two = profile.replay(events, INVENTORY, 2, "persistent", "decode")
        self.assertEqual((two["hits"], two["misses"]), (2, 4))
        self.assertEqual(two["cold_misses"], 4)
        self.assertEqual(two["warm_misses"], 0)
        self.assertEqual(two["evictions"], 2)
        self.assertEqual(two["peak_resident_bytes"], 20)
        four = profile.replay(events, INVENTORY, 4, "persistent", "decode")
        self.assertEqual((four["hits"], four["misses"]), (2, 4))
        self.assertEqual(four["evictions"], 0)

    def test_over_capacity_is_explicitly_streamed(self):
        events = [event(0, 0, "prefill", [[0, 1], [2, 3]]),
                  event(1, 0, "prefill", [[0, 1], [2, 3]])]
        result = profile.replay(events, INVENTORY, 2, "persistent", "all")
        self.assertEqual(result["blocked_over_capacity_calls"], 2)
        self.assertEqual(result["streamed_experts"], 8)
        self.assertEqual(result["misses"], 8)
        self.assertEqual(result["hits"], 0)

    def test_reset_policy_clears_at_prefill_only(self):
        events = [event(0, 0, "decode", [[0, 1]]),
                  event(1, 0, "prefill", [[0, 1]]),
                  event(2, 0, "decode", [[0, 1]])]
        reset = profile.replay(events, INVENTORY, 2, "reset", "all")
        self.assertEqual((reset["hits"], reset["misses"]), (2, 4))
        persistent = profile.replay(events, INVENTORY, 2, "persistent", "all")
        self.assertEqual((persistent["hits"], persistent["misses"]), (4, 2))

    def test_uniform_size_oracle(self):
        events = [event(0, 0, "decode", [[0, 1]]),
                  event(1, 0, "decode", [[2, 3]]),
                  event(2, 0, "decode", [[0, 1]])]
        result = profile.oracle(events, INVENTORY, 2)
        self.assertEqual((result["uniform_size_clairvoyant_hits"], result["misses"]), (0, 6))

    def test_contract_accepts_fixture_and_rejects_unknown_key(self):
        header = {"schema": "splot.expert-residency.v1",
                  "checkpoint_sha256": "0" * 64, "config_sha256": "1" * 64,
                  "manifest_sha256": "2" * 64, "synthetic": True,
                  "expert_inventory": INVENTORY, "shared_bytes": 10,
                  "router_bytes": 1, "non_expert_bytes": 100,
                  "workload_id": "fixture", "expected_event_count": 2}
        events = [event(0, 0, "prefill", [[0, 1], [1, 2]]),
                  event(1, 0, "decode", [[0, 1]])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text(json.dumps(header) + "\n" +
                            "".join(json.dumps(e) + "\n" for e in events))
            self.assertTrue(profile.validate(header, events, path)["passed"])
            bad = [dict(events[0], raw_text="forbidden"), events[1]]
            path.write_text(json.dumps(header) + "\n" +
                            "".join(json.dumps(e) + "\n" for e in bad))
            with self.assertRaises(ValueError):
                profile.validate(header, bad, path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
