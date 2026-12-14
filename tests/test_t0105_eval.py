"""T0105 trace, route, snapshot and candidate tests."""
import unittest

import numpy as np
import torch

import t0105_eval as ev


class T0105Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ev.t2.tiny_model(42)
        cls.prompt = [ev.BOS] + [(index % 61) + 2 for index in range(7)]

    def test_routed_trace_and_candidate(self):
        from splot.fast_decode import DeviceRunner
        runner = ev.RoutedRunner(DeviceRunner(
            self.model, loops=2, readouts=(2,), offset2_depths=(2,)))
        trace = ev.traced_stable(runner, self.prompt, 8)
        self.assertEqual(len(trace["tokens"]), 8)
        self.assertTrue(trace["calls"])
        for call in trace["calls"]:
            self.assertFalse(call["metadata_errors"], call["metadata_errors"])
            self.assertEqual(call["route_ordered_mismatch"], 0)
            self.assertEqual(call["route_top1_mismatch"], 0)
        self.assertGreaterEqual(trace["snapshot_bytes"], 0)
        self.assertEqual(trace["snapshot_alias_failures"], 0)

    def test_candidate_matches_untouched_d2(self):
        from splot.fast_decode import DeviceRunner, decode_d2_anchored
        untouched = decode_d2_anchored(DeviceRunner(
            self.model, loops=2, readouts=(2,), offset2_depths=(2,)),
            self.prompt, 8)
        stable = ev.traced_stable(ev.RoutedRunner(DeviceRunner(
            self.model, loops=2, readouts=(2,), offset2_depths=(2,))),
            self.prompt, 8)
        self.assertEqual(tuple(untouched.tokens), tuple(stable["tokens"]))

    def test_candidate_fixtures(self):
        eos_prompt = ev.t4.find_eos_prompt(self.model)
        self.assertIsNotNone(eos_prompt)
        fixtures = ev.candidate_fixtures(
            self.model, self.prompt, self.model, eos_prompt)
        self.assertTrue(fixtures["all_pass"])

    def test_oracle_small(self):
        gold = [(index % 57) + 3 for index in range(32)]
        report = ev.oracle_cell(self.model, self.prompt, gold, 1e18)
        self.assertTrue(report["token_exact"])
        self.assertTrue(report["stable_d0038_pass"])
        self.assertEqual(report["stable_snapshot_alias_failures"], 0)
        self.assertEqual(report["route_mismatch_stable"], 0)

    def test_partition_replay(self):
        from splot.fast_decode import DeviceRunner
        runner = ev.RoutedRunner(DeviceRunner(
            self.model, loops=2, readouts=(2,), offset2_depths=(2,)))
        trace = ev.traced_d2(runner, self.prompt, 8)
        replay = ev.replay_partition_states(
            self.model, self.prompt, trace["calls"])
        self.assertIn(trace["state"].length, replay)


if __name__ == "__main__":
    unittest.main()
