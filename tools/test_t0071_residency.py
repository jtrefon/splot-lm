"""T0071 trace/replay tests. In-process synthetic fixtures only; no torch/GPU."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from t0071_residency import (MAX_FILE_BYTES, Header, OracleLimit, ReplayError,
                             ResidencyReplay, TraceError, TraceReader,
                             all_resident_comparator, optimal_transfers,
                             shuffled_events, transfer_model)


def inventory(*items):
    return [{"pool": pool, "expert": expert, "bytes": size}
            for pool, expert, size in items]


def event(seq, request, pool=0, depth=1, phase="decode",
          rows=((0,),), tokens=None):
    return {"seq": seq, "request": request, "phase": phase, "pool": pool,
            "depth": depth, "assignments": [list(row) for row in rows],
            "logical_tokens": len(rows) if tokens is None else tokens}


def write_trace(root, events, *, items=None, shared=0, non_expert=0,
                expected=None, header_extra=None, event_lines=None):
    path = Path(root) / "trace.jsonl"
    header = {
        "schema": "splot.expert-residency.v1",
        "checkpoint_sha256": "a" * 64,
        "config_sha256": "b" * 64,
        "manifest_sha256": "c" * 64,
        "synthetic": True,
        "expert_inventory": items or inventory((0, 0, 100), (0, 1, 100),
                                               (0, 2, 100)),
        "shared_bytes": shared,
        "non_expert_bytes": non_expert,
        "workload_id": "synthetic-t0071",
        "expected_event_count": expected if expected is not None else len(events),
    }
    if header_extra:
        header.update(header_extra)
    lines = [json.dumps(header, sort_keys=True)]
    if event_lines is not None:
        lines.extend(event_lines)
    else:
        lines.extend(json.dumps(item, sort_keys=True) for item in events)
    path.write_text("\n".join(lines) + "\n")
    return path


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t0071-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_valid_header_events_and_identity(self):
        events = [event(0, 0, rows=((0, 1), (1,))),
                  event(1, 0, depth=2, rows=((0,),))]
        path = write_trace(self.tmp, events, shared=50, non_expert=25)
        reader = TraceReader(path)
        header, read = reader.read_all()
        self.assertEqual(len(read), 2)
        self.assertEqual(header.all_expert_bytes, 300)
        self.assertEqual(header.total_weight_bytes, 375)
        self.assertEqual(header.trace_sha256, reader.header.trace_sha256)
        self.assertEqual(len(header.trace_sha256), 64)

    def test_malformed_trace_rejected(self):
        events = [event(0, 0)]
        cases = [
            (write_trace(self.tmp, events, expected=2), "count"),
            (write_trace(self.tmp, [event(1, 0)], expected=1), "sequence"),
            (write_trace(self.tmp, [event(0, 0, rows=((0, 0),))]), "duplicate"),
            (write_trace(self.tmp, [event(0, 0, rows=((9,),))]), "inventory"),
            (write_trace(self.tmp, [event(0, 0, tokens=2)]), "length"),
        ]
        for path, name in cases:
            with self.subTest(name=name):
                with self.assertRaises(TraceError):
                    TraceReader(path).read_all()
        path = write_trace(self.tmp, events)
        path.write_text(path.read_text().replace('"expected_event_count": 1',
                                                  '"expected_event_count": 1, "unknown": 0'))
        with self.assertRaises(TraceError):
            TraceReader(path).read_all()
        path = write_trace(self.tmp, events)
        lines = path.read_text().splitlines()
        lines[1] = '{"seq":0,"seq":0,"request":0,"phase":"decode","pool":0,"depth":1,"assignments":[[0]],"logical_tokens":1}'
        path.write_text("\n".join(lines) + "\n")
        with self.assertRaises(TraceError):
            TraceReader(path).read_all()

    def test_wrong_identity_rejected(self):
        path = write_trace(self.tmp, [event(0, 0)])
        with self.assertRaises(TraceError):
            TraceReader(path, expected_identity={"checkpoint_sha256": "d" * 64,
                                                 "config_sha256": "b" * 64,
                                                 "manifest_sha256": "c" * 64})

    def test_file_and_event_caps(self):
        events = [event(0, 0), event(1, 1)]
        path = write_trace(self.tmp, events)
        with self.assertRaises(TraceError):
            TraceReader(path, max_file_bytes=10)
        with self.assertRaises(TraceError):
            TraceReader(path, max_events=1)

    def test_shared_and_non_expert_baseline_separate(self):
        path = write_trace(self.tmp, [event(0, 0)], shared=40, non_expert=10)
        header, _ = TraceReader(path).read_all()
        comparator = all_resident_comparator(header)
        self.assertEqual(comparator["resident_expert_bytes"], 300)
        self.assertEqual(comparator["shared_bytes"], 40)
        self.assertEqual(comparator["non_expert_bytes"], 10)
        self.assertEqual(comparator["total_weight_bytes"], 350)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t0071-replay-"))
        self.events = [
            event(0, 0, rows=((0, 1), (1,))),
            event(1, 0, depth=2, rows=((0, 1),)),
            event(2, 1, rows=((1, 2), (2,))),
            event(3, 1, depth=2, phase="bonus", rows=((0, 2),)),
        ]
        self.path = write_trace(self.tmp, self.events)
        self.header, self.read = TraceReader(self.path).read_all()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_hand_calculated_persistent_lru(self):
        result = ResidencyReplay(self.header, 200, policy="persistent").run(self.read)
        self.assertEqual(result.unique_requests, 8)
        self.assertEqual(result.unique_hits, 4)
        self.assertEqual(result.unique_misses, 4)
        self.assertEqual(result.assignment_requests, 10)
        self.assertEqual(result.assignment_hits, 5)
        self.assertEqual(result.assignment_misses, 5)
        self.assertEqual(result.transferred_bytes, 400)
        self.assertEqual(result.evictions, 2)
        self.assertEqual(result.peak_resident_bytes, 200)

    def test_reset_policy_is_cold_per_request(self):
        result = ResidencyReplay(self.header, 200, policy="reset").run(self.read)
        self.assertEqual(result.transferred_bytes, 500)
        self.assertEqual(result.evictions, 1)
        self.assertEqual(result.unique_requests, 8)

    def test_heterogeneous_sizes_and_budget_boundary(self):
        items = inventory((0, 0, 100), (0, 1, 100), (0, 2, 50))
        events = [event(0, 0, rows=((0, 2),)),
                  event(1, 1, rows=((1, 2),))]
        path = write_trace(self.tmp, events, items=items)
        header, read = TraceReader(path).read_all()
        result = ResidencyReplay(header, 150).run(read)
        self.assertEqual(result.transferred_bytes, 250)
        self.assertEqual(result.evictions, 1)
        self.assertEqual(result.peak_resident_bytes, 150)

    def test_infeasible_request_is_explicit(self):
        items = inventory((0, 0, 100), (0, 1, 100))
        path = write_trace(self.tmp, [event(0, 0, rows=((0, 1),))], items=items)
        header, read = TraceReader(path).read_all()
        with self.assertRaises(ReplayError):
            ResidencyReplay(header, 150).run(read)
        header, read = TraceReader(path).read_all()
        result = ResidencyReplay(header, 150, on_infeasible="stream").run(read)
        self.assertEqual(result.infeasible_calls, 1)

    def test_duplicate_assignment_is_charged_once(self):
        path = write_trace(self.tmp, [event(0, 0, rows=((0,), (0,)))])
        header, read = TraceReader(path).read_all()
        result = ResidencyReplay(header, 100).run(read)
        self.assertEqual(result.unique_requests, 1)
        self.assertEqual(result.assignment_requests, 2)
        self.assertEqual(result.transferred_bytes, 100)

    def test_per_dimension_aggregates(self):
        result = ResidencyReplay(self.header, 200).run(self.read)
        self.assertEqual(sum(item["events"] for item in result.per_phase.values()), 4)
        self.assertEqual(sum(item["unique_requests"] for item in result.per_pool.values()), 8)
        self.assertEqual(sum(item["unique_requests"] for item in result.per_depth.values()), 8)

    def test_transfer_model_requires_calibration(self):
        result = ResidencyReplay(self.header, 200).run(self.read)
        model = transfer_model(result, latency_s=0.001, bandwidth_bytes_per_s=1e9)
        self.assertGreater(model["serialized_estimate_s"], 0)
        with self.assertRaises(ReplayError):
            transfer_model(result, latency_s=-1, bandwidth_bytes_per_s=1)

    def test_shuffled_control_is_deterministic(self):
        first = shuffled_events(self.read, seed=7)
        second = shuffled_events(self.read, seed=7)
        self.assertEqual(first, second)
        self.assertEqual([e["seq"] for e in first], list(range(len(first))))


class OracleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="t0071-oracle-"))
        self.items = inventory((0, 0, 1), (0, 1, 1), (0, 2, 1))
        self.events = [event(0, 0, rows=((0,),)),
                       event(1, 1, rows=((1,),)),
                       event(2, 2, rows=((0, 1),)),
                       event(3, 3, rows=((2,),))]
        self.path = write_trace(self.tmp, self.events, items=self.items)
        self.header, self.read = TraceReader(self.path).read_all()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_oracle_bounded_and_replay_not_below(self):
        oracle = optimal_transfers(self.read, self.header, 2)
        replay = ResidencyReplay(self.header, 2).run(self.read)
        self.assertEqual(oracle["optimal_transferred_bytes"], 3)
        self.assertGreaterEqual(replay.transferred_bytes,
                                oracle["optimal_transferred_bytes"])
        self.assertLessEqual(oracle["states"], 200000)

    def test_oracle_state_cap_fails_closed(self):
        with self.assertRaises(OracleLimit):
            optimal_transfers(self.read, self.header, 2, max_states=1)


if __name__ == "__main__":
    unittest.main()
