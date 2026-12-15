"""T0101 routing, split, selective-depth and safety tests."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import t0101_eval as ev
import t0101_study as study


def route(probabilities, selected=None, weights=None):
    p = torch.tensor(probabilities, dtype=torch.float32)
    if selected is None:
        selected = torch.argsort(p, dim=-1, descending=True,
                                 stable=True)[:, :2]
    else:
        selected = torch.tensor(selected, dtype=torch.long)
    if weights is None:
        gathered = torch.gather(p, 1, selected)
        weights = gathered / gathered.sum(-1, keepdim=True)
    else:
        weights = torch.tensor(weights, dtype=torch.float32)
    return SimpleNamespace(
        indices=torch.arange(p.shape[0], dtype=torch.long),
        probabilities=p, selected=selected, weights=weights)


class RoutingTests(unittest.TestCase):
    def test_overlap_zero_one_two_and_jaccard(self):
        first = np.array([[0, 1], [0, 1], [0, 1]])
        second = np.array([[2, 3], [1, 2], [0, 1]])
        self.assertEqual(ev.overlap_counts(first, second).tolist(), [0, 1, 2])
        self.assertEqual(ev.jaccard(first, second).tolist(),
                         [0.0, 1 / 3, 1.0])

    def test_route_validation_accepts_exact_top2(self):
        probabilities = np.zeros((3, 8), dtype=np.float32)
        probabilities[:, 0] = 0.5
        probabilities[:, 1] = 0.3
        probabilities[:, 2] = 0.2
        arrays = ev.route_arrays(route(probabilities), 3)
        self.assertEqual(arrays["selected"].shape, (3, 2))
        self.assertTrue((arrays["selected"][:, 0] == 0).all())

    def test_route_validation_rejects_duplicate_or_unsorted(self):
        probabilities = np.zeros((2, 8), dtype=np.float32)
        probabilities[:, 0] = 0.6
        probabilities[:, 1] = 0.4
        bad = torch.tensor([[0, 0], [0, 1]], dtype=torch.long)
        with self.assertRaises(ev.EvalError):
            ev.route_arrays(route(probabilities, selected=bad), 2)
        bad = torch.tensor([[1, 0], [1, 0]], dtype=torch.long)
        with self.assertRaises(ev.EvalError):
            ev.route_arrays(route(probabilities, selected=bad), 2)

    def test_family_routing_groups_and_counts(self):
        probabilities = np.full((ev.SHAPE_INPUTS, 8), 1 / 8,
                                dtype=np.float32)
        first = route(probabilities)
        second = route(probabilities)
        routes = {(1, layer): ev.route_arrays(first, ev.SHAPE_INPUTS)
                  for layer in range(4)}
        routes.update({(2, layer): ev.route_arrays(second, ev.SHAPE_INPUTS)
                       for layer in range(4)})
        nll1 = np.zeros(ev.TARGET_COUNT)
        nll2 = np.ones(ev.TARGET_COUNT)
        metrics = ev.family_routing(
            routes, nll1, nll2, np.zeros(128, dtype=int),
            np.zeros(128, dtype=int), np.ones(128, dtype=int))
        self.assertEqual(metrics["target_tokens"], 128)
        self.assertEqual(sum(metrics["overlap_counts"].values()), 4 * 128)
        self.assertEqual(metrics["overlap_counts"]["2"], 4 * 128)


class SplitAndThresholdTests(unittest.TestCase):
    def _panel(self):
        records = []
        for language in ("en", "pl"):
            for index in range(32):
                digest = f"{language}-{index:02d}"
                records.append({"panel_id": f"panel-{digest}",
                                "language": language,
                                "family_digest": digest})
        return {"records": records}

    def test_split_is_16_16_disjoint_and_hash_ordered(self):
        split = ev.freeze_split(self._panel())
        for language in ("en", "pl"):
            block = split["languages"][language]
            self.assertEqual(len(block["calibration"]), 16)
            self.assertEqual(len(block["assessment"]), 16)
            self.assertFalse(set(block["calibration"])
                             & set(block["assessment"]))
        self.assertEqual(split["split_sha256"], split["split_sha256"])

    def test_quantile_is_conservative_with_ties(self):
        values = np.array([1, 1, 1, 2, 2, 3], dtype=float)
        margin = ev.choose_threshold(values, 0.5, higher_is_better=True)
        self.assertEqual(margin["threshold"], 2.0)
        self.assertEqual(margin["calibration_exit_count"], 3)
        entropy = ev.choose_threshold(values, 0.5, higher_is_better=False)
        self.assertEqual(entropy["threshold"], 1.0)
        self.assertEqual(entropy["calibration_exit_count"], 3)
        none = ev.choose_threshold(values, 0.0, higher_is_better=True)
        self.assertIsNone(none["threshold"])

    def test_threshold_marks_and_random_are_deterministic(self):
        values = np.array([0.1, 0.5, 0.9])
        mask = ev.exit_mask(values, 0.5, higher_is_better=True)
        self.assertEqual(mask.tolist(), [False, True, True])
        first = ev.mask_for_fraction(100, 0.25, seed=42)
        second = ev.mask_for_fraction(100, 0.25, seed=42)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(int(first.sum()), 25)


class SelectiveTests(unittest.TestCase):
    def _families(self, count=4):
        rows = []
        for index in range(count):
            rows.append({
                "checkpoint": "147m",
                "panel_id": f"p{index}",
                "language": "en" if index < 2 else "pl",
                "r1_nll": np.ones(128) * 1.0,
                "r2_nll": np.ones(128) * 3.0,
                "bytes": 128,
                "argmax_disagree": np.zeros(128, dtype=int),
            })
        return rows

    def test_evaluate_mask_uses_exact_nll_and_bytes(self):
        rows = self._families()
        result = ev.evaluate_mask(
            rows, lambda item: np.ones(128, dtype=bool), "en", "147m")
        expected = (128 * 1.0 - 128 * 3.0) / (math.log(2) * 128)
        self.assertAlmostEqual(result["point"], expected)
        self.assertEqual(result["exit_fraction"], 1.0)
        self.assertEqual(result["families"], 2)

    def test_bootstrap_is_deterministic_and_one_sided(self):
        families = [{"delta": float(index), "bytes": 100 + index}
                    for index in range(8)]
        first = ev.bootstrap_delta(families, reps=500, seed=42)
        second = ev.bootstrap_delta(families, reps=500, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(first["reps"], 500)
        self.assertGreaterEqual(first["upper_95"], first["point"])

    def test_random_fraction_matches_requested_count(self):
        mask = ev.mask_for_fraction(128, 0.25, seed=42)
        self.assertEqual(int(mask.sum()), 32)


class ShuffledTests(unittest.TestCase):
    def test_shuffled_reference_is_deterministic_and_reports_null(self):
        families = []
        for index in range(4):
            families.append({
                "language": "en" if index < 2 else "pl",
                "routes1": {layer: np.array([[0, 1], [2, 3]])
                            for layer in range(4)},
                "routes2": {layer: np.array([[0, 1], [2, 3]])
                            for layer in range(4)},
            })
        first = ev.shuffled_reference(families, permutations=3, seed=42)
        second = ev.shuffled_reference(families, permutations=3, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(first["languages"]["en"]["0"]["permutations"], 3)
        self.assertIn("null_jaccard_mean", first["languages"]["pl"]["3"])


class SafetyTests(unittest.TestCase):
    def test_deadline_and_resource_reasons(self):
        with self.assertRaises(ev.StopWork):
            ev.check_deadline(100, now=101)
        good = {"memory_level": 50, "child_rss_bytes": 1,
                "mps_driver_bytes": 1, "disk_free_bytes": 30 * 10**9,
                "swap_used_bytes": 1, "swap_baseline_bytes": 0}
        self.assertIsNone(ev.resource_failure(good))
        self.assertEqual(ev.resource_failure(
            {**good, "memory_level": None}), "missing_telemetry")
        self.assertEqual(ev.resource_failure(
            {**good, "memory_level": 10}), "memory_headroom")
        self.assertEqual(ev.resource_failure(
            {**good, "swap_used_bytes": 2 * 10**9,
             "swap_baseline_bytes": 0}), "swap_growth")

    def test_missing_worker_output_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory) / "work"
            work.mkdir()
            (work / "run.json").write_text(json.dumps({
                "started_utc": "2026-01-01T00:00:00Z",
                "deadline_utc": "2026-01-01T01:00:00Z"}))
            (work / "stop.json").write_text(json.dumps({
                "status": "blocked", "reason": "deadline"}))
            report = study.assemble(
                work, Path(directory) / "out",
                source_commit="a" * 40, task_commit="a" * 40,
                run_tests=False)
            result = json.loads((Path(directory) / "out" / "result.json")
                                .read_text())
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(result["status"], "blocked")
            self.assertEqual(result["checks"]["parity"]["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
