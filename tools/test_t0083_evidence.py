"""T0083 evidence-auditor tests: hand oracles and adversarial fixtures."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from t0083_evidence import (AuditError, Caps, _bootstrap, _run_metrics,
                            audit_bundle, canonical_json, load_evidence)

LN2 = math.log(2.0)


def h(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


CHECKPOINTS = (("6M", 6_000_000), ("24M", 24_000_000))


def make_fixture(seeds=(42,), checkpoints=CHECKPOINTS, group_count=4,
                 delta_by_seed=None, control_bpb=1.5, threshold=None,
                 walls=None, missing=(), bootstrap_replicates=64) -> dict:
    seeds = tuple(seeds)
    delta_by_seed = delta_by_seed or {seed: -0.01 for seed in seeds}
    checkpoint_labels = [label for label, _ in checkpoints]
    manifest = {
        "kind": "manifest",
        "schema": "splot-t0083-evidence-v1",
        "evidence_id": "fixture",
        "source": {
            "family_id": "splot",
            "source_id": "synthetic-fixture",
            "source_sha256": h("source"),
            "permitted_difference": {
                "field": "injection",
                "values": {"I0": "none", "I1": "convex_0.20"},
            },
            "control": "I0",
        },
        "identity": {
            "tokenizer_sha256": h("tokenizer"),
            "manifest_sha256": h("manifest"),
            "validation_cohort_sha256": h("validation"),
            "precision": "fp32",
            "measurement_boundary": "train+eval+checkpoint",
        },
        "checkpoints": [{"label": label, "targets": targets}
                        for label, targets in checkpoints],
        "preregistered": {
            "bpb_threshold": threshold if threshold is not None
            else control_bpb - 0.005,
            "margin": 0.01,
            "registered_before_outcomes": True,
        },
        "bootstrap": {"seed": 1234, "replicates": bootstrap_replicates},
        "minimum_group_coverage": 2,
    }
    if "6M" in checkpoint_labels and "24M" in checkpoint_labels:
        manifest["exposure_contrast"] = {"low": "6M", "high": "24M"}
    runs = []
    groups = []
    for seed in seeds:
        delta = delta_by_seed[seed]
        for arm in ("I0", "I1"):
            parent = None
            for index, (label, targets) in enumerate(checkpoints):
                run_id = f"s{seed}-{arm}-{label}"
                prefix = h(f"prefix:{seed}:{label}")
                if (seed, arm, label) in missing:
                    runs.append({
                        "kind": "run", "run_id": run_id, "treatment": arm,
                        "seed": seed, "checkpoint": label, "targets": targets,
                        "target_overshoot": 7, "wall_seconds": None,
                        "device": "cpu", "host": "fixture-host",
                        "status": "missing",
                        "missing_reason": "fixture missing run",
                        "injection": "none" if arm == "I0" else "convex_0.20",
                    })
                    parent = None
                    continue
                if walls and (seed, arm, label) in walls:
                    wall = walls[(seed, arm, label)]
                else:
                    wall = 100.0 + (seed % 100) + index * 100.0
                    wall += 10.0 if arm == "I1" else 0.0
                runs.append({
                    "kind": "run", "run_id": run_id, "treatment": arm,
                    "seed": seed, "checkpoint": label, "targets": targets,
                    "target_overshoot": 7, "wall_seconds": wall,
                    "device": "cpu", "host": "fixture-host",
                    "status": "measured",
                    "injection": "none" if arm == "I0" else "convex_0.20",
                    "identity": {
                        "initial_state_sha256": h(f"init:{seed}"),
                        "optimizer_sha256": h("optimizer"),
                        "schedule_sha256": h("schedule"),
                        "order_sha256": h(f"order:{seed}"),
                        "target_ledger_sha256": h(f"ledger:{seed}"),
                    },
                    "prefix": {"length": targets, "sha256": prefix},
                    "parent_prefix_sha256": parent,
                })
                parent = prefix
                for gi in range(group_count):
                    covered = 100 + 10 * gi
                    arm_bpb = control_bpb + (delta if arm == "I1" else 0.0)
                    nll = arm_bpb * LN2 * covered
                    groups.append({
                        "kind": "group", "run_id": run_id,
                        "group_id": f"g{gi}", "component_id": f"c{gi}",
                        "domain": "math" if gi < 2 else "life",
                        "language": "en" if gi % 2 == 0 else "pl",
                        "source": "srcA" if gi < 2 else "srcB",
                        "split": "validation", "support": 10,
                        "covered_bytes": covered,
                        "content_nll_nats": nll,
                        "eos_count": 2, "eos_correct": 1,
                        "eos_nll_nats": 0.5,
                    })
    return {"manifest": manifest, "runs": runs, "groups": groups}


def write_fixture(directory: str | Path, fixture: dict,
                  name: str = "evidence.jsonl") -> Path:
    path = Path(directory) / name
    records = [fixture["manifest"], *fixture["runs"], *fixture["groups"]]
    if path.suffix == ".json":
        path.write_text(json.dumps(records), encoding="utf-8")
    else:
        path.write_text("\n".join(canonical_json(record) for record in records) + "\n",
                        encoding="utf-8")
    return path


def load_fixture(directory: str | Path, fixture: dict,
                 caps: Caps | None = None) -> dict:
    path = write_fixture(directory, fixture)
    return load_evidence([path], caps=caps)


class HandOracleTests(unittest.TestCase):
    def test_pooled_bpb_is_not_mean_group_bpb(self):
        run = {"wall_seconds": 1.0, "targets": 10, "target_overshoot": 0,
               "device": "cpu", "host": "fixture"}
        groups = [
            {"content_nll_nats": 10.0, "covered_bytes": 100, "eos_count": 0,
             "eos_correct": 0, "eos_nll_nats": 0.0},
            {"content_nll_nats": 20.0, "covered_bytes": 300, "eos_count": 0,
             "eos_correct": 0, "eos_nll_nats": 0.0},
        ]
        metrics = _run_metrics(run, groups)
        expected = 30.0 / (LN2 * 400)
        self.assertAlmostEqual(metrics["bpb"], expected, places=15)
        mean_group = (10.0 / (LN2 * 100) + 20.0 / (LN2 * 300)) / 2
        self.assertNotAlmostEqual(metrics["bpb"], mean_group, places=6)
        self.assertAlmostEqual(metrics["mean_group_bpb_diagnostic"], mean_group)

    def test_eos_is_separate_from_content(self):
        run = {"wall_seconds": 1.0, "targets": 10, "target_overshoot": 0,
               "device": "cpu", "host": "fixture"}
        groups = [{"content_nll_nats": 5.0, "covered_bytes": 100,
                   "eos_count": 4, "eos_correct": 3, "eos_nll_nats": 2.0}]
        metrics = _run_metrics(run, groups)
        self.assertEqual(metrics["eos"]["count"], 4)
        self.assertEqual(metrics["eos"]["correct"], 3)
        self.assertAlmostEqual(metrics["eos"]["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["eos"]["mean_nll_nats"], 0.5)
        self.assertAlmostEqual(metrics["bpb"], 5.0 / (LN2 * 100))

    def test_bootstrap_constant_effect_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(bootstrap_replicates=50)
            bundle = load_fixture(tmp, fixture)
            report = audit_bundle(bundle)
            self.assertTrue(all(row["available"] for row in report["bootstrap"]))
            for row in report["bootstrap"]:
                for interval in row["intervals"].values():
                    self.assertAlmostEqual(interval["ci95_low"], -0.01, places=12)
                    self.assertAlmostEqual(interval["ci95_high"], -0.01, places=12)
                    self.assertAlmostEqual(interval["point_delta_bpb"], -0.01,
                                           places=12)

    def test_bootstrap_cap_reports_unavailable_without_subsampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(group_count=2001, bootstrap_replicates=2)
            bundle = load_fixture(tmp, fixture)
            report = audit_bundle(bundle)
            self.assertFalse(report["bootstrap"][0]["available"])
            self.assertEqual(report["bootstrap"][0]["reason"],
                             "component_count_exceeds_bootstrap_cap")
            self.assertIsNone(report["bootstrap"][0].get("intervals"))

    def test_group_count_bootstrap_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(group_count=3)
            for group in fixture["groups"]:
                group["component_id"] = "c0"
            bundle = load_fixture(tmp, fixture)
            report = audit_bundle(bundle, caps=Caps(max_bootstrap_units=2))
            self.assertFalse(report["bootstrap"][0]["available"])
            self.assertEqual(report["bootstrap"][0]["reason"],
                             "group_count_exceeds_bootstrap_cap")

    def test_seed_summary_requires_three_seeds_for_sd(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(seeds=(42, 43, 44),
                                   delta_by_seed={42: -0.01, 43: -0.02,
                                                  44: -0.03},
                                   bootstrap_replicates=20)
            report = audit_bundle(load_fixture(tmp, fixture))
            for row in report["seed_summary"]:
                self.assertEqual(row["seed_count"], 3)
                self.assertAlmostEqual(row["mean_relative_reduction_percent"],
                                       0.02 * 100 / 1.5, places=6)
                self.assertIsNotNone(row["sample_sd_percent"])
                self.assertFalse(row["inferential"])
        with tempfile.TemporaryDirectory() as tmp:
            report = audit_bundle(load_fixture(tmp, make_fixture()))
            self.assertIsNone(report["seed_summary"][0]["sample_sd_percent"])
            self.assertFalse(report["seed_summary"][0]["inferential"])

    def test_censoring_interval_and_right_censoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(threshold=1.495)
            report = audit_bundle(load_fixture(tmp, fixture))
            arms = {(row["seed"], row["treatment"]): row
                    for row in report["time_to_quality"]["arms"]}
            control = arms[(42, "I0")]
            treatment = arms[(42, "I1")]
            self.assertTrue(treatment["reached"])
            self.assertEqual(treatment["checkpoint"], "6M")
            self.assertEqual(treatment["interval_lower_wall_seconds"], 0.0)
            self.assertEqual(treatment["interval_upper_wall_seconds"],
                             100.0 + 42 + 10.0)
            self.assertFalse(control["reached"])
            self.assertTrue(control["right_censored"])
            self.assertIsNone(control["upper_bound_wall_seconds"])

            # Crossing only at 24M: interval is between the two measured walls.
            fixture = make_fixture(threshold=1.495)
            for run in fixture["runs"]:
                if run["treatment"] == "I1" and run["checkpoint"] == "6M":
                    for group in fixture["groups"]:
                        if group["run_id"] == run["run_id"]:
                            group["content_nll_nats"] = 1.51 * LN2 * group["covered_bytes"]
            report = audit_bundle(load_fixture(tmp, fixture))
            treatment = {(row["seed"], row["treatment"]): row
                         for row in report["time_to_quality"]["arms"]}[(42, "I1")]
            self.assertEqual(treatment["checkpoint"], "24M")
            self.assertEqual(treatment["interval_lower_wall_seconds"],
                             100.0 + 42 + 10.0)
            self.assertEqual(treatment["interval_upper_wall_seconds"],
                             100.0 + 42 + 100.0 + 10.0)

    def test_exposure_contrast(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            # Make 24M treatment advantage larger than 6M.
            for run in fixture["runs"]:
                if run["treatment"] == "I1" and run["checkpoint"] == "24M":
                    for group in fixture["groups"]:
                        if group["run_id"] == run["run_id"]:
                            group["content_nll_nats"] = 1.47 * LN2 * group["covered_bytes"]
            report = audit_bundle(load_fixture(tmp, fixture))
            contrast = report["architecture_by_exposure"]
            self.assertTrue(contrast["available"])
            self.assertFalse(contrast["causal_claim"])
            self.assertAlmostEqual(contrast["seeds"][0]["delta24M_minus_delta6M"],
                                   -0.02, places=12)

    def test_pareto_tradeoff_and_dominance(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            report = audit_bundle(load_fixture(tmp, fixture))
            self.assertTrue(report["pareto"]["ranking_available"])
            self.assertTrue(report["pareto"]["metric_dependent"])
            self.assertEqual(report["pareto"]["comparisons"][0]["dominance"],
                             "tradeoff")
            # Treatment both lower BPB and lower wall dominates.
            fixture = make_fixture(walls={
                (42, "I0", "6M"): 200.0, (42, "I1", "6M"): 100.0,
                (42, "I0", "24M"): 400.0, (42, "I1", "24M"): 300.0,
            })
            report = audit_bundle(load_fixture(tmp, fixture))
            self.assertEqual(report["pareto"]["comparisons"][0]["dominance"],
                             "treatment")

    def test_ranking_reversal_across_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            for run in fixture["runs"]:
                if run["treatment"] == "I1" and run["checkpoint"] == "24M":
                    for group in fixture["groups"]:
                        if group["run_id"] == run["run_id"]:
                            group["content_nll_nats"] = 1.51 * LN2 * group["covered_bytes"]
            report = audit_bundle(load_fixture(tmp, fixture))
            self.assertTrue(report["pareto"]["ranking_reversal"])
            self.assertIn("control", report["pareto"]["quality_winner_values"])
            self.assertIn("treatment", report["pareto"]["quality_winner_values"])

    def test_underpowered_cell_and_source_confounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = audit_bundle(load_fixture(tmp, make_fixture(group_count=3)))
            life = next(row for row in report["cells"]["domain"]
                        if row["value"] == "life")
            self.assertFalse(life["available"])
            self.assertEqual(life["reason"], "below_minimum_group_coverage")
            sources = {row["value"] for row in report["cells"]["source"]}
            self.assertEqual(sources, {"srcA", "srcB"})
            self.assertTrue(any("source" in item for item in report["limitations"]))

    def test_missing_run_marks_incomplete_and_disables_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(missing={(42, "I1", "24M")})
            report = audit_bundle(load_fixture(tmp, fixture))
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(len(report["missing"]), 1)
            self.assertFalse(report["pareto"]["ranking_available"])
            treatment = next(row for row in report["time_to_quality"]["arms"]
                             if row["seed"] == 42
                             and row["treatment"] == "I1")
            self.assertFalse(treatment["available"])


class FailClosedTests(unittest.TestCase):
    def _error(self, tmp, fixture, caps=None, mutate=None):
        if mutate:
            mutate(fixture)
        with self.assertRaises(AuditError) as caught:
            load_fixture(tmp, fixture, caps=caps)
        return caught.exception.code

    def test_duplicate_json_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.jsonl"
            path.write_text('{"kind":"manifest","kind":"run"}\n', encoding="utf-8")
            with self.assertRaises(AuditError) as caught:
                load_evidence([path])
            self.assertEqual(caught.exception.code, "E_DUPLICATE_KEY")

    def test_nonfinite_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nan.jsonl"
            path.write_text('{"kind":"run","value":NaN}\n', encoding="utf-8")
            with self.assertRaises(AuditError) as caught:
                load_evidence([path])
            self.assertEqual(caught.exception.code, "E_NONFINITE")

    def test_unmatched_group_bytes(self):
        def mutate(fixture):
            target = next(group for group in fixture["groups"]
                          if group["run_id"].startswith("s42-I1"))
            target["covered_bytes"] += 1
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._error(tmp, make_fixture(), mutate=mutate),
                             "E_UNMATCHED_GROUP")

    def test_test_split_rejected(self):
        def mutate(fixture):
            fixture["groups"][0]["split"] = "test"
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._error(tmp, make_fixture(), mutate=mutate),
                             "E_TEST_DATA")

    def test_missing_checkpoint(self):
        def mutate(fixture):
            fixture["runs"] = [run for run in fixture["runs"]
                               if not (run["run_id"] == "s42-I0-24M")]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._error(tmp, make_fixture(), mutate=mutate),
                             "E_MISSING_CHECKPOINT")

    def test_prefix_chain_break(self):
        def mutate(fixture):
            target = next(run for run in fixture["runs"]
                          if run["run_id"] == "s42-I0-24M")
            target["parent_prefix_sha256"] = h("wrong")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._error(tmp, make_fixture(), mutate=mutate),
                             "E_PREFIX")

    def test_wall_monotonic_break(self):
        def mutate(fixture):
            target = next(run for run in fixture["runs"]
                          if run["run_id"] == "s42-I0-24M")
            target["wall_seconds"] = 1.0
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._error(tmp, make_fixture(), mutate=mutate),
                             "E_MONOTONIC")

    def test_duplicate_run_record(self):
        def mutate(fixture):
            fixture["runs"].append(dict(fixture["runs"][0]))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._error(tmp, make_fixture(), mutate=mutate),
                             "E_DUPLICATE_RECORD")

    def test_bad_hash(self):
        def mutate(fixture):
            fixture["manifest"]["identity"]["tokenizer_sha256"] = "not-a-hash"
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._error(tmp, make_fixture(), mutate=mutate),
                             "E_HASH")

    def test_record_size_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["manifest"]["padding"] = "x" * 600
            caps = Caps(max_record_bytes=512)
            self.assertEqual(self._error(tmp, fixture, caps=caps),
                             "E_RECORD_SIZE")

    def test_seed_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(seeds=(42, 43, 44))
            self.assertEqual(self._error(tmp, fixture,
                                         caps=Caps(max_seeds=2)),
                             "E_CAP_SEEDS")

    def test_group_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(group_count=4)
            self.assertEqual(self._error(tmp, fixture,
                                         caps=Caps(max_groups=2)),
                             "E_CAP_GROUPS")

    def test_milestone_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            self.assertEqual(self._error(tmp, fixture,
                                         caps=Caps(max_milestones=1)),
                             "E_CAP_MILESTONES")

    def test_record_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            self.assertEqual(self._error(tmp, fixture,
                                         caps=Caps(max_records=2)),
                             "E_RECORD_LIMIT")

    def test_unknown_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["groups"].append({"kind": "mystery"})
            with self.assertRaises(AuditError) as caught:
                write_fixture(tmp, fixture)
                load_evidence([Path(tmp) / "evidence.jsonl"])
            self.assertEqual(caught.exception.code, "E_KIND")

    def test_unmatched_arm(self):
        def mutate(fixture):
            fixture["runs"] = [run for run in fixture["runs"]
                               if not run["run_id"].startswith("s42-I1-")]
            fixture["groups"] = [group for group in fixture["groups"]
                                 if not group["run_id"].startswith("s42-I1-")]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self._error(tmp, make_fixture(), mutate=mutate),
                             "E_UNMATCHED_ARM")

    def test_json_array_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            path = write_fixture(tmp, fixture, name="evidence.json")
            bundle = load_evidence([path])
            self.assertEqual(bundle.manifest["evidence_id"], "fixture")

    def test_cli_exit_codes_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(__file__).resolve().parents[1]
            fixture = make_fixture()
            path = write_fixture(tmp, fixture)
            out = Path(tmp) / "out"
            command = [sys.executable, str(root / "tools" / "t0083_audit.py"),
                       "--input", str(path), "--out", str(out)]
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((out / "report.json").is_file())
            self.assertTrue((out / "report.md").is_file())
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["status"], "valid")
            print("T0083_DEMO_SUMMARY " + json.dumps({
                "status": report["status"],
                "control_bpb": report["paired"][0]["control_bpb"],
                "treatment_bpb": report["paired"][0]["treatment_bpb"],
                "delta_bpb": report["paired"][0]["delta_bpb"],
                "bootstrap_ci95": report["bootstrap"][0]["intervals"]["6M"],
                "time_to_quality": report["time_to_quality"]["arms"],
                "pareto": report["pareto"]["comparisons"][0],
                "hash_attestations": report["verification"]["hash_attestations"],
            }, sort_keys=True))

            bad = Path(tmp) / "bad.jsonl"
            bad.write_text('{"kind":"run"}\n', encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(root / "tools" / "t0083_audit.py"),
                 "--input", str(bad), "--out", str(Path(tmp) / "bad-out")],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 2, result.stderr)

            missing = make_fixture(missing={(42, "I1", "24M")})
            missing_path = write_fixture(tmp, missing, name="missing.jsonl")
            result = subprocess.run(
                [sys.executable, str(root / "tools" / "t0083_audit.py"),
                 "--input", str(missing_path), "--out",
                 str(Path(tmp) / "missing-out")],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 3, result.stderr)

    def test_no_torch_import(self):
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
