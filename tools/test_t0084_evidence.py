"""T0084 hardened evidence-auditor tests: adversarial and hand oracles."""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from t0084_evidence import (Caps, EvidenceError, _run_metrics,
                            audit_bundle, canonical_json, load_evidence)

LN2 = math.log(2.0)
CHECKPOINTS = (("6M", 6_000_000, 7), ("24M", 24_000_000, 11))


def h(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def make_fixture(seeds=(42,), checkpoints=CHECKPOINTS, group_count=4,
                 delta_by_seed=None, control_bpb=1.5, threshold=1.495,
                 walls=None, missing=(), bootstrap_replicates=64,
                 inventory=True, preregistered=True) -> dict:
    seeds = tuple(seeds)
    delta_by_seed = delta_by_seed or {seed: -0.01 for seed in seeds}
    manifest = {
        "kind": "manifest",
        "schema": "splot-t0084-evidence-v2",
        "evidence_id": "fixture-v2",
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
            "measurement_boundary": "train+validation+checkpoint+cleanup",
        },
        "checkpoints": [
            {"label": label, "nominal_targets": nominal,
             "max_overshoot": overshoot}
            for label, nominal, overshoot in checkpoints
        ],
        "attestation": {
            "source": {"sha256": h("source"), "replayed": False},
            "tokenizer": {"sha256": h("tokenizer"), "replayed": False},
            "checkpoint": {"sha256": h("checkpoint"), "replayed": False},
            "prefix": {"sha256": h("prefix"), "replayed": False},
        },
        "cost_boundary": {
            "kind": "full_wall",
            "includes": ["setup", "training", "validation", "checkpoint",
                         "cleanup"],
        },
        "bootstrap": {"seed": 1234, "replicates": bootstrap_replicates},
        "minimum_group_coverage": 2,
    }
    if preregistered:
        manifest["preregistered"] = {
            "bpb_threshold": threshold,
            "margin": 0.01,
            "registered_before_outcomes": True,
        }
    if "6M" in [label for label, _, _ in checkpoints] and "24M" in [
            label for label, _, _ in checkpoints]:
        manifest["exposure_contrast"] = {"low": "6M", "high": "24M"}
    runs = []
    groups = []
    for seed in seeds:
        delta = delta_by_seed[seed]
        for arm in ("I0", "I1"):
            parent = None
            for index, (label, nominal, overshoot) in enumerate(checkpoints):
                run_id = f"s{seed}-{arm}-{label}"
                prefix = h(f"prefix:{seed}:{label}")
                if (seed, arm, label) in missing:
                    runs.append({
                        "kind": "run", "run_id": run_id, "treatment": arm,
                        "seed": seed, "checkpoint": label,
                        "nominal_targets": nominal,
                        "target_overshoot": overshoot,
                        "actual_targets": nominal + overshoot,
                        "wall_seconds": None, "device": "cpu",
                        "host": "fixture-host", "status": "missing",
                        "missing_reason": "fixture missing run",
                        "injection": "none" if arm == "I0" else "convex_0.20",
                        "cost_boundary": manifest["cost_boundary"],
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
                    "seed": seed, "checkpoint": label,
                    "nominal_targets": nominal,
                    "target_overshoot": overshoot,
                    "actual_targets": nominal + overshoot,
                    "wall_seconds": wall, "device": "cpu",
                    "host": "fixture-host", "status": "measured",
                    "injection": "none" if arm == "I0" else "convex_0.20",
                    "cost_boundary": manifest["cost_boundary"],
                    "identity": {
                        "initial_state_sha256": h(f"init:{seed}"),
                        "optimizer_sha256": h("optimizer"),
                        "schedule_sha256": h("schedule"),
                        "order_sha256": h(f"order:{seed}"),
                        "target_ledger_sha256": h(f"ledger:{seed}"),
                    },
                    "prefix": {"length": nominal + overshoot,
                               "sha256": prefix},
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
    if inventory:
        metadata = []
        for gi in range(group_count):
            metadata.append({
                "group_id": f"g{gi}", "component_id": f"c{gi}",
                "domain": "math" if gi < 2 else "life",
                "language": "en" if gi % 2 == 0 else "pl",
                "source": "srcA" if gi < 2 else "srcB",
                "split": "validation", "support": 10,
                "covered_bytes": 100 + 10 * gi, "eos_count": 2,
            })
        metadata.sort(key=lambda row: row["group_id"])
        manifest["group_inventory"] = {
            "sha256": hashlib.sha256(canonical_json(metadata).encode()).hexdigest(),
            "groups": metadata,
        }
    return {"manifest": manifest, "runs": runs, "groups": groups}


def write_fixture(directory: str | Path, fixture: dict,
                  name: str = "evidence.jsonl") -> Path:
    path = Path(directory) / name
    records = [fixture["manifest"], *fixture["runs"], *fixture["groups"]]
    path.write_text("\n".join(canonical_json(record) for record in records)
                    + "\n", encoding="utf-8")
    return path


def load_fixture(directory: str | Path, fixture: dict,
                 caps: Caps | None = None, expected_files=None):
    path = write_fixture(directory, fixture)
    return load_evidence([path], caps=caps, expected_files=expected_files)


class HandOracleTests(unittest.TestCase):
    def test_pooled_bpb_is_not_mean_group_bpb(self):
        run = {"wall_seconds": 1.0, "nominal_targets": 10,
               "target_overshoot": 0, "actual_targets": 10,
               "device": "cpu", "host": "fixture"}
        groups = [
            {"content_nll_nats": 10.0, "covered_bytes": 100,
             "eos_count": 0, "eos_correct": 0, "eos_nll_nats": 0.0},
            {"content_nll_nats": 20.0, "covered_bytes": 300,
             "eos_count": 0, "eos_correct": 0, "eos_nll_nats": 0.0},
        ]
        metrics = _run_metrics(run, groups)
        expected = 30.0 / (LN2 * 400)
        self.assertAlmostEqual(metrics["bpb"], expected, places=15)
        mean_group = (10.0 / (LN2 * 100) + 20.0 / (LN2 * 300)) / 2
        self.assertNotAlmostEqual(metrics["bpb"], mean_group, places=6)
        self.assertAlmostEqual(metrics["mean_group_bpb_diagnostic"], mean_group)

    def test_bootstrap_constant_effect_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = load_fixture(tmp, make_fixture(bootstrap_replicates=50))
            report = audit_bundle(bundle)
            self.assertTrue(all(row["available"] for row in report["bootstrap"]))
            for row in report["bootstrap"]:
                for interval in row["intervals"].values():
                    self.assertAlmostEqual(interval["ci95_low"], -0.01,
                                           places=12)
                    self.assertAlmostEqual(interval["ci95_high"], -0.01,
                                           places=12)
                    self.assertAlmostEqual(interval["point_delta_bpb"], -0.01,
                                           places=12)

    def test_bootstrap_cap_reports_unavailable_without_subsampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(group_count=2001, bootstrap_replicates=2,
                                   inventory=False)
            bundle = load_fixture(tmp, fixture)
            report = audit_bundle(bundle)
            self.assertFalse(report["bootstrap"][0]["available"])
            self.assertEqual(report["bootstrap"][0]["reason"],
                             "component_count_exceeds_bootstrap_cap")
            self.assertIsNone(report["bootstrap"][0].get("intervals"))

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
            report = audit_bundle(load_fixture(tmp, make_fixture()))
            arms = {(row["seed"], row["treatment"]): row
                    for row in report["time_to_quality"]["arms"]}
            treatment = arms[(42, "I1")]
            self.assertTrue(treatment["reached"])
            self.assertEqual(treatment["checkpoint"], "6M")
            self.assertEqual(treatment["interval_lower_wall_seconds"], 0.0)
            self.assertEqual(treatment["interval_upper_wall_seconds"],
                             100.0 + 42 + 10.0)
            control = arms[(42, "I0")]
            self.assertFalse(control["reached"])
            self.assertTrue(control["right_censored"])
            self.assertIsNone(control["upper_bound_wall_seconds"])

    def test_exposure_contrast_and_pareto(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            for run in fixture["runs"]:
                if run["treatment"] == "I1" and run["checkpoint"] == "24M":
                    for group in fixture["groups"]:
                        if group["run_id"] == run["run_id"]:
                            group["content_nll_nats"] = (
                                1.47 * LN2 * group["covered_bytes"])
            report = audit_bundle(load_fixture(tmp, fixture))
            contrast = report["architecture_by_exposure"]
            self.assertTrue(contrast["available"])
            self.assertFalse(contrast["causal_claim"])
            self.assertAlmostEqual(
                contrast["seeds"][0]["delta24M_minus_delta6M"], -0.02,
                places=12)
            self.assertTrue(report["pareto"]["ranking_available"])
            self.assertTrue(report["pareto"]["metric_dependent"])


class IntegrityTests(unittest.TestCase):
    def test_actual_targets_equal_nominal_plus_overshoot(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["runs"][0]["actual_targets"] += 1
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_TARGETS")

    def test_overshoot_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["runs"][0]["target_overshoot"] = 8
            fixture["runs"][0]["actual_targets"] += 1
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_OVERSHOOT")

    def test_paired_prefix_and_actual_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            treatment = next(run for run in fixture["runs"]
                             if run["treatment"] == "I1"
                             and run["checkpoint"] == "6M")
            treatment["prefix"]["sha256"] = h("different-prefix")
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_PREFIX")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            treatment = next(run for run in fixture["runs"]
                             if run["treatment"] == "I1"
                             and run["checkpoint"] == "6M")
            treatment["actual_targets"] += 1
            treatment["prefix"]["length"] += 1
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_TARGETS")

    def test_identity_and_cost_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["runs"][1]["identity"]["optimizer_sha256"] = h("other")
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_IDENTITY")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["runs"][0]["cost_boundary"] = {
                "kind": "reconstructed", "includes": ["training"]}
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_COST")

    def test_common_omission_requires_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(inventory=True)
            removed = "g0"
            fixture["groups"] = [group for group in fixture["groups"]
                                 if group["group_id"] != removed]
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_MISSING_GROUPS")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(inventory=False)
            fixture["groups"] = [group for group in fixture["groups"]
                                 if group["group_id"] != "g0"]
            bundle = load_fixture(tmp, fixture)
            report = audit_bundle(bundle)
            self.assertEqual(bundle.inventory_status, "not_provided")
            self.assertFalse(
                report["manifest"]["group_inventory_completeness_claim"])

    def test_group_drift_and_extra_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["groups"][0]["covered_bytes"] += 1
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_GROUP_DRIFT")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            inventory = fixture["manifest"]["group_inventory"]
            inventory["groups"].append({
                "group_id": "extra", "component_id": "c9",
                "domain": "math", "language": "en", "source": "srcA",
                "split": "validation", "support": 1, "covered_bytes": 1,
                "eos_count": 0,
            })
            inventory["sha256"] = hashlib.sha256(
                canonical_json(sorted(inventory["groups"],
                                      key=lambda row: row["group_id"]))
                .encode()).hexdigest()
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_MISSING_GROUPS")

    def test_metric_only_report_without_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture(preregistered=False)
            bundle = load_fixture(tmp, fixture)
            report = audit_bundle(bundle)
            self.assertEqual(report["status"], "valid")
            self.assertIsNone(
                report["manifest"]["preregistered"]["bpb_threshold"])
            self.assertFalse(report["time_to_quality"]["available"])
            self.assertFalse(report["decision"]["adoption"]["available"])
            self.assertEqual(report["time_to_quality"]["arms"], [])

    def test_attestation_cannot_claim_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["manifest"]["attestation"]["source"]["replayed"] = True
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_ATTESTATION")

    def test_missing_arm_and_unknown_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["runs"] = [run for run in fixture["runs"]
                               if not (run["seed"] == 42
                                       and run["treatment"] == "I1"
                                       and run["checkpoint"] == "6M")]
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertIn(raised.exception.code,
                          ("E_MISSING_CHECKPOINT", "E_UNMATCHED_ARM"))
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["groups"][0]["run_id"] = "unknown"
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_GROUP")

    def test_sealed_test_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["groups"][0]["split"] = "test"
            with self.assertRaises(EvidenceError) as raised:
                load_fixture(tmp, fixture)
            self.assertEqual(raised.exception.code, "E_TEST_DATA")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            fixture["groups"][0]["content_nll_nats"] = float("nan")
            path = Path(tmp) / "bad.jsonl"
            path.write_text("\n".join(json.dumps(record)
                                     for record in [fixture["manifest"],
                                                    *fixture["runs"],
                                                    *fixture["groups"]])
                            + "\n")
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([path])
            self.assertEqual(raised.exception.code, "E_NONFINITE")


class ParserTests(unittest.TestCase):
    def test_record_and_aggregate_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            path = write_fixture(tmp, fixture)
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([path], caps=Caps(max_record_bytes=128))
            self.assertEqual(raised.exception.code, "E_RECORD_SIZE")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            path = write_fixture(tmp, fixture)
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([path], caps=Caps(max_input_bytes=256))
            self.assertEqual(raised.exception.code, "E_INPUT_SIZE")

    def test_duplicate_key_deep_json_and_integer_overflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.json"
            path.write_text('{"kind":"manifest","kind":"manifest"}')
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([path])
            self.assertEqual(raised.exception.code, "E_DUPLICATE_KEY")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "deep.json"
            path.write_text("[" * 80 + "]" * 80)
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([path])
            self.assertEqual(raised.exception.code, "E_JSON_DEPTH")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "integer.json"
            path.write_text('{"kind":"manifest","n":' + "9" * 40 + "}")
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([path])
            self.assertEqual(raised.exception.code, "E_INTEGER")

    def test_duplicate_trailing_and_blank_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trailing.json"
            path.write_text('{"kind":"manifest"}{"kind":"manifest"}')
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([path])
            self.assertEqual(raised.exception.code, "E_JSON")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blank.jsonl"
            path.write_text('{"kind":"manifest"}\n\n')
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([path])
            self.assertEqual(raised.exception.code, "E_BLANK")

    def test_symlink_and_changed_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            path = write_fixture(tmp, fixture)
            link = Path(tmp) / "link.jsonl"
            link.symlink_to(path)
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([link])
            self.assertEqual(raised.exception.code, "E_INPUT")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            path = write_fixture(tmp, fixture)
            expected = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
            path.write_text(path.read_text() + " ", encoding="utf-8")
            with self.assertRaises(EvidenceError) as raised:
                load_evidence([path], expected_files=expected)
            self.assertEqual(raised.exception.code, "E_INPUT_CHANGED")

    def test_cli_valid_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = make_fixture()
            path = write_fixture(tmp, fixture)
            out = Path(tmp) / "report"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1]
                                    / "tools" / "t0084_audit.py"),
                 "--input", str(path), "--out", str(out)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["status"], "valid")
            self.assertEqual(report["manifest"]["group_inventory_status"],
                             "frozen_inventory")
            fixture["runs"][0]["actual_targets"] += 1
            path = write_fixture(tmp, fixture)
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1]
                                    / "tools" / "t0084_audit.py"),
                 "--input", str(path), "--out", str(out)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 2)
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
