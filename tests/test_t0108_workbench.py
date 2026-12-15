"""T0108/001 workbench contract, transaction, reporting and cost tests."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

import t0102_eval as t2
import t0104_eval as t4
import t0107_mtp as t7mtp
import t0108_checkpoint as c108
import t0108_protocol as p108
import t0108_workbench as w
from splot.fast_decode import DeviceRunner, decode_d0, decode_d2_anchored


class T0108Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.protocol = p108.frozen_protocol()
        cls.panel = p108.build_fixture_panel()
        cls.built = c108.build_fixture_manifests(
            cls.root / "fixtures", protocol=cls.protocol, panel=cls.panel)
        cls.first_manifest = cls.built["entries"][0]["manifest_path"]
        cls.model, cls.record = c108.load_admitted_fixture_model(
            cls.first_manifest, protocol=cls.protocol)
        cls.byte_lengths = w._tokenizer_byte_lengths(cls.first_manifest)
        cls.family = cls.panel["families"][0]
        cls.prompt = cls.family["prompt_tokens"]["128"]
        cls.gold = cls.family["gold_tokens"]["128"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_protocol_and_panel_contract(self):
        protocol = self.protocol
        self.assertTrue(p108.validate_protocol(protocol)["pass"])
        again = p108.frozen_protocol()
        self.assertEqual(protocol["protocol_sha256"],
                         again["protocol_sha256"])
        milestones = protocol["t0095_reference"]["milestone_checkpoints"]
        self.assertEqual(len(milestones), 7)
        self.assertTrue(all(item["manifest_admitted"] is False
                            and item["manifest_sha256"] is None
                            for item in milestones))
        self.assertEqual(protocol["evaluation"]["generated_budget"], 32)
        self.assertEqual(protocol["evaluation"]["mandatory_contexts"],
                         [128, 512])
        self.assertEqual(protocol["evaluation"]["variants"][1]["available"],
                         False)
        self.assertTrue(protocol["practical_gate"][
            "correctness_prerequisite"])
        self.assertIn("no_launch_authorization_on_mac",
                      protocol["cost_plan"]["forecast"])
        self.assertFalse(protocol["a2_training_overhead_note"][
            "training_authorized_here"])
        self.assertTrue(protocol["cost_plan"][
            "no_benchmark_or_architecture_decision_on_mac"])
        self.assertTrue(p108.validate_panel(self.panel,
                                            protocol)["pass"])
        schema = p108.report_schema()
        self.assertIn("required_row_fields", schema)
        self.assertTrue(schema["no_silent_pooling_or_zero_fill"])

    def test_panel_adversarial_cases(self):
        base = self.panel
        cases = []
        sealed = copy.deepcopy(base)
        sealed["families"][0]["split"] = "sealed_test"
        sealed["panel_sha256"] = p108.panel_digest(sealed)
        cases.append(sealed)
        raw = copy.deepcopy(base)
        raw["contains_raw_text"] = True
        raw["panel_sha256"] = p108.panel_digest(raw)
        cases.append(raw)
        order = copy.deepcopy(base)
        order["families"] = list(reversed(order["families"]))
        order["panel_sha256"] = p108.panel_digest(order)
        cases.append(order)
        missing_context = copy.deepcopy(base)
        missing_context["contexts"] = [128]
        missing_context["panel_sha256"] = p108.panel_digest(
            missing_context)
        cases.append(missing_context)
        digest_bad = copy.deepcopy(base)
        digest_bad["families"][0]["prompt_sha256"]["128"] = "0" * 64
        digest_bad["panel_sha256"] = p108.panel_digest(digest_bad)
        cases.append(digest_bad)
        unchanged_cf = copy.deepcopy(base)
        unchanged_cf["families"][0]["counterfactual_swap_tokens"]["128"] = \
            unchanged_cf["families"][0]["prompt_tokens"]["128"]
        unchanged_cf["families"][0]["counterfactual_swap_sha256"]["128"] = \
            w.tokens_sha(unchanged_cf["families"][0][
                "counterfactual_swap_tokens"]["128"])
        unchanged_cf["panel_sha256"] = p108.panel_digest(unchanged_cf)
        cases.append(unchanged_cf)
        for index, candidate in enumerate(cases):
            result = p108.validate_panel(candidate, self.protocol)
            self.assertFalse(result["pass"], f"case {index} unexpectedly passed")
        insufficient = copy.deepcopy(base)
        insufficient["scope"] = "authorized_real"
        insufficient["panel_sha256"] = p108.panel_digest(insufficient)
        result = p108.validate_panel(insufficient, self.protocol)
        self.assertFalse(result["pass"])
        self.assertTrue(any("insufficient_authorized_families" in x
                            for x in result["errors"]))

    def test_checkpoint_manifest_contract_and_adverse(self):
        record = c108.validate_manifest(
            self.first_manifest, protocol=self.protocol,
            allow_fixture=True, load_weights=True)
        self.assertEqual(record["status"], "fixture_admitted")
        self.assertEqual(record["reasons"], [])
        self.assertTrue(record["loaded_weights"])
        self.assertFalse(record["real_checkpoint_loaded"])
        denied = c108.validate_manifest(
            self.first_manifest, protocol=self.protocol,
            allow_fixture=False, load_weights=True)
        self.assertEqual(denied["status"], "blocked")
        self.assertIn("fixture_scope_requires_explicit_allowance",
                      denied["reasons"])
        # Pure trained metadata envelope check without real weights.
        manifest = p108.read_json_strict(self.first_manifest)
        trained = copy.deepcopy(manifest)
        trained["scope"] = "trained"
        trained["checkpoint_id"] = "t0095-1b"
        trained["milestone_label"] = "1B"
        trained["milestone_exposures"] = 1_000_000_000
        trained["actual_content_targets"] = 1_000_000_512
        trained["unique_content_tokens"] = 900_000_000
        trained["architecture"]["parameters"] = 36_763_620
        trained["rights"]["scope"] = "private_research_no_release"
        panel_validation = p108.validate_panel(self.panel, self.protocol)
        errors = c108.validate_metadata(trained, self.protocol,
                                        panel_validation)
        self.assertEqual([e for e in errors if not e.startswith(
            "fixture_milestone_label") and e !=
            "fixture_checkpoint_id_must_be_prefixed_fixture"], [])
        bad_cases = {
            "milestone_label": {"milestone_label": "3B"},
            "targets_below": {"actual_content_targets": 1},
            "unique_above": {"unique_content_tokens": 2_000_000_000},
            "parameter_confusion": {"actual_content_targets": 36_763_620},
            "objective": {"objective": {**trained["objective"],
                                        "native_a2": False}},
            "r2_a2_identity": {"architecture": {**trained["architecture"],
                                               "native_mtp_objective": "NTP"}},
            "source_digest": {"source": {**trained["source"],
                                         "evaluator_protocol_sha256":
                                             "0" * 64}},
            "sealed": {"sealed_split_used": True},
            "rights_scope": {"rights": {**trained["rights"],
                                        "scope": "fixture_only"}},
        }
        for name, patch in bad_cases.items():
            candidate = copy.deepcopy(trained)
            candidate.update(patch)
            errors = c108.validate_metadata(candidate, self.protocol,
                                            panel_validation)
            self.assertTrue(errors, name)
        no_load = c108.validate_manifest(
            self.first_manifest, protocol=self.protocol,
            allow_fixture=True, load_weights=False)
        self.assertEqual(no_load["status"], "blocked")
        self.assertFalse(no_load["loaded_weights"])
        self.assertTrue(no_load["checks"]["panel_file_identity"])

    def test_teacher_forced_shifts_masks_and_exact_bytes(self):
        model = t2.tiny_model(42)
        prompt = [t2.BOS, 3, 4, 5, 6, 7]
        gold = [8, 9, 10, 11, 12, 13, 14, 15]
        bytes_map = {token: 1 + (token % 4) for token in range(64)}
        with torch.inference_mode():
            metrics = w.teacher_forced_metrics(
                model, prompt, gold, bytes_map, eos_id=2, bos_id=1)
        self.assertTrue(metrics["same_position_target_bytes_exact"])
        self.assertEqual(metrics["ntp"]["target_bytes"],
                         sum(bytes_map[token] for token in gold))
        self.assertAlmostEqual(metrics["ntp"]["nll_nats_independent_scalar"],
                               metrics["ntp"]["nll_nats_torch_float64"],
                               places=8)
        self.assertAlmostEqual(metrics["a2"]["nll_nats_independent_scalar"],
                               metrics["a2"]["nll_nats_torch_float64"],
                               places=8)
        self.assertGreaterEqual(len(metrics["a2"]["distinct_byte_lengths"]), 2)
        p = len(prompt)
        self.assertTrue(all(t == s + 1 for s, t in zip(
            metrics["ntp"]["source_positions"],
            metrics["ntp"]["target_positions"])))
        self.assertTrue(all(t == s + 2 for s, t in zip(
            metrics["a2"]["source_positions"],
            metrics["a2"]["target_positions"])))
        self.assertNotEqual(metrics["ntp"]["source_positions"],
                            metrics["a2"]["source_positions"])
        self.assertNotEqual(metrics["ntp"]["bpb"], metrics["a2"]["bpb"])
        # BOS/EOS exclusion + boundary mask exact denominator.
        special_gold = [8, t2.BOS, 10, p108.EOS_TOKEN_ID, 12, 13, 14, 15]
        mask = [True] * len(special_gold)
        mask[5] = False
        with torch.inference_mode():
            masked = w.teacher_forced_metrics(
                model, prompt, special_gold, bytes_map, eos_id=2, bos_id=1,
                valid_mask=mask)
        included_tokens = [8, 10, 12]  # BOS/EOS/13(masked false?) check below
        # targets: idx0=8, idx1=BOS excl, idx2=10, idx3=EOS excl,
        # idx4=12, idx5=13 masked false, idx6=14, idx7=15
        expected_tokens = [8, 10, 12, 14, 15]
        self.assertEqual(masked["ntp"]["target_bytes"],
                         sum(bytes_map[t] for t in expected_tokens))
        self.assertEqual(masked["a2"]["target_bytes"],
                         sum(bytes_map[t] for t in expected_tokens))
        reasons = {item["reason"] for item in masked["ntp"]["excluded"]}
        self.assertIn("bos_eos_excluded", reasons)
        self.assertIn("boundary_mask_false", reasons)
        self.assertTrue(masked["bos_eos_excluded"])
        self.assertTrue(masked["no_true_continuation_as_draft"])

    def test_exact_transaction_variants_and_remaining_budget(self):
        with torch.inference_mode():
            reference = w._run_variant_trace(
                self.model, self.prompt, 4, p108.EOS_TOKEN_ID,
                "d0_target_only")
            for variant in ("d2_ordinary_joint", "d2_anchored_full_depth",
                            "t0105_partition_stable"):
                result = w.verify_transaction(
                    self.model, self.prompt, 4, p108.EOS_TOKEN_ID, variant,
                    reference_trace=reference)
                self.assertEqual(result["status"], "passed",
                                 (variant, result.get("failures")))
                self.assertTrue(result["pass"])
                self.assertTrue(result["timing_allowed"])
                self.assertEqual(result["tokens"],
                                 [int(x) for x in reference["result"].tokens])
                self.assertEqual(result["counts"]["proposed"],
                                 result["counts"]["first_proposed"]
                                 + result["counts"]["second_proposed"])
                self.assertTrue(result["per_commit_oracle"]["pass"])
                self.assertTrue(result["routes"]["equal_reference_d0"])
                self.assertTrue(result["continued_decode"]["pass"])
                self.assertTrue(result["roles_exhausted"])
                self.assertEqual(result["snapshot_alias_failures"], 0)
            unavailable = w.verify_transaction(
                self.model, self.prompt, 4, p108.EOS_TOKEN_ID,
                "d1_shallow_if_supported", reference_trace=reference)
            self.assertEqual(unavailable["status"], "unavailable")
            self.assertFalse(unavailable["timing_allowed"])
            # Remaining budget 1 and rollback/alias candidate fixtures.
            tiny = t2.tiny_model(42)
            tiny_prompt = [t2.BOS, 3, 4, 5]
            d0 = decode_d0(DeviceRunner(tiny, loops=2, readouts=(2,)),
                           tiny_prompt, 1)
            anchored = decode_d2_anchored(DeviceRunner(
                tiny, loops=2, readouts=(2,), offset2_depths=(2,)),
                tiny_prompt, 1)
            stable = w._run_variant_trace(
                tiny, tiny_prompt, 1, None, "t0105_partition_stable")
            self.assertEqual(len(d0.tokens), 1)
            self.assertEqual(len(anchored.tokens), 1)
            self.assertEqual(len(stable["result"].tokens), 1)
            self.assertEqual(anchored.bonus, 0)
            # Actual EOS-commit prompt on tiny fixture for all variants.
            eos_prompt = t4.find_eos_prompt(self.model, seed=42)
            self.assertIsNotNone(eos_prompt)
            eos_ref = w._run_variant_trace(
                self.model, eos_prompt, 8, p108.EOS_TOKEN_ID,
                "d0_target_only")
            self.assertTrue(eos_ref["result"].eos_committed)
            for variant in ("d2_ordinary_joint", "d2_anchored_full_depth",
                            "t0105_partition_stable"):
                eos_result = w.verify_transaction(
                    self.model, eos_prompt, 8, p108.EOS_TOKEN_ID, variant,
                    reference_trace=eos_ref)
                self.assertEqual(eos_result["status"], "passed",
                                 (variant, eos_result.get("failures")))
                self.assertTrue(eos_result["eos_committed"])
                self.assertEqual(eos_result["tokens"][-1],
                                 p108.EOS_TOKEN_ID)

    def test_transaction_fail_closed_adversarial(self):
        with torch.inference_mode():
            reference = w._run_variant_trace(
                self.model, self.prompt, 4, p108.EOS_TOKEN_ID,
                "d0_target_only")
            trace = w._run_variant_trace(
                self.model, self.prompt, 4, p108.EOS_TOKEN_ID,
                "d2_anchored_full_depth")
        from types import SimpleNamespace
        bad_trace = copy.deepcopy(trace)
        bad_trace["result"] = SimpleNamespace(**vars(trace["result"]))
        tokens = list(trace["result"].tokens)
        tokens[0] = (tokens[0] + 1) % self.model.config.dense.vocab_size
        bad_trace["result"].tokens = tuple(tokens)
        with mock.patch.object(w, "_run_variant_trace",
                               return_value=bad_trace):
            result = w.verify_transaction(
                self.model, self.prompt, 4, p108.EOS_TOKEN_ID,
                "d2_anchored_full_depth", reference_trace=reference)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["timing_allowed"])
        self.assertTrue(any("committed_greedy_tokens_mismatch" in f
                            for f in result["failures"]))
        with mock.patch.object(w, "_run_variant_trace",
                               side_effect=RuntimeError("corrupt model")):
            errored = w.verify_transaction(
                self.model, self.prompt, 4, p108.EOS_TOKEN_ID,
                "d2_anchored_full_depth", reference_trace=reference)
        self.assertEqual(errored["status"], "failed")
        self.assertFalse(errored["timing_allowed"])
        self.assertTrue(errored["failures"][0].startswith("exception:"))
        # Cache / A2 corruption through T0107 per-commit oracle.
        base_fresh = t7mtp._make_state(seed=13, value=1.0)
        base_inc = t7mtp._clone_state(base_fresh)
        for key, value in base_inc.cache.states.items():
            base_inc.cache.states[key] = tuple(t + 1e-5 for t in value)
        base_inc.next_logits = base_inc.next_logits + 1e-5
        base_inc.next_offset2 = base_inc.next_offset2 + 1e-5
        candidate = t7mtp._clone_state(base_inc)
        replay = t7mtp._clone_state(candidate)
        good = t7mtp.check_commit(candidate, replay, base_inc, base_fresh)
        self.assertTrue(good["pass"])
        bad_cache = t7mtp._clone_state(candidate)
        key = next(iter(bad_cache.cache.states))
        bad_cache.cache.states[key] = tuple(
            t + 1.0 for t in bad_cache.cache.states[key])
        self.assertFalse(t7mtp.check_commit(
            bad_cache, replay, base_inc, base_fresh)["pass"])
        bad_a2 = t7mtp._clone_state(candidate)
        bad_a2.next_offset2.view(-1)[0] = float("nan")
        self.assertFalse(t7mtp.check_commit(
            bad_a2, replay, base_inc, base_fresh)["pass"])

    def _row(self, checkpoint, family, language, context, variant, repeat,
             status="passed", value=10.0):
        return {
            "checkpoint_id": checkpoint, "family_id": family,
            "language": language, "domain": "synthetic_fixture",
            "context": context, "variant": variant, "repeat": repeat,
            "status": status, "timing_allowed": False,
            "exact_transaction_pass": status == "passed",
            "greedy_acceptance": {
                "committed_tokens_per_verify_round": value,
                "second_draft_acceptance_rate": 0.5},
            "teacher_forced_a2": {"top1_accuracy": 0.25, "bpb": value},
            "teacher_forced_ntp": {"bpb": value + 0.1},
            "failure_reasons": [] if status == "passed" else ["failed"],
            "missing_reason": None if status == "passed" else "missing",
        }

    def test_paired_report_bootstrap_missing_failure_and_gate(self):
        protocol = self.protocol
        panel = self.panel
        family = self.panel["families"][0]
        planned = []
        rows = []
        for checkpoint, base_value in (("fixture-a", 10.0),
                                       ("fixture-b", 12.0)):
            for context in (128, 512):
                for variant in ("d0_target_only", "d2_anchored_full_depth"):
                    key = (checkpoint, family["family_id"], context,
                           variant, 0)
                    planned.append(key)
                    rows.append(self._row(
                        checkpoint, family["family_id"], family["language"],
                        context, variant, 0, value=base_value
                        + (1.0 if variant == "d0_target_only" else 0.0)))
        report_a = w.build_paired_report(
            rows, planned, protocol, panel,
            baseline_checkpoint="fixture-a")
        report_b = w.build_paired_report(
            rows, planned, protocol, panel,
            baseline_checkpoint="fixture-a")
        self.assertEqual(report_a["complete_rows"], len(planned))
        self.assertEqual(report_a["missing_rows"], 0)
        self.assertEqual(report_a["maturity_differences"],
                         report_b["maturity_differences"])
        ok_items = [item for item in report_a["maturity_differences"]
                    if item.get("status") == "ok"]
        self.assertTrue(ok_items)
        self.assertEqual(ok_items[0]["bootstrap_seed"],
                         protocol["paired_reporting_rules"]["bootstrap_seed"])
        self.assertIsNotNone(ok_items[0]["ci95"][0])
        self.assertTrue(ok_items[0]["not_causal_training_proof"])
        # Missing cell -> explicit missing, complete denominator false, blocked.
        missing_rows = rows[:-1]
        missing_report = w.build_paired_report(
            missing_rows, planned, protocol, panel)
        self.assertEqual(missing_report["missing_rows"], 1)
        self.assertEqual(missing_report["complete_rows"], len(planned) - 1)
        self.assertTrue(any(item.get("status") == "blocked"
                            for item in missing_report[
                                "maturity_differences"]))
        # Failed cell preserved, never pooled away.
        failed_rows = copy.deepcopy(rows)
        failed_rows[0]["status"] = "failed"
        failed_report = w.build_paired_report(
            failed_rows, planned, protocol, panel)
        self.assertEqual(failed_report["failed_rows"], 1)
        blocked = [item for item in failed_report["maturity_differences"]
                   if item.get("status") == "blocked"]
        self.assertTrue(blocked)
        self.assertTrue(any("failed_or_unavailable" in str(item.get(
            "reason")) for item in blocked))
        # Mixed language/domain cell rejected.
        mixed_rows = copy.deepcopy(rows)
        mixed_rows[0]["language"] = "pl" if mixed_rows[0]["language"] == \
            "en" else "en"
        mixed_report = w.build_paired_report(
            mixed_rows, planned, protocol, panel)
        self.assertTrue(mixed_report["mixed_cell_errors"])
        self.assertEqual(mixed_report["failed_rows"], 1)
        # Unavailable arm explicit, no substitution.
        unavailable_rows = copy.deepcopy(rows) + [self._row(
            "fixture-a", family["family_id"], family["language"], 128,
            "d1_shallow_if_supported", 0, status="unavailable")]
        unavailable_planned = planned + [(
            "fixture-a", family["family_id"], 128,
            "d1_shallow_if_supported", 0)]
        unavailable_report = w.build_paired_report(
            unavailable_rows, unavailable_planned, protocol, panel)
        self.assertEqual(unavailable_report["unavailable_rows"], 1)
        # Missing baseline checkpoint -> blocked paired differences.
        comparison_only = [row for row in rows
                           if row["checkpoint_id"] == "fixture-b"]
        baseline_missing = w.build_paired_report(
            comparison_only, planned, protocol, panel)
        self.assertTrue(all(item.get("status") == "blocked"
                            for item in baseline_missing[
                                "maturity_differences"]))
        # Practical gate: blocked without timing; passes with good mock timing.
        self.assertEqual(report_a["practical_gate"]["status"], "blocked")
        gate_rows = []
        gate_planned = []
        for context in (128, 512):
            for variant in ("d0_target_only", "d2_anchored_full_depth"):
                key = ("fixture-a", family["family_id"], context, variant, 0)
                gate_planned.append(key)
                gate_rows.append(self._row(
                    "fixture-a", family["family_id"], family["language"],
                    context, variant, 0, value=10.0))
        timing = []
        for context, reduction in ((128, 0.20), (512, 0.15)):
            timing.append({
                "checkpoint_id": "fixture-a", "family_id": family["family_id"],
                "context": context, "variant": "d2_anchored_full_depth",
                "repeat": 0, "d0_decode_s": 1.0,
                "variant_decode_s": 1.0 - reduction,
                "d0_total_wall_s": 1.1,
                "variant_total_wall_s": 1.1 - reduction * 0.5,
                "correctness_pass": True,
            })
        passed = w.evaluate_practical_gate(
            gate_rows, context=[128, 512], baseline_checkpoint="fixture-a",
            protocol=protocol, timing_rows=timing)
        self.assertTrue(passed["gate"], passed)
        self.assertEqual(passed["status"], "passed")
        bad_timing = copy.deepcopy(timing)
        bad_timing[0]["variant_decode_s"] = 0.98  # <10% reduction
        failed = w.evaluate_practical_gate(
            gate_rows, context=[128, 512], baseline_checkpoint="fixture-a",
            protocol=protocol, timing_rows=bad_timing)
        self.assertFalse(failed["gate"])
        self.assertEqual(failed["status"], "failed")
        worst_timing = copy.deepcopy(timing)
        worst_timing[0]["variant_decode_s"] = 1.10  # worst < -5%
        worst = w.evaluate_practical_gate(
            gate_rows, context=[128, 512], baseline_checkpoint="fixture-a",
            protocol=protocol, timing_rows=worst_timing)
        self.assertFalse(worst["gate"])

    def test_prospective_cost_plan_and_schema_validation(self):
        plan = w.plan_hardware_run(self.protocol, self.panel, 7)
        self.assertEqual(plan["checkpoint_count"], 7)
        self.assertFalse(plan["admission"]["admitted"])
        self.assertIsNone(plan["forecast"]["measured_envelope_bytes"])
        self.assertIn("all-arm peak device and host memory forecast",
                      " ".join(plan["forecast"]["required_before_admission"]
                               ).lower() + " " + " ".join(
                                   plan["forecast"]["required_before_admission"]
                                   ).lower())
        self.assertGreater(plan["all_arm_measurement_count"], 0)
        self.assertTrue(plan["correctness_qualification_separate"])
        self.assertFalse(plan["admission"]["no_launch_authorization_on_mac"]
                         is False)
        prompt = self.prompt[:16]
        with torch.inference_mode():
            probe, validation = w.run_fixture_cost_probe(
                self.model, prompt, budget=2, eos=2)
        self.assertTrue(validation["pass"], validation["errors"])
        self.assertTrue(probe["synthetic_fixture_only"])
        self.assertFalse(probe["benchmark_claim"])
        bad = copy.deepcopy(probe)
        bad["timing_rows"][0].pop("prefill_s")
        self.assertFalse(w.validate_cost_report(
            bad, self.protocol)["pass"])
        warm = copy.deepcopy(probe)
        warm["timing_rows"][0]["warmup"] = True
        self.assertFalse(w.validate_cost_report(warm, self.protocol)["pass"])
        nan = copy.deepcopy(probe)
        nan["timing_rows"][0]["decode_s"] = float("nan")
        self.assertFalse(w.validate_cost_report(nan, self.protocol)["pass"])
        mismatch = copy.deepcopy(probe)
        mismatch["timing_rows"][1]["precision"] = "bf16"
        self.assertFalse(w.validate_cost_report(
            mismatch, self.protocol)["pass"])
        admitted = copy.deepcopy(probe)
        admitted["admission"] = {"admitted": True}
        self.assertFalse(w.validate_cost_report(
            admitted, self.protocol)["pass"])
        claimed = copy.deepcopy(probe)
        claimed["benchmark_claim"] = True
        self.assertFalse(w.validate_cost_report(
            claimed, self.protocol)["pass"])

    def test_workbench_integration_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = w.run_fixture_workbench(
                tmp, protocol=self.protocol, panel=self.panel,
                budget=2, repeats=1)
        self.assertEqual(len(report["rows"]), 40)
        self.assertEqual(report["paired_report"]["status_counts"],
                         {"passed": 32, "unavailable": 8})
        self.assertTrue(report["adverse_cases"][
            "all_expected_fail_closed"])
        self.assertTrue(report["teacher_forced_same_position_bytes_verified"])
        self.assertTrue(report["fixture_cost_probe_validation"]["pass"])
        self.assertEqual(report["paired_report"]["practical_gate"]["status"],
                         "blocked")
        self.assertTrue(report["no_learned_or_benchmark_claim"])
        self.assertTrue(report["no_real_checkpoint_loaded"])
        self.assertTrue(all(record["status"] == "fixture_admitted"
                            for record in report["checkpoint_records"]))
        row = next(item for item in report["rows"]
                   if item["status"] == "passed")
        for field in p108.report_schema()["required_row_fields"]:
            self.assertIn(field, row)
        self.assertTrue(row["teacher_forced_only_not_draft_source"])
        self.assertTrue(row["timing_allowed"])
        self.assertFalse(row["timing_measured"])
        self.assertFalse(row["timing_claim"])
        unavailable = next(item for item in report["rows"]
                           if item["status"] == "unavailable")
        self.assertFalse(unavailable["timing_allowed"])


if __name__ == "__main__":
    unittest.main()
