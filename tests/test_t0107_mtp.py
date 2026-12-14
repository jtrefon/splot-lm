"""T0107 Stage C repaired A2/MTP oracle tests."""
import unittest

import torch
from types import SimpleNamespace

import t0107_mtp as mtp


class T0107MtpTests(unittest.TestCase):
    def test_structure_and_missing_or_nonfinite_a2_failure(self):
        base = mtp._make_state(seed=3)
        clone = mtp._clone_state(base)
        structure = mtp.validate_structure(
            {"candidate": base, "replay": clone}, require_a2=True)
        self.assertTrue(structure["pass"], structure["errors"])
        missing = mtp._clone_state(base)
        missing.next_offset2 = None
        result = mtp.same_partition_check(base, missing)
        self.assertFalse(result["pass"])
        self.assertIn("replay:missing_a2_next_logits", result["errors"])
        nan = mtp._clone_state(base)
        nan.next_offset2[0, 0] = float("nan")
        result = mtp.validate_structure(
            {"candidate": base, "replay": nan}, require_a2=True)
        self.assertIn("replay:nonfinite_a2_next_logits", result["errors"])
        wrong_shape = mtp._clone_state(base)
        wrong_shape.next_offset2 = torch.zeros(1, 5)
        result = mtp.validate_structure(
            {"candidate": base, "replay": wrong_shape}, require_a2=True)
        self.assertIn("replay:a2_shape_mismatch", result["errors"])
        wrong_dtype = mtp._clone_state(base)
        wrong_dtype.cache.states[("P", 0, 0)] = (
            wrong_dtype.cache.states[("P", 0, 0)][0].double(),
            wrong_dtype.cache.states[("P", 0, 0)][1])
        result = mtp.validate_structure(
            {"candidate": base, "replay": wrong_dtype}, require_a2=True)
        self.assertTrue(any("cache_structure_mismatch" in item
                            for item in result["errors"]))
        extra = mtp._clone_state(base)
        extra.cache.states[("extra",)] = (torch.zeros(1, 2, 2),)
        result = mtp.validate_structure(
            {"candidate": base, "replay": extra}, require_a2=True)
        self.assertTrue(any("cache_keys_mismatch" in item
                            for item in result["errors"]))
        self.assertFalse(mtp.same_partition_check(base, None)["pass"])

    def test_same_tolerance_and_independent_envelope_separation(self):
        fresh = mtp._make_state(seed=5, value=1.0)
        inc = mtp._clone_state(fresh)
        for key, value in inc.cache.states.items():
            inc.cache.states[key] = tuple(t + 1e-5 for t in value)
        inc.next_logits = inc.next_logits + 1e-5
        inc.next_offset2 = inc.next_offset2 + 1e-5
        candidate = mtp._clone_state(inc)
        replay = mtp._clone_state(candidate)
        normal = mtp.check_commit(candidate, replay, inc, fresh)
        self.assertTrue(normal["pass"], normal["errors"])
        self.assertEqual(normal["same_partition"]["tolerance"]["atol"],
                         mtp.ATOL)
        self.assertEqual(normal["same_partition"]["tolerance"]["rtol"],
                         mtp.RTOL)
        # Same-partition uses the fixed 1e-4/1e-5 tolerance; a 1e-3 delta
        # fails even if both candidate and replay share it.
        shifted = mtp._clone_state(candidate)
        shifted.cache.states[("C", 1, 0)] = (
            shifted.cache.states[("C", 1, 0)][0] + 1e-3,)
        same = mtp.same_partition_check(shifted, replay)
        self.assertFalse(same["pass"])
        # A self-derived comparator including replay-vs-incremental would
        # inflate tolerance and accept; independent baseline envelope rejects.
        far = mtp._clone_state(inc)
        for key, value in far.cache.states.items():
            far.cache.states[key] = tuple(t + 5.0 for t in value)
        far.next_logits = far.next_logits + 5.0
        far.next_offset2 = far.next_offset2 + 5.0
        far_replay = mtp._clone_state(far)
        rejected = mtp.check_commit(far, far_replay, inc, fresh)
        self.assertFalse(rejected["pass"])
        self.assertFalse(rejected["cross_partition"]["pass"])
        self.assertEqual(
            rejected["cross_partition_envelope"]["a2_envelope"], 1.0)
        replay_vs_inc = mtp.tree_compare(
            far_replay.next_offset2, inc.next_offset2)["max_norm"]
        self.assertGreater(replay_vs_inc, 1.0)
        # Raising only the independent baseline drift raises the frozen
        # envelope legitimately.
        high_fresh = mtp._make_state(seed=9, value=1.0)
        high_inc = mtp._clone_state(high_fresh)
        for key, value in high_inc.cache.states.items():
            high_inc.cache.states[key] = tuple(t + 0.5 for t in value)
        high_inc.next_logits = high_inc.next_logits + 0.5
        high_inc.next_offset2 = high_inc.next_offset2 + 0.5
        envelope = mtp.cross_partition_envelope(high_inc, high_fresh)
        self.assertTrue(envelope["pass"])
        self.assertGreater(envelope["a2_envelope"], 1.0)
        mid = mtp._clone_state(high_fresh)
        for key, value in mid.cache.states.items():
            mid.cache.states[key] = tuple(t + 0.25 for t in value)
        mid.next_logits = mid.next_logits + 0.25
        mid.next_offset2 = mid.next_offset2 + 0.25
        accepted = mtp.check_commit(mid, mtp._clone_state(mid),
                                    high_inc, high_fresh)
        self.assertTrue(accepted["pass"], accepted["errors"])

    def test_missing_and_nonfinite_controls_and_perturbations(self):
        report = mtp.perturbation_checks()
        self.assertTrue(report["normal_check"]["pass"])
        self.assertTrue(report["all_as_expected"], report["cases"])
        cases = {row["case"]: row for row in report["cases"]}
        self.assertIn("missing_candidate_a2", cases)
        self.assertIn("nonfinite_candidate_a2", cases)
        self.assertIn("missing_control_a2", cases)
        self.assertIn("nonfinite_control_a2", cases)
        self.assertIn("self_derived_comparator_not_inflating", cases)

    def test_trace_alignment_rejects_misalignment(self):
        import t0102_eval as t2
        import t0105_eval as t5
        from splot.fast_decode import DeviceRunner
        model = t2.tiny_model(42)
        prompt = [t2.BOS, 3, 4, 5]
        runner = t5.RoutedRunner(DeviceRunner(
            model, loops=2, readouts=(2,), offset2_depths=(2,)))
        trace = t5.traced_stable(runner, prompt, 2)
        replay = t5.replay_partition_states(model, prompt, trace["calls"])
        alignment = mtp.validate_trace_alignment(
            trace, len(prompt), replay_by_length=replay)
        self.assertTrue(alignment["pass"], alignment["errors"])
        bad_role = dict(trace, calls=[dict(trace["calls"][0], role="unset")]
                        + list(trace["calls"][1:]))
        self.assertFalse(mtp.validate_trace_alignment(
            bad_role, len(prompt))["pass"])
        bad_replay = dict(replay)
        bad_replay.pop(len(prompt) + len(trace["events"][0]["committed"]))
        self.assertFalse(mtp.validate_trace_alignment(
            trace, len(prompt), replay_by_length=bad_replay)["pass"])
        bad_tokens = [99] * len(trace["tokens"])
        bad_trace = dict(trace, tokens=bad_tokens)
        self.assertFalse(mtp.validate_trace_alignment(
            bad_trace, len(prompt))["pass"])

    def test_integrated_tiny_repaired_oracle(self):
        import t0102_eval as t2
        model = t2.tiny_model(42)
        prompt = [t2.BOS] + [(index % 61) + 2 for index in range(7)]
        with torch.inference_mode():
            stable = mtp.repaired_oracle_trace(model, prompt, budget=2,
                                               trace_name="stable")
            d2 = mtp.repaired_oracle_trace(model, prompt, budget=2,
                                           trace_name="d2")
            operator = mtp.operator_observation_fixture(seed=42)
        self.assertTrue(stable["alignment"]["pass"])
        self.assertTrue(stable["all_passed"])
        self.assertTrue(d2["alignment"]["pass"])
        self.assertTrue(d2["all_passed"])
        self.assertTrue(operator["observed_hook_output_only"])
        self.assertFalse(operator["proven_arithmetic_root"])


if __name__ == "__main__":
    unittest.main()
