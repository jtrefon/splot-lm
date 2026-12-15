"""T0107 Stage B causal evaluator and physical accounting tests."""
import math
import unittest

import torch

import t0107_eval as ev


class T0107EvalTests(unittest.TestCase):
    def test_shift_denominator_masks_and_independent_scalar(self):
        ids = [ev.BOS, 3, 4, ev.EOS, 5, 6, 7]
        logits = torch.zeros(len(ids), 8)
        logits[0, 3] = 3.0
        logits[1, 4] = 2.0
        logits[2, ev.EOS] = 4.0
        logits[3, 5] = 2.5
        logits[4, 6] = 1.5
        logits[5, 7] = 3.5
        by_position = {position: logits[position]
                       for position in range(len(ids) - 1)}
        bytes_map = {token: ev.TOKEN_BYTES.get(token, 1)
                     for token in range(8)}
        bytes_map.update({3: 1, 4: 3, 5: 2, 6: 4, 7: 1})
        score = ev.score_next_token(
            by_position, ids, bytes_map,
            eval_positions=[1, 2, 3, 4, 5, 6],
            valid_mask=[True, True, True, True, True, True, False])
        self.assertEqual(score["evaluated_target_positions"],
                         [1, 2, 4, 5])
        self.assertTrue(all(label == source + 1 for source, label in zip(
            score["evaluated_source_positions"],
            score["evaluated_target_positions"])))
        self.assertEqual(score["target_bytes"], 1 + 3 + 2 + 4)
        self.assertEqual(score["distinct_byte_lengths"], [1, 2, 3, 4])
        self.assertLessEqual(score["independent_abs_diff_nats"], 1e-9)
        reasons = {item["reason"] for item in score["excluded"]}
        self.assertIn("bos_eos_exclusion", reasons)
        self.assertIn("boundary_mask_false", reasons)
        shifted_wrong = {position: logits[position + 1]
                         for position in range(len(ids) - 1)}
        wrong = ev.score_next_token(
            shifted_wrong, ids, bytes_map,
            eval_positions=[1, 2, 3, 4, 5, 6],
            valid_mask=[True, True, True, True, True, True, False])
        self.assertNotEqual(score["bpb"], wrong["bpb"])
        scalar = ev.independent_scalar_nll([[0.0, 0.0, 2.0]], [2])
        expected = math.log(1.0 + 2.0 * math.exp(-2.0))
        self.assertAlmostEqual(scalar, expected, places=9)

    def test_physical_accounting_and_decisions(self):
        model = ev.TinyCausalModel(107)
        tokens = [3 + (index % 12) for index in range(16)]
        docs = [0] * len(tokens)
        full = ev.run_arm(model, tokens, docs, 10, "full", 1.0,
                          page_size=4, intervals=(10,))
        inventory = full["summary"]["inventory"]
        self.assertEqual(
            inventory["resident_bytes"],
            ev.PagedKVCache.nominal_full_resident_bytes(len(tokens) - 1, 4))
        self.assertEqual(inventory["scale_bytes"], 0)
        self.assertGreaterEqual(inventory["slack_bytes"], 0)
        self.assertFalse(inventory["hidden_full_cache_present"])
        nonbinding = ev.run_arm(model, tokens, docs, 10, "evict", 1.0,
                                page_size=4, intervals=(10,))
        self.assertEqual(
            nonbinding["summary"]["retention"]["decisions"][0]["status"],
            "nonbinding")
        inadmissible = ev.run_arm(model, tokens, docs, 10, "evict", 0.02,
                                  page_size=4, intervals=(10,))
        decision = inadmissible["summary"]["retention"]["decisions"][0]
        self.assertEqual(decision["status"], "inadmissible")
        self.assertFalse(decision["admissible"])
        self.assertFalse(decision["applied"])
        longer = [3 + (index % 15) for index in range(30)]
        demoted = ev.run_arm(model, longer, [0] * 30, 22, "demote_evict",
                             0.9, page_size=4, intervals=(22,))
        inv = demoted["summary"]["inventory"]
        self.assertGreater(inv["scale_bytes"], 0)
        self.assertGreater(inv["demoted_page_count"], 0)
        self.assertTrue(demoted["summary"]["retention"]["decisions"][0][
            "admissible"])
        # Releasing the cache must free all physical tensors.
        cache = ev.PagedKVCache(page_size=4)
        cache.append(torch.ones(2, 4), torch.ones(2, 4), 0, 0)
        cache.release()
        released = cache.inventory()
        self.assertEqual(released["resident_bytes"], 0)
        self.assertTrue(released["released"])

    def test_eviction_changes_attended_set_and_keeps_past_logits(self):
        model = ev.TinyCausalModel(107)
        tokens = [3, 4, 5, 6] + [9, 10, 11, 12] + \
            [5 + (index % 8) for index in range(24)]
        tokens = tokens[:36]
        docs = [0] * len(tokens)
        full = ev.run_arm(model, tokens, docs, 24, "full", 1.0,
                          page_size=4, sink_tokens=2, recent_tokens=8,
                          intervals=(24,))
        evict = ev.run_arm(model, tokens, docs, 24, "evict", 0.5,
                           page_size=4, sink_tokens=2, recent_tokens=8,
                           intervals=(24,))
        self.assertNotEqual(full["attended"][23], evict["attended"][23])
        diff = (full["decisions"][23].double()
                - evict["decisions"][23].double()).abs().max()
        self.assertGreater(float(diff), 0.0)
        # Prefix decisions are computed before retention and are identical.
        for position in full["past_logits"]:
            self.assertTrue(torch.equal(full["past_logits"][position],
                                        evict["past_logits"][position]))
        self.assertFalse(evict["summary"]["inventory"][
            "hidden_full_cache_present"])
        self.assertTrue(evict["summary"]["fp64_retained_set_control"]["pass"])

    def test_full_evaluation_fixture_and_retrieval(self):
        report = ev.run_evaluation(seed=107)
        self.assertTrue(report["all_checks_pass"], report["checks"])
        self.assertTrue(report["fixture_within_128_token_bound"])
        self.assertTrue(report["no_learned_quality_claim"])
        self.assertTrue(report["metrics_checks"]["exact_byte_denominator"][
            "pass"])
        self.assertTrue(report["matched_target_bytes_across_contexts"][
            "pass"])
        self.assertTrue(report["adversarial"][
            "eviction_changes_future_attended_set"])
        self.assertTrue(report["adversarial"]["demotion_changes_representation"])
        self.assertTrue(report["adversarial"]["past_logits_unchanged"]["pass"])
        self.assertTrue(report["isolation"]["future_token_perturbation"]["pass"])
        self.assertTrue(report["isolation"]["document_isolation"]["pass"])
        self.assertFalse(report["inference_mode"]["grad_enabled"])
        self.assertFalse(report["inference_mode"]["parameters_require_grad"])
        retrieval = report["retrieval"]
        self.assertTrue(retrieval["no_all_one_claim"])
        self.assertTrue(retrieval["same_prompt_before_divergence"])
        self.assertTrue(retrieval["target_lengths_matched"])
        self.assertTrue(retrieval["counterfactual_swap_present"])
        self.assertTrue(retrieval["absent_needle_present"])
        for row in retrieval["rows"]:
            self.assertTrue(row["source_positions_verified"])
            self.assertTrue(all(label == source + 1 for source, label in zip(
                row["source_positions"], row["label_positions"])))
            self.assertEqual(row["chance_pair_accuracy"], 0.5)
            self.assertFalse(row["all_one_claim"])


if __name__ == "__main__":
    unittest.main()
