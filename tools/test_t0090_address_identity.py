"""T0090/007 address identity, causal oracle and collision-frontier tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch

from t0074_ngram import NgramAddresser, NgramConfig
from t0090_address_identity import (
    BOS_ID, CANONICAL_RECIPE_ID, EOS_ID, ORDERS, PAD_ID, ROW_CAPACITIES,
    SEEDS, SPECIAL_IDS, AddressIdentityError, analyze_address_run,
    build_canonical_map, build_fixture_vocabulary, build_fixtures,
    build_identity_map, causal_boundary_checks, canonical_safety_checks,
    cost_accounting, determinism_checks, iter_address_keys,
    make_memory_config, run_arm, run_identity_parity, run_matrix,
    stable_identity_payload)

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "t0090_address_identity.py"


def oracle_config(vocab, *, seed, rows):
    return NgramConfig(
        tokenizer_sha256=vocab.digest, orders=ORDERS, heads=4,
        rows_per_head=rows, row_dim=32, seed=seed, vocab_size=vocab.size,
        special_ids=SPECIAL_IDS, bos_id=BOS_ID, eos_id=EOS_ID)


class AddressIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = build_fixture_vocabulary()
        cls.canonical = build_canonical_map(cls.vocab)
        cls.identity = build_identity_map(cls.vocab)
        cls.fixtures = build_fixtures(cls.vocab)

    def test_vocabulary_contract(self):
        vocab = self.vocab
        self.assertGreater(vocab.size, 300)
        self.assertEqual(vocab.token_bytes[:8], (None,) * 8)
        for offset in range(256):
            self.assertEqual(vocab.token_bytes[8 + offset], bytes([offset]))
        self.assertEqual(vocab.ids_with_bytes(b"duplicate-bytes"),
                         (312, 313))
        self.assertEqual(len(vocab.ids_with_bytes("s\u0105d")), 1)
        self.assertEqual(len(vocab.digest), 64)
        self.assertEqual(vocab.id_for(b"\xff"), 8 + 255)
        with self.assertRaises(AddressIdentityError):
            vocab.id_for(b"absent-token")
        with self.assertRaises(AddressIdentityError):
            vocab.id_for(vocab.size)

    def test_fixture_contract(self):
        main = self.fixtures["main"]
        self.assertEqual(main.tokens[0], BOS_ID)
        self.assertIn(EOS_ID, main.tokens)
        self.assertEqual(main.valid[-4:], (False, False, False, False))
        self.assertEqual(main.tokens[-4:], (PAD_ID,) * 4)
        self.assertEqual(len(self.vocab.ids_with_bytes("s\u0105")), 1)
        self.assertEqual(len(main.tokens), 76)
        self.assertGreater(len(self.fixtures["near_collision"].tokens), 100)
        self.assertEqual(self.fixtures["no_alias"].documents[0], 0)

    def test_canonical_aliases_and_forbidden_transforms(self):
        result = canonical_safety_checks(self.vocab, self.canonical)
        self.assertTrue(result["all_passed"], json.dumps(result, indent=2))
        self.assertEqual(result["canonical_stats"]["alias_groups"], 13)
        self.assertEqual(result["canonical_stats"]["aliased_ids"], 13)
        self.assertEqual(self.identity.stats["alias_groups"], 0)

    def test_map_determinism_idempotence_and_recipe_pinning(self):
        result = determinism_checks(self.vocab, self.canonical)
        self.assertTrue(result["all_passed"])
        self.assertEqual(result["canonical_map_digest"],
                         result["canonical_map_rebuild_digest"])
        self.assertEqual(result["identity_map_digest"],
                         result["identity_map_rebuild_digest"])
        for token, representative in enumerate(
                self.canonical.representative):
            self.assertEqual(
                self.canonical.representative[representative], representative)
        tokens = list(self.fixtures["main"].tokens)
        before = tuple(tokens)
        applied = self.canonical.apply(tokens)
        self.assertEqual(tuple(tokens), before)
        self.assertEqual(self.canonical.apply(applied), applied)
        with self.assertRaises(AddressIdentityError):
            self.canonical.apply(tokens, expected_recipe_digest="0" * 64)
        with self.assertRaises(AddressIdentityError):
            self.canonical.apply(tokens, expected_tokenizer_digest="0" * 64)
        with self.assertRaises(AddressIdentityError):
            self.canonical.apply([self.vocab.size])

    def test_identity_map_is_bijective(self):
        self.assertEqual(self.identity.representative,
                         tuple(range(self.vocab.size)))
        self.assertEqual(self.identity.groups, ())
        self.assertEqual(self.identity.apply(self.fixtures["main"].tokens),
                         self.fixtures["main"].tokens)

    def test_independent_scalar_oracle_matches_a0(self):
        for name, fixture in self.fixtures.items():
            run = run_arm(self.vocab, self.canonical, "a0", fixture,
                          seed=0, rows=64)
            oracle = NgramAddresser(
                oracle_config(self.vocab, seed=0, rows=64)).process_chunk(
                    list(fixture.tokens), list(fixture.documents),
                    list(fixture.positions), list(fixture.valid))
            for time, item in enumerate(oracle):
                for order_index, order in enumerate(ORDERS):
                    values = item[str(order)]
                    for head in range(4):
                        expected = None if values is None else values[head]
                        present = bool(run.mask[0, time, order_index, head])
                        actual = int(run.rows[0, time, order_index, head]) \
                            if present else None
                        self.assertEqual(actual, expected,
                                         (name, time, order, head))

    def test_a0_a1_identity_parity_all_fixtures(self):
        result = run_identity_parity(
            self.vocab, self.canonical, self.fixtures,
            seeds=(0, 2), capacities=(64, 4096))
        self.assertTrue(result["all_passed"], json.dumps(result, indent=2))
        for record in result["records"]:
            self.assertTrue(record["rows_equal"])
            self.assertTrue(record["mask_equal"])
            self.assertTrue(record["states_equal"])
            self.assertTrue(record["stats_equal"])

    def test_matched_matrix_complete_and_masks_preserved(self):
        matrix = run_matrix(self.vocab, self.canonical, self.fixtures)
        self.assertEqual(len(matrix["records"]),
                         len(self.fixtures) * len(SEEDS)
                         * len(ROW_CAPACITIES) * 2)
        self.assertEqual(len(matrix["paired_checks"]),
                         len(self.fixtures) * len(SEEDS)
                         * len(ROW_CAPACITIES))
        self.assertEqual(matrix["seeds"], list(SEEDS))
        self.assertEqual(matrix["row_capacities"], list(ROW_CAPACITIES))
        self.assertEqual(matrix["orders"], list(ORDERS))
        self.assertEqual(matrix["heads"], 4)
        for record in matrix["records"]:
            self.assertEqual(record["fixture"] in self.fixtures, True)
            self.assertEqual(record["seed"] in SEEDS, True)
            self.assertEqual(record["rows_capacity"] in ROW_CAPACITIES, True)
            self.assertEqual(len(record["orders"]), 2)
            for order in record["orders"]:
                self.assertEqual(len(order["heads"]), 4)
                self.assertEqual(order["hashed_key_kind"],
                                 "raw" if record["arm"] == "a0"
                                 else "canonical")
                for head in order["heads"]:
                    self.assertEqual(head["lookup_events"],
                                     order["lookup_events_per_head"])
                    self.assertIsInstance(
                        head["intended_alias_group_sizes"], dict)
                    self.assertGreaterEqual(
                        head["physical_collision_rows"], 0)
                    self.assertGreaterEqual(
                        head["physical_collision_pairs"], 0)
                    self.assertLessEqual(
                        head["occupied_rows"], record["rows_capacity"])
        for paired in matrix["paired_checks"]:
            self.assertTrue(paired["mask_equal"])
            self.assertTrue(paired["lookup_count_equal"])
            self.assertTrue(paired["raw_sequence_equal"])
            if paired["fixture"] == "no_alias":
                self.assertTrue(paired["exact_rows_equal"])
        collisions = [
            record["totals"]["physical_collision_pairs"]
            for record in matrix["records"]
            if record["fixture"] == "near_collision"
            and record["rows_capacity"] == 64
        ]
        self.assertGreater(sum(collisions), 0)
        for record in matrix["records"]:
            for order in record["orders"]:
                self.assertIn("full_head_signature_collision_pairs", order)
                self.assertIn("max_keys_per_full_head_signature", order)

    def test_alias_groups_are_not_counted_as_physical_collisions(self):
        run = run_arm(self.vocab, self.canonical, "a2",
                      self.fixtures["main"], seed=0, rows=64)
        analysis = analyze_address_run(self.vocab, self.canonical, run)
        self.assertGreater(analysis["totals"]["intended_alias_key_groups"], 0)
        self.assertGreater(analysis["totals"]["physical_collision_pairs"], 0)
        for order in analysis["orders"]:
            self.assertEqual(
                order["canonical_unique_keys"],
                order["raw_unique_keys"]
                - order["intended_alias_extra_keys"])
            for head in order["heads"]:
                self.assertLessEqual(
                    head["max_distinct_keys_per_row"],
                    order["hashed_unique_keys"])
                self.assertEqual(
                    head["uniform_key_collision_numerator"],
                    head["physical_collision_pairs"])

    def test_causal_boundaries_and_future_perturbation(self):
        result = causal_boundary_checks(self.vocab, self.canonical,
                                        self.fixtures)
        self.assertTrue(result["all_passed"], json.dumps(result, indent=2))
        self.assertTrue(result["chunk_rows_equal"])
        self.assertTrue(result["chunk_mask_equal"])
        self.assertTrue(result["future_prefix_rows_equal"])
        self.assertTrue(result["mask_expectations"]["bos_all_missing"])
        self.assertTrue(result["mask_expectations"]["eos_all_missing"])
        self.assertTrue(result["mask_expectations"]["padding_all_missing"])

    def test_segmentation_is_not_inferred_across_tokens(self):
        combined = self.vocab.id_for("s\u0105d")
        split = [self.vocab.id_for("s\u0105"), self.vocab.id_for("d")]
        combined_keys = iter_address_keys(
            [BOS_ID, combined], [0, 0], [0, 1], [True, True],
            make_memory_config(self.vocab.size, seed=0, rows=64),
            self.canonical.representative)
        split_keys = iter_address_keys(
            [BOS_ID] + split, [0, 0, 0], [0, 1, 2], [True, True, True],
            make_memory_config(self.vocab.size, seed=0, rows=64),
            self.canonical.representative)
        self.assertNotEqual(combined_keys[-1][2], split_keys[-1][2])
        self.assertNotEqual(combined_keys[-1][3], split_keys[-1][3])
        self.assertNotEqual(self.canonical.representative[combined],
                            self.canonical.representative[split[0]])

    def test_special_tokens_remain_unmapped(self):
        for token in self.vocab.special_ids:
            self.assertEqual(self.canonical.representative[token], token)
            self.assertEqual(self.canonical.apply([token]), (token,))
        main = self.fixtures["main"]
        a0 = run_arm(self.vocab, self.canonical, "a0", main,
                     seed=0, rows=64)
        a2 = run_arm(self.vocab, self.canonical, "a2", main,
                     seed=0, rows=64)
        self.assertTrue(torch.equal(a0.mask, a2.mask))
        eos = next(index for index, token in enumerate(main.tokens)
                   if token == EOS_ID)
        self.assertFalse(bool(a2.mask[0, eos].any()))

    def test_cost_accounting_is_bounded_and_exact(self):
        matrix = run_matrix(self.vocab, self.canonical,
                            {name: self.fixtures[name]
                             for name in ("main", "no_alias")})
        cost = cost_accounting(self.vocab, self.canonical, matrix,
                               matrix_wall_seconds=0.0)
        self.assertEqual(cost["learned_tables"]["allocated_bytes"], 0)
        self.assertEqual(cost["learned_tables"]["allocated_parameters"], 0)
        storage = cost["map_storage"]
        self.assertGreater(storage["representative_bytes_uint32"], 0)
        self.assertGreater(storage["serialized_map_json_bytes"], 0)
        self.assertEqual(storage["map_digest_bytes"], 32)
        self.assertEqual(
            storage["estimated_minimum_map_bytes"],
            storage["representative_bytes_uint32"]
            + storage["alias_group_encoding_bytes"] + 32)
        work = cost["matrix_cpu_work"]
        self.assertEqual(work["conditions"], len(matrix["records"]))
        self.assertEqual(work["hash_calls"], work["lookup_events"])
        expected_fetches = sum(
            len(self.fixtures[record["fixture"]].tokens)
            for record in matrix["records"] if record["arm"] != "a0")
        self.assertEqual(work["mapped_token_fetches"], expected_fetches)
        self.assertFalse(cost["learned_tables"]["allocated_bytes"])
        self.assertEqual(cost["lookup_overhead"]["a0_extra_map_fetches_per_token"], 0)
        self.assertEqual(cost["lookup_overhead"]["a2_extra_map_fetches_per_token"], 1)

    def test_no_global_model_or_tokenizer_change(self):
        from splot.conditional_memory import MemoryConfig

        default_before = MemoryConfig().digest()
        before = self.canonical
        raw_before = run_arm(self.vocab, self.canonical, "a0",
                             self.fixtures["main"], seed=0, rows=64)
        snapshot = tuple(self.fixtures["main"].tokens)
        rebuilt = build_canonical_map(self.vocab)
        raw_after = run_arm(self.vocab, rebuilt, "a0",
                            self.fixtures["main"], seed=0, rows=64)
        self.assertEqual(before.map_digest, rebuilt.map_digest)
        self.assertEqual(raw_before.digest, raw_after.digest)
        self.assertEqual(tuple(self.fixtures["main"].tokens), snapshot)
        self.assertEqual(self.vocab.special_ids, SPECIAL_IDS)
        self.assertEqual(MemoryConfig().digest(), default_before)
        self.assertIsInstance(self.canonical.recipe_id, str)
        self.assertEqual(self.canonical.recipe_id, CANONICAL_RECIPE_ID)

    def test_fresh_process_stable_identity_outputs(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT / "src"), str(ROOT / "tools")])
        first = subprocess.check_output(
            [sys.executable, "-W", "error::SyntaxWarning", str(TOOL),
             "--identity-digest"], cwd=ROOT, env=env, text=True)
        second = subprocess.check_output(
            [sys.executable, "-W", "error::SyntaxWarning", str(TOOL),
             "--identity-digest"], cwd=ROOT, env=env, text=True)
        self.assertEqual(first, second)
        payload = json.loads(first)
        native = stable_identity_payload(
            self.vocab, self.canonical, self.identity)
        self.assertEqual(payload, native)
        self.assertEqual(payload["canonical_map_digest"],
                         self.canonical.map_digest)
        self.assertEqual(payload["identity_map_digest"],
                         self.identity.map_digest)
        self.assertEqual(payload["vocab_digest"], self.vocab.digest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
