"""CPU tests for the T0087/004 transportation planner and order oracle."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import t0087_plan4 as planner


def domain_targets(total=100_000_000):
    return planner.integer_targets(total, planner.DOMAIN_TARGET)


class TransportTests(unittest.TestCase):
    def test_feasible_cross_language_witness(self):
        domains = domain_targets()
        capacity = {}
        for domain, value in domains.items():
            capacity[("en", domain)] = value
            capacity[("pl", domain)] = value
        for domain in ("life_science", "math", "education", "engineering"):
            capacity[("en", domain)] = 0
        for domain in ("literature", "social_science", "history",
                       "physical_science", "geography", "systems", "general"):
            capacity[("pl", domain)] = 0
        capacity[("pl", "life_science")] = 40_000_000
        result = planner.transport(capacity, planner.LANGUAGE_TARGET, domains)
        self.assertTrue(result["feasible"])
        self.assertEqual(result["achievable_tokens"], 100_000_000)
        self.assertEqual(result["allocation"][("pl", "life_science")],
                         28_000_000)
        self.assertEqual(result["allocation"][("pl", "math")], 6_000_000)
        self.assertEqual(result["allocation"][("pl", "education")], 5_000_000)
        self.assertEqual(result["allocation"][("pl", "engineering")],
                         1_000_000)
        self.assertEqual(result["allocation"][("en", "literature")],
                         20_000_000)
        self.assertEqual(result["used_language"],
                         {"pl": 40_000_000, "en": 60_000_000})

    def test_infeasible_reports_real_deficit(self):
        domains = domain_targets()
        capacity = {("en", domain): value for domain, value in domains.items()}
        capacity.update({("pl", domain): value for domain, value in domains.items()})
        capacity[("pl", "life_science")] = 27_000_000
        capacity[("en", "life_science")] = 0
        result = planner.transport(capacity, planner.LANGUAGE_TARGET, domains)
        self.assertFalse(result["feasible"])
        self.assertEqual(result["domain_deficit"]["life_science"], 1_000_000)
        self.assertEqual(result["total_shortfall"], 1_000_000)

    def test_old_fixed_cell_allocator_regression(self):
        # Capacities on which the rejected fixed-cell plan overshoots to 64% PL
        # and 35.2% life science instead of failing closed.
        domains = domain_targets()
        capacity = {}
        for domain, value in domains.items():
            capacity[("pl", domain)] = 60_000_000
        capacity[("pl", "life_science")] = 40_000_000
        for domain, value in domains.items():
            capacity[("en", domain)] = 0
        for domain, value in (("literature", 12_000_000),
                              ("social_science", 8_400_000),
                              ("history", 6_000_000),
                              ("physical_science", 4_800_000),
                              ("geography", 1_800_000),
                              ("systems", 1_800_000),
                              ("general", 1_200_000)):
            capacity[("en", domain)] = value
        legacy = legacy_fixed_cell(capacity, domains)
        self.assertAlmostEqual(legacy["language_share"]["pl"], 0.64)
        self.assertAlmostEqual(legacy["domain_share"]["life_science"], 0.352)
        result = planner.transport(capacity, planner.LANGUAGE_TARGET, domains)
        self.assertFalse(result["feasible"])


def legacy_fixed_cell(capacity, domains):
    """The rejected attempt-003 fixed language-by-domain allocator."""
    target = {}
    for domain, value in domains.items():
        for language, share in planner.LANGUAGE_TARGET.items():
            target[(language, domain)] = value * share / 100_000_000
    allocated = Counter()
    for cell, value in target.items():
        allocated[cell] = min(value, capacity.get(cell, 0))
    deficit = 100_000_000 - sum(allocated.values())
    order = [(language, domain) for language in ("pl", "en")
             for domain in planner.DECLARED_DOMAINS]
    while deficit > 0:
        progressed = False
        for cell in order:
            spare = capacity.get(cell, 0) - allocated[cell]
            if spare <= 0:
                continue
            add = min(spare, deficit)
            allocated[cell] += add
            deficit -= add
            progressed = True
            if deficit == 0:
                break
        if not progressed:
            break
    total = sum(allocated.values())
    language = Counter()
    domain = Counter()
    for (lang, dom), value in allocated.items():
        language[lang] += value
        domain[dom] += value
    return {
        "total": total,
        "language_share": {key: language[key] / total for key in ("pl", "en")},
        "domain_share": {key: domain[key] / total for key in domains},
    }


class SelectionTests(unittest.TestCase):
    def test_integer_targets(self):
        domains = domain_targets()
        self.assertEqual(sum(domains.values()), 100_000_000)
        self.assertEqual(sum(planner.LANGUAGE_TARGET.values()), 100_000_000)
        self.assertEqual(list(domains), list(planner.DOMAIN_TARGET))

    def test_prefix_mask_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 900 token ids, each token's bytes are b"x".
            ids = [8 + (index % 10) for index in range(900)]
            (root / "tokens-000.bin").write_bytes(
                struct.pack("<" + "H" * len(ids), *ids))
            table = {index: b"x" for index in range(8, 18)}
            table.update({index: b"" for index in range(8)})
            rows = []
            offset = 0
            for ord_, count in enumerate((200, 300, 400)):
                rows.append({
                    "block_id": 0, "ordinal": ord_, "segment_id": f"s{ord_}",
                    "source_tokens": count, "text_bytes": count,
                    "content_sha256": "0" * 64,
                    "source_id": "test", "group_id": "g",
                    "language": "pl", "domain": "math", "shard":
                    "tokens-000.bin", "offset": offset, "natural_bytes": count,
                })
                offset += count
            # The selector only reconstructs a truncated row; use a real shard
            # covering the requested prefix and a correct hash for that prefix.
            import hashlib
            raw = b"x" * 200
            rows[0]["content_sha256"] = hashlib.sha256(raw).hexdigest()
            selected = planner.select_cell(
                rows, 650, table, cell={"name": "pl:math", "root": root})
            self.assertEqual(sum(row["take_tokens"] for row in selected), 650)
            self.assertEqual(selected[0]["take_tokens"], 200)
            self.assertEqual(selected[1]["take_tokens"], 300)
            self.assertEqual(selected[2]["take_tokens"], 150)
            self.assertTrue(selected[2]["truncated"])
            self.assertEqual(selected[2]["text_bytes"], 150)

    def test_order_and_prefix_balance(self):
        selected = []
        quota = {"pl:math": 5000, "pl:history": 2500, "en:literature": 2500}
        block_id = 0
        for cell, count in (("pl:math", 5000), ("pl:history", 2500),
                            ("en:literature", 2500)):
            language, domain = cell.split(":")
            for index in range(count // 50):
                selected.append({
                    "block_id": block_id,
                    "ordinal": 0,
                    "segment_id": f"s{block_id}",
                    "take_tokens": 50,
                    "language": language,
                    "domain": domain,
                    "content_sha256": "0" * 64,
                    "natural_bytes": 50,
                    "source_tokens": 50,
                    "text_bytes": 50,
                    "source_id": "test",
                    "group_id": "g",
                })
                block_id += 1
        ordered, _ = planner.order_blocks(selected, quota, 10000)
        self.assertEqual(sum(block["tokens"] for block in ordered), 10000)
        self.assertEqual(len({block["block_id"] for block in ordered}),
                         len(ordered))
        prefix = planner.prefix_shares(
            ordered, 10000, {"pl": 7500, "en": 2500},
            {"math": 0.5, "history": 0.25, "literature": 0.25}, 5000)
        self.assertLessEqual(prefix["max_domain_error_pp"], 1.0)
        self.assertLessEqual(prefix["max_language_error_pp"], 1.0)


    def test_pl_stem_cycle_shift_preserves_marginals(self):
        domains = domain_targets()
        capacity = {}
        for language in ("pl", "en"):
            for domain in planner.DECLARED_DOMAINS:
                capacity[(language, domain)] = domains[domain]
        capacity[("pl", "math")] = 3_000_000
        capacity[("pl", "physical_science")] = 2_000_000
        capacity[("pl", "social_science")] = 35_000_000
        capacity[("en", "social_science")] = 2_000_000
        solved = planner.transport(capacity, planner.LANGUAGE_TARGET, domains)
        self.assertTrue(solved["feasible"])
        allocation, shifts = planner.prefer_pl_stem(
            solved["allocation"], capacity, planner.LANGUAGE_TARGET, domains)
        self.assertGreater(allocation[("pl", "math")], 0)
        self.assertGreater(allocation[("pl", "physical_science")], 0)
        self.assertEqual(sum(allocation[("pl", d)] for d in domains),
                         planner.LANGUAGE_TARGET["pl"])
        self.assertEqual(sum(allocation[("en", d)] for d in domains),
                         planner.LANGUAGE_TARGET["en"])
        for domain in domains:
            self.assertEqual(allocation[("pl", domain)] +
                             allocation[("en", domain)], domains[domain])
        self.assertTrue(shifts)

    def test_hash_order_and_cursor(self):
        plan = {"schema": planner.SCHEMA, "target_tokens": 100,
                "blocks": [{"block_id": 1}], "cursor": {"start_block_index": 0}}
        first = planner.sha(plan)
        plan2 = json.loads(json.dumps(plan))
        self.assertEqual(first, planner.sha(plan2))
        plan2["blocks"].append({"block_id": 2})
        self.assertNotEqual(first, planner.sha(plan2))
        self.assertEqual(planner.sha(plan["cursor"]),
                         planner.sha({"start_block_index": 0}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
