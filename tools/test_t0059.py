"""Contract tests for T0059 near-dedup and transitive component helpers."""
import random
import unittest

from t0059_corpus import UnionFind, jaccard, minhash, shingles


def near_text(seed, edits=1):
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(200)]
    changed = list(words)
    for _ in range(edits):
        changed[rng.randrange(len(changed))] = f"x{rng.randrange(10000)}"
    return " ".join(words), " ".join(changed)


class NearDedupTests(unittest.TestCase):
    def test_seeded_near_duplicate_recall(self):
        for seed in range(20):
            left, right = near_text(seed)
            self.assertGreaterEqual(jaccard(left, right), 0.80)

    def test_minhash_is_deterministic(self):
        left, _ = near_text(1)
        self.assertEqual(minhash(left), minhash(left))

    def test_heavy_edit_is_not_near(self):
        left = " ".join(f"w{i}" for i in range(200))
        right = " ".join(f"z{i}" for i in range(200))
        self.assertLess(jaccard(left, right), 0.80)


class ComponentTests(unittest.TestCase):
    def test_transitive_chain_is_one_component(self):
        uf = UnionFind()
        uf.union("doc:a", "k:author:x")
        uf.union("doc:b", "k:author:x")
        uf.union("doc:c", "k:work:y")
        uf.union("doc:b", "k:work:y")
        roots = {uf.find(x) for x in ("doc:a", "doc:b", "doc:c")}
        self.assertEqual(len(roots), 1)

    def test_disjoint_families_stay_separate(self):
        uf = UnionFind()
        uf.union("a", "k:1")
        uf.union("b", "k:2")
        self.assertNotEqual(uf.find("a"), uf.find("b"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
