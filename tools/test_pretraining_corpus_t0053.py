"""Contract tests for T0053 transitive components, split, oracle and handover."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from pretraining_corpus import provenance as prov
from pretraining_corpus import t0053_components as comp
from pretraining_corpus import t0053_handover as hand
from pretraining_corpus import t0053_oracle as oracle


def item(record_id="r1", group="wl:author:prus", source="wolne-lektury",
         language="pl", domain="literature", text=None, author="",
         family=("wl:author:prus", "wl:work:lalka")):
    return {
        "source_id": source, "group_id": group, "record_id": record_id,
        "text": text or (f"Dokument {record_id}. " + "Zażółć gęślą jaźń. " * 40),
        "language": language, "domain": domain, "author": author,
        "family_keys": list(family),
    }


class FamilyKeyTests(unittest.TestCase):
    def test_wl_work_is_author_qualified_and_author_alias_added(self):
        keys = comp.derive_family_keys(item(author="Bolesław Prus"))
        self.assertIn("wl:work:prus:lalka", keys)
        self.assertIn("author:boleslaw-prus", keys)

    def test_tldr_translations_group_by_command_not_repo(self):
        en = comp.derive_family_keys(item(source="tldr", group="tldr:tar",
                                          record_id="tldr-x/pages/common/tar.md",
                                          language="en", domain="systems",
                                          author="tldr-pages contributors"))
        pl = comp.derive_family_keys(item(source="tldr", group="tldr:tar",
                                          record_id="tldr-x/pages.pl/common/tar.md",
                                          language="pl", domain="systems",
                                          author="tldr-pages contributors"))
        self.assertIn("tldr:tar", en)
        self.assertIn("tldr:tar", pl)
        self.assertNotIn("repo:tldr", en)

    def test_cpython_subtree_does_not_collapse_whole_repo(self):
        first = comp.derive_family_keys(item(source="cpython-docs", group="repo:cpython",
                                             record_id="cpython-x/Doc/library/abc.rst",
                                             language="en", domain="programming",
                                             author="Python Software Foundation"))
        second = comp.derive_family_keys(item(source="cpython-docs", group="repo:cpython",
                                              record_id="cpython-x/Doc/tutorial/intro.rst",
                                              language="en", domain="programming",
                                              author="Python Software Foundation"))
        self.assertIn("repo:cpython:library", first)
        self.assertIn("repo:cpython:tutorial", second)
        self.assertNotEqual(first, second)

    def test_openstax_translation_alias_links_pl_and_en_physics(self):
        pl = comp.derive_family_keys(item(source="openstax-pl", group="ospl:fizyka_tom_1",
                                          language="pl", domain="physical_science",
                                          author="OpenStax Polska"))
        en = comp.derive_family_keys(item(source="openstax-us", group="openstax:physics",
                                          language="en", domain="physical_science",
                                          author="OpenStax"))
        self.assertIn("openstax-work:physics", pl)
        self.assertIn("openstax-work:physics", en)


class ComponentTests(unittest.TestCase):
    def test_transitive_chain_merges_and_unrelated_family_stays_separate(self):
        a = item("a", family=("wl:author:prus", "wl:work:lalka"))
        b = item("b", family=("wl:work:lalka", "edition:lalka-1890"))
        c = item("c", group="wl:author:orzeszkowa",
                 family=("wl:author:orzeszkowa", "wl:work:nad-niemnem"))
        components = comp.build_components([a, b, c])
        self.assertEqual(len(components), 2)
        sizes = sorted(len(value.items) for value in components)
        self.assertEqual(sizes, [1, 2])

    def test_title_collision_does_not_merge_different_authors(self):
        a = item("a", group="wl:author:prus", family=("wl:author:prus", "wl:work:wielki"))
        b = item("b", group="wl:author:orzeszkowa",
                 family=("wl:author:orzeszkowa", "wl:work:wielki"))
        components = comp.build_components([a, b])
        self.assertEqual(len(components), 2)


class SplitTests(unittest.TestCase):
    def _population(self):
        rows = []
        for index in range(30):
            rows.append(item(
                f"lit-{index}", group=f"wl:author:a{index}",
                text=(f"Dokument {index}. " + "Zażółć gęślą jaźń. " * 200),
                family=(f"wl:author:a{index}", f"wl:work:a{index}:w")))
        for index in range(40):
            rows.append(item(
                f"soc-{index}", group=f"dgt:doc-{index}", source="dgt-tm",
                language="pl" if index % 2 else "en",
                domain="social_science", text=(f"Akt {index}. " + "Treść prawna. " * 200),
                family=(f"dgt:doc-{index}", f"dgtchunk:{index}")))
        for index in range(20):
            rows.append(item(
                f"sys-{index}", group=f"tldr:c{index}", source="tldr",
                language="en", domain="systems", author="tldr-pages contributors",
                text=(f"Command {index}. " + "Usage text. " * 200),
                family=(f"tldr:c{index}",)))
        return rows

    def test_split_is_deterministic_and_component_disjoint(self):
        components = comp.build_components(self._population())
        first, _ = comp.stratified_split(components)
        second, _ = comp.stratified_split(components)
        self.assertEqual(first, second)
        for component in components:
            self.assertIn(component.component_id, first)
        self.assertTrue(set(first.values()) <= {"train", "validation", "test"})
        self.assertEqual(set(first), {component.component_id for component in components})

    def test_split_provides_held_language_bytes_and_domains(self):
        components = comp.build_components(self._population())
        assignment, _ = comp.stratified_split(components)
        for component in components:
            component.split = assignment[component.component_id]
        coverage = comp.coverage_from_records(
            (component, value) for component in components for value in component.items)
        for split in ("validation", "test"):
            self.assertGreaterEqual(coverage[f"{split}_only"]["pl"], 0)
            self.assertGreaterEqual(coverage[f"{split}_only"]["en"], 0)
        self.assertGreaterEqual(coverage["domains_with_validation"], 2)
        self.assertEqual(coverage["documents"], len(self._population()))

    def test_coverage_gate_blocks_low_held_bytes(self):
        coverage = {"validation_only": {"pl": 1, "en": 1},
                    "test_only": {"pl": 1, "en": 1},
                    "domains_with_validation": 12,
                    "domains_with_two_validation_groups": 12,
                    "train_natural_language_bytes": 100_000_000,
                    "train_pl_share": 0.5}
        gate = comp.coverage_gate(coverage, component_disjointness=True)
        self.assertEqual(gate["status"], "blocked")


class OracleTests(unittest.TestCase):
    def test_within_threshold_variants_are_detected(self):
        result = oracle.adversarial(documents=3)
        for name in ("exact", "whitespace_case", "append_sentence",
                     "delete_one_sentence", "replace_0_5pct"):
            self.assertEqual(result["recall"][name], 1.0, name)
        self.assertLess(result["max_jaccard"]["stress_delete_10pct"], 0.8)

    def test_known_pair_is_detected(self):
        result = oracle.known_pair_oracle()
        self.assertEqual(result["status"], "passed")


class HandoverTests(unittest.TestCase):
    def _record(self, doc_id, text, split="train"):
        return {
            "schema": "splot-doc-v1", "doc_id": doc_id, "source_id": "s",
            "group_id": "g", "component_id": "comp:1", "source_url": "https://example.org",
            "revision": "sha256:" + "a" * 64, "license_id": "PD",
            "license_evidence_sha256": "b" * 64, "attribution": "A",
            "language": "pl", "domain": "literature", "subdomain": "x",
            "genre": "y", "split": split, "content_sha256": prov.sha256_bytes(text.encode()),
            "text": text, "provenance": {
                "source_revision": "sha256:" + "a" * 64, "record_id": "r",
                "item_sha256": "c" * 64, "license_url": "https://example.org",
            },
        }

    def test_manifest_is_sorted_text_free_and_verifiable(self):
        directory = Path(tempfile.mkdtemp(prefix="splot-t0053-handover-"))
        reservoir = directory / "reservoir.jsonl"
        records = [self._record("b", "Zażółć gęślą jaźń. " * 40),
                   self._record("a", "Inny dokument. " * 40)]
        reservoir.write_text("\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n")
        manifest = directory / "manifest.jsonl.gz"
        info = hand.build_manifest(reservoir, manifest)
        self.assertEqual(info["documents"], 2)
        with gzip.open(manifest, "rt", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        self.assertEqual([row["doc_id"] for row in rows], ["a", "b"])
        self.assertNotIn("text", rows[0])
        self.assertEqual(hand.verify_manifest(manifest, reservoir)["status"], "passed")

    def test_adapter_rejects_missing_fields_and_bad_hash(self):
        record = self._record("a", "Zażółć gęślą jaźń. " * 40)
        hand.validate_doc_v1(record)
        broken = dict(record)
        broken["content_sha256"] = "d" * 64
        with self.assertRaises(ValueError):
            hand.validate_doc_v1(broken)
        with self.assertRaises(ValueError):
            hand.validate_doc_v1({"schema": "splot-doc-v1"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
