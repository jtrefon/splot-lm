"""Adversarial contract tests for T0051 fail-closed provenance and dedup."""
import json
import tempfile
import unittest
from pathlib import Path

from pretraining_corpus import provenance as prov


def item(**overrides):
    values = dict(
        source_id="wl-test", source_family="wolne-lektury",
        source_revision="sha256:" + "a" * 64,
        record_id="lalka", item_sha256="b" * 64,
        item_url="https://wolnelektury.pl/media/book/epub/lalka.epub",
        text=("Zażółć gęślą jaźń. " * 40), language="pl",
        domain="literature", subdomain="powieść", genre="powieść",
        license_id="PD", license_version="",
        license_url="https://wolnelektury.pl/info/o-projekcie/",
        license_evidence_sha256="c" * 64,
        license_basis="author death 1912; life+70",
        attribution="Bolesław Prus, Lalka; Wolne Lektury",
        author="Bolesław Prus", author_death_year=1912,
        translator_death_years=(), edition="WL EPUB",
        territorial_basis="Poland life+70", derivation="original",
        parent_record_id="", family_keys=("wl:author:prus",),
        group_id="wl:author:prus", retrieved_utc="2026-11-30",
        raw_bytes=1000, source_url="https://wolnelektury.pl/",
        notes="",
    )
    values.update(overrides)
    return prov.SourceItem(**values)


class AdmissionTests(unittest.TestCase):
    def test_valid_pd_item_is_admitted(self):
        self.assertEqual(prov.validate_item(item()), [])

    def test_ambiguous_and_unversioned_licences_are_rejected(self):
        for licence in ("Various open data", "CC-By", "CC BY", "CC-BY-SA-4.0",
                        "CC-BY-NC-4.0", "CC-BY-ND-4.0", "GFDL", "unknown"):
            reasons = prov.validate_item(item(license_id=licence))
            self.assertTrue(reasons, licence)

    def test_exact_licence_version_and_url_are_required(self):
        self.assertTrue(prov.validate_item(item(license_id="CC-BY-4.0",
                                                license_version="3.0",
                                                license_url="https://creativecommons.org/licenses/by/4.0/")))
        self.assertTrue(prov.validate_item(item(license_id="CC-BY-4.0",
                                                license_version="4.0",
                                                license_url="https://example.org/by")))

    def test_missing_item_or_licence_evidence_is_rejected(self):
        self.assertTrue(prov.validate_item(item(license_evidence_sha256="")))
        self.assertTrue(prov.validate_item(item(item_sha256="not-a-hash")))

    def test_mutable_revision_is_rejected(self):
        for revision in ("main", "HEAD", "2026-11-30", "git:main"):
            self.assertTrue(prov.validate_item(item(source_revision=revision)), revision)

    def test_pd_requires_death_year_and_life_plus_70(self):
        self.assertTrue(prov.validate_item(item(author_death_year=None)))
        self.assertTrue(prov.validate_item(item(author_death_year=1960)))
        self.assertEqual(prov.validate_item(item(author_death_year=1912)), [])

    def test_provider_pd_needs_no_death_but_needs_basis(self):
        value = item(license_id="PD-PROVIDER", author_death_year=None,
                     license_basis="provider states parliamentary data is public domain")
        self.assertEqual(prov.validate_item(value), [])
        self.assertTrue(prov.validate_item(
            item(license_id="PD-PROVIDER", author_death_year=None, license_basis="")))

    def test_translation_requires_public_domain_translator(self):
        value = item(derivation="translation", translator_death_years=())
        self.assertTrue(prov.validate_item(value))
        value = item(derivation="translation", translator_death_years=(1960,))
        self.assertTrue(prov.validate_item(value))
        value = item(derivation="translation", translator_death_years=(1890,))
        self.assertEqual(prov.validate_item(value), [])

    def test_group_must_be_a_declared_family(self):
        self.assertTrue(prov.validate_item(item(family_keys=("other",))))

    def test_domain_language_and_size_are_closed(self):
        self.assertTrue(prov.validate_item(item(domain="physics")))
        self.assertTrue(prov.validate_item(item(language="de")))
        self.assertTrue(prov.validate_item(item(text="short")))

    def test_credentials_and_email_are_redacted_before_hashing(self):
        text, counts = prov.redact("mail a@b.pl key AKIA" + "A" * 16)
        self.assertIn("[redacted:email]", text)
        self.assertIn("[redacted:aws-access-key]", text)
        self.assertEqual(counts["email"], 1)
        self.assertEqual(prov.validate_item(item(text="Zażółć. " * 40 + " a@b.pl")), [])

    def test_control_characters_are_rejected_after_clean(self):
        value = item(text=("Zażółć. " * 40) + "\x00")
        self.assertTrue(prov.validate_item(value))


class SplitAndGroupTests(unittest.TestCase):
    def test_split_is_deterministic_and_group_bound(self):
        self.assertEqual(prov.split_for("wl:author:prus"), prov.split_for("wl:author:prus"))
        self.assertGreater(len({prov.split_for(f"wl:author:{i}") for i in range(200)}), 1)
        counts = {"train": 0, "validation": 0, "test": 0}
        for index in range(20000):
            counts[prov.split_for(f"group-{index}")] += 1
        self.assertTrue(0.975 < counts["train"] / 20000 < 0.985)
        self.assertTrue(0.008 < counts["validation"] / 20000 < 0.012)
        self.assertTrue(0.008 < counts["test"] / 20000 < 0.012)

    def test_family_key_is_normalised(self):
        self.assertEqual(prov.family_key(" Author ", "Dzieło  X"),
                         "author:dzieło-x")

    def test_doc_id_binds_source_revision_and_record(self):
        first = item()
        self.assertEqual(first.doc_id, item().doc_id)
        self.assertNotEqual(first.doc_id, item(record_id="other").doc_id)
        self.assertNotEqual(first.doc_id, item(source_revision="sha256:" + "d" * 64).doc_id)


class DedupTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="splot-t0051-dedup-"))
        self.dedup = prov.DiskDedup(self.directory / "dedup.sqlite")

    def tearDown(self):
        self.dedup.close()

    def test_exact_duplicate_is_rejected(self):
        text = "Zażółć gęślą jaźń. " * 40
        self.assertEqual(self.dedup.check_and_add("a", text)["status"], "admitted")
        self.assertEqual(self.dedup.check_and_add("b", text)["status"], "exact")

    def test_normalised_duplicate_is_rejected(self):
        text = "Zażółć gęślą jaźń. " * 40
        self.dedup.check_and_add("a", text)
        self.assertEqual(self.dedup.check_and_add(
            "b", "  " + text.upper().replace(".", " . ") + "  ")["status"], "normalized")

    def test_near_duplicate_is_rejected_and_distinct_text_is_kept(self):
        base = "".join(f"Ala ma kota numer {i} i pies ma kota numer {i}. "
                       for i in range(120))
        self.dedup.check_and_add("a", base)
        near = base + " Dodatkowe zdanie na końcu."
        self.assertEqual(self.dedup.check_and_add("b", near)["status"], "near")
        distinct = "".join(f"Zdarzenie numer {i} opisuje inne zjawisko. "
                           for i in range(60))
        self.assertEqual(self.dedup.check_and_add("c", distinct)["status"], "admitted")

    def test_short_documents_use_exact_only_and_are_deterministic(self):
        text = "Krótki tekst bez trzynastu słów."
        self.assertEqual(self.dedup.check_and_add("a", text)["status"], "admitted")
        self.assertEqual(self.dedup.check_and_add("b", text)["status"], "exact")


class BuildTests(unittest.TestCase):
    def test_build_is_atomic_and_reports_coverage(self):
        directory = Path(tempfile.mkdtemp(prefix="splot-t0051-build-"))
        out = directory / "attempt"
        docs = [item(record_id=f"r{i}", group_id=f"wl:author:prus",
                     family_keys=("wl:author:prus",),
                     text=(f"Dokument {i}. " + "Zażółć gęślą jaźń. " * 30))
                for i in range(5)]
        summary = prov.build(docs, out, max_bytes=10 * 1024 * 1024,
                             dedup_path=directory / "dedup.sqlite")
        self.assertTrue((out / "reservoir.jsonl").is_file())
        self.assertTrue((out / "build-summary.json").is_file())
        self.assertFalse((directory / "attempt.tmp").exists())
        self.assertEqual(summary["stats"]["admitted"], 5)
        self.assertEqual(summary["coverage"]["domain_count"], 1)
        self.assertEqual(len({row["split"] for row in map(json.loads,
                          (out / "reservoir.jsonl").read_text().splitlines())}), 1)
        with self.assertRaises(FileExistsError):
            prov.build(docs, out, max_bytes=1, dedup_path=directory / "d2.sqlite")

    def test_build_rejects_inadmissible_and_duplicate_items(self):
        directory = Path(tempfile.mkdtemp(prefix="splot-t0051-build-"))
        out = directory / "attempt"
        docs = [item(), item(record_id="copy"), item(license_id="Various open data")]
        summary = prov.build(docs, out, max_bytes=10 * 1024 * 1024,
                             dedup_path=directory / "dedup.sqlite")
        self.assertEqual(summary["stats"]["admitted"], 1)
        self.assertEqual(summary["stats"]["exact"], 1)
        self.assertEqual(summary["stats"]["rejected"], 2)

    def test_coverage_gate_is_blocked_when_pl_share_is_low(self):
        coverage = {"bytes": 100_000_000, "domain_count": 12, "family_count": 8,
                    "pl_natural_language_share": 0.10,
                    "held_bytes": {"pl": 500_000, "en": 500_000}}
        gate = prov.coverage_gate(coverage, min_tokens=10_000_000,
                                  bytes_per_token=3.5)
        self.assertEqual(gate["status"], "blocked")
        self.assertFalse(gate["checks"]["pl_share"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
