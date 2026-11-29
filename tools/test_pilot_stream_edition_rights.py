"""Stdlib tests for T0042 edition-rights metadata reconciliation."""
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import pilot_stream_edition_rights as rights


POLICY_HTML = """<html><head><title>Zasady wykorzystania</title></head><body>
<p>Na Wolnych Lekturach udostępnione są utwory znajdujące się w domenie publicznej
lub na wolnej licencji.</p>
<p>Utwory w domenie publicznej można wykorzystywać bez ograniczeń.</p>
</body></html>""".encode()


def xml_part(creator="Prus, Bolesław", title="Lalka, tom pierwszy",
             editor="Sekuła, Aleksandra"):
    return f"""<utwor><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description><dc:creator xmlns:dc="http://purl.org/dc/elements/1.1/">{creator}</dc:creator>
<dc:title xmlns:dc="http://purl.org/dc/elements/1.1/">{title}</dc:title>
<dc:contributor.editor xmlns:dc="http://purl.org/dc/elements/1.1/">{editor}</dc:contributor.editor>
<dc:language xmlns:dc="http://purl.org/dc/elements/1.1/">pol</dc:language>
</rdf:Description></rdf:RDF></utwor>""".encode()


class FakeResponse:
    def __init__(self, data, status=200):
        self.data = data
        self.status = status

    def read(self, size=-1):
        return self.data if size < 0 else self.data[:size]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeOpener:
    def __init__(self, data):
        self.data = data

    def open(self, request, timeout=45):
        return FakeResponse(self.data)


class EditionRightsTests(unittest.TestCase):
    def test_endpoint_allowlist(self):
        rights.validate_url(rights.POLICY_URL)
        rights.validate_url("https://query.wikidata.org/sparql?query=x")
        for bad in ("http://wolnelektury.pl/info/zasady-wykorzystania/",
                    "https://wolnelektury.pl/katalog/lektura/lalka/",
                    "https://example.com/sparql",
                    "https://www.wikidata.org/wiki/Special:EntityData/Q1.json"):
            with self.assertRaises(rights.RightsError):
                rights.validate_url(bad)

    def test_policy_statement_and_false_positive(self):
        title, text = rights.policy_text(POLICY_HTML)
        self.assertIn("Zasady", title)
        self.assertTrue(rights.policy_statement(text))
        generic = "Kolekcje edukacyjne twórców przechodzących do domeny publicznej."
        self.assertEqual(rights.policy_statement(generic), [])

    def test_oversize_redirect_count_and_private_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = rights.MetadataClient(tmp, max_response=10)
            with mock.patch.object(rights.urllib.request, "build_opener",
                                   return_value=FakeOpener(b"x" * 11)):
                with self.assertRaises(rights.RightsError):
                    client.fetch(rights.POLICY_URL, "policy")
            client = rights.MetadataClient(tmp, max_requests=1)
            with mock.patch.object(rights.urllib.request, "build_opener",
                                   return_value=FakeOpener(b"ok")):
                client.fetch(rights.POLICY_URL, "policy1")
                with self.assertRaises(rights.RightsError):
                    client.fetch(rights.POLICY_URL, "policy2")
            client = rights.MetadataClient(tmp, max_private=1)
            with mock.patch.object(rights.urllib.request, "build_opener",
                                   return_value=FakeOpener(b"ok")):
                with self.assertRaises(rights.RightsError):
                    client.fetch(rights.POLICY_URL, "policy3")
            client = rights.MetadataClient(tmp)
            opener = mock.Mock()
            opener.open.side_effect = urllib.error.HTTPError(
                rights.POLICY_URL, 302, "redirect", {}, None)
            with mock.patch.object(rights.urllib.request, "build_opener",
                                   return_value=opener):
                with self.assertRaises(rights.RightsError):
                    client.fetch(rights.POLICY_URL, "policy4")

    def test_edition_metadata_only(self):
        metadata = rights.edition_metadata([xml_part()])
        self.assertEqual(metadata["creator"], ["Prus, Bolesław"])
        self.assertEqual(metadata["editors"], ["Sekuła, Aleksandra"])
        self.assertEqual(metadata["language"], ["pol"])
        self.assertIn("motyw", metadata["annotation_exclusions"])
        self.assertNotIn("Lalka", json.dumps(metadata["annotation_exclusions"]))

    def test_author_disambiguation_and_assessment(self):
        authors = {
            "Q1": {"qid": "Q1", "names": ["Bolesław Prus"], "death": "1912-05-19T00:00:00Z"},
            "Q2": {"qid": "Q2", "names": ["Bolesław Prus"], "death": "2000-01-01T00:00:00Z"},
        }
        self.assertEqual(rights._select_author(authors, "Prus, Bolesław", 1912)["qid"], "Q1")
        self.assertIsNone(rights._select_author(authors, "Prus, Bolesław", 1911))
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp)
            (private / "parts" / "pl-train-lalka").mkdir(parents=True)
            (private / "parts" / "pl-train-lalka" / "part.xml").write_bytes(xml_part())
            registry = {"sources": [{
                "candidate_id": "pl-train-lalka", "language": "pl", "split": "train",
                "title": "Lalka", "author": "Bolesław Prus",
                "source_url": "https://wolnelektury.pl/katalog/lektura/lalka/",
                "revision": "local-sha256:x"}]}
            registry_path = private / "registry.json"
            registry_path.write_text(json.dumps(registry))
            candidates = {"candidates": [{"author": "Bolesław Prus",
                                          "author_death_year": 1912}]}
            candidates_path = private / "candidates.json"
            candidates_path.write_text(json.dumps(candidates))
            policy = {"url": rights.POLICY_URL, "sha256": "x", "bytes": 1,
                      "title": "policy", "statement": ["utwory w domenie publicznej"]}
            result = rights.assess_editions(
                private, registry_path, policy, authors,
                candidate_registry_path=candidates_path)
            self.assertEqual(result["gate"], "passed")
            self.assertEqual(result["works"][0]["status"], "cleared_current")
            self.assertEqual(result["works"][0]["authority"]["qid"], "Q1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
