"""Edition-specific rights reconciliation for the frozen T0036 corpus.

Metadata-only network access: one official Wolne Lektury rights-policy page and
one official Wikidata SPARQL author query. Redirects are rejected, endpoints are
exact-path allowlisted, and request/response/aggregate/private caps are checked
before writes. No corpus text, preview API or item-page scraping is performed.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

ALLOWED_ENDPOINTS = {
    ("wolnelektury.pl", "/info/zasady-wykorzystania/"),
    ("query.wikidata.org", "/sparql"),
}
MAX_NEW_REQUESTS = 12
MAX_RESPONSE_BYTES = 128 * 1024
MAX_COMBINED_BYTES = 1536 * 1024
MAX_PRIVATE_BYTES = 128 * 1024 * 1024
TIMEOUT = 45
POLICY_URL = "https://wolnelektury.pl/info/zasady-wykorzystania/"
SPARQL_URL = "https://query.wikidata.org/sparql"
AUTHOR_NAMES = (
    '"Bolesław Prus"@pl', '"Władysław Reymont"@pl',
    '"Władysław Stanisław Reymont"@pl', '"Stefan Żeromski"@pl',
    '"Eliza Orzeszkowa"@pl', '"Henryk Sienkiewicz"@pl',
    '"Józef Ignacy Kraszewski"@pl', '"Jane Austen"@en',
    '"Mary Shelley"@en', '"Arthur Conan Doyle"@en', '"H. G. Wells"@en',
    '"Lewis Carroll"@en', '"Charlotte Brontë"@en', '"Herman Melville"@en',
    '"Nathaniel Hawthorne"@en',
)
SPARQL_QUERY = (
    "SELECT DISTINCT ?person ?name ?death WHERE { VALUES ?name { "
    + " ".join(AUTHOR_NAMES)
    + " } ?person rdfs:label ?name . ?person wdt:P31 wd:Q5 . "
      "OPTIONAL { ?person wdt:P570 ?death . } }"
)


class RightsError(ValueError):
    pass


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_url(url: str) -> None:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or (parsed.hostname, parsed.path) not in ALLOWED_ENDPOINTS:
        raise RightsError("metadata URL is not an allowlisted official endpoint")
    if parsed.username or parsed.password:
        raise RightsError("metadata URL must not contain credentials")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RightsError(f"redirect rejected: HTTP {code}")


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def policy_text(data: bytes) -> tuple[str, str]:
    html = data.decode("utf-8", errors="replace")
    title = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    parser = _Text()
    parser.feed(html)
    return (re.sub(r"\s+", " ", title.group(1)).strip() if title else "",
            re.sub(r"\s+", " ", " ".join(parser.parts)).strip())


def policy_statement(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    patterns = (
        r"utw[oó]r[^.]{0,220}(domenie publicznej|domena publiczna)",
        r"tekst[^.]{0,220}(domenie publicznej|domena publiczna)",
        r"(domena publiczna)[^.]{0,220}(utw[oó]r|tekst)",
        r"licencj[^.]{0,180}(cc by|cc0|domena publiczna)",
    )
    found = []
    for sentence in sentences:
        lower = sentence.casefold()
        if any(re.search(pattern, lower) for pattern in patterns):
            cleaned = sentence.strip()
            if cleaned and cleaned not in found:
                found.append(cleaned)
    return found


class MetadataClient:
    """Bounded metadata-only HTTPS client with redirect and cap enforcement."""

    def __init__(self, private_root, *, max_requests: int = MAX_NEW_REQUESTS,
                 max_response: int = MAX_RESPONSE_BYTES,
                 max_combined: int = MAX_COMBINED_BYTES,
                 max_private: int = MAX_PRIVATE_BYTES,
                 timeout: int = TIMEOUT):
        self.root = Path(private_root)
        self.max_requests = max_requests
        self.max_response = max_response
        self.max_combined = max_combined
        self.max_private = max_private
        self.timeout = timeout
        self.requests = 0
        self.combined = 0
        self.records = []

    def _private_bytes(self) -> int:
        return sum(path.stat().st_size for path in self.root.rglob("*")
                   if path.is_file())

    def fetch(self, url: str, label: str) -> dict:
        validate_url(url)
        if self.requests >= self.max_requests:
            raise RightsError("metadata request cap reached")
        private_now = self._private_bytes()
        if private_now > self.max_private:
            raise RightsError("private cap already exceeded")
        opener = urllib.request.build_opener(_NoRedirect)
        request = urllib.request.Request(url, headers={"User-Agent": "splot-t0042/1.0"})
        try:
            with opener.open(request, timeout=self.timeout) as response:
                if response.status != 200:
                    raise RightsError(f"metadata HTTP status {response.status}")
                data = response.read(self.max_response + 1)
        except RightsError:
            raise
        except urllib.error.HTTPError as exc:
            raise RightsError(f"metadata HTTP error {exc.code}") from exc
        if len(data) > self.max_response:
            raise RightsError("metadata response exceeds 128 KiB cap")
        if self.combined + len(data) > self.max_combined:
            raise RightsError("metadata combined cap would be exceeded")
        metadata = {"schema": "splot-T0042-metadata-v1",
                    "label": label, "url": url, "retrieved_at_utc": _utc(),
                    "bytes": len(data), "sha256": _sha(data),
                    "content_type": "json" if label.startswith("wikidata") else "html"}
        estimate = len(json.dumps(metadata, indent=2, sort_keys=True)) + 256
        if private_now + len(data) + estimate > self.max_private:
            raise RightsError("private cap would be exceeded before write")
        target_dir = self.root / "rights" / "metadata"
        target_dir.mkdir(parents=True, exist_ok=True)
        page = target_dir / f"{label}.data.{metadata['content_type']}"
        page.write_bytes(data)
        meta = target_dir / f"{label}.meta.json"
        meta.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
        self.requests += 1
        self.combined += len(data)
        self.records.append(metadata)
        return {**metadata, "data": data, "page": page, "meta": meta}

    def fetch_policy(self) -> dict:
        record = self.fetch(POLICY_URL, "wolne-policy")
        title, text = policy_text(record["data"])
        return {**record, "title": title, "text": text,
                "statement": policy_statement(text)}

    def fetch_authors(self) -> dict:
        query = urllib.parse.urlencode({"query": SPARQL_QUERY, "format": "json"})
        url = f"{SPARQL_URL}?{query}"
        record = self.fetch(url, "wikidata-authors")
        value = json.loads(record["data"].decode("utf-8"))
        authors = {}
        for binding in value.get("results", {}).get("bindings", []):
            uri = binding.get("person", {}).get("value", "")
            name = binding.get("name", {}).get("value", "")
            death = binding.get("death", {}).get("value")
            qid = uri.rsplit("/", 1)[-1] if "/entity/" in uri else None
            if not qid or not name:
                continue
            entity = authors.setdefault(qid, {"qid": qid, "names": set(),
                                              "death": death})
            entity["names"].add(name)
            if death:
                entity["death"] = death
        for entity in authors.values():
            entity["names"] = sorted(entity["names"])
        return {**record, "authors": authors}


def edition_metadata(parts) -> dict:
    """Extract only RDF/edition metadata fields from frozen XML parts."""
    import xml.etree.ElementTree as ET

    wanted = ("creator", "title", "contributor.editor",
              "contributor.technical_editor", "contributor.translator",
              "date", "publisher", "language", "relation.isPartOf",
              "relation.hasPart", "type", "subject.genre")
    values = {key: [] for key in wanted}
    for data in parts:
        root = ET.fromstring(data)
        for element in root.iter():
            tag = element.tag.rsplit("}", 1)[-1]
            if tag in values:
                text = " ".join("".join(element.itertext()).split())
                if text and text not in values[tag]:
                    values[tag].append(text)
    return {
        "creator": values["creator"], "title": values["title"],
        "editors": values["contributor.editor"],
        "technical_editors": values["contributor.technical_editor"],
        "translators": values["contributor.translator"],
        "edition_date": values["date"], "publisher": values["publisher"],
        "language": values["language"], "part_of": values["relation.isPartOf"],
        "has_part": values["relation.hasPart"], "types": values["type"],
        "genres": values["subject.genre"],
        "annotation_exclusions": ["motyw", "przypisy", "slowo_obce",
                                  "nota_red", "uwaga", "ilustracja",
                                  "begin", "end"],
    }


def _surname(name: str) -> str:
    if "," in name:
        return name.split(",", 1)[0].strip().casefold()
    return name.split()[-1].casefold()


def _death_year(entity: dict):
    death = entity.get("death")
    if not isinstance(death, str) or len(death) < 4 or not death[:4].isdigit():
        return None
    return int(death[:4])


def _select_author(authors, author_name, expected_year):
    surname = _surname(author_name)
    matches = []
    for entity in authors.values():
        if _death_year(entity) != expected_year:
            continue
        if any(_surname(name) == surname for name in entity["names"]):
            matches.append(entity)
    return matches[0] if len(matches) == 1 else None


def assess_editions(private_root, registry_path, policy, authors, *,
                    previous_rights_path=None,
                    candidate_registry_path="research/data/source-registry-candidates.json") -> dict:
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    root = Path(private_root)
    candidates = json.loads(Path(candidate_registry_path).read_text(encoding="utf-8"))
    expected_years = {}
    for record in candidates["candidates"]:
        expected_years.setdefault(_surname(record["author"]), record["author_death_year"])
    previous = {}
    if previous_rights_path is not None:
        prior = json.loads(Path(previous_rights_path).read_text(encoding="utf-8"))
        previous = {item["candidate_id"]: item.get("rights_status")
                    for item in prior.get("items", [])}
    results = []
    for source in registry["sources"]:
        cid = source["candidate_id"]
        parts = sorted((root / "parts" / cid).glob("*"))
        if source["language"] == "en":
            expected = expected_years.get(_surname(source["author"]))
            entity = _select_author(authors, source["author"], expected)
            prior_ok = previous.get(cid) == "archived"
            cleared = bool(prior_ok and entity)
            results.append({
                "candidate_id": cid, "language": "en", "split": source["split"],
                "underlying_work": {"title": source["title"],
                                    "author": source["author"],
                                    "language": "en"},
                "edition": {"provider": "Standard Ebooks",
                            "url": source["source_url"],
                            "revision": source["revision"]},
                "authority": {"qid": entity["qid"] if entity else None,
                              "death": entity.get("death") if entity else None,
                              "names": entity["names"] if entity else []},
                "territory": {"us": "T0040 current item-page public-domain warning",
                              "eu_spain": "author-death authority plus provider CC0/public-domain statement; US warning retained; not legal opinion"},
                "territory_basis": {"death_year": int(entity["death"][:4]) if entity else None,
                                    "eu_life_plus_70_earliest": (int(entity["death"][:4]) + 71) if entity else None,
                                    "policy": "Standard Ebooks item statement + provider CC0/public-domain statement",
                                    "us_caveat": "US-oriented warning retained; not EU legal clearance from the warning alone"},
                "status": "cleared_current" if cleared else "blocked",
                "reason": ("T0040 item statement + authoritative author death + provider statement"
                           if cleared else "missing T0040 item statement or authoritative author death"),
            })
            continue
        metadata = edition_metadata([path.read_bytes() for path in parts])
        author_name = metadata["creator"][0] if metadata["creator"] else ""
        expected = expected_years.get(_surname(author_name)) if author_name else None
        entity = _select_author(authors, author_name, expected) if author_name else None
        statement = bool(policy.get("statement"))
        cleared = bool(metadata["creator"] and metadata["title"] and statement
                       and entity and entity.get("death"))
        results.append({
            "candidate_id": cid, "language": "pl", "split": source["split"],
            "underlying_work": {"title": metadata["title"],
                                "author": metadata["creator"],
                                "language": metadata["language"]},
            "edition": {"provider": "Wolne Lektury", "url": source["source_url"],
                        "editors": metadata["editors"],
                        "technical_editors": metadata["technical_editors"],
                        "translators": metadata["translators"],
                        "edition_date": metadata["edition_date"],
                        "publisher": metadata["publisher"],
                        "genres": metadata["genres"],
                        "annotation_exclusions": metadata["annotation_exclusions"]},
            "authority": {"qid": entity["qid"] if entity else None,
                          "death": entity.get("death") if entity else None,
                          "names": entity["names"] if entity else []},
            "territory": {"poland_eu_spain": "provider policy + authoritative death + edition metadata",
                          "us": "separate US caveat; not inferred from EU assessment"},
            "territory_basis": {"death_year": int(entity["death"][:4]) if entity else None,
                                "eu_life_plus_70_earliest": (int(entity["death"][:4]) + 71) if entity else None,
                                "policy": "Wolne Lektury policy covers public-domain works; edition metadata identifies this item",
                                "us_caveat": "separate US assessment; not inferred from EU assessment"},
            "status": "cleared_current" if cleared else "blocked",
            "reason": ("current provider policy + authoritative author/edition metadata"
                       if cleared else "missing policy, authority or edition metadata"),
            "provider_policy": {"url": policy["url"], "sha256": policy["sha256"],
                                "statement": policy.get("statement", [])},
        })
    return {"schema": "splot-T0042-edition-rights-v1",
            "assessment_date_utc": _utc(),
            "not_retroactive": True,
            "not_legal_opinion": True,
            "previous_rights_source": str(previous_rights_path) if previous_rights_path else None,
            "policy": {"url": policy["url"], "sha256": policy["sha256"],
                       "bytes": policy["bytes"], "title": policy.get("title"),
                       "statement": policy.get("statement", [])},
            "author_authority": {item["candidate_id"]: item.get("authority")
                                 for item in results},
            "works": results,
            "cleared": sum(1 for item in results if item["status"] in ("cleared_current", "archived_current")),
            "blocked": sum(1 for item in results if item["status"] not in ("cleared_current", "archived_current")),
            "gate": "passed" if all(item["status"] in ("cleared_current", "archived_current")
                                    for item in results) else "blocked"}
