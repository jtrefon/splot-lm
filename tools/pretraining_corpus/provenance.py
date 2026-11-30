"""Fail-closed provenance, family grouping and disk-backed dedup for T0051.

This module deliberately separates *admission* from *acquisition*.  An item is
admitted only when its immutable source revision, item hash, item-level licence
evidence, attribution and (for public-domain works) author death year are
present and consistent.  Unknown or ambiguous licences are rejected rather
than normalised into a permissive bucket.

The dedup store is SQLite-backed: exact and normalised hashes are exact, near
duplicates use a deterministic bottom-k shingle sketch for candidate recall and
an exact Jaccard re-check before rejection.  Nothing here loads the corpus into
RAM.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Iterator

SCHEMA = "splot-doc-v1"
CURRENT_YEAR = 2026
DOMAINS = ("general", "literature", "history", "geography", "math",
           "physical_science", "life_science", "engineering", "programming",
           "systems", "social_science", "education")
LANGUAGES = ("pl", "en", "code", "mixed")
DERIVATIONS = ("original", "translation", "parallel", "derived")
MAX_RECORD_BYTES = 4 * 1024 * 1024
MIN_RECORD_BYTES = 200
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(
    r"^(sha256:[0-9a-f]{64}|git:[0-9a-f]{40}|tag:[0-9a-f]{40}"
    r"|arxiv:[0-9]{4}\.[0-9]{4,5}v[0-9]+|doi:10\.[^\s]+)$")
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,127}$")

# Exact licence identifiers.  No substring matching and no "various" buckets:
# an unrecognised string is a rejection, not a warning.
LICENSE_RULES = {
    "PD": {"version": "", "url_prefix": None,
           "requires_death": True, "requires_attribution": True},
    "PD-PROVIDER": {"version": "", "url_prefix": None,
                    "requires_death": False, "requires_attribution": True},
    "CC0-1.0": {"version": "1.0",
                "url_prefix": "https://creativecommons.org/publicdomain/zero/1.0",
                "requires_death": False, "requires_attribution": False},
    "CC-BY-4.0": {"version": "4.0",
                  "url_prefix": "https://creativecommons.org/licenses/by/4.0",
                  "requires_death": False, "requires_attribution": True},
    "CC-BY-3.0": {"version": "3.0",
                  "url_prefix": "https://creativecommons.org/licenses/by/3.0",
                  "requires_death": False, "requires_attribution": True},
    "PSF-2.0": {"version": "2.0",
                "url_prefix": "https://docs.python.org/3/license.html",
                "requires_death": False, "requires_attribution": True},
    "EU-REUSE-2011-833": {"version": "2011/833/EU", "url_prefix": None,
                          "requires_death": False, "requires_attribution": True},
    "US-GOV-PD": {"version": "", "url_prefix": None,
                  "requires_death": False, "requires_attribution": True},
    "NASA-PD": {"version": "", "url_prefix": None,
                "requires_death": False, "requires_attribution": True},
    "BSD-3-Clause": {"version": "3-Clause",
                     "url_prefix": "https://opensource.org/license/bsd-3-clause",
                     "requires_death": False, "requires_attribution": True},
}

EXCLUDED_LICENSE_MARKERS = ("sa", "nc", "nd", "gfdl", "various", "unknown",
                            "research", "noncommercial", "sharealike",
                            "noderivatives")

_SENSITIVE = (
    (re.compile(r"AKIA[0-9A-Z]{16}"), "aws-access-key"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private-key"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{36,}"), "github-token"),
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "api-secret"),
    (re.compile(r"(?i)\bpassword\s*[:=]\s*\S{6,}"), "password-assignment"),
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS = re.compile(r"\s+")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_text(value: str) -> str:
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _CONTROL.sub("", value)
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n{4,}", "\n\n\n", value)
    return value.strip()


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Remove credential-shaped strings and e-mail addresses.

    Redaction is part of admission, not a post-hoc cleanup: the recorded
    content hash and text are the redacted bytes.
    """
    counts: dict[str, int] = {}
    for pattern, name in _SENSITIVE:
        text, n = pattern.subn(f"[redacted:{name}]", text)
        if n:
            counts[name] = counts.get(name, 0) + n
    text, n = _EMAIL.subn("[redacted:email]", text)
    if n:
        counts["email"] = counts.get("email", 0) + n
    return text, counts


def normalized_hash(text: str) -> str:
    # Punctuation and whitespace are not semantic content for duplicate
    # detection; collapsing them catches OCR/typographic variants.
    return sha256_bytes(re.sub(r"\W+", "", text.casefold()).encode("utf-8"))


# --------------------------------------------------------------------------- #
# Item model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SourceItem:
    source_id: str
    source_family: str
    source_revision: str
    record_id: str
    item_sha256: str
    item_url: str
    text: str
    language: str
    domain: str
    subdomain: str
    genre: str
    license_id: str
    license_version: str
    license_url: str
    license_evidence_sha256: str
    license_basis: str
    attribution: str
    author: str
    author_death_year: int | None
    translator_death_years: tuple[int, ...]
    edition: str
    territorial_basis: str
    derivation: str
    parent_record_id: str
    family_keys: tuple[str, ...]
    group_id: str
    retrieved_utc: str
    raw_bytes: int = 0
    source_url: str = ""
    notes: str = ""

    @property
    def content_sha256(self) -> str:
        return sha256_bytes(self.text.encode("utf-8"))

    @property
    def text_bytes(self) -> int:
        return len(self.text.encode("utf-8"))

    @property
    def doc_id(self) -> str:
        identity = {
            "source_id": self.source_id,
            "source_revision": self.source_revision,
            "record_id": self.record_id,
            "parent_record_id": self.parent_record_id,
            "derivation": self.derivation,
        }
        return sha256_bytes(json.dumps(identity, sort_keys=True,
                                       separators=(",", ":")).encode())

    def to_record(self, *, split: str) -> dict:
        return {
            "schema": SCHEMA,
            "doc_id": self.doc_id,
            "source_id": self.source_id,
            "group_id": self.group_id,
            "source_url": self.item_url,
            "revision": self.source_revision,
            "license_id": self.license_id,
            "license_evidence_sha256": self.license_evidence_sha256,
            "attribution": self.attribution,
            "language": self.language,
            "domain": self.domain,
            "subdomain": self.subdomain,
            "genre": self.genre,
            "split": split,
            "content_sha256": self.content_sha256,
            "text": self.text,
            "provenance": {
                "source_family": self.source_family,
                "source_revision": self.source_revision,
                "record_id": self.record_id,
                "item_sha256": self.item_sha256,
                "item_url": self.item_url,
                "license_id": self.license_id,
                "license_version": self.license_version,
                "license_url": self.license_url,
                "license_evidence_sha256": self.license_evidence_sha256,
                "license_basis": self.license_basis,
                "author": self.author,
                "author_death_year": self.author_death_year,
                "translator_death_years": list(self.translator_death_years),
                "edition": self.edition,
                "territorial_basis": self.territorial_basis,
                "derivation": self.derivation,
                "parent_record_id": self.parent_record_id,
                "family_keys": list(self.family_keys),
                "retrieved_utc": self.retrieved_utc,
                "raw_bytes": self.raw_bytes,
                "notes": self.notes,
            },
        }

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "SourceItem":
        data = json.loads(line)
        data["translator_death_years"] = tuple(data.get("translator_death_years") or ())
        data["family_keys"] = tuple(data.get("family_keys") or ())
        return cls(**{key: data[key] for key in cls.__dataclass_fields__})


def _reason(code: str, detail: str) -> dict:
    return {"code": code, "detail": detail}


def validate_item(item: SourceItem, *, current_year: int = CURRENT_YEAR) -> list[dict]:
    """Return admission failures.  An empty list means admitted."""
    reasons: list[dict] = []
    if not SLUG_RE.match(item.source_id):
        reasons.append(_reason("source_id", "source_id must be a lowercase slug"))
    if not SLUG_RE.match(item.source_family):
        reasons.append(_reason("source_family", "source_family must be a lowercase slug"))
    if not REVISION_RE.match(item.source_revision):
        reasons.append(_reason("source_revision", "revision is not an immutable pin"))
    if not item.record_id or len(item.record_id) > 512:
        reasons.append(_reason("record_id", "record_id missing or too long"))
    if not SHA256_RE.match(item.item_sha256):
        reasons.append(_reason("item_sha256", "item_sha256 must be 64 hex characters"))
    if not item.item_url.startswith("https://"):
        reasons.append(_reason("item_url", "item_url must be https"))
    if item.language not in LANGUAGES:
        reasons.append(_reason("language", f"unsupported language {item.language!r}"))
    if item.domain not in DOMAINS:
        reasons.append(_reason("domain", f"unsupported domain {item.domain!r}"))
    if item.derivation not in DERIVATIONS:
        reasons.append(_reason("derivation", f"unsupported derivation {item.derivation!r}"))
    if not item.attribution.strip():
        reasons.append(_reason("attribution", "attribution is required"))
    if not item.license_basis.strip():
        reasons.append(_reason("license_basis", "licence basis is required"))
    if not item.territorial_basis.strip():
        reasons.append(_reason("territorial_basis", "territorial basis is required"))
    if not SHA256_RE.match(item.license_evidence_sha256):
        reasons.append(_reason("license_evidence", "licence evidence hash must be 64 hex"))
    rule = LICENSE_RULES.get(item.license_id)
    if rule is None:
        reasons.append(_reason("license_id", f"licence {item.license_id!r} is not on the exact allowlist"))
    else:
        if item.license_version != rule["version"]:
            reasons.append(_reason("license_version",
                                   f"{item.license_id} requires version {rule['version']!r}"))
        if not item.license_url.startswith("https://"):
            reasons.append(_reason("license_url", "licence URL must be https"))
        elif rule["url_prefix"] and not item.license_url.startswith(rule["url_prefix"]):
            reasons.append(_reason("license_url", f"licence URL must start with {rule['url_prefix']}"))
        if rule["requires_attribution"] and not item.attribution.strip():
            reasons.append(_reason("license_attribution", "licence requires attribution"))
        if rule["requires_death"]:
            if not isinstance(item.author_death_year, int):
                reasons.append(_reason("author_death_year", "PD requires an author death year"))
            elif item.author_death_year + 70 >= current_year:
                reasons.append(_reason("author_death_year",
                                       "author is not public domain under life+70"))
    if item.derivation in ("translation", "parallel"):
        if item.derivation == "translation":
            if not item.translator_death_years:
                reasons.append(_reason("translator", "translation requires translator death years"))
            elif any(year + 70 >= current_year for year in item.translator_death_years):
                reasons.append(_reason("translator", "translator is not public domain"))
    if not item.family_keys:
        reasons.append(_reason("family_keys", "at least one family key is required"))
    elif item.group_id not in item.family_keys:
        reasons.append(_reason("group_id", "group_id must be present in family_keys"))
    if not item.group_id or any(ch.isspace() for ch in item.group_id):
        reasons.append(_reason("group_id", "group_id must be non-empty and whitespace-free"))
    if item.text_bytes < MIN_RECORD_BYTES:
        reasons.append(_reason("text_size", f"text shorter than {MIN_RECORD_BYTES} bytes"))
    if item.text_bytes > MAX_RECORD_BYTES:
        reasons.append(_reason("text_size", f"text longer than {MAX_RECORD_BYTES} bytes"))
    if not item.text.strip():
        reasons.append(_reason("text_empty", "text is empty"))
    if _CONTROL.search(item.text):
        reasons.append(_reason("text_control", "text contains control characters"))
    return reasons


def assert_admissible(item: SourceItem, *, current_year: int = CURRENT_YEAR) -> SourceItem:
    reasons = validate_item(item, current_year=current_year)
    if reasons:
        raise ValueError("inadmissible item: " + json.dumps(reasons, sort_keys=True))
    return item


# --------------------------------------------------------------------------- #
# Deterministic split and family helpers
# --------------------------------------------------------------------------- #
def split_for(group_id: str) -> str:
    """98/1/1 split, frozen by the group identity (not by corpus order)."""
    value = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:16], 16)
    fraction = value / float(1 << 64)
    if fraction < 0.98:
        return "train"
    return "validation" if fraction < 0.99 else "test"


def family_key(*parts: str) -> str:
    cleaned = [re.sub(r"\s+", "-", str(part).strip().casefold()) for part in parts]
    return ":".join(part for part in cleaned if part)


# --------------------------------------------------------------------------- #
# Deterministic bottom-k near-duplicate sketch
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"\w+", re.UNICODE)
_FNV_B = 0x100000001B3
_MASK = (1 << 64) - 1
SHINGLE_N = 13
SKETCH_SIZE = 64
BAND_SIZE = 4


def _word_hash(word: str, cache: dict[str, int]) -> int:
    value = cache.get(word)
    if value is None:
        value = int.from_bytes(hashlib.blake2b(word.encode("utf-8"),
                                               digest_size=8).digest(), "big")
        cache[word] = value
    return value


def shingle_hashes(text: str, *, n: int = SHINGLE_N,
                   cap: int = 20000) -> set[int]:
    """Rolling 64-bit hashes of word n-grams, bounded by ``cap``."""
    words = _WORD.findall(text.casefold())
    if len(words) < n:
        return set()
    cache: dict[str, int] = {}
    power = pow(_FNV_B, n - 1, 1 << 64)
    value = 0
    for word in words[:n]:
        value = ((value * _FNV_B) + _word_hash(word, cache)) & _MASK
    out = {value}
    limit = min(len(words), n + cap)
    for index in range(n, limit):
        value = ((((value - _word_hash(words[index - n], cache) * power) & _MASK)
                  * _FNV_B) + _word_hash(words[index], cache)) & _MASK
        out.add(value)
    return out


def bottom_k(text: str, *, k: int = SKETCH_SIZE, cap: int = 20000) -> list[int]:
    return sorted(shingle_hashes(text, cap=cap))[:k]


def jaccard(left: set[int], right: set[int]) -> float:
    if not left or not right:
        return 0.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


class DiskDedup:
    """SQLite-backed exact/normalised/near dedup store."""

    def __init__(self, path: Path | str, *, near_threshold: float = 0.8,
                 sample_modulus: int = 128):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.near_threshold = near_threshold
        self.sample_modulus = sample_modulus
        self.conn = sqlite3.connect(self.path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS exact (hash TEXT PRIMARY KEY, doc_id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS normalized (hash TEXT PRIMARY KEY, doc_id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS texts (doc_id TEXT PRIMARY KEY, text TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS bands (band TEXT NOT NULL, doc_id TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS bands_band ON bands(band);
            CREATE TABLE IF NOT EXISTS near_pairs
                (left_id TEXT NOT NULL, right_id TEXT NOT NULL, jaccard REAL NOT NULL,
                 decision TEXT NOT NULL, PRIMARY KEY (left_id, right_id));
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    def _bands(self, text: str) -> list[str]:
        # Deterministic 1/128 shingle sampling.  Existing samples are stable
        # when new text is appended, unlike a bottom-k sketch whose bands shift.
        return [f"s:{value}" for value in shingle_hashes(text)
                if value % self.sample_modulus == 0]

    def check_and_add(self, doc_id: str, text: str) -> dict:
        exact = sha256_bytes(text.encode("utf-8"))
        row = self.conn.execute("SELECT doc_id FROM exact WHERE hash=?", (exact,)).fetchone()
        if row:
            return {"status": "exact", "existing": row[0]}
        norm = normalized_hash(text)
        row = self.conn.execute("SELECT doc_id FROM normalized WHERE hash=?", (norm,)).fetchone()
        if row:
            return {"status": "normalized", "existing": row[0]}
        bands = self._bands(text)
        if bands:
            marks = ",".join("?" for _ in bands)
            candidates = [row[0] for row in self.conn.execute(
                f"SELECT DISTINCT doc_id FROM bands WHERE band IN ({marks}) "
                "ORDER BY doc_id LIMIT 100", bands)]
            current = shingle_hashes(text)
            for candidate in candidates:
                other = self.conn.execute("SELECT text FROM texts WHERE doc_id=?",
                                          (candidate,)).fetchone()
                if not other:
                    continue
                score = jaccard(current, shingle_hashes(other[0]))
                if score >= self.near_threshold:
                    self.conn.execute(
                        "INSERT OR REPLACE INTO near_pairs VALUES (?,?,?,?)",
                        (min(doc_id, candidate), max(doc_id, candidate), score, "rejected"))
                    self.conn.commit()
                    return {"status": "near", "existing": candidate, "jaccard": score}
        self.conn.execute("INSERT INTO exact VALUES (?,?)", (exact, doc_id))
        self.conn.execute("INSERT INTO normalized VALUES (?,?)", (norm, doc_id))
        self.conn.execute("INSERT INTO texts VALUES (?,?)", (doc_id, text))
        for band in bands:
            self.conn.execute("INSERT INTO bands VALUES (?,?)", (band, doc_id))
        self.conn.commit()
        return {"status": "admitted"}

    def stats(self) -> dict:
        def count(table: str) -> int:
            return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        return {"exact": count("exact"), "normalized": count("normalized"),
                "texts": count("texts"), "bands": count("bands"),
                "near_pairs": count("near_pairs"),
                "near_threshold": self.near_threshold,
                "sample_modulus": self.sample_modulus,
                "shingle_n": SHINGLE_N,
                "method": "sampled-shingle candidate recall; exact Jaccard verification",
                "limitations": ("bounded shingle cap 20000; sampled recall can miss "
                                "low-overlap pairs; short documents use exact/normalised only")}


# --------------------------------------------------------------------------- #
# Coverage and build
# --------------------------------------------------------------------------- #
def coverage_from_jsonl(path: Path | str) -> dict:
    by_cell: dict[str, dict] = {}
    sources: dict[str, dict] = {}
    families: dict[str, dict] = {}
    domains: dict[str, dict] = {}
    languages = {language: {"documents": 0, "bytes": 0}
                 for language in LANGUAGES}
    splits = {split: {"documents": 0, "bytes": 0}
              for split in ("train", "validation", "test")}
    total_docs = total_bytes = 0
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            size = len(row["text"].encode("utf-8"))
            language, domain, split = row["language"], row["domain"], row["split"]
            key = f"{language}|{domain}|{split}"
            cell = by_cell.setdefault(key, {"documents": 0, "bytes": 0})
            cell["documents"] += 1
            cell["bytes"] += size
            source = sources.setdefault(row["source_id"], {"documents": 0, "bytes": 0})
            source["documents"] += 1
            source["bytes"] += size
            family = families.setdefault(row["provenance"]["source_family"],
                                         {"documents": 0, "bytes": 0})
            family["documents"] += 1
            family["bytes"] += size
            dom = domains.setdefault(domain, {"documents": 0, "bytes": 0})
            dom["documents"] += 1
            dom["bytes"] += size
            languages[language]["documents"] += 1
            languages[language]["bytes"] += size
            splits[split]["documents"] += 1
            splits[split]["bytes"] += size
            total_docs += 1
            total_bytes += size
    natural = languages["pl"]["bytes"] + languages["en"]["bytes"]
    held = {}
    for language in LANGUAGES:
        held[language] = sum(
            value["bytes"] for key, value in by_cell.items()
            if key.startswith(f"{language}|") and
            (key.endswith("|validation") or key.endswith("|test")))
    missing = [f"{language}:{domain}" for language in ("pl", "en")
               for domain in DOMAINS
               if by_cell.get(f"{language}|{domain}|train", {}).get("documents", 0) == 0
               and by_cell.get(f"{language}|{domain}|validation", {}).get("documents", 0) == 0
               and by_cell.get(f"{language}|{domain}|test", {}).get("documents", 0) == 0]
    if languages["code"]["documents"]:
        missing += [f"code:{domain}" for domain in DOMAINS
                    if by_cell.get(f"code|{domain}|train", {}).get("documents", 0) == 0
                    and by_cell.get(f"code|{domain}|validation", {}).get("documents", 0) == 0
                    and by_cell.get(f"code|{domain}|test", {}).get("documents", 0) == 0]
    top_source = max(sources.items(), key=lambda kv: kv[1]["bytes"], default=(None, {"bytes": 0}))
    return {
        "schema": "splot-T0051-coverage-v1",
        "documents": total_docs,
        "bytes": total_bytes,
        "natural_language_bytes": natural,
        "pl_natural_language_share": (languages["pl"]["bytes"] / natural) if natural else None,
        "languages": languages,
        "splits": splits,
        "held_bytes": held,
        "by_language_domain_split": dict(sorted(by_cell.items())),
        "sources": dict(sorted(sources.items())),
        "families": dict(sorted(families.items())),
        "domains": dict(sorted(domains.items())),
        "domain_count": len(domains),
        "family_count": len(families),
        "missing_language_domains": missing,
        "top_source": {"source_id": top_source[0],
                       "bytes": top_source[1]["bytes"],
                       "share": (top_source[1]["bytes"] / total_bytes) if total_bytes else None},
    }


def build(items: Iterable[SourceItem], out_dir: Path | str, *,
          max_bytes: int, dedup_path: Path | str,
          current_year: int = CURRENT_YEAR,
          coverage_every: int = 0) -> dict:
    """Stream items into an atomic private reservoir directory.

    ``out_dir`` must not exist.  Everything is written under a sibling
    ``.tmp`` directory and renamed only after all outputs are complete.
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"attempt output already exists: {out_dir}")
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        raise FileExistsError(f"temporary output already exists: {tmp}")
    tmp.mkdir(parents=True)
    dedup = DiskDedup(dedup_path)
    stats = {"seen": 0, "admitted": 0, "bytes": 0, "rejected": 0,
             "exact": 0, "normalized": 0, "near": 0,
             "redactions": {}, "reject_reasons": {}, "sources": {}}
    reservoir = (tmp / "reservoir.jsonl").open("w", encoding="utf-8")
    provenance = (tmp / "provenance.jsonl").open("w", encoding="utf-8")
    try:
        for item in items:
            stats["seen"] += 1
            text, redactions = redact(item.text)
            if redactions:
                stats["redactions"][item.source_id] = (
                    stats["redactions"].get(item.source_id, 0) + sum(redactions.values()))
            item = replace(item, text=clean_text(text))
            reasons = validate_item(item, current_year=current_year)
            if reasons:
                stats["rejected"] += 1
                for reason in reasons:
                    key = f"{reason['code']}:{reason['detail'][:80]}"
                    stats["reject_reasons"][key] = stats["reject_reasons"].get(key, 0) + 1
                continue
            if stats["bytes"] >= max_bytes:
                break
            if stats["bytes"] + item.text_bytes > max_bytes:
                stats["rejected"] += 1
                stats["reject_reasons"]["budget"] = stats["reject_reasons"].get("budget", 0) + 1
                continue
            result = dedup.check_and_add(item.doc_id, item.text)
            if result["status"] != "admitted":
                stats[result["status"]] += 1
                stats["rejected"] += 1
                continue
            split = split_for(item.group_id)
            record = item.to_record(split=split)
            reservoir.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
            provenance.write(item.to_json() + "\n")
            stats["admitted"] += 1
            stats["bytes"] += item.text_bytes
            source = stats["sources"].setdefault(item.source_id,
                                                 {"documents": 0, "bytes": 0})
            source["documents"] += 1
            source["bytes"] += item.text_bytes
            if coverage_every and stats["admitted"] % coverage_every == 0:
                print(json.dumps({"admitted": stats["admitted"],
                                  "bytes": stats["bytes"]}), flush=True)
    finally:
        reservoir.close()
        provenance.close()
    dedup_stats = dedup.stats()
    dedup.close()
    coverage = coverage_from_jsonl(tmp / "reservoir.jsonl")
    summary = {"schema": "splot-T0051-build-v1", "stats": stats,
               "coverage": coverage, "dedup": dedup_stats}
    (tmp / "build-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (tmp / "coverage.json").write_text(
        json.dumps(coverage, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (tmp / "dedup.json").write_text(
        json.dumps(dedup_stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir)
    return summary


def coverage_gate(coverage: dict, *, min_tokens: int, bytes_per_token: float,
                  min_domains: int = 8, min_families: int = 6,
                  min_held_pl: int = 100_000, min_held_en: int = 100_000) -> dict:
    pl_share = coverage.get("pl_natural_language_share")
    provisional = int(coverage["bytes"] / bytes_per_token)
    checks = {
        "provisional_train_tokens": provisional >= min_tokens,
        "pl_share": pl_share is not None and 0.35 <= pl_share <= 0.65,
        "domain_count": coverage["domain_count"] >= min_domains,
        "family_count": coverage["family_count"] >= min_families,
        "held_pl": coverage["held_bytes"].get("pl", 0) >= min_held_pl,
        "held_en": coverage["held_bytes"].get("en", 0) >= min_held_en,
    }
    return {"status": "passed" if all(checks.values()) else "blocked",
            "checks": checks, "provisional_train_tokens": provisional,
            "pl_natural_language_share": pl_share,
            "domain_count": coverage["domain_count"],
            "family_count": coverage["family_count"],
            "held_bytes": coverage["held_bytes"]}
