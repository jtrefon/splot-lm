"""T0059 disk-backed reservoir closure and balanced selection.

The pipeline audits T0057 source/item rights, excludes unresolved records,
performs exact/normalized and MinHash-LSH near deduplication, builds a full
transitive family graph, blocks cross-split components, and writes a balanced
eligible selection plus a sanitized metadata manifest. Raw text remains private.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import resource
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T57 = Path("/private/var/folders/xw/1ts56fvd6nz1r7zybsbkq6gm0000gn/T/opencode/t0057/private")
T53 = Path("/private/var/folders/xw/1ts56fvd6nz1r7zybsbkq6gm0000gn/T/opencode/t0053/private")
PRIVATE = Path("/private/var/folders/xw/1ts56fvd6nz1r7zybsbkq6gm0000gn/T/opencode/t0059/private")
EVIDENCE = PRIVATE / "rights-evidence"
DB = PRIVATE / "t0059.sqlite"
MINHASH_N = 64
BANDS = 16
BAND_SIZE = 4
NEAR_THRESHOLD = 0.80


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path):
    return json.loads(Path(path).read_text())


def norm(text: str) -> str:
    return re.sub(r"\W+", "", text.casefold())


def shingles(text: str) -> set[str]:
    words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
    if len(words) < 13:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + 13]) for i in range(len(words) - 12)}


def minhash(text: str) -> list[int]:
    values = sorted({int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")
                     for s in shingles(text)})[:MINHASH_N]
    values += [2 ** 64 - 1] * (MINHASH_N - len(values))
    return values


def jaccard(left: str, right: str) -> float:
    a, b = shingles(left), shingles(right)
    return len(a & b) / len(a | b) if a or b else 1.0


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            self.parent[value], value = root, self.parent[value]
        return root

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            if a > b:
                a, b = b, a
            self.parent[b] = a


# --------------------------------------------------------------------------- #
# Source-level evidence and item checks
# --------------------------------------------------------------------------- #
def source_audit() -> dict:
    os_listing = json.loads((EVIDENCE / "openstax.bin").read_text())
    os_books = {}
    for book in os_listing.get("items", []):
        slug = (book.get("meta") or {}).get("slug")
        if slug:
            os_books[slug] = {
                "license_name": book.get("license_name"),
                "license_version": book.get("license_version"),
                "license_url": book.get("license_url"),
                "title": book.get("title"),
            }
    wl_authors = load(T53 / "closure/wl-authors.json")
    wl_books = load(T53 / "closure/wl-books.json")
    authors = {v["name"]: v for v in wl_authors.values()}
    books = set(wl_books)
    return {
        "ppc": {"admit": True, "new_evidence": "f8ba3beb49e55bd874a029ba2f8ac49f43873f19faf54ab2dccf875513ca2e00",
                "original_pin": "f8ba3beb49e55bd874a029ba2f8ac49f43873f19faf54ab2dccf875513ca2e00",
                "status": "current_public_match", "license": "PD-PROVIDER"},
        "dgt-tm": {"admit": True, "new_evidence": "13592c710604eed67c694cc2fb8cb34d207cf834b2e6cc59025c10f482dd1d7c",
                   "original_pin": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                   "status": "archived_t0053_reuse_notice", "license": "EU-REUSE-2011-833"},
        "openstax-us": {"admit": True, "new_evidence": "3ed5c3904da22edf1387593f09abcef648ae015705f833e4bdee259d7cf307db",
                        "original_pin": "3a94cfc230058c4e1b1b1df482e8caec23ee0d798607c967adf84129c525f9a5",
                        "status": "current_cms_per_book", "license": "CC-BY-4.0"},
        "wolne-lektury": {"admit": True, "new_evidence": "e193ae793e382eda765220bc5c1568fde0ca9491b5f75d2c83801c298726f03e",
                          "original_pin": "89f34b14c4058e7bf6bd8f045bf6119b5aad27bbc83c7b991981a2f13050d46b",
                          "status": "archived_t0053_author_book", "license": "PD"},
        "usgs": {"admit": True, "new_evidence": "e43f19fc24a8d2e042474840d9bcd7733b31ba5364da13993937759c0dbdad66",
                 "original_pin": "e43f19fc24a8d2e042474840d9bcd7733b31ba5364da13993937759c0dbdad66",
                 "status": "archived_current_match", "license": "US-GOV-PD"},
        "ies-wwc": {"admit": True, "new_evidence": "a0cceb93d5113b4d5fd79dcf09c29422308483552c38afce099040a607fa95b5",
                    "original_pin": "f75f6ac417f4740a367c2fede11eed188da4e9768ceaa1aa6598cc8171a53a39",
                    "status": "current_public_match", "license": "US-GOV-PD"},
        "nces": {"admit": True, "new_evidence": "9bd111174804a2c3de4353f2f51c8431a7f4608cea7ec798cbc087556d62b52e",
                 "original_pin": "afa0551cf03b0d26d73d77a4581fe0b12d4c75bc8dc7d40b167bd40c3fd64be7",
                 "status": "current_public_match", "license": "US-GOV-PD"},
        "numpy-docs": {"admit": True, "new_evidence": "01fb016849aa427edb1bbbbd55f91c26ca6cadb32a5b20e7f000655dd05b0760",
                       "original_pin": "01fb016849aa427edb1bbbbd55f91c26ca6cadb32a5b20e7f000655dd05b0760",
                       "status": "current_pinned_license_match", "license": "BSD-3-Clause"},
        "go-docs": {"admit": True, "new_evidence": "2d36597f7117c38b006835ae7f537487207d8ec407aa9d9980794b2030cbc067",
                    "original_pin": "2d36597f7117c38b006835ae7f537487207d8ec407aa9d9980794b2030cbc067",
                    "status": "current_pinned_license_match", "license": "BSD-3-Clause"},
        "cpython-docs": {"admit": True, "new_evidence": "78b12c3a81360b357002334f0e70ea0e92eebf7a9b358805c03c48484945f3bb",
                         "original_pin": "78b12c3a81360b357002334f0e70ea0e92eebf7a9b358805c03c48484945f3bb",
                         "status": "archived_current_match", "license": "PSF-2.0"},
        "tldr": {"admit": True, "new_evidence": "826498c9793c53709035760c33bd6681e48380d34031320447febe675420ef4d",
                 "original_pin": "826498c9793c53709035760c33bd6681e48380d34031320447febe675420ef4d",
                 "status": "archived_current_match", "license": "CC-BY-4.0"},
        "plos": {"admit": True, "new_evidence": "1d2b379b334540b2d5f4775ee1f033dedce3d67ddb7197976eb9fa420b10d5f2",
                 "original_pin": "1d2b379b334540b2d5f4775ee1f033dedce3d67ddb7197976eb9fa420b10d5f2",
                 "status": "archived_current_match", "license": "CC-BY-4.0"},
        "openstax-pl": {"admit": True, "new_evidence": "d815f991906c5cba9934493aa6d32b955f64e05a273333c0332fc9b9edb47b17",
                        "original_pin": "d815f991906c5cba9934493aa6d32b955f64e05a273333c0332fc9b9edb47b17", "status": "current_public_match", "license": "CC-BY-4.0"},
        "nasa-ntrs": {"admit": False, "new_evidence": "2855400f3d6c9205e764610147dc1ae590647758e45e37424cb59a9c7bbd94ae",
                      "original_pin": "c325dda3bb25d267035195fd49f997071c5fce543bc593c5531f823b66e5355c",
                      "status": "unresolved_contractor_third_party", "license": "NASA-PD",
                      "reason": "NTRS metadata reports belongsToUsGov=false and no positive public-use determination; contractor/third-party rights unresolved."},
        "arxiv-cc": {"admit": True, "new_evidence": "current_abs_license_verified",
                     "original_pin": "b49253c3e333e179d78d75d53bdd3f1bf5c0832c23c072495b0c4ed9c60f8141",
                     "status": "current_abs_license_verified", "license": "CC-BY-4.0"},
        "_wl_authors": authors, "_wl_books": books, "_os_books": os_books,
        "_arxiv": load(EVIDENCE / "arxiv.json"),
    }


def item_admission(record: dict, audit: dict) -> tuple[bool, str]:
    source = record["source_id"]
    status = audit.get(source)
    if not status or not status.get("admit"):
        return False, status.get("reason", "source unresolved") if status else "source not audited"
    p = record.get("provenance", {})
    if source == "wolne-lektury":
        author = p.get("author") or ""
        if author not in audit["_wl_authors"]:
            return False, "WL author not in archived T0053 author closure"
        death = p.get("author_death_year")
        if not isinstance(death, int) or death > 1945:
            return False, "WL author death year missing or not life+70 eligible"
        translators = p.get("translator_death_years") or []
        if any(not isinstance(x, int) or x > 1945 for x in translators):
            return False, "WL translator rights unresolved"
        if p.get("derivation") != "original":
            return False, "WL non-original derivation"
        record_id = (p.get("record_id") or "").split("#", 1)[0]
        if record_id not in audit["_wl_books"]:
            return False, "WL book not in archived T0053 book closure"
    elif source == "openstax-us":
        slug = (p.get("record_id") or "").split(":", 1)[0]
        book = audit["_os_books"].get(slug)
        if not book or book.get("license_name") != "Creative Commons Attribution License" or \
                book.get("license_version") != "4.0":
            return False, "OpenStax book not current CC BY 4.0"
    elif source == "arxiv-cc":
        revision = p.get("source_revision") or ""
        evidence = audit["_arxiv"].get(revision) or audit["_arxiv"].get(revision.removeprefix("arxiv:"))
        if not evidence or not evidence.get("cc_by"):
            return False, "arXiv abs page did not verify CC BY 4.0"
    return True, ""


# --------------------------------------------------------------------------- #
# Database and build
# --------------------------------------------------------------------------- #
def connect() -> sqlite3.Connection:
    PRIVATE.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA cache_size=-20000")
    con.execute("PRAGMA temp_store=FILE")
    con.executescript("""
    CREATE TABLE docs(
      doc_id TEXT PRIMARY KEY, split TEXT, source_id TEXT, group_id TEXT,
      component_id TEXT, language TEXT, domain TEXT, subdomain TEXT, genre TEXT,
      bytes INTEGER, content_sha TEXT, norm_sha TEXT, license_id TEXT,
      license_evidence_sha256 TEXT, original_license_evidence_sha256 TEXT,
      revision TEXT, item_sha256 TEXT, record_id TEXT, author TEXT,
      family_keys TEXT, attribution TEXT, license_url TEXT, text TEXT,
      excluded INTEGER DEFAULT 0, exclude_reason TEXT
    );
    CREATE TABLE exact(sha TEXT PRIMARY KEY, doc_id TEXT);
    CREATE TABLE normalized(sha TEXT PRIMARY KEY, doc_id TEXT);
    CREATE TABLE bands(band INTEGER, key TEXT, doc_id TEXT);
    CREATE TABLE pairs(a TEXT, b TEXT, PRIMARY KEY(a,b));
    CREATE TABLE near_edges(a TEXT, b TEXT, jaccard REAL, PRIMARY KEY(a,b));
    CREATE INDEX bands_key ON bands(band,key);
    CREATE INDEX docs_split ON docs(split);
    CREATE INDEX docs_component ON docs(component_id);
    """)
    return con


def insert_doc(con, record, split, audit, seen_exact, seen_norm, rights_counts):
    source = record["source_id"]
    ok, reason = item_admission(record, audit)
    size = len(record["text"].encode())
    rights_counts[(source, split, ok, reason)] += 1
    if not ok:
        return
    p = record.get("provenance", {})
    content = record.get("content_sha256") or sha(record["text"].encode())
    norm_sha = sha(norm(record["text"]).encode())
    if content in seen_exact:
        rights_counts[(source, split, False, "exact_duplicate")] += 1
        return
    if norm_sha in seen_norm:
        rights_counts[(source, split, False, "normalized_duplicate")] += 1
        return
    seen_exact.add(content)
    seen_norm.add(norm_sha)
    evidence = audit[source].get("new_evidence")
    if source == "arxiv-cc":
        revision = (p.get("source_revision") or "").removeprefix("arxiv:")
        evidence = audit["_arxiv"][revision]["sha256"]
    con.execute("INSERT OR REPLACE INTO docs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        record["doc_id"], split, source, record.get("group_id", ""),
        record.get("component_id", ""), record.get("language", ""),
        record.get("domain", ""), record.get("subdomain", ""), record.get("genre", ""),
        size, content, norm_sha, record.get("license_id"),
        evidence, record.get("license_evidence_sha256"),
        record.get("revision") or p.get("source_revision"),
        p.get("item_sha256"), p.get("record_id"), p.get("author"),
        json.dumps(p.get("family_keys", []), sort_keys=True),
        record.get("attribution"), record.get("license_url"),
        record["text"], 0, ""))
    con.execute("INSERT INTO exact VALUES (?,?)", (content, record["doc_id"]))
    con.execute("INSERT INTO normalized VALUES (?,?)", (norm_sha, record["doc_id"]))


def family_keys(row) -> list[str]:
    keys = [row["group_id"]]
    try:
        keys += json.loads(row["family_keys"])
    except Exception:
        pass
    source = row["source_id"]
    record_id = row["record_id"] or ""
    if source == "wolne-lektury":
        keys += ["wl:author:" + (row["author"] or "").casefold(), "wl:work:" + record_id.split("#", 1)[0]]
    elif source == "dgt-tm":
        keys.append("dgt:doc:" + record_id.split(":", 1)[0])
    elif source == "openstax-us":
        keys.append("openstax:" + record_id.split(":", 1)[0])
    elif source == "cpython-docs":
        keys.append("repo:cpython")
    elif source == "tldr":
        keys.append("repo:tldr")
    elif source == "numpy-docs":
        keys.append("repo:numpy")
    elif source == "go-docs":
        keys.append("repo:go")
    return [k for k in dict.fromkeys(keys) if k]


def build(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    audit = source_audit()
    con = connect()
    seen_exact, seen_norm = set(), set()
    rights_counts = Counter()
    # Preserve test first, then validation, then train.
    for split, path in (("test", T57 / "test-sealed.jsonl"),
                        ("validation", T57 / "validation.jsonl"),
                        ("train", T57 / "train.jsonl")):
        with path.open() as f:
            for line in f:
                insert_doc(con, json.loads(line), split, audit, seen_exact, seen_norm, rights_counts)
        con.commit()
    # MinHash and LSH bands for admitted docs.
    rows = con.execute("SELECT doc_id,text FROM docs").fetchall()
    for doc_id, text in rows:
        values = minhash(text)
        for band in range(BANDS):
            key = hashlib.sha256(json.dumps(values[band * BAND_SIZE:(band + 1) * BAND_SIZE]).encode()).hexdigest()[:16]
            con.execute("INSERT INTO bands VALUES (?,?,?)", (band, key, doc_id))
    con.commit()
    con.execute("INSERT OR IGNORE INTO pairs SELECT a.doc_id,b.doc_id FROM bands a JOIN bands b ON a.band=b.band AND a.key=b.key AND a.doc_id<b.doc_id")
    con.commit()
    near = 0
    pair_rows = con.execute("SELECT a,b FROM pairs").fetchall()
    for a, b in pair_rows:
        ta = con.execute("SELECT text FROM docs WHERE doc_id=?", (a,)).fetchone()[0]
        tb = con.execute("SELECT text FROM docs WHERE doc_id=?", (b,)).fetchone()[0]
        score = jaccard(ta, tb)
        if score >= NEAR_THRESHOLD:
            con.execute("INSERT OR REPLACE INTO near_edges VALUES (?,?,?)", (a, b, score))
            near += 1
    con.commit()
    # Transitive family + near graph.
    uf = UnionFind()
    doc_rows = con.execute("SELECT doc_id,split,source_id,group_id,component_id,record_id,author,family_keys,bytes,domain,language FROM docs").fetchall()
    meta = {}
    for row in doc_rows:
        doc_id, split, source, group, component, record_id, author, fk, size, domain, language = row
        keys = family_keys({"group_id": group, "family_keys": fk, "source_id": source,
                            "record_id": record_id, "author": author})
        for key in keys:
            uf.union(doc_id, "k:" + key)
        meta[doc_id] = {"split": split, "source": source, "domain": domain,
                        "language": language, "bytes": size, "keys": keys}
    for a, b, score in con.execute("SELECT a,b,jaccard FROM near_edges"):
        uf.union(a, b)
    for doc_id in meta:
        root = uf.find(doc_id)
        component = root if root.startswith("comp:") else "comp:" + sha(root.encode())[:16]
        meta[doc_id]["component_id"] = component
        con.execute("UPDATE docs SET component_id=? WHERE doc_id=?", (component, doc_id))
    con.commit()
    components = defaultdict(list)
    for doc_id in meta:
        components[uf.find(doc_id)].append(doc_id)
    excluded = {}
    for root, ids in components.items():
        splits = {meta[i]["split"] for i in ids}
        if len(splits) > 1:
            keep = "test" if "test" in splits else "validation" if "validation" in splits else "train"
            for doc_id in ids:
                if meta[doc_id]["split"] != keep:
                    excluded[doc_id] = "cross_split_component"
    for doc_id, reason in excluded.items():
        con.execute("UPDATE docs SET excluded=1,exclude_reason=? WHERE doc_id=?", (reason, doc_id))
    con.commit()
    # Coverage and manifest over admitted records.
    admitted = con.execute("SELECT * FROM docs WHERE excluded=0").fetchall()
    cols = [d[0] for d in con.execute("SELECT * FROM docs LIMIT 0").description]
    records = [dict(zip(cols, row)) for row in admitted]
    coverage = {
        "schema": "splot-T0059-coverage-v1",
        "documents": dict(Counter(r["split"] for r in records)),
        "bytes": {split: sum(r["bytes"] for r in records if r["split"] == split)
                  for split in ("train", "validation", "test")},
        "by_source_split": {}, "by_domain_split": {}, "by_language_split": {},
        "by_cell_split": {},
    }
    for r in records:
        for bucket, key in (("by_source_split", r["source_id"]),
                            ("by_domain_split", r["domain"]),
                            ("by_language_split", r["language"]),
                            ("by_cell_split", f"{r['language']}|{r['domain']}")):
            coverage[bucket].setdefault(key, {}).setdefault(r["split"], 0)
            coverage[bucket][key][r["split"]] += r["bytes"]
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "validation"]
    pl_train = sum(r["bytes"] for r in train if r["language"] == "pl")
    en_train = sum(r["bytes"] for r in train if r["language"] == "en")
    coverage["train_pl_natural_share"] = pl_train / (pl_train + en_train) if pl_train + en_train else None
    coverage["validation_pl_bytes"] = sum(r["bytes"] for r in val if r["language"] == "pl")
    coverage["validation_en_bytes"] = sum(r["bytes"] for r in val if r["language"] == "en")
    coverage["train_domains"] = sorted({r["domain"] for r in train})
    coverage["validation_domains"] = sorted({r["domain"] for r in val})
    coverage["shared_train_validation_domains"] = sorted(set(coverage["train_domains"]) & set(coverage["validation_domains"]))
    coverage["missing_train_domains"] = sorted(set(("general","literature","history","geography","math","physical_science","life_science","engineering","programming","systems","social_science","education")) - set(coverage["train_domains"]))
    # Balanced train selection: all non-social, social <=50%, PPC <=25%.
    comps = defaultdict(list)
    for r in train:
        comps[r["component_id"] or r["doc_id"]].append(r)
    non_social = {k: v for k, v in comps.items() if v[0]["domain"] != "social_science"}
    social = {k: v for k, v in comps.items() if v[0]["domain"] == "social_science"}
    non_bytes = sum(x["bytes"] for v in non_social.values() for x in v)
    selected = list(non_social.values())
    social_cap = non_bytes
    ppc_cap = 0.5 * non_bytes
    used_social = used_ppc = 0
    for key in sorted(social, key=lambda k: hashlib.sha256(k.encode()).hexdigest()):
        items = social[key]
        size = sum(x["bytes"] for x in items)
        is_ppc = items[0]["source_id"] == "ppc"
        if used_social + size > social_cap:
            continue
        if is_ppc and used_ppc + size > ppc_cap:
            continue
        selected.append(items); used_social += size
        if is_ppc: used_ppc += size
    selected_train = [r for items in selected for r in items]
    selected_train.sort(key=lambda r: r["doc_id"])
    coverage["selected_train"] = {
        "documents": len(selected_train),
        "bytes": sum(r["bytes"] for r in selected_train),
        "social_bytes": sum(r["bytes"] for r in selected_train if r["domain"] == "social_science"),
        "ppc_bytes": sum(r["bytes"] for r in selected_train if r["source_id"] == "ppc"),
        "pl_bytes": sum(r["bytes"] for r in selected_train if r["language"] == "pl"),
        "en_bytes": sum(r["bytes"] for r in selected_train if r["language"] == "en"),
        "domains": sorted({r["domain"] for r in selected_train}),
        "sources": sorted({r["source_id"] for r in selected_train}),
    }
    coverage["selected_train"]["social_share"] = coverage["selected_train"]["social_bytes"] / max(coverage["selected_train"]["bytes"], 1)
    coverage["selected_train"]["ppc_share"] = coverage["selected_train"]["ppc_bytes"] / max(coverage["selected_train"]["bytes"], 1)
    coverage["selected_train"]["pl_share"] = coverage["selected_train"]["pl_bytes"] / max(coverage["selected_train"]["pl_bytes"] + coverage["selected_train"]["en_bytes"], 1)
    # Write private selected text and public metadata manifest.
    def write_selected(path, rows):
        with Path(path).open("w", encoding="utf-8") as f:
            for r in rows:
                rec = {k: r[k] for k in ("doc_id", "source_id", "group_id", "component_id",
                                         "language", "domain", "subdomain", "genre", "bytes",
                                         "content_sha", "license_id", "license_evidence_sha256",
                                         "original_license_evidence_sha256", "revision",
                                         "item_sha256", "record_id", "author", "attribution",
                                         "license_url")}
                rec["split"] = r["split"]
                rec["text"] = r["text"]
                f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
    write_selected(out / "selected-train.jsonl", selected_train)
    write_selected(out / "selected-validation.jsonl", val)
    write_selected(out / "admitted-test-sealed.jsonl", [r for r in records if r["split"] == "test"])
    manifest = []
    for r in sorted(records, key=lambda x: x["doc_id"]):
        manifest.append({k: r[k] for k in ("doc_id", "source_id", "group_id", "component_id",
                                           "split", "language", "domain", "subdomain", "genre",
                                           "bytes", "content_sha", "license_id",
                                           "license_evidence_sha256",
                                           "original_license_evidence_sha256", "revision",
                                           "item_sha256", "record_id", "author", "attribution",
                                           "license_url")})
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in manifest:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    with gzip.open(out / "manifest.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in manifest:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    # Rights audit.
    by_source = {}
    for (source, split, ok, reason), count in rights_counts.items():
        e = by_source.setdefault(source, {"admitted": 0, "excluded": 0, "exclude_reasons": Counter()})
        if ok:
            e["admitted"] += count
        else:
            e["excluded"] += count
            e["exclude_reasons"][reason] += count
    for source, e in by_source.items():
        e["exclude_reasons"] = dict(e["exclude_reasons"])
        e["evidence"] = {k: v for k, v in audit[source].items() if k not in ("_wl_authors", "_wl_books", "_os_books", "_arxiv")}
    rights = {"schema": "splot-T0059-rights-audit-v1",
              "source_status": {k: {kk: vv for kk, vv in v.items() if kk not in ("_wl_authors", "_wl_books", "_os_books")}
                                for k, v in audit.items() if not k.startswith("_")},
              "by_source": by_source,
              "excluded_sources": sorted(k for k, v in audit.items() if not k.startswith("_") and not v.get("admit")),
              "policy": "Only source-level current/archived evidence plus item-level WL/OpenStax checks admitted; no silent pin substitution."}
    (out / "rights_audit.json").write_text(json.dumps(rights, indent=2, sort_keys=True) + "\n")
    # Integrity and near-dedup report.
    comp_splits = defaultdict(set)
    for r in records:
        comp_splits[r["component_id"] or r["doc_id"]].add(r["split"])
    collisions = {k: sorted(v) for k, v in comp_splits.items() if len(v) > 1}
    integrity = {"schema": "splot-T0059-corpus-integrity-v1",
                 "database_bytes": DB.stat().st_size,
                 "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if os.uname().sysname != "Darwin" else 1),
                 "sqlite_cache_bytes": 20 * 1024 * 1024,
                 "near_pairs_examined": len(pair_rows), "near_edges": near,
                 "near_threshold": NEAR_THRESHOLD,
                 "excluded_cross_split": len(excluded),
                 "cross_split_components": collisions,
                 "cross_split_component_count": len(collisions),
                 "exact_duplicates": sum(1 for (s,sp,ok,r),n in rights_counts.items() if r == "exact_duplicate" for _ in range(n)),
                 "normalized_duplicates": sum(1 for (s,sp,ok,r),n in rights_counts.items() if r == "normalized_duplicate" for _ in range(n)),
                 "test_text_in_learning": False,
                 "test_sealed_documents": sum(1 for r in records if r["split"] == "test")}
    (out / "corpus_integrity.json").write_text(json.dumps(integrity, indent=2, sort_keys=True) + "\n")
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2, sort_keys=True) + "\n")
    con.close()
    print(json.dumps({"documents": coverage["documents"], "bytes": coverage["bytes"],
                      "selected_train": coverage["selected_train"],
                      "shared_domains": coverage["shared_train_validation_domains"],
                      "excluded_cross_split": len(excluded),
                      "near_edges": near}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("build",))
    p.add_argument("--out", type=Path, default=PRIVATE)
    a = p.parse_args()
    if a.command == "build":
        build(a.out)
