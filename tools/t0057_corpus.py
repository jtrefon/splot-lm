"""T0057 bounded corpus expansion toward 100M provisional BPE16k tokens.

The builder reuses the verified T0053 reservoir as a fixed train/validation/test
base, adds only prospective permissively licensed public items, rejects any item
whose transitive family collides with a held base split, and physically separates
sealed test text from the ordinary learning files. No raw text is published.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import sys
import urllib.parse
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import ppc_corpus
from pretraining_corpus import provenance as prov
from pretraining_corpus import t0051_sources as s1
from pretraining_corpus import t0053_components as comp

DOMAINS = prov.DOMAINS
CAPS = {
    "ppc": 180 * 1024 * 1024,
    "dgt": 120 * 1024 * 1024,
    "openstax": 120 * 1024 * 1024,
    "ies": 20 * 1024 * 1024,
    "nces": 20 * 1024 * 1024,
    "usgs": 25 * 1024 * 1024,
    "nasa": 25 * 1024 * 1024,
    "wl-extra": 24 * 1024 * 1024,
}
T0053 = Path("/private/var/folders/xw/1ts56fvd6nz1r7zybsbkq6gm0000gn/T/opencode/t0053/private")
T0051 = Path("/private/var/folders/xw/1ts56fvd6nz1r7zybsbkq6gm0000gn/T/opencode/t0051/private")
T0046 = Path("/private/var/folders/xw/1ts56fvd6nz1r7zybsbkq6gm0000gn/T/opencode/t0046/private")
PRIVATE = Path("/private/var/folders/xw/1ts56fvd6nz1r7zybsbkq6gm0000gn/T/opencode/t0057/private")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            count += 1
    return count


def base_rows():
    return read_jsonl(T0053 / "reservoir/reservoir.jsonl")


def item_record(item, split="train"):
    return item.to_record(split=split)


def keys_for(record: dict) -> tuple[str, ...]:
    p = record.get("provenance", {})
    keys = list(comp.derive_family_keys({
        "source_id": record["source_id"], "group_id": record["group_id"],
        "family_keys": p.get("family_keys", []),
        "record_id": p.get("record_id", ""), "author": p.get("author", ""),
    }))
    for key in p.get("family_keys", []):
        if key not in keys:
            keys.append(key)
    return tuple(keys)


def normalize(text: str) -> str:
    return re.sub(r"\W+", "", text.casefold())


# --------------------------------------------------------------------------- #
# Prospective source adapters
# --------------------------------------------------------------------------- #
def ppc_extra(client, errors):
    """Extract new PPC train documents from the pinned T0046 archive."""
    archive = T0046 / "raw/2005-2007-tei.zip"
    if sha_file(archive) != s1.PPC_ARCHIVE_SHA:
        raise RuntimeError("PPC archive hash does not match T0046 pin")
    known = {r["provenance"]["record_id"] for r in base_rows()
             if r["source_id"] == "ppc"}
    with zipfile.ZipFile(archive) as z:
        docs = []
        for info in z.infolist():
            if not info.filename.endswith("/text_structure.xml"):
                continue
            directory = info.filename.rsplit("/", 1)[0]
            doc_id = directory.rsplit("/", 1)[-1]
            if doc_id in known or ppc_corpus.split_for(doc_id) != "train":
                continue
            if 20_000 <= info.file_size <= 2_500_000:
                docs.append((hashlib.sha256(doc_id.encode()).hexdigest(),
                             doc_id, info.file_size))
    docs.sort()
    selected, xml_bytes = [], 0
    for _, doc_id, size in docs:
        if xml_bytes >= 220 * 1024 * 1024:
            break
        selected.append(doc_id)
        xml_bytes += size
    out = PRIVATE / "ppc/term"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = ppc_corpus.extract(archive, out / "text", select=set(selected),
                              max_documents=len(selected),
                              max_document_bytes=4 * 1024 * 1024)
    (out / "documents.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(T0046 / "rights-page.html", PRIVATE / "ppc/rights-page.html")
    produced = 0
    for item in s1.ppc(PRIVATE / "ppc", max_bytes=CAPS["ppc"], errors=errors):
        produced += len(item.text.encode())
        yield item
    print(json.dumps({"source": "ppc", "selected_documents": len(selected),
                      "xml_bytes": xml_bytes, "text_bytes": produced}), flush=True)


def dgt_volume(client, errors, volume="DGT-TM-2015", name="Vol_2014_1.zip"):
    """One DGT-TM volume not used by T0053 (2014 reference year)."""
    url = f"https://wt-public.emm4u.eu/Resources/{volume}/{name}"
    licence = s1.evidence(client, s1.DGT_LICENSE_URL, allowed_hosts={"eur-lex.europa.eu"})
    archive = client.fetch(url, max_bytes=256 << 20, allowed_hosts=s1.DGT_HOSTS,
                           content_types=("application/zip", "application/octet-stream"))
    zip_sha = sha(archive.data)
    produced = 0
    with zipfile.ZipFile(io.BytesIO(archive.data)) as bundle:
        for member in sorted(bundle.namelist()):
            if not member.casefold().endswith(".tmx"):
                continue
            pairs = s1._tmx_pairs(bundle.read(member))
            pl_parts, en_parts, chunk = [], [], 0
            for tuid, pl, en in pairs:
                pl_parts.append(pl)
                en_parts.append(en)
                if (sum(len(x.encode()) for x in pl_parts) >= 4000 or
                        sum(len(x.encode()) for x in en_parts) >= 4000):
                    group = prov.family_key("dgt", volume, Path(member).stem, str(chunk))
                    for language, parts in (("pl", pl_parts), ("en", en_parts)):
                        text = s1.clean("\n".join(parts))
                        size = len(text.encode())
                        if size < 200:
                            continue
                        if produced + size > CAPS["dgt"]:
                            return
                        yield s1._item(
                            source_id="dgt-tm", source_family="dgt-tm",
                            source_revision=f"sha256:{zip_sha}",
                            record_id=f"{member}:{chunk}:{language}",
                            item_sha256=zip_sha, item_url=url, text=text,
                            language=language, domain="social_science",
                            subdomain="law", genre="legal",
                            license_id="EU-REUSE-2011-833",
                            license_version="2011/833/EU",
                            license_url=s1.DGT_LICENSE_URL,
                            license_evidence_sha256=licence["sha256"],
                            license_basis="Commission Decision 2011/833/EU reuse; official DGT-TM distribution",
                            attribution="European Commission, DGT Translation Memory",
                            author="European Commission", author_death_year=None,
                            translator_death_years=(), edition=f"{volume}/{name}",
                            territorial_basis="EU reuse decision; worldwide with acknowledgement",
                            derivation="parallel", parent_record_id=f"{member}:{chunk}",
                            family_keys=(group, prov.family_key("dgt", volume, Path(member).stem)),
                            group_id=group, retrieved_utc=s1.utc_now(),
                            raw_bytes=len(archive.data), source_url=url,
                            notes=f"TMX parallel segment; first_tuid={tuid}")
                        produced += size
                    pl_parts, en_parts = [], []
                    chunk += 1
    print(json.dumps({"source": "dgt-tm", "volume": volume,
                      "archive_sha256": zip_sha, "text_bytes": produced}), flush=True)


OS_SLUGS = {
    "algebra-and-trigonometry": ("math", "algebra"),
    "college-algebra": ("math", "algebra"),
    "prealgebra": ("math", "arithmetic"),
    "precalculus": ("math", "precalculus"),
    "elementary-algebra": ("math", "algebra"),
    "intermediate-algebra": ("math", "algebra"),
    "introductory-statistics": ("math", "statistics"),
    "introductory-business-statistics": ("math", "statistics"),
    "college-physics": ("physical_science", "physics"),
    "astronomy": ("physical_science", "astronomy"),
    "chemistry": ("physical_science", "chemistry"),
    "chemistry-atoms-first": ("physical_science", "chemistry"),
    "biology": ("life_science", "biology"),
    "anatomy-and-physiology": ("life_science", "anatomy"),
    "american-government-3e": ("social_science", "government"),
    "principles-economics-2e": ("social_science", "economics"),
    "principles-macroeconomics-2e": ("social_science", "economics"),
    "principles-microeconomics-2e": ("social_science", "economics"),
    "psychology": ("social_science", "psychology"),
    "introduction-sociology-2e": ("social_science", "sociology"),
    "introduction-intellectual-property": ("social_science", "law"),
}
OS_QUOTAS = {"math": 34 << 20, "physical_science": 34 << 20,
             "life_science": 28 << 20, "social_science": 24 << 20}


def openstax_cc_by(client, errors):
    found = client.fetch(
        "https://openstax.org/apps/cms/api/v2/pages/?type=books.Book"
        "&fields=title,slug,license_name,license_version,license_url,pdf_url,book_state"
        "&limit=200", max_bytes=8 << 20, allowed_hosts=s1.OS_HOSTS,
        content_types=("application/json", "text/html"))
    payload = json.loads(found.data)
    listing_sha = sha(found.data)
    books = {}
    for book in payload.get("items", []):
        slug = (book.get("meta") or {}).get("slug")
        if slug in OS_SLUGS and book.get("pdf_url") and \
                book.get("license_name") == "Creative Commons Attribution License" and \
                book.get("license_version") == "4.0":
            books[slug] = book
    produced = Counter()
    for slug, (domain, subdomain) in OS_SLUGS.items():
        book = books.get(slug)
        if not book or produced[domain] >= OS_QUOTAS[domain]:
            continue
        try:
            pdf = client.fetch(book["pdf_url"], max_bytes=256 << 20,
                               allowed_hosts=s1.OS_HOSTS,
                               content_types=("application/pdf",))
            text = s1.pdf_text(pdf.data)
            pdf_sha = sha(pdf.data)
            group = prov.family_key("openstax", slug)
            for index, chunk in enumerate(s1.chunk_text(text)):
                size = len(chunk.encode())
                if produced[domain] + size > OS_QUOTAS[domain]:
                    break
                yield s1._item(
                    source_id="openstax-us", source_family="openstax-us",
                    source_revision=f"sha256:{pdf_sha}",
                    record_id=f"{slug}:chunk{index}", item_sha256=pdf_sha,
                    item_url=book["pdf_url"], text=chunk, language="en",
                    domain=domain, subdomain=subdomain, genre="textbook",
                    license_id="CC-BY-4.0", license_version="4.0",
                    license_url="https://creativecommons.org/licenses/by/4.0/",
                    license_evidence_sha256=listing_sha,
                    license_basis="OpenStax CMS metadata license_name CC BY 4.0",
                    attribution=f"OpenStax, {book.get('title')}; CC BY 4.0",
                    author="OpenStax", author_death_year=None,
                    translator_death_years=(), edition=book.get("title") or slug,
                    territorial_basis="CC BY 4.0 worldwide",
                    derivation="original", parent_record_id="",
                    family_keys=(group,), group_id=group,
                    retrieved_utc=s1.utc_now(), raw_bytes=len(pdf.data),
                    source_url=book.get("license_url", ""),
                    notes="PDF body text; retired CC BY edition")
                produced[domain] += size
        except Exception as exc:
            errors.append({"source": "openstax-us", "record": slug,
                           "error": f"{type(exc).__name__}: {exc}"})
    print(json.dumps({"source": "openstax-us", "books": len(books),
                      "listing_sha256": listing_sha,
                      "text_bytes": dict(produced)}), flush=True)


NCES_DOCS = {
    "2024144": "https://nces.ed.gov/pubs2024/2024144.pdf",
    "2024145": "https://nces.ed.gov/pubs2024/2024145.pdf",
}


def nces(client, errors):
    policy = s1.evidence(client, "https://nces.ed.gov/", allowed_hosts={"nces.ed.gov"})
    produced = 0
    for name, url in NCES_DOCS.items():
        try:
            pdf = client.fetch(url, max_bytes=64 << 20, allowed_hosts={"nces.ed.gov"},
                               content_types=("application/pdf",))
            text = s1.pdf_text(pdf.data)
            pdf_sha = sha(pdf.data)
            group = prov.family_key("nces", name)
            for index, chunk in enumerate(s1.chunk_text(text)):
                size = len(chunk.encode())
                if produced + size > CAPS["nces"]:
                    return
                yield s1._item(
                    source_id="nces", source_family="nces",
                    source_revision=f"sha256:{pdf_sha}",
                    record_id=f"{name}:chunk{index}", item_sha256=pdf_sha,
                    item_url=url, text=chunk, language="en",
                    domain="education", subdomain="statistics", genre="report",
                    license_id="US-GOV-PD", license_version="",
                    license_url="https://nces.ed.gov/",
                    license_evidence_sha256=policy["sha256"],
                    license_basis="US Government work; 17 U.S.C. 105",
                    attribution=f"National Center for Education Statistics, {name}",
                    author="National Center for Education Statistics",
                    author_death_year=None, translator_death_years=(),
                    edition=name, territorial_basis="US Government public domain",
                    derivation="original", parent_record_id="",
                    family_keys=(group,), group_id=group,
                    retrieved_utc=s1.utc_now(), raw_bytes=len(pdf.data),
                    source_url=url, notes="NCES Condition of Education report")
                produced += size
        except Exception as exc:
            errors.append({"source": "nces", "record": name,
                           "error": f"{type(exc).__name__}: {exc}"})
    print(json.dumps({"source": "nces", "text_bytes": produced}), flush=True)


def wl_extra(base_ids: set[str]):
    produced = 0
    for record in read_jsonl(T0051 / "reservoir/reservoir.jsonl"):
        if record["source_id"] != "wolne-lektury" or record["doc_id"] in base_ids:
            continue
        size = len(record["text"].encode())
        if produced + size > CAPS["wl-extra"]:
            break
        record = dict(record)
        record["split"] = "train"
        yield record
        produced += size
    print(json.dumps({"source": "wolne-lektury-extra", "text_bytes": produced}), flush=True)


def numpy_docs(client, errors):
    """NumPy documentation at a pinned tag; BSD-3-Clause."""
    try:
        commit = s1._github_commit(client, "numpy/numpy", "v2.1.3")
        archive = s1._tarball(client, "numpy/numpy", commit, max_bytes=64 << 20)
        archive_sha = sha(archive)
        licence = client.fetch(
            f"https://raw.githubusercontent.com/numpy/numpy/{commit}/LICENSE.txt",
            max_bytes=2 << 20, allowed_hosts=s1.GITHUB_HOSTS,
            content_types=("text/plain", "application/octet-stream"))
        licence_sha = sha(licence.data)
        produced = 0
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
            for member in sorted(bundle.getmembers(), key=lambda value: value.name):
                if not member.isfile() or not member.name.endswith((".rst", ".md")):
                    continue
                if "/doc/source/" not in member.name:
                    continue
                handle = bundle.extractfile(member)
                if handle is None:
                    continue
                text = s1.clean(handle.read().decode("utf-8", errors="replace"))
                size = len(text.encode())
                if size < 200 or produced + size > CAPS.get("numpy", 24 << 20):
                    continue
                group = prov.family_key("numpy", member.name.split("/doc/source/", 1)[-1].split("/")[0])
                yield s1._item(
                    source_id="numpy-docs", source_family="numpy-docs",
                    source_revision=f"git:{commit}", record_id=member.name,
                    item_sha256=archive_sha,
                    item_url=f"https://github.com/numpy/numpy/blob/{commit}/{member.name}",
                    text=text, language="en", domain="programming",
                    subdomain="scientific-computing", genre="documentation",
                    license_id="BSD-3-Clause", license_version="3-Clause",
                    license_url="https://opensource.org/license/bsd-3-clause",
                    license_evidence_sha256=licence_sha,
                    license_basis="NumPy repository LICENSE.txt at pinned commit",
                    attribution=f"NumPy Developers, NumPy {commit}",
                    author="NumPy Developers", author_death_year=None,
                    translator_death_years=(), edition="NumPy v2.1.3",
                    territorial_basis="BSD-3-Clause; worldwide",
                    derivation="original", parent_record_id="",
                    family_keys=(group,), group_id=group,
                    retrieved_utc=s1.utc_now(), raw_bytes=size,
                    source_url=f"https://github.com/numpy/numpy/tree/{commit}",
                    notes="doc/source tree only")
                produced += size
        print(json.dumps({"source": "numpy-docs", "text_bytes": produced}), flush=True)
    except Exception as exc:
        errors.append({"source": "numpy-docs", "record": "tarball",
                       "error": f"{type(exc).__name__}: {exc}"})


def acquire(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    client = s1.HttpClient(timeout=120)
    errors = []
    sources = {}
    base = list(base_rows())
    base_ids = {r["doc_id"] for r in base}
    generators = {
        "ppc": lambda: ppc_extra(client, errors),
        "dgt": lambda: dgt_volume(client, errors),
        "openstax": lambda: openstax_cc_by(client, errors),
        "nces": lambda: nces(client, errors),
        "ies": lambda: s1.ies(client, max_bytes=CAPS["ies"], errors=errors),
        "usgs": lambda: s1.usgs(client, max_bytes=CAPS["usgs"], errors=errors,
                                max_documents=80),
        "nasa": lambda: s1.nasa(client, max_bytes=CAPS["nasa"], errors=errors,
                                max_documents=80),
        "wl-extra": lambda: wl_extra(base_ids),
    }
    all_new = []
    for name, factory in generators.items():
        before = len(all_new)
        try:
            for item in factory():
                if isinstance(item, dict):
                    record = item
                else:
                    record = item_record(item, "train")
                all_new.append(record)
        except Exception as exc:
            errors.append({"source": name, "error": f"{type(exc).__name__}: {exc}"})
        sources[name] = {
            "records": len(all_new) - before,
            "text_bytes": sum(len(r["text"].encode()) for r in all_new[before:]),
        }
    write_jsonl(out / "new-items.jsonl", all_new)
    summary = {
        "schema": "splot-T0057-acquisition-v1",
        "sources": sources,
        "new_records": len(all_new),
        "new_text_bytes": sum(len(r["text"].encode()) for r in all_new),
        "network_bytes_read": client.bytes_read,
        "requests": client.requests,
        "errors": errors,
        "caps": CAPS,
    }
    (out / "acquisition.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"new_records": len(all_new),
                      "new_text_bytes": summary["new_text_bytes"],
                      "network_bytes": client.bytes_read,
                      "errors": len(errors)}, indent=2))


# --------------------------------------------------------------------------- #
# Merge, transitive grouping, dedup and sealed split
# --------------------------------------------------------------------------- #
def build(out: Path, base_path: Path = T0053 / "reservoir/reservoir.jsonl"):
    out.mkdir(parents=True, exist_ok=True)
    base = list(read_jsonl(base_path))
    source = out / "new-items-final2.jsonl"
    if not source.exists():
        source = out / "new-items-final.jsonl"
    if not source.exists():
        source = out / "new-items.jsonl"
    new = list(read_jsonl(source))
    base_ids = {r["doc_id"] for r in base}
    content = {r["content_sha256"] for r in base}
    normalized = {sha(normalize(r["text"]).encode()) for r in base}
    key_splits = defaultdict(set)
    uf = comp.UnionFind()
    for r in base:
        keys = [r["component_id"], r["group_id"]] + list(
            r.get("provenance", {}).get("family_keys", []))
        for key in keys:
            key_splits[key].add(r["split"])
            uf.union(keys[0], key)
    accepted, rejected = [], Counter()
    for r in new:
        if r["doc_id"] in base_ids:
            rejected["base_doc_id"] += 1
            continue
        r["content_sha256"] = sha(r["text"].encode())
        r["bytes"] = len(r["text"].encode())
        keys = keys_for(r)
        if not keys:
            keys = (r["group_id"],)
        held = {split for key in keys for split in key_splits.get(key, ())
                if split != "train"}
        if held:
            rejected["held_family_collision"] += 1
            continue
        if r["content_sha256"] in content:
            rejected["exact_duplicate"] += 1
            continue
        norm = sha(normalize(r["text"]).encode())
        if norm in normalized:
            rejected["normalized_duplicate"] += 1
            continue
        content.add(r["content_sha256"])
        normalized.add(norm)
        for key in keys:
            key_splits[key].add("train")
            uf.union(keys[0], key)
        accepted.append((r, keys))
    for r, keys in accepted:
        root = uf.find(keys[0])
        r["component_id"] = root if root.startswith("comp:") else "comp:" + sha(root.encode())[:16]
        r["split"] = "train"
    train = [r for r in base if r["split"] == "train"] + [r for r, _ in accepted]
    validation = [r for r in base if r["split"] == "validation"]
    test = [r for r in base if r["split"] == "test"]
    for rows in (train, validation, test):
        rows.sort(key=lambda r: r["doc_id"])
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "validation.jsonl", validation)
    write_jsonl(out / "test-sealed.jsonl", test)
    metadata = []
    for split, rows in (("train", train), ("validation", validation), ("test", test)):
        for r in rows:
            p = r.get("provenance", {})
            metadata.append({
                "schema": "splot-T0057-manifest-v1", "doc_id": r["doc_id"],
                "source_id": r["source_id"], "group_id": r["group_id"],
                "component_id": r["component_id"], "split": split,
                "language": r["language"], "domain": r["domain"],
                "subdomain": r["subdomain"], "genre": r["genre"],
                "content_sha256": r["content_sha256"],
                "bytes": len(r["text"].encode()),
                "revision": r.get("revision") or p.get("source_revision"),
                "license_id": r.get("license_id"),
                "license_evidence_sha256": r.get("license_evidence_sha256"),
                "item_sha256": p.get("item_sha256"),
                "record_id": p.get("record_id"),
                "family_keys": p.get("family_keys", []),
            })
    metadata.sort(key=lambda r: r["doc_id"])
    write_jsonl(out / "manifest.jsonl", metadata)
    write_jsonl(out / "test-metadata.jsonl",
                [r for r in metadata if r["split"] == "test"])
    # Dedicated sealed-test integrity path: hash text bytes, emit counts only.
    sealed_ok = 0
    sealed_bad = 0
    with (out / "test-sealed.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if sha(r["text"].encode()) == r["content_sha256"]:
                sealed_ok += 1
            else:
                sealed_bad += 1
    (out / "sealed-audit.json").write_text(json.dumps({
        "schema": "splot-T0057-sealed-audit-v1",
        "sealed_sha256": sha_file(out / "test-sealed.jsonl"),
        "sealed_bytes": (out / "test-sealed.jsonl").stat().st_size,
        "test_documents": len(test), "content_hashes_ok": sealed_ok,
        "content_hashes_bad": sealed_bad,
        "ordinary_learning_files": ["train.jsonl", "validation.jsonl"],
        "note": "sealed text is read only by this dedicated integrity path",
    }, indent=2, sort_keys=True) + "\n")
    def count(rows, key):
        c = Counter()
        for r in rows:
            c[key(r)] += len(r["text"].encode())
        return dict(sorted(c.items()))
    coverage = {
        "schema": "splot-T0057-coverage-v1",
        "documents": {"train": len(train), "validation": len(validation), "test": len(test)},
        "bytes": {"train": sum(len(r["text"].encode()) for r in train),
                  "validation": sum(len(r["text"].encode()) for r in validation),
                  "test": sum(len(r["text"].encode()) for r in test)},
        "by_source_split": {},
        "by_language_split": {},
        "by_domain_split": {},
        "by_cell_split": {},
    }
    for split, rows in (("train", train), ("validation", validation), ("test", test)):
        for r in rows:
            for bucket, key in (("by_source_split", r["source_id"]),
                                ("by_language_split", r["language"]),
                                ("by_domain_split", r["domain"]),
                                ("by_cell_split", f"{r['language']}|{r['domain']}")):
                d = coverage[bucket].setdefault(key, {})
                d[split] = d.get(split, 0) + len(r["text"].encode())
    pl_train = sum(len(r["text"].encode()) for r in train if r["language"] == "pl")
    en_train = sum(len(r["text"].encode()) for r in train if r["language"] == "en")
    coverage["train_pl_natural_share"] = pl_train / (pl_train + en_train) if pl_train + en_train else None
    coverage["validation_pl_bytes"] = sum(len(r["text"].encode()) for r in validation if r["language"] == "pl")
    coverage["validation_en_bytes"] = sum(len(r["text"].encode()) for r in validation if r["language"] == "en")
    train_domains = sorted({r["domain"] for r in train})
    val_domains = sorted({r["domain"] for r in validation})
    coverage["train_domains"] = train_domains
    coverage["validation_domains"] = val_domains
    coverage["shared_train_validation_domains"] = sorted(set(train_domains) & set(val_domains))
    coverage["missing_train_domains"] = sorted(set(DOMAINS) - set(train_domains))
    coverage["missing_validation_domains"] = sorted(set(DOMAINS) - set(val_domains))
    coverage["source_concentration_train"] = max(
        (v.get("train", 0) for v in coverage["by_source_split"].values()), default=0) / max(
        coverage["bytes"]["train"], 1)
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2, sort_keys=True) + "\n")
    component_splits = defaultdict(set)
    for r in train + validation + test:
        component_splits[r["component_id"]].add(r["split"])
    collisions = {k: sorted(v) for k, v in component_splits.items() if len(v) > 1}
    (out / "dedup.json").write_text(json.dumps({
        "schema": "splot-T0057-dedup-v1",
        "base_documents": len(base), "new_candidates": len(new),
        "accepted_new": len(accepted), "rejected": dict(rejected),
        "exact_duplicate_policy": "content_sha256 against all base and accepted",
        "normalized_duplicate_policy": "casefolded non-word removal against all base and accepted",
        "near_duplicate_policy": "not performed in this bounded build; reported as a limitation",
        "components": len(component_splits),
        "cross_split_components": collisions,
        "cross_split_collision_count": len(collisions),
    }, indent=2, sort_keys=True) + "\n")
    summary = {
        "schema": "splot-T0057-build-v1",
        "base_documents": len(base), "new_candidates": len(new),
        "accepted_new": len(accepted), "rejected": dict(rejected),
        "train_documents": len(train), "validation_documents": len(validation),
        "test_documents": len(test),
        "train_bytes": coverage["bytes"]["train"],
        "validation_bytes": coverage["bytes"]["validation"],
        "test_bytes": coverage["bytes"]["test"],
        "train_pl_natural_share": coverage["train_pl_natural_share"],
        "cross_split_components": len(collisions),
    }
    (out / "build-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))


def usgs_expand(client, errors):
    """USGS reports with a larger per-PDF cap than the T0051 adapter."""
    licence = s1.evidence(client, s1.USGS_LICENSE_URL, allowed_hosts={"www.usgs.gov"})
    total = produced = 0
    for query in ("geography", "earth science", "geologic map"):
        if total >= 40 << 20 or produced >= 120:
            return
        try:
            found = client.fetch(
                "https://pubs.usgs.gov/pubs-services/publication/"
                f"?q={urllib.parse.quote(query)}&page_size=40",
                max_bytes=16 << 20, allowed_hosts=s1.USGS_HOSTS,
                content_types=("application/json",))
            data = json.loads(found.data)
            listing_sha = sha(found.data)
            for record in data.get("records", []):
                if total >= 40 << 20 or produced >= 120:
                    return
                pdf_url = ""
                for link in record.get("links") or []:
                    candidate = link.get("url") or ""
                    if "pubs.usgs.gov" in candidate and candidate.endswith(".pdf") \
                            and "spanish" not in candidate.casefold():
                        pdf_url = candidate
                        break
                if not pdf_url:
                    continue
                try:
                    pdf = client.fetch(pdf_url, max_bytes=128 << 20,
                                       allowed_hosts=s1.USGS_HOSTS,
                                       content_types=("application/pdf",))
                    text = s1.pdf_text(pdf.data)
                    pdf_sha = sha(pdf.data)
                    title = s1.clean(record.get("title") or record.get("id"))
                    group = prov.family_key("usgs", str(record.get("id")))
                    for index, chunk in enumerate(s1.chunk_text(text)):
                        size = len(chunk.encode())
                        if total + size > 40 << 20:
                            return
                        yield s1._item(
                            source_id="usgs", source_family="usgs",
                            source_revision=f"sha256:{pdf_sha}",
                            record_id=f"{record.get('id')}:chunk{index}",
                            item_sha256=pdf_sha, item_url=pdf_url,
                            text=chunk, language="en", domain="geography",
                            subdomain="earth-science", genre="report",
                            license_id="US-GOV-PD", license_version="",
                            license_url=s1.USGS_LICENSE_URL,
                            license_evidence_sha256=licence["sha256"],
                            license_basis="US Government work; 17 U.S.C. 105",
                            attribution=f"USGS, {title}",
                            author="United States Geological Survey",
                            author_death_year=None, translator_death_years=(),
                            edition=str(record.get("id")),
                            territorial_basis="US Government public domain",
                            derivation="original", parent_record_id="",
                            family_keys=(group,), group_id=group,
                            retrieved_utc=s1.utc_now(), raw_bytes=len(pdf.data),
                            source_url=pdf_url,
                            notes=f"query={query}; listing_sha256={listing_sha}")
                        total += size
                    produced += 1
                except Exception as exc:
                    errors.append({"source": "usgs", "record": record.get("id"),
                                   "error": f"{type(exc).__name__}: {exc}"})
        except Exception as exc:
            errors.append({"source": "usgs", "record": query,
                           "error": f"{type(exc).__name__}: {exc}"})


def go_docs(client, errors):
    """Go documentation at a pinned tag; BSD-3-Clause."""
    try:
        commit = s1._github_commit(client, "golang/go", "go1.23.4")
        archive = s1._tarball(client, "golang/go", commit, max_bytes=96 << 20)
        archive_sha = sha(archive)
        licence = client.fetch(
            f"https://raw.githubusercontent.com/golang/go/{commit}/LICENSE",
            max_bytes=2 << 20, allowed_hosts=s1.GITHUB_HOSTS,
            content_types=("text/plain", "application/octet-stream"))
        licence_sha = sha(licence.data)
        produced = 0
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
            for member in sorted(bundle.getmembers(), key=lambda value: value.name):
                if not member.isfile() or not member.name.endswith((".md", ".html", ".txt")):
                    continue
                if "/doc/" not in member.name:
                    continue
                handle = bundle.extractfile(member)
                if handle is None:
                    continue
                text = s1.clean(handle.read().decode("utf-8", errors="replace"))
                size = len(text.encode())
                if size < 200 or produced + size > (20 << 20):
                    continue
                tail = member.name.split("/doc/", 1)[-1]
                group = prov.family_key("go", tail.split("/")[0])
                yield s1._item(
                    source_id="go-docs", source_family="go-docs",
                    source_revision=f"git:{commit}", record_id=member.name,
                    item_sha256=archive_sha,
                    item_url=f"https://github.com/golang/go/blob/{commit}/{member.name}",
                    text=text, language="en", domain="programming",
                    subdomain="language-docs", genre="documentation",
                    license_id="BSD-3-Clause", license_version="3-Clause",
                    license_url="https://opensource.org/license/bsd-3-clause",
                    license_evidence_sha256=licence_sha,
                    license_basis="Go repository LICENSE at pinned commit",
                    attribution=f"The Go Authors, Go {commit}",
                    author="The Go Authors", author_death_year=None,
                    translator_death_years=(), edition="Go 1.23.4",
                    territorial_basis="BSD-3-Clause; worldwide",
                    derivation="original", parent_record_id="",
                    family_keys=(group,), group_id=group,
                    retrieved_utc=s1.utc_now(), raw_bytes=size,
                    source_url=f"https://github.com/golang/go/tree/{commit}",
                    notes="doc tree only")
                produced += size
        print(json.dumps({"source": "go-docs", "text_bytes": produced}), flush=True)
    except Exception as exc:
        errors.append({"source": "go-docs", "record": "tarball",
                       "error": f"{type(exc).__name__}: {exc}"})


def acquire_second_pass(out: Path):
    """Expand PPC/DGT/OpenStax and add NumPy without re-fetching kept sources."""
    existing = list(read_jsonl(out / "new-items.jsonl"))
    kept = [r for r in existing if r["source_id"] not in
            {"ppc", "dgt-tm", "openstax-us", "numpy-docs"}]
    client = s1.HttpClient(timeout=180)
    errors = []
    added = list(kept)
    # PPC: more train documents from the same pinned archive.
    for item in ppc_extra(client, errors):
        added.append(item_record(item, "train"))
    # DGT: three additional reference years, balanced PL/EN.
    for volume, name in (("DGT-TM-2016", "Vol_2015_1.zip"),
                         ("DGT-TM-2017", "Vol_2016_1.zip"),
                         ("DGT-TM-2018", "Vol_2017_1.zip")):
        try:
            for item in dgt_volume(client, errors, volume, name):
                added.append(item_record(item, "train"))
        except Exception as exc:
            errors.append({"source": "dgt-tm", "record": f"{volume}/{name}",
                           "error": f"{type(exc).__name__}: {exc}"})
    # OpenStax biology: the one CC BY book over the first-pass PDF cap.
    try:
        found = client.fetch(
            "https://openstax.org/apps/cms/api/v2/pages/?type=books.Book"
            "&fields=title,slug,license_name,license_version,license_url,pdf_url"
            "&limit=200", max_bytes=8 << 20, allowed_hosts=s1.OS_HOSTS,
            content_types=("application/json", "text/html"))
        payload = json.loads(found.data)
        listing_sha = sha(found.data)
        book = next((b for b in payload.get("items", [])
                     if (b.get("meta") or {}).get("slug") == "biology" and
                     b.get("license_name") == "Creative Commons Attribution License" and
                     b.get("license_version") == "4.0"), None)
        if book:
            pdf = client.fetch(book["pdf_url"], max_bytes=320 << 20,
                               allowed_hosts=s1.OS_HOSTS,
                               content_types=("application/pdf",))
            text = s1.pdf_text(pdf.data)
            pdf_sha = sha(pdf.data)
            group = prov.family_key("openstax", "biology")
            produced = 0
            for index, chunk in enumerate(s1.chunk_text(text)):
                size = len(chunk.encode())
                if produced + size > 28 << 20:
                    break
                added.append(item_record(s1._item(
                    source_id="openstax-us", source_family="openstax-us",
                    source_revision=f"sha256:{pdf_sha}",
                    record_id=f"biology:chunk{index}", item_sha256=pdf_sha,
                    item_url=book["pdf_url"], text=chunk, language="en",
                    domain="life_science", subdomain="biology", genre="textbook",
                    license_id="CC-BY-4.0", license_version="4.0",
                    license_url="https://creativecommons.org/licenses/by/4.0/",
                    license_evidence_sha256=listing_sha,
                    license_basis="OpenStax CMS metadata license_name CC BY 4.0",
                    attribution=f"OpenStax, {book.get('title')}; CC BY 4.0",
                    author="OpenStax", author_death_year=None,
                    translator_death_years=(), edition=book.get("title") or "biology",
                    territorial_basis="CC BY 4.0 worldwide",
                    derivation="original", parent_record_id="",
                    family_keys=(group,), group_id=group,
                    retrieved_utc=s1.utc_now(), raw_bytes=len(pdf.data),
                    source_url=book.get("license_url", ""),
                    notes="PDF body text; retired CC BY edition"), "train"))
                produced += size
            print(json.dumps({"source": "openstax-biology", "text_bytes": produced}), flush=True)
    except Exception as exc:
        errors.append({"source": "openstax-us", "record": "biology",
                       "error": f"{type(exc).__name__}: {exc}"})
    for item in numpy_docs(client, errors):
        added.append(item_record(item, "train"))
    write_jsonl(out / "new-items-2.jsonl", added)
    summary = {
        "schema": "splot-T0057-acquisition-v2",
        "kept_records": len(kept), "total_records": len(added),
        "total_text_bytes": sum(len(r["text"].encode()) for r in added),
        "network_bytes_read": client.bytes_read, "requests": client.requests,
        "errors": errors, "caps": CAPS,
    }
    (out / "acquisition-2.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"total_records": len(added),
                      "total_text_bytes": summary["total_text_bytes"],
                      "network_bytes": client.bytes_read,
                      "errors": len(errors)}, indent=2))


def acquire_third_pass(out: Path):
    existing = list(read_jsonl(out / "new-items-2.jsonl"))
    kept = [r for r in existing if r["source_id"] not in
            {"ppc", "usgs", "go-docs"}]
    client = s1.HttpClient(timeout=180)
    errors = []
    added = list(kept)
    for item in ppc_extra(client, errors):
        added.append(item_record(item, "train"))
    for item in usgs_expand(client, errors):
        added.append(item_record(item, "train"))
    for item in go_docs(client, errors):
        added.append(item_record(item, "train"))
    write_jsonl(out / "new-items-3.jsonl", added)
    summary = {
        "schema": "splot-T0057-acquisition-v3",
        "kept_records": len(kept), "total_records": len(added),
        "total_text_bytes": sum(len(r["text"].encode()) for r in added),
        "network_bytes_read": client.bytes_read, "requests": client.requests,
        "errors": errors, "caps": CAPS,
    }
    (out / "acquisition-3.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"total_records": len(added),
                      "total_text_bytes": summary["total_text_bytes"],
                      "network_bytes": client.bytes_read,
                      "errors": len(errors)}, indent=2))


def add_dgt2020(out: Path):
    rows = list(read_jsonl(out / "new-items-final.jsonl"))
    client = s1.HttpClient(timeout=180)
    errors = []
    for item in dgt_volume(client, errors, "DGT-TM-2020", "Vol_2019_1.zip"):
        record = item_record(item, "train")
        rows.append(record)
    rows = sorted({r["doc_id"]: r for r in rows}.values(), key=lambda r: r["doc_id"])
    write_jsonl(out / "new-items-final2.jsonl", rows)
    by = {}
    for r in rows:
        key = f"{r['source_id']}|{r['language']}"
        e = by.setdefault(key, {"records": 0, "bytes": 0})
        e["records"] += 1; e["bytes"] += len(r["text"].encode())
    summary = {"schema": "splot-T0057-acquisition-final2-v1", "records": len(rows),
               "text_bytes": sum(len(r["text"].encode()) for r in rows),
               "by_source_language": dict(sorted(by.items())),
               "network_bytes_read": client.bytes_read, "errors": errors}
    (out / "acquisition-final2.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"records": len(rows), "text_bytes": summary["text_bytes"],
                      "pl_bytes": sum(v["bytes"] for k, v in by.items() if k.endswith("|pl")),
                      "en_bytes": sum(v["bytes"] for k, v in by.items() if k.endswith("|en")),
                      "errors": len(errors)}, indent=2))


def finalize(out: Path):
    first = list(read_jsonl(out / "new-items.jsonl"))
    third = list(read_jsonl(out / "new-items-3.jsonl"))
    keep_first = [r for r in first if r["source_id"] in {"openstax-us", "dgt-tm"}]
    merged = {r["doc_id"]: r for r in keep_first + third}
    client = s1.HttpClient(timeout=180)
    errors = []
    for item in usgs_expand(client, errors):
        record = item_record(item, "train")
        merged[record["doc_id"]] = record
    for item in dgt_volume(client, errors, "DGT-TM-2019", "Vol_2018_1.zip"):
        record = item_record(item, "train")
        merged[record["doc_id"]] = record
    rows = sorted(merged.values(), key=lambda r: r["doc_id"])
    write_jsonl(out / "new-items-final.jsonl", rows)
    by = {}
    for r in rows:
        key = f"{r['source_id']}|{r['language']}"
        entry = by.setdefault(key, {"records": 0, "bytes": 0})
        entry["records"] += 1
        entry["bytes"] += len(r["text"].encode())
    summary = {
        "schema": "splot-T0057-acquisition-final-v1",
        "records": len(rows),
        "text_bytes": sum(len(r["text"].encode()) for r in rows),
        "by_source_language": dict(sorted(by.items())),
        "network_bytes_read": client.bytes_read,
        "errors": errors,
    }
    (out / "acquisition-final.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"records": len(rows), "text_bytes": summary["text_bytes"],
                      "pl_bytes": sum(v["bytes"] for k, v in by.items() if k.endswith("|pl")),
                      "en_bytes": sum(v["bytes"] for k, v in by.items() if k.endswith("|en")),
                      "errors": len(errors)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("acquire", "build", "acquire2", "acquire3", "finalize", "add-dgt2020"))
    parser.add_argument("--out", type=Path, default=PRIVATE)
    args = parser.parse_args()
    if args.command == "acquire":
        acquire(args.out)
    elif args.command == "acquire2":
        acquire_second_pass(args.out)
    elif args.command == "acquire3":
        acquire_third_pass(args.out)
    elif args.command == "finalize":
        finalize(args.out)
    elif args.command == "add-dgt2020":
        add_dgt2020(args.out)
    elif args.command == "build":
        build(args.out)
