"""T0095 lawful corpus acquisition for the 2B-token research reference.

The tool is deliberately task-owned and resumable.  It downloads only the
pinned artifacts named in the frozen acquisition study, records their hashes,
and writes canonical ``splot-doc-v1`` JSONL documents with item-level terms.
No raw corpus text is published.

Supported source kinds:

* ``parquet-text``  -- a Hugging Face parquet shard with a text column
* ``wikipedia``     -- the Wikimedia parquet mirror with article rows
* ``code-tarball``  -- a pinned GitHub tarball, text files selected by suffix
* ``jsonl-dialogue``-- gzipped OpenAssistant message JSONL (Polish subset)

Every document is assigned to train or validation by a stable source-local
hash, except code, which is split by repository to keep family components
disjoint.  The packer performs the actual exact/normalized/near dedup.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

UA = "splot-t0095-acquisition/1.0 (research corpus construction)"
UTC_RE = re.compile(r"^20[0-9]{2}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MAX_DOC_BYTES = 3_900_000
VALIDATION_FRACTION = 0.004
CODE_SUFFIXES = (".py", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp", ".go",
                 ".java", ".js", ".ts", ".tsx", ".md", ".rst", ".toml",
                 ".yaml", ".yml", ".sh", ".txt")
CODE_SKIP_DIRS = (".git", "third_party", "third-party", "vendor", "node_modules",
                  "target", "build", "dist", "__pycache__")


class AcquireError(RuntimeError):
    pass


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_jsonl(handle, value):
    handle.write(canonical(value).encode("utf-8") + b"\n")


def download(url, dest, *, expected_size=None, timeout=180):
    """Resumable download with a size check.  Returns the local Path."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_size is None or dest.stat().st_size == expected_size:
            return dest
        dest.unlink()
    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": UA, "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            mode = "ab" if offset and response.status == 206 else "wb"
            if mode == "wb":
                offset = 0
            with part.open(mode) as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
    except urllib.error.HTTPError as exc:
        raise AcquireError(f"download failed {url}: HTTP {exc.code}") from exc
    if expected_size is not None and part.stat().st_size != expected_size:
        raise AcquireError(
            f"download size mismatch {url}: {part.stat().st_size} != {expected_size}")
    os.replace(part, dest)
    return dest


def normalize_text(text):
    if not isinstance(text, str):
        raise AcquireError("text is not a string")
    value = CONTROL_RE.sub(" ", text)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    if len(value.encode("utf-8")) > MAX_DOC_BYTES:
        raw = value.encode("utf-8")[:MAX_DOC_BYTES]
        value = raw.decode("utf-8", errors="ignore")
    value = value.strip()
    if not value:
        raise AcquireError("empty text")
    return value


def stable_fraction(*parts):
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def domain_for_url(url, default="general"):
    lowered = (url or "").lower()
    rules = (
        ("wikipedia.org", "general"),
        ("sejm.gov.pl", "social_science"),
        ("isap.sejm.gov.pl", "social_science"),
        ("europa.eu", "social_science"),
        ("gov.pl", "social_science"),
        ("gutenberg.org", "literature"),
        ("arxiv.org", "math"),
        ("github.com", "programming"),
        ("stackoverflow.com", "programming"),
        ("math", "math"),
        ("physics", "physical_science"),
        ("chem", "physical_science"),
        ("bio", "life_science"),
        ("med", "life_science"),
        ("history", "history"),
        ("geo", "geography"),
        ("edu.", "education"),
        ("university", "education"),
    )
    for needle, domain in rules:
        if needle in lowered:
            return domain
    return default


def build_doc(source, *, record_id, text, item_url, language, domain,
              subdomain, genre, split, attribution, notes=""):
    raw = text.encode("utf-8")
    content_sha = sha_bytes(raw)
    group_id = f"{source['source_id']}:{domain}:{split}"
    identity = {
        "source_id": source["source_id"],
        "source_family": source["source_family"],
        "source_revision": source["revision"],
        "record_id": record_id,
        "parent_record_id": "",
        "derivation": "original",
    }
    doc_id = sha_bytes(canonical(identity).encode("utf-8"))
    provenance = {
        "source_family": source["source_family"],
        "source_revision": source["revision"],
        "record_id": record_id,
        "item_sha256": content_sha,
        "item_url": item_url if item_url.startswith("https://") else "https://" + urllib.parse.urlparse(item_url).netloc + urllib.parse.urlparse(item_url).path,
        "license_id": source["license_id"],
        "license_version": source["license_version"],
        "license_url": source["license_url"],
        "license_evidence_sha256": source["license_evidence_sha256"],
        "license_basis": source["license_basis"],
        "attribution": attribution,
        "derivation": "original",
        "parent_record_id": "",
        "family_keys": [group_id, record_id],
        "retrieved_utc": source["retrieved_utc"],
        "notes": notes[:2000],
    }
    return {
        "schema": "splot-doc-v1",
        "doc_id": doc_id,
        "source_id": source["source_id"],
        "group_id": group_id,
        "source_url": source["source_url"],
        "revision": source["revision"],
        "license_id": source["license_id"],
        "license_evidence_sha256": source["license_evidence_sha256"],
        "attribution": attribution,
        "language": language,
        "domain": domain,
        "subdomain": subdomain,
        "genre": genre,
        "split": split,
        "content_sha256": content_sha,
        "text": text,
        "provenance": provenance,
    }


def split_for(source_id, record_id, fraction):
    return "validation" if stable_fraction(source_id, record_id) < fraction else "train"


def make_source(study, source_id):
    value = dict(study["sources"][source_id])
    value["source_id"] = source_id
    value["retrieved_utc"] = study["retrieved_utc"]
    return value


def extract_parquet(source, artifact, out, *, budget_bytes, seen):
    import pyarrow.parquet as pq

    text_column = source.get("text_column", "text")
    url_column = source.get("url_column", "url")
    id_column = source.get("id_column", "id")
    language = source["language"]
    domain = source["domain"]
    subdomain = source["subdomain"]
    genre = source["genre"]
    attribution = source["attribution"]
    written = chars = rows = skipped = 0
    handle = out.open("ab")
    try:
        parquet = pq.ParquetFile(artifact)
        columns = [text_column]
        for column in (url_column, id_column, "token_count"):
            if column in parquet.schema_arrow.names and column not in columns:
                columns.append(column)
        for batch in parquet.iter_batches(batch_size=1000, columns=columns):
            data = batch.to_pydict()
            for index in range(len(data[text_column])):
                rows += 1
                text_value = data[text_column][index]
                if not isinstance(text_value, str):
                    skipped += 1
                    continue
                record_id = str(data[id_column][index]) if id_column in data else f"{artifact.name}:{rows}"
                if record_id in seen:
                    skipped += 1
                    continue
                try:
                    text = normalize_text(text_value)
                except AcquireError:
                    skipped += 1
                    continue
                item_url = str(data.get(url_column, [""] * (index + 1))[index] or "")
                split = split_for(source["source_id"], record_id, source["validation_fraction"])
                row_domain = (domain_for_url(item_url, domain)
                              if source.get("classify_url") else domain)
                doc = build_doc(
                    source, record_id=record_id, text=text, item_url=item_url,
                    language=language, domain=row_domain, subdomain=subdomain,
                    genre=genre, split=split, attribution=attribution,
                    notes=f"source artifact {artifact.name}")
                append_jsonl(handle, doc)
                seen.add(record_id)
                written += 1
                chars += len(text.encode("utf-8"))
                if written % 2000 == 0:
                    handle.flush()
                    print(f"{source['source_id']}: {written} docs {chars} bytes",
                          flush=True)
                if chars >= budget_bytes:
                    break
            if chars >= budget_bytes:
                break
    finally:
        handle.close()
    return {"documents": written, "text_bytes": chars, "rows_seen": rows,
            "skipped": skipped}


def extract_wikipedia(source, artifact, out, *, budget_bytes, seen):
    import pyarrow.parquet as pq

    written = chars = rows = skipped = 0
    handle = out.open("ab")
    try:
        parquet = pq.ParquetFile(artifact)
        for batch in parquet.iter_batches(batch_size=500):
            data = batch.to_pydict()
            for index in range(len(data["text"])):
                rows += 1
                record_id = str(data["id"][index])
                if record_id in seen:
                    skipped += 1
                    continue
                try:
                    text = normalize_text(data["text"][index])
                except AcquireError:
                    skipped += 1
                    continue
                title = str(data.get("title", [""] * (index + 1))[index] or "")
                item_url = str(data.get("url", [""] * (index + 1))[index] or "")
                if not item_url:
                    item_url = f"https://pl.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                split = split_for(source["source_id"], record_id,
                                  source["validation_fraction"])
                doc = build_doc(
                    source, record_id=record_id, text=text, item_url=item_url,
                    language=source["language"], domain=source["domain"],
                    subdomain=source["subdomain"], genre=source["genre"],
                    split=split, attribution=source["attribution"],
                    notes=f"article {title}; artifact {artifact.name}")
                append_jsonl(handle, doc)
                seen.add(record_id)
                written += 1
                chars += len(text.encode("utf-8"))
                if written % 2000 == 0:
                    handle.flush()
                    print(f"{source['source_id']}: {written} docs {chars} bytes",
                          flush=True)
                if chars >= budget_bytes:
                    break
            if chars >= budget_bytes:
                break
    finally:
        handle.close()
    return {"documents": written, "text_bytes": chars, "rows_seen": rows,
            "skipped": skipped}


def _code_domain(source, name):
    lowered = name.lower()
    if "/docs/" in lowered or lowered.endswith(".md") or lowered.endswith(".rst"):
        return "systems" if source.get("docs_as_systems") else "programming"
    return source["domain"]


def extract_code(source, artifact, out, *, budget_bytes, seen):
    written = chars = files = skipped = 0
    handle = out.open("ab")
    try:
        with tarfile.open(artifact, "r:gz") as archive:
            members = [item for item in archive.getmembers()
                       if item.isfile() and item.size > 0]
            members.sort(key=lambda item: item.name)
            for member in members:
                name = member.name
                if not name.endswith(CODE_SUFFIXES):
                    continue
                if any(f"/{part}/" in name for part in CODE_SKIP_DIRS):
                    continue
                if member.size > 2_000_000:
                    skipped += 1
                    continue
                try:
                    text = archive.extractfile(member).read().decode("utf-8")
                except (UnicodeDecodeError, AttributeError):
                    skipped += 1
                    continue
                try:
                    text = normalize_text(text)
                except AcquireError:
                    skipped += 1
                    continue
                record_id = f"{source['commit']}:{name}"
                if record_id in seen:
                    skipped += 1
                    continue
                split = split_for(source["source_id"], record_id,
                                  source["validation_fraction"])
                domain = _code_domain(source, name)
                item_url = f"{source['repo_url']}/blob/{source['commit']}/{name}"
                doc = build_doc(
                    source, record_id=record_id, text=text, item_url=item_url,
                    language="code", domain=domain,
                    subdomain=source["subdomain"], genre=source["genre"],
                    split=split, attribution=source["attribution"],
                    notes=f"file {name}; commit {source['commit']}; licence {source['license_id']}")
                append_jsonl(handle, doc)
                seen.add(record_id)
                written += 1
                files += 1
                chars += len(text.encode("utf-8"))
                if written % 1000 == 0:
                    handle.flush()
                    print(f"{source['source_id']}: {files} files {chars} bytes",
                          flush=True)
                if chars >= budget_bytes:
                    break
    finally:
        handle.close()
    return {"documents": written, "text_bytes": chars, "files_seen": files,
            "skipped": skipped}


def extract_dialogue(source, artifact, out, *, budget_bytes, seen):
    written = chars = rows = skipped = 0
    language = source["language"]
    handle = out.open("ab")
    try:
        with gzip.open(artifact, "rt", encoding="utf-8") as source_handle:
            for line in source_handle:
                rows += 1
                row = json.loads(line)
                if row.get("lang") != language:
                    continue
                if row.get("deleted") or row.get("synthetic"):
                    skipped += 1
                    continue
                text_value = row.get("text")
                try:
                    text = normalize_text(text_value)
                except AcquireError:
                    skipped += 1
                    continue
                record_id = str(row["message_id"])
                if record_id in seen:
                    skipped += 1
                    continue
                split = split_for(source["source_id"], record_id,
                                  source["validation_fraction"])
                doc = build_doc(
                    source, record_id=record_id, text=text,
                    item_url="https://huggingface.co/datasets/OpenAssistant/oasst1",
                    language=language, domain=source["domain"],
                    subdomain=source["subdomain"], genre=source["genre"],
                    split=split, attribution=source["attribution"],
                    notes=f"message role {row.get('role')}; tree {row.get('message_tree_id')}")
                append_jsonl(handle, doc)
                seen.add(record_id)
                written += 1
                chars += len(text.encode("utf-8"))
                if chars >= budget_bytes:
                    break
    finally:
        handle.close()
    return {"documents": written, "text_bytes": chars, "rows_seen": rows,
            "skipped": skipped}


EXTRACTORS = {
    "parquet-text": extract_parquet,
    "wikipedia": extract_wikipedia,
    "code-tarball": extract_code,
    "jsonl-dialogue": extract_dialogue,
}


def source_artifact_path(scratch, source_id, url, index):
    name = Path(urllib.parse.urlparse(url).path).name
    return scratch / "downloads" / source_id / f"{index:03d}-{name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--source", action="append", default=None)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    study = load(args.study)
    if study.get("schema") != "splot-t0095-acquisition-v1":
        raise SystemExit("unexpected acquisition study schema")
    if not UTC_RE.match(study["retrieved_utc"]):
        raise SystemExit("invalid retrieval timestamp")
    scratch = Path(args.scratch)
    raw = scratch / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    selected = args.source or sorted(study["sources"])
    summary = {}
    for source_id in selected:
        source = make_source(study, source_id)
        source["validation_fraction"] = source.get(
            "validation_fraction", VALIDATION_FRACTION)
        out = raw / f"{source_id}.jsonl"
        seen = set()
        if out.exists() and not source.get("append", False):
            # A resumed extraction re-reads the existing IDs to keep them
            # unique; the file itself is not rewritten.
            with out.open("rb") as handle:
                for line in handle:
                    if line.strip():
                        seen.add(json.loads(line)["provenance"]["record_id"])
        result = {"artifacts": [], "documents": 0, "text_bytes": 0}
        for index, url in enumerate(source["urls"]):
            expected = source.get("sizes", [None] * len(source["urls"]))[index]
            artifact = source_artifact_path(scratch, source_id, url, index)
            download(url, artifact, expected_size=expected)
            digest = sha_file(artifact)
            result["artifacts"].append({"url": url, "path": artifact.name,
                                        "bytes": artifact.stat().st_size,
                                        "sha256": digest})
        if args.download_only:
            summary[source_id] = result
            continue
        budget = int(source["budget_text_bytes"])
        for index, url in enumerate(source["urls"]):
            artifact = source_artifact_path(scratch, source_id, url, index)
            extractor = EXTRACTORS[source["kind"]]
            part = extractor(source, artifact, out, budget_bytes=budget,
                             seen=seen)
            result["documents"] += part["documents"]
            result["text_bytes"] += part["text_bytes"]
            result.update({key: value for key, value in part.items()
                           if key not in ("documents", "text_bytes")})
            if part["text_bytes"] >= budget:
                break
        summary[source_id] = result
        print(json.dumps({source_id: result}, indent=2), flush=True)
    write(scratch / "acquisition-summary.json", summary)


if __name__ == "__main__":
    main()
