"""Deterministic, sanitized T0036-family corpus drivers.

The module is parameterized by an explicit registry and private root. It never
contains private paths or corpus text. `acquire-source` performs bounded official
downloads only when invoked by an authorized future task; T0038 runs only
`verify-provenance` against the existing private snapshots.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import pilot_stream as stream
import pilot_stream_corpus as corpus
import pilot_stream_producer as producer

SCHEMA = "splot-pilot-stream-pipeline-v1"
SAMPLE_BYTES = 4 * 1024 * 1024
TARGETS = {"train": 100_000, "validation": 10_000, "test": 10_000}
MAX_SOURCE_BYTES = 4 * 1024 * 1024
TIMEOUT = 45


class PipelineError(ValueError):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_registry(path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("schema") != "splot-source-registry-T0036-v1" \
            or not isinstance(value.get("sources"), list):
        raise PipelineError("unexpected source registry schema")
    return value


def private_layout(root) -> dict:
    root = Path(root)
    return {
        "root": root,
        "parts": root / "parts",
        "raw": root / "raw",
        "content": root / "content",
        "meta": root / "meta",
        "tokenizer": root / "tokenizer",
        "corpus": root / "corpus",
    }


def acquire_source(registry: dict, candidate_id: str, private_root,
                   *, timeout: int = TIMEOUT, archive_rights: bool = False) -> dict:
    """Acquire one frozen source; no caller in T0038 invokes this path."""
    record = next((item for item in registry["sources"]
                   if item["candidate_id"] == candidate_id), None)
    if record is None:
        raise PipelineError("unknown candidate_id")
    layout = private_layout(private_root)
    for key in ("parts", "raw", "content", "meta"):
        layout[key].mkdir(parents=True, exist_ok=True)
    parts_dir = layout["parts"] / candidate_id
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    total = 0
    for index, url in enumerate(record["selected_parts"]):
        name = url.rsplit("/", 1)[-1]
        path = parts_dir / f"{index:03d}-{name}"
        request = urllib.request.Request(url, headers={"User-Agent": "splot-t0038/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read()
        if len(data) > MAX_SOURCE_BYTES:
            raise PipelineError("part exceeds per-file cap")
        total += len(data)
        if total > MAX_SOURCE_BYTES:
            raise PipelineError("raw aggregate exceeds per-file cap")
        path.write_bytes(data)
        parts.append({"index": index, "url": url, "name": name,
                      "bytes": len(data), "sha256": _sha(data)})
    if record["language"] == "en":
        extracted = corpus.extract_standard_ebooks([(parts_dir / f"{p['index']:03d}-{p['name']}").read_bytes()
                                                    for p in parts])
    else:
        extracted = corpus.extract_wolne_lektury([(parts_dir / f"{p['index']:03d}-{p['name']}").read_bytes()
                                                 for p in parts])
    deduped, dedup = corpus.dedup_paragraphs(extracted)
    raw = b"".join((parts_dir / f"{p['index']:03d}-{p['name']}").read_bytes() for p in parts)
    content = deduped.encode("utf-8")
    if len(raw) > MAX_SOURCE_BYTES or len(content) > MAX_SOURCE_BYTES:
        raise PipelineError("raw/content exceeds per-file cap")
    (layout["raw"] / f"{candidate_id}.raw").write_bytes(raw)
    (layout["content"] / f"{candidate_id}.content").write_bytes(content)
    rights = {"archived": False, "path": None, "sha256": None}
    if archive_rights:
        request = urllib.request.Request(record["rights_evidence_url"],
                                         headers={"User-Agent": "splot-t0038/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            page = response.read()
        rights_dir = layout["root"] / "rights"
        rights_dir.mkdir(exist_ok=True)
        rights_path = rights_dir / f"{candidate_id}.html"
        rights_path.write_bytes(page)
        rights = {"archived": True, "path": str(rights_path.relative_to(layout["root"])),
                  "sha256": _sha(page)}
    meta = {
        "schema": "splot-pilot-stream-source-v1",
        "candidate_id": candidate_id, "family_id": record["family_id"],
        "title": record["title"], "author": record["author"],
        "language": record["language"], "split": record["split"],
        "provider": record["provider"], "source_url": record["source_url"],
        "rights_evidence_url": record["rights_evidence_url"],
        "rights_archived": rights,
        "revision": record["revision"] if record["language"] == "en"
        else f"local-sha256:{_sha(raw)}",
        "parts": parts, "raw_bytes": len(raw), "raw_sha256": _sha(raw),
        "content_bytes": len(content), "content_sha256": _sha(content),
        **dedup,
    }
    (layout["meta"] / f"{candidate_id}.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return meta


def select_train_sample(private_root, registry: dict,
                        sample_bytes: int = SAMPLE_BYTES):
    """Deterministic train-only proportional paragraph sample."""
    layout = private_layout(private_root)
    train = sorted([item for item in registry["sources"]
                    if item["split"] == "train"], key=lambda item: item["candidate_id"])
    contents = {item["candidate_id"]: (layout["content"] / f"{item['candidate_id']}.content").read_bytes()
                for item in train}
    paragraphs = {cid: [p for p in data.decode("utf-8").split("\n\n") if p]
                  for cid, data in contents.items()}
    total = sum(len(data) for data in contents.values())
    quotas = {cid: max(1, sample_bytes * len(contents[cid]) // total)
              for cid in contents}
    selected = []
    used = {cid: 0 for cid in contents}
    cursor = {cid: 0 for cid in contents}
    for item in train:
        cid = item["candidate_id"]
        while cursor[cid] < len(paragraphs[cid]):
            paragraph = paragraphs[cid][cursor[cid]]
            size = len(paragraph.encode("utf-8")) + 2
            if used[cid] + size > quotas[cid]:
                break
            selected.append(paragraph)
            used[cid] += size
            cursor[cid] += 1
    selected_bytes = sum(len(p.encode("utf-8")) + 2 for p in selected)
    while selected_bytes < sample_bytes:
        added = False
        for item in train:
            cid = item["candidate_id"]
            if cursor[cid] >= len(paragraphs[cid]):
                continue
            paragraph = paragraphs[cid][cursor[cid]]
            size = len(paragraph.encode("utf-8")) + 2
            if selected_bytes + size > sample_bytes:
                continue
            selected.append(paragraph)
            selected_bytes += size
            cursor[cid] += 1
            added = True
        if not added:
            break
    return selected, {"sample_bytes": selected_bytes,
                      "sample_paragraphs": len(selected),
                      "train_sources": [item["candidate_id"] for item in train]}


def fit_tokenizer(private_root, registry: dict, *, vocab_size: int = 16384,
                  sample_bytes: int = SAMPLE_BYTES) -> dict:
    layout = private_layout(private_root)
    texts, sample = select_train_sample(private_root, registry, sample_bytes)
    tokenizer = corpus.fit_byte_level_bpe(texts, vocab_size=vocab_size,
                                         special_tokens=corpus.SPECIAL_TOKENS)
    vocab = tokenizer.get_vocab()
    special_ids = {tokenizer.token_to_id(name) for name in corpus.SPECIAL_TOKENS}
    if special_ids != set(range(8)):
        raise PipelineError("tokenizer special IDs are not 0..7")
    table = corpus.token_bytes_from_vocab(vocab, special_ids)
    layout["tokenizer"].mkdir(parents=True, exist_ok=True)
    artifact = layout["tokenizer"] / "tokenizer.json"
    tokenizer.save(str(artifact))
    (layout["tokenizer"] / "token-bytes.hex").write_text(
        "\n".join(value.hex() for value in table) + "\n", encoding="utf-8")
    summary = {
        "schema": "splot-pilot-stream-tokenizer-v1", **sample,
        "provider": "HF Tokenizers", "version": __import__("tokenizers").__version__,
        "vocab_size": tokenizer.get_vocab_size(),
        "special_ids": {name: tokenizer.token_to_id(name) for name in corpus.SPECIAL_TOKENS},
        "complete_byte_alphabet": len({value for value in table if len(value) == 1}) == 256,
        "artifact_bytes": artifact.stat().st_size,
        "artifact_sha256": _sha(artifact.read_bytes()),
        "token_bytes_table_sha256": _sha(b"".join(value.hex().encode() + b"\n" for value in table)),
    }
    (layout["tokenizer"] / "tokenizer-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _chunk_records(text, tokenizer, table, max_tokens):
    def encode(value):
        return tokenizer.encode(value, add_special_tokens=False).ids

    def encode_offsets(value):
        encoding = tokenizer.encode(value, add_special_tokens=False)
        return encoding.ids, encoding.offsets

    chunks = corpus.chunk_text(text, encode, max_tokens,
                               encode_with_offsets=encode_offsets)
    records = []
    cursor = byte_cursor = 0
    for chunk in chunks:
        start = text.find(chunk, cursor)
        if start < 0:
            raise PipelineError("chunk not found in content")
        byte_cursor += len(text[cursor:start].encode("utf-8"))
        start_byte = byte_cursor
        byte_cursor += len(chunk.encode("utf-8"))
        ids = encode(chunk)
        if len(ids) > max_tokens or b"".join(table[token] for token in ids) != chunk.encode("utf-8"):
            raise PipelineError("chunk/token binding failed")
        records.append({"text": chunk, "start_byte": start_byte,
                        "end_byte": byte_cursor, "token_ids": tuple(ids),
                        "content_tokens": len(ids)})
        cursor = start + len(chunk)
    return records


def build_corpus(private_root, registry: dict, *, sequence_length: int = 512,
                 targets=None) -> dict:
    from tokenizers import Tokenizer
    layout = private_layout(private_root)
    targets = dict(TARGETS if targets is None else targets)
    tokenizer = Tokenizer.from_file(str(layout["tokenizer"] / "tokenizer.json"))
    table = tuple(bytes.fromhex(line) if line else b""
                  for line in (layout["tokenizer"] / "token-bytes.hex").read_text().splitlines())
    metas = {item["candidate_id"]: item
             for item in (json.loads(path.read_text())
                          for path in sorted(layout["meta"].glob("*.json")))}
    sources, segments, selection = [], [], {}
    doc_id = 0
    for record in registry["sources"]:
        cid = record["candidate_id"]
        meta = metas[cid]
        content = (layout["content"] / f"{cid}.content").read_text(encoding="utf-8")
        records = _chunk_records(content, tokenizer, table, sequence_length - 2)
        selected, tokens = [], 0
        for item in records:
            if tokens + item["content_tokens"] > targets[record["split"]]:
                break
            selected.append(item)
            tokens += item["content_tokens"]
        if not selected:
            raise PipelineError(f"no selected chunks for {cid}")
        for item in selected:
            doc_id += 1
            segments.append(producer.SegmentSpec(
                doc_id=doc_id, segment_id=f"seg-{doc_id:08d}",
                source_id=f"src-{cid}", source_byte_start=item["start_byte"],
                source_byte_end=item["end_byte"], segment_byte_start=item["start_byte"],
                segment_byte_end=item["end_byte"], segment_index=0,
                segment_count=1, token_ids=item["token_ids"]))
        sources.append(producer.SourceSpec(
            source_id=f"src-{cid}", family_id=record["family_id"],
            language=record["language"], split=record["split"],
            source_url=record["source_url"], revision=meta["revision"],
            rights_evidence_url=record["rights_evidence_url"],
            raw=(layout["raw"] / f"{cid}.raw").read_bytes(),
            content=(layout["content"] / f"{cid}.content").read_bytes()))
        selection[cid] = {"split": record["split"],
                          "selected_chunks": len(selected),
                          "selected_content_tokens": tokens,
                          "target_content_tokens": targets[record["split"]],
                          "shortfall": max(0, targets[record["split"]] - tokens)}
    spec = producer.StreamSpec(sequence_length=sequence_length, vocab_size=16384,
                               token_bytes=table, sources=tuple(sources),
                               segments=tuple(segments),
                               shards_per_split={"train": 4, "validation": 1,
                                                 "test": 1})
    summary = producer.write_dataset(spec, layout["corpus"] / "dataset")
    loaded = stream.load_stream_dataset(layout["corpus"] / "dataset",
                                        summary["manifest_sha256"])
    result = {"schema": "splot-pilot-stream-build-v1",
              "manifest_sha256": summary["manifest_sha256"],
              "counts": summary["counts"], "splits": loaded["splits"],
              "selection": selection, "segments": len(segments),
              "file_bytes": sum(path.stat().st_size for path in
                               (layout["corpus"] / "dataset").rglob("*")
                               if path.is_file())}
    (layout["corpus"] / "build-summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def reconcile_private_bytes(private_root) -> dict:
    layout = private_layout(private_root)
    files = [path for path in layout["root"].rglob("*") if path.is_file()]
    by_top = {}
    for path in files:
        key = path.relative_to(layout["root"]).parts[0]
        by_top[key] = by_top.get(key, 0) + path.stat().st_size
    total = sum(path.stat().st_size for path in files)
    return {"schema": f"{SCHEMA}-bytes-v1", "files": len(files),
            "total_bytes": total, "available_bytes": 128 * 1024 * 1024,
            "within_available": total <= 128 * 1024 * 1024,
            "by_top_level": by_top, "incidental_files": sorted(
                name for name in by_top if name not in
                {"parts", "raw", "content", "meta", "tokenizer", "corpus", "rights"})}


def verify_provenance(private_root, evidence_dir, rights_assessment_path=None) -> dict:
    layout = private_layout(private_root)
    evidence = Path(evidence_dir)
    acquisition = json.loads((evidence / "acquisition.json").read_text())
    tokenizer = json.loads((evidence / "tokenizer-summary.json").read_text())
    identity = json.loads((evidence / "corpus-identity.json").read_text())
    failures = []
    for source in acquisition["sources_detail"]:
        cid = source["candidate_id"]
        raw = layout["raw"] / f"{cid}.raw"
        content = layout["content"] / f"{cid}.content"
        for path, size, digest, label in (
                (raw, source["raw_bytes"], source["raw_sha256"], "raw"),
                (content, source["content_bytes"], source["content_sha256"], "content")):
            if not path.is_file() or path.stat().st_size != size or _sha(path.read_bytes()) != digest:
                failures.append(f"{cid}:{label}")
        for part in source["selected_parts"]:
            path = layout["parts"] / cid / f"{part['index']:03d}-{part['name']}"
            if not path.is_file() or path.stat().st_size != part["bytes"] \
                    or _sha(path.read_bytes()) != part["sha256"]:
                failures.append(f"{cid}:part-{part['index']}")
    artifact = layout["tokenizer"] / "tokenizer.json"
    if not artifact.is_file() or artifact.stat().st_size != tokenizer["artifact_bytes"] \
            or _sha(artifact.read_bytes()) != tokenizer["artifact_sha256"]:
        failures.append("tokenizer")
    manifest = layout["corpus"] / "dataset/manifest.json"
    if not manifest.is_file() or _sha(manifest.read_bytes()) != identity["manifest_sha256"]:
        failures.append("manifest")
    rights_missing = []
    rights_source = "T0036 rights item metadata"
    if rights_assessment_path is not None:
        assessment = json.loads(Path(rights_assessment_path).read_text(encoding="utf-8"))
        rights_missing = [item["candidate_id"] for item in assessment["works"]
                          if item["status"] not in ("cleared_current", "archived_current")]
        rights_source = str(rights_assessment_path)
    for source in acquisition["sources_detail"] if rights_assessment_path is None else []:
        cid = source["candidate_id"]
        rights_meta = layout["root"] / "rights" / "items" / f"{cid}.json"
        archived = False
        if rights_meta.is_file():
            rights_record = json.loads(rights_meta.read_text())
            archived = rights_record.get("rights_status") == "archived"
        if not archived:
            meta = layout["meta"] / f"{cid}.json"
            value = json.loads(meta.read_text())
            marker = value.get("rights_archived")
            archived = isinstance(marker, dict) and bool(marker.get("archived"))
        if not archived:
            rights_missing.append(cid)
    if rights_assessment_path is not None:
        rights_archived_for = len(assessment["works"]) - len(rights_missing)
        rights_gate = assessment["gate"]
    else:
        rights_archived_for = len(acquisition["sources_detail"]) - len(rights_missing)
        rights_gate = "blocked" if rights_missing else "passed"
    bytes_result = reconcile_private_bytes(private_root)
    return {
        "schema": f"{SCHEMA}-provenance-v1",
        "private_bytes": bytes_result,
        "hash_failures": failures,
        "hashes_verified": not failures,
        "rights_archived_for": rights_archived_for,
        "rights_missing_for": rights_missing,
        "rights_gate": rights_gate,
        "rights_source": rights_source,
        "rights_note": "Item-specific statements/digests absent from T0036 private metadata; a separate reviewed acquisition/rights follow-up is required. Do not invent or retrospectively archive.",
        "drivers": "tools/pilot_stream_pipeline.py",
        "t0036_registry_frozen": "research/data/source-registry-T0036.json",
        "status": "blocked" if rights_missing or failures else "passed",
    }


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    acquire = sub.add_parser("acquire-source")
    acquire.add_argument("--registry", required=True)
    acquire.add_argument("--private-root", required=True)
    acquire.add_argument("--candidate-id", required=True)
    acquire.add_argument("--archive-rights", action="store_true")
    acquire.add_argument("--timeout", type=int, default=TIMEOUT)
    fit = sub.add_parser("fit-tokenizer")
    fit.add_argument("--registry", required=True)
    fit.add_argument("--private-root", required=True)
    fit.add_argument("--vocab-size", type=int, default=16384)
    fit.add_argument("--sample-bytes", type=int, default=SAMPLE_BYTES)
    build = sub.add_parser("build-corpus")
    build.add_argument("--registry", required=True)
    build.add_argument("--private-root", required=True)
    build.add_argument("--sequence-length", type=int, default=512)
    verify = sub.add_parser("verify-provenance")
    verify.add_argument("--private-root", required=True)
    verify.add_argument("--evidence", required=True)
    verify.add_argument("--rights-assessment", default=None)
    verify.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "acquire-source":
        result = acquire_source(load_registry(args.registry), args.candidate_id,
                                args.private_root, timeout=args.timeout,
                                archive_rights=args.archive_rights)
    elif args.command == "fit-tokenizer":
        result = fit_tokenizer(args.private_root, load_registry(args.registry),
                               vocab_size=args.vocab_size,
                               sample_bytes=args.sample_bytes)
    elif args.command == "build-corpus":
        result = build_corpus(args.private_root, load_registry(args.registry),
                              sequence_length=args.sequence_length)
    else:
        result = verify_provenance(args.private_root, args.evidence,
                                   rights_assessment_path=args.rights_assessment)
        Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True,
                                             ensure_ascii=False) + "\n",
                                  encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
