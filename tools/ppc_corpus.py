"""Bounded, reproducible Polish Parliamentary Corpus acquisition and build.

Reusable drivers recovered from T0044: provider-host-only download with a hard
byte cap, safe ZIP audit, utterance-only TEI extraction with sensitive-identifier
filtering, deterministic sitting-level split, train-only ByteLevel BPE and
stream-v1 production. No corpus text is committed; callers keep data private.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import pilot_stream as stream
import pilot_stream_audit as audit
import pilot_stream_corpus as corpus
import pilot_stream_producer as producer

PROVIDER_URL = "https://clip.ipipan.waw.pl/PPC"
ALLOWED_HOSTS = ("clip.ipipan.waw.pl", "kdp.ipipan.waw.pl")
EXTRACTION_VERSION = "ppc-utterance-orth-v1"
SENSITIVE = re.compile(r"(@|https?://|www\.|\b\d{9,11}\b)")
PARATEXT_WHO = re.compile(r"(przypis|komentarz|stenotyp)", re.I)
MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 8 * 1024 * 1024 * 1024
MAX_ENTRIES = 1_000_000
MAX_DOCUMENT_BYTES = 4 * 1024 * 1024
MAX_DOCUMENTS = 32
SEQUENCE_LENGTH = 512
MAX_CONTENT = 510


class CorpusError(ValueError):
    """Raised when a corpus bound, identity or safety check fails."""


def _require(condition, message):
    if not condition:
        raise CorpusError(message)


def sha256_file(path, chunk=1 << 20):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def _host(url):
    return (urllib.parse.urlparse(url).hostname or "").lower()


def acquire(url, out, *, max_bytes=MAX_ARCHIVE_BYTES, timeout=60):
    """Download one reviewed official archive with a hard byte cap."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _require(_host(url) in ALLOWED_HOSTS, "archive host is not the reviewed provider")
    _require(out.suffix == ".zip", "archive output must be .zip")
    request = urllib.request.Request(url, headers={"User-Agent": "splot-t0046/1.0"})
    received = 0
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        _require(_host(response.geturl()) in ALLOWED_HOSTS,
                 "redirect left the reviewed provider")
        length = response.headers.get("Content-Length")
        _require(length is not None, "provider did not declare a content length")
        _require(int(length) <= max_bytes, "archive exceeds the compressed cap")
        temporary = out.with_suffix(".zip.part")
        with open(temporary, "wb") as handle:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                received += len(block)
                _require(received <= max_bytes, "archive exceeded the cap while streaming")
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
    if temporary.stat().st_size != int(length):
        raise CorpusError("archive byte count does not match Content-Length")
    os.replace(temporary, out)
    return {
        "url": url, "final_url": response.geturl(), "bytes": received,
        "sha256": sha256_file(out), "seconds": time.perf_counter() - start,
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _safe_name(name):
    _require(isinstance(name, str) and name, "empty ZIP entry name")
    _require(not name.startswith("/") and "\\" not in name, "absolute or unsafe ZIP path")
    parts = name.split("/")
    _require(all(part not in ("", ".", "..") for part in parts if part), "ZIP traversal path")
    return parts


def audit_zip(path, *, max_entries=MAX_ENTRIES,
              max_uncompressed=MAX_UNCOMPRESSED_BYTES):
    """Audit the central directory without extracting anything."""
    path = Path(path)
    _require(path.is_file() and not path.is_symlink(), "archive must be a regular file")
    _require(path.stat().st_size <= MAX_ARCHIVE_BYTES, "archive exceeds the compressed cap")
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        _require(0 < len(infos) <= max_entries, "archive entry count is invalid")
        total = 0
        documents = set()
        for info in infos:
            _safe_name(info.filename)
            _require(not (info.external_attr >> 16) & 0o170000 == 0o120000,
                     "archive contains a symlink")
            total += info.file_size
            _require(total <= max_uncompressed, "archive exceeds the uncompressed cap")
            if info.filename.endswith("/"):
                continue
            parts = info.filename.split("/")
            if len(parts) >= 2:
                documents.add(parts[0])
        return {"entries": len(infos), "uncompressed_bytes": total,
                "documents": len(documents), "compressed_bytes": path.stat().st_size}


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _orth_map(root):
    mapping = {}
    for seg in root.iter():
        if _local(seg.tag) != "seg":
            continue
        seg_id = seg.attrib.get("{http://www.w3.org/XML/1998/namespace}id")
        if not seg_id:
            continue
        for field in seg.iter():
            if _local(field.tag) == "f" and field.attrib.get("name") == "orth":
                text = " ".join("".join(field.itertext()).split())
                if text:
                    mapping[seg_id] = text
                break
    return mapping


def _who_map(root):
    who = {}
    for utterance in root.iter():
        if _local(utterance.tag) != "u":
            continue
        uid = utterance.attrib.get("{http://www.w3.org/XML/1998/namespace}id")
        if uid:
            who[uid] = utterance.attrib.get("who", "")
    return who


def split_for(doc_id):
    """Deterministic 80/10/10 assignment by sitting/session document hash."""
    value = int(hashlib.sha256(doc_id.encode()).hexdigest(), 16) / (1 << 256)
    return "train" if value < 0.8 else "validation" if value < 0.9 else "test"


def document_kind(doc_id):
    return "plenary" if "-ppxxx-" in doc_id else "other"


def _header_metadata(archive, directory, names):
    """Derive public document metadata from header.xml and the path."""
    header = directory + "/header.xml"
    title = directory.rsplit("/", 1)[-1]
    if header in names:
        try:
            root = ET.fromstring(archive.read(header))
            for element in root.iter():
                if _local(element.tag) == "bibl":
                    value = " ".join("".join(element.itertext()).split())
                    if value:
                        title = value[:300]
                    break
        except ET.ParseError:
            pass
    parts = directory.split("/")
    house = "Senat" if "senat" in parts else "Sejm"
    text_type = "Posiedzenie Plenarne" if document_kind(parts[-1]) == "plenary" else "Posiedzenie"
    return {"title": title, "text_type": text_type, "system": "III RP", "house": house}


def select_documents(zip_path, *, train_xml_bytes=6 * 1024 * 1024,
                     val_xml_bytes=400 * 1024, test_xml_bytes=500 * 1024,
                     small_min_bytes=20 * 1024, small_max_bytes=700 * 1024,
                     plenary_min_bytes=800 * 1024,
                     max_sources=MAX_DOCUMENTS):
    """Deterministically choose whole groups before tokenizer fitting."""
    zip_path = Path(zip_path)
    plenary, small = [], []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if not info.filename.endswith("/text_structure.xml"):
                continue
            directory = info.filename.rsplit("/", 1)[0]
            doc_id = directory.rsplit("/", 1)[-1]
            parts = directory.split("/")
            split = split_for(doc_id)
            if document_kind(doc_id) == "plenary" and info.file_size >= plenary_min_bytes:
                plenary.append((hashlib.sha256(doc_id.encode()).hexdigest(), doc_id,
                                split, info.file_size))
            elif "komisje" in parts and small_min_bytes <= info.file_size <= small_max_bytes:
                small.append((hashlib.sha256(doc_id.encode()).hexdigest(), doc_id,
                              split, info.file_size))
    plenary.sort()
    small.sort()
    selected = {"train": [], "validation": [], "test": []}
    excluded = {"train": 0, "validation": 0, "test": 0}
    for _, doc_id, split, size in plenary:
        if split != "train" or sum(item[1] for item in selected["train"]) >= train_xml_bytes:
            excluded[split] += 1
            continue
        selected["train"].append((doc_id, size))
    for split, target in (("validation", val_xml_bytes), ("test", test_xml_bytes)):
        for _, doc_id, assigned, size in small:
            if assigned != split:
                continue
            if sum(item[1] for item in selected[split]) >= target:
                excluded[split] += 1
                continue
            selected[split].append((doc_id, size))
    total = sum(len(items) for items in selected.values())
    _require(total <= max_sources, "selection exceeds the source cap")
    _require(selected["train"] and selected["validation"] and selected["test"],
             "selection did not fill every split")
    return {
        "schema": "splot-T0046-selection-v1",
        "rule": ("train from plenary parts; validation/test from committee groups; "
                 "each pool ordered by sha256(document id) before tokenizer fit"),
        "targets": {"train_xml_bytes": train_xml_bytes,
                    "val_xml_bytes": val_xml_bytes,
                    "test_xml_bytes": test_xml_bytes},
        "selected": {split: [{"doc_id": doc_id, "xml_bytes": size}
                             for doc_id, size in items]
                     for split, items in selected.items()},
        "excluded_counts": excluded,
        "counts": {split: len(items) for split, items in selected.items()},
    }


def extract(zip_path, out_dir, *, select=None, max_documents=MAX_DOCUMENTS,
            max_document_bytes=MAX_DOCUMENT_BYTES):
    """Extract utterance text only; supports sample and term TEI layouts."""
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        directories = sorted({name.rsplit("/", 1)[0] for name in names
                              if "/" in name and name.rsplit("/", 1)[-1] in
                              ("mtas_tei.xml", "text_structure.xml")})
        if select is not None:
            directories = [directory for directory in directories
                           if directory.rsplit("/", 1)[-1] in select]
        _require(len(directories) <= max_documents, "document count exceeds the cap")
        for directory in directories:
            leaf = directory.rsplit("/", 1)[-1]
            text_name = directory + "/mtas_tei.xml"
            doc_name = directory + "/doc.json"
            if doc_name in names:
                doc = json.loads(archive.read(doc_name))[0]
            else:
                doc = dict(_header_metadata(archive, directory, names), id=leaf)
            if text_name in names:
                root = ET.fromstring(archive.read(text_name))
            utterances, excluded, filtered = [], 0, 0
            if text_name in names:
                orth = _orth_map(root)
                who = {}
                structure_name = directory + "/text_structure.xml"
                if structure_name in names:
                    who = _who_map(ET.fromstring(archive.read(structure_name)))
                groups, order = {}, []
                for seg in root.iter():
                    if _local(seg.tag) != "seg":
                        continue
                    value = None
                    for field in seg.iter():
                        if _local(field.tag) == "f" and field.attrib.get("name") == "orth":
                            value = " ".join("".join(field.itertext()).split())
                            break
                    if not value:
                        continue
                    correspondence = seg.attrib.get("corresp", "")
                    if "#segm_" not in correspondence:
                        continue
                    uid = correspondence.split("#segm_", 1)[1].rsplit("-seg", 1)[0]
                    if uid not in groups:
                        groups[uid] = []
                        order.append(uid)
                    groups[uid].append(value)
                for uid in order:
                    if PARATEXT_WHO.search(who.get(uid, "")):
                        excluded += 1
                        continue
                    text = " ".join(groups[uid])
                    if SENSITIVE.search(text):
                        filtered += 1
                        continue
                    utterances.append(text)
            else:
                structure_name = directory + "/text_structure.xml"
                _require(structure_name in names, "document has no TEI text")
                structure = ET.fromstring(archive.read(structure_name))
                for utterance in structure.iter():
                    if _local(utterance.tag) != "u":
                        continue
                    if PARATEXT_WHO.search(utterance.attrib.get("who", "")):
                        excluded += 1
                        continue
                    text = " ".join("".join(utterance.itertext()).split())
                    if not text:
                        continue
                    if SENSITIVE.search(text):
                        filtered += 1
                        continue
                    utterances.append(text)
            content = "\n\n".join(utterances).encode("utf-8")
            _require(len(content) <= max_document_bytes, "document exceeds the byte cap")
            path = out_dir / f"{doc['id']}.txt"
            path.write_bytes(content)
            rows.append({
                "doc_id": doc["id"], "title": doc["title"],
                "text_type": doc["text_type"], "system": doc["system"],
                "house": doc["house"], "term_no": doc.get("termNo"),
                "number": doc.get("number"), "part": doc.get("part"),
                "authors": doc.get("author", []), "split": split_for(doc["id"]),
                "utterances": len(utterances), "excluded_paratext": excluded,
                "filtered_sensitive": filtered, "text_bytes": len(content),
                "text_sha256": hashlib.sha256(content).hexdigest(),
            })
    return rows


def pack_paragraphs(text, encode, max_tokens):
    """Greedily pack paragraphs into deterministic blocks under max_tokens."""
    paragraphs = [part.strip() for part in re.split(r"\n{2,}", text) if part.strip()]
    blocks, current = [], ""
    for paragraph in paragraphs:
        candidate = paragraph if not current else current + "\n\n" + paragraph
        if len(encode(candidate)) <= max_tokens:
            current = candidate
            continue
        if current:
            blocks.append(current)
        current = ""
        if len(encode(paragraph)) <= max_tokens:
            current = paragraph
            continue
        ids, offsets = encode(paragraph, with_offsets=True)
        start_char, index = 0, 0
        while index < len(ids):
            end_index = min(index + max_tokens, len(ids))
            while end_index > index:
                end_char = offsets[end_index - 1][1]
                if len(encode(paragraph[start_char:end_char])) <= max_tokens:
                    break
                end_index -= 1
            _require(end_index > index, "oversized paragraph cannot be split")
            piece = paragraph[start_char:end_char].strip()
            if piece:
                blocks.append(piece)
            start_char = end_char
            index = end_index
        current = ""
    if current:
        blocks.append(current)
    return blocks


def chunk_records(text, tokenizer, table):
    def encode(value, with_offsets=False):
        encoded = tokenizer.encode(value, add_special_tokens=False)
        return (encoded.ids, encoded.offsets) if with_offsets else encoded.ids

    records, cursor = [], 0
    byte_cursor = 0
    for block in pack_paragraphs(text, encode, MAX_CONTENT):
        start = text.find(block, cursor)
        _require(start >= 0, "block is not contiguous in the source text")
        byte_cursor += len(text[cursor:start].encode())
        start_byte = byte_cursor
        byte_cursor += len(block.encode())
        ids = encode(block)
        _require(len(ids) <= MAX_CONTENT, "block exceeds the token cap")
        _require(b"".join(table[i] for i in ids) == block.encode(),
                 "token bytes do not reconstruct the block")
        records.append({"text": block, "start_byte": start_byte,
                        "end_byte": byte_cursor, "token_ids": tuple(ids),
                        "content_tokens": len(ids)})
        cursor = start + len(block)
    return records


def allocate(records_by_doc, target):
    total = sum(sum(item["content_tokens"] for item in rows)
                for rows in records_by_doc.values())
    selected = {}
    for doc_id, rows in records_by_doc.items():
        quota = target * sum(item["content_tokens"] for item in rows) // total if total else 0
        chosen, used = [], 0
        for row in rows:
            if used + row["content_tokens"] > quota:
                break
            chosen.append(row)
            used += row["content_tokens"]
        selected[doc_id] = chosen
    return selected


def fit_tokenizer(rows, texts_dir, tokenizer_dir, *, vocab_size=16384):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    texts = [(Path(texts_dir) / f"{row['doc_id']}.txt").read_text(encoding="utf-8")
             for row in rows if row["split"] == "train"]
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False,
                                                       use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, max_token_length=128,
        special_tokens=list(corpus.SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(texts, trainer=trainer)
    vocab = tokenizer.get_vocab()
    special_ids = {tokenizer.token_to_id(name) for name in corpus.SPECIAL_TOKENS}
    table = corpus.token_bytes_from_vocab(vocab, special_ids)
    tokenizer_dir = Path(tokenizer_dir)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    artifact = tokenizer_dir / "tokenizer.json"
    tokenizer.save(str(artifact))
    (tokenizer_dir / "token-bytes.hex").write_text(
        "\n".join(value.hex() for value in table) + "\n", encoding="utf-8")
    summary = {
        "schema": "splot-T0046-tokenizer-v1",
        "provider": "HF Tokenizers",
        "version": __import__("tokenizers").__version__,
        "vocab_size": tokenizer.get_vocab_size(),
        "special_ids": {name: tokenizer.token_to_id(name)
                        for name in corpus.SPECIAL_TOKENS},
        "complete_byte_alphabet": len({v for v in table if len(v) == 1}) == 256,
        "sample_documents": len(texts),
        "sample_bytes": sum(len(text.encode()) for text in texts),
        "artifact_bytes": artifact.stat().st_size,
        "artifact_sha256": sha256_file(artifact),
        "token_bytes_table_sha256": hashlib.sha256(
            b"".join(value.hex().encode() + b"\n" for value in table)).hexdigest(),
    }
    (tokenizer_dir / "tokenizer-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return tokenizer, table, summary


def _shingles(value, n):
    words = re.findall(r"\w+", value.casefold(), flags=re.UNICODE)
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def build(archive, archive_meta, texts_dir, out_dir, *, corpus_id,
          provider_url=PROVIDER_URL, attribution, tokenizer_dir=None,
          target_validation=35000, target_train=None, max_test_tokens=None,
          bpe_vocab_limit=16384, dedup_ngram=13, shards=None):
    """Freeze a split, fit train-only BPE and write a verified stream dataset."""
    out_dir = Path(out_dir)
    texts_dir = Path(texts_dir)
    _require(archive_meta["sha256"] == sha256_file(archive),
             "archive hash changed after acquisition")
    rows = json.loads((Path(texts_dir).parent / "documents.json").read_text())
    _require(all(row["doc_id"] for row in rows), "documents are missing identifiers")
    tokenizer_dir = Path(tokenizer_dir) if tokenizer_dir else out_dir / "tokenizer"
    tokenizer, table, tokenizer_summary = fit_tokenizer(
        rows, texts_dir, tokenizer_dir, vocab_size=bpe_vocab_limit)

    records = {}
    for row in rows:
        text = (texts_dir / f"{row['doc_id']}.txt").read_text(encoding="utf-8")
        records[row["doc_id"]] = chunk_records(text, tokenizer, table)
    split_of = {row["doc_id"]: row["split"] for row in rows}
    train = {k: v for k, v in records.items() if split_of[k] == "train"}
    validation = {k: v for k, v in records.items() if split_of[k] == "validation"}
    test = {k: v for k, v in records.items() if split_of[k] == "test"}
    selected_validation = allocate(validation, target_validation)
    selected_train = allocate(train, target_train) if target_train else train
    selected_test = test
    test_dropped = []
    if max_test_tokens:
        kept, used = {}, 0
        for doc_id in sorted(test):
            tokens = sum(item["content_tokens"] for item in test[doc_id])
            if used + tokens > max_test_tokens:
                test_dropped.append({"doc_id": doc_id, "content_tokens": tokens})
                continue
            kept[doc_id] = test[doc_id]
            used += tokens
        selected_test = kept

    reference = set()
    for group in (train, test):
        for blocks in group.values():
            for item in blocks:
                reference |= _shingles(item["text"], dedup_ngram)
    excluded = {}
    for doc_id, blocks in selected_validation.items():
        kept = [item for item in blocks if not (_shingles(item["text"], dedup_ngram) & reference)]
        if len(kept) != len(blocks):
            excluded[doc_id] = len(blocks) - len(kept)
        selected_validation[doc_id] = kept
    selected = {**selected_train, **selected_validation, **selected_test}

    sources, segments = [], []
    doc_id_counter = 0
    selection, split_texts = {}, {"train": [], "validation": [], "test": []}
    for row in rows:
        identifier = row["doc_id"]
        chosen = selected.get(identifier, [])
        if not chosen:
            continue
        content = (texts_dir / f"{identifier}.txt").read_bytes()
        raw = stream._canonical({
            "doc": row["doc_id"], "title": row["title"],
            "text_type": row["text_type"], "system": row["system"],
            "house": row["house"], "archive_sha256": archive_meta["sha256"],
            "extraction": EXTRACTION_VERSION,
        })
        sources.append(producer.SourceSpec(
            source_id=identifier, family_id=identifier, language="pl",
            split=row["split"], source_url=provider_url,
            revision=f"archive-sha256:{archive_meta['sha256']}",
            rights_evidence_url=provider_url, raw=raw, content=content))
        for item in chosen:
            doc_id_counter += 1
            segments.append(producer.SegmentSpec(
                doc_id=doc_id_counter, segment_id=f"seg-{doc_id_counter:08d}",
                source_id=identifier, source_byte_start=item["start_byte"],
                source_byte_end=item["end_byte"],
                segment_byte_start=item["start_byte"],
                segment_byte_end=item["end_byte"], segment_index=0,
                segment_count=1, token_ids=item["token_ids"]))
            split_texts[row["split"]].append(item["text"])
        selection[identifier] = {
            "split": row["split"], "blocks": len(chosen),
            "content_tokens": sum(item["content_tokens"] for item in chosen),
            "target": target_validation if row["split"] == "validation" else None,
        }

    spec = producer.StreamSpec(
        sequence_length=SEQUENCE_LENGTH, vocab_size=tokenizer.get_vocab_size(),
        token_bytes=table, sources=tuple(sources), segments=tuple(segments),
        shards_per_split=shards or {"train": 4, "validation": 1, "test": 1})
    start = time.perf_counter()
    summary = producer.write_dataset(spec, out_dir / "dataset")
    manifest = summary["manifest_sha256"]
    loaded = stream.load_stream_dataset(out_dir / "dataset", manifest)
    audited = audit.audit(out_dir / "dataset", manifest)
    overlap = corpus.ngram_overlap({k: "\n\n".join(v) for k, v in split_texts.items()})
    file_bytes = sum(path.stat().st_size for path in (out_dir / "dataset").rglob("*")
                     if path.is_file())
    result = {
        "schema": "splot-T0046-build-v1",
        "corpus_id": corpus_id,
        "manifest_sha256": manifest,
        "counts": summary["counts"], "splits": loaded["splits"],
        "shards": summary["shards"], "sources": len(sources),
        "segments": len(segments), "selection": selection,
        "ngram_overlap": overlap, "file_bytes": file_bytes,
        "seconds": time.perf_counter() - start,
        "audit_matches": audited["counts"] == summary["counts"],
        "test_blocks_audited": audited["test_blocks_audited"],
        "test_blocks_exposed": audited["test_blocks_exposed"],
        "tokenizer": tokenizer_summary,
        "archive": {"sha256": archive_meta["sha256"],
                    "bytes": archive_meta["bytes"], "url": archive_meta["url"]},
        "near_duplicate_excluded_validation_blocks": excluded,
        "train_target": target_train,
        "test_dropped_for_cap": test_dropped,
        "near_duplicate_rule": f"{dedup_ngram}-word shingle intersection with train+test",
        "split_policy": "sha256(document id) 80/10/10 by sitting/session group",
        "extraction": {"version": EXTRACTION_VERSION,
                       "utterance_only": True, "raw_text_included": False},
        "attribution": attribution,
    }
    (out_dir / "build-summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return result


def write_provenance(out_dir, build_summary, *, corpus_id, provider_url=PROVIDER_URL,
                     title, attribution, rights_evidence_sha256=None,
                     rights_evidence_bytes=None, archive_url=None):
    out_dir = Path(out_dir)
    counts = {split: {"blocks": build_summary["counts"]["by_split"][split]["blocks"],
                      "content_tokens": build_summary["counts"]["by_split"][split]["content_tokens"]}
              for split in ("train", "validation", "test")}
    splits = {key: value["split"]
              for key, value in build_summary["selection"].items()}
    record = {
        "schema": "splot-T0046-provenance-v1",
        "corpus_id": corpus_id,
        "manifest_sha256": build_summary["manifest_sha256"],
        "corpus": {"corpus_id": corpus_id, "title": title,
                   "provider_url": provider_url, "language": "pl",
                   "domain": "parliamentary"},
        "rights": {"text": "public-domain", "annotations": "CC-BY",
                   "evidence_url": provider_url,
                   "evidence_sha256": rights_evidence_sha256,
                   "evidence_bytes": rights_evidence_bytes,
                   "attribution": attribution,
                   "basis": ("Provider licence statement: parliamentary data is "
                             "public domain; corpus annotations are CC BY."),
                   "exclusions": ["XML annotation layers not redistributed",
                                  "third-party attachments not extracted",
                                  "private or sensitive identifiers filtered",
                                  "raw text excluded from publication"]},
        "archive": {"url": archive_url or build_summary["archive"]["url"],
                    "sha256": build_summary["archive"]["sha256"],
                    "bytes": build_summary["archive"]["bytes"],
                    "format": "zip of TEI XML"},
        "extraction": build_summary["extraction"],
        "tokenizer": {"provider": "HF Tokenizers",
                      "version": build_summary["tokenizer"]["version"],
                      "vocab_size": build_summary["tokenizer"]["vocab_size"],
                      "artifact_sha256": build_summary["tokenizer"]["artifact_sha256"],
                      "table_sha256": build_summary["tokenizer"]["token_bytes_table_sha256"],
                      "trained_on": "train split only"},
        "counts": counts, "splits": splits,
        "test_used_for_training": False,
        "split_policy": build_summary["split_policy"],
    }
    path = out_dir / "provenance.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True,
                               ensure_ascii=False) + "\n", encoding="utf-8")
    return record, sha256_file(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    acquire_parser = sub.add_parser("acquire")
    acquire_parser.add_argument("--url", required=True)
    acquire_parser.add_argument("--out", required=True, type=Path)
    extract_parser = sub.add_parser("extract")
    extract_parser.add_argument("--archive", required=True, type=Path)
    extract_parser.add_argument("--out", required=True, type=Path)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--archive", required=True, type=Path)
    build_parser.add_argument("--texts", required=True, type=Path)
    build_parser.add_argument("--out", required=True, type=Path)
    build_parser.add_argument("--corpus-id", required=True)
    build_parser.add_argument("--attribution", required=True)
    build_parser.add_argument("--target-validation", type=int, default=35000)
    build_parser.add_argument("--target-train", type=int, default=None)
    build_parser.add_argument("--max-test-tokens", type=int, default=None)
    build_parser.add_argument("--bpe-vocab-limit", type=int, default=16384)
    build_parser.add_argument("--archive-json", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "acquire":
        print(json.dumps(acquire(args.url, args.out), indent=2))
    elif args.command == "extract":
        audit = audit_zip(args.archive)
        rows = extract(args.archive, args.out)
        (args.out.parent / "documents.json").write_text(
            json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"audit": audit, "documents": len(rows),
                          "text_bytes": sum(row["text_bytes"] for row in rows)}, indent=2))
    else:
        meta = json.loads(args.archive_json.read_text())
        result = build(args.archive, meta, args.texts, args.out,
                       corpus_id=args.corpus_id, attribution=args.attribution,
                       target_validation=args.target_validation,
                       target_train=args.target_train,
                       max_test_tokens=args.max_test_tokens,
                       bpe_vocab_limit=args.bpe_vocab_limit)
        print(json.dumps({"manifest_sha256": result["manifest_sha256"],
                          "counts": result["counts"],
                          "segments": result["segments"],
                          "file_bytes": result["file_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
