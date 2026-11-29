"""Standalone corpus adapter for splot-pilot-stream-v1.

Pure-stdlib extraction, normalization, chunking, token-byte mapping and
dedup/cross-split audit helpers. The optional HF Tokenizers fit is imported only
when explicitly requested; hosted stdlib tests do not need the package.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>",
                  "<res0>", "<res1>", "<res2>", "<res3>")
SPECIAL_IDS = {name: index for index, name in enumerate(SPECIAL_TOKENS)}
MAX_SEGMENT_TOKENS = 510
WORD_NGRAM = 13

STANDARD_EXCLUDED = {
    "titlepage", "imprint", "colophon", "uncopyright", "endnotes",
    "halftitlepage", "editorial-note", "introduction", "preface",
    "loi", "dedication", "epigraph", "translator-note", "glossary",
}
STANDARD_TEXT_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6",
                      "li", "dt", "dd"}
STANDARD_SKIP_TAGS = {"figure", "img", "table", "tr", "td", "th",
                      "svg", "math", "aside"}

WOLNE_EXCLUDED = {
    "abstrakt", "nota_red", "nota", "motyw", "pr", "uwaga", "slowo_obce",
    "ilustracja", "begin", "end", "meta", "description",
}
WOLNE_TEXT_TAGS = {"akap", "akap_dialog", "naglowek_rozdzial", "dlugi_cytat"}
WOLNE_SKIP_TAGS = {"pe", "strofa", "poezja_cyt", "zastepnik_wersu",
                   "tytul_dziela", "didaskalia"}


def _local(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def _clean(text: str) -> str:
    return " ".join(text.replace("\u00a0", " ").split())


def _collect_text(element, skip_tags) -> str:
    parts = []

    def walk(node):
        tag = _local(node.tag)
        if tag in skip_tags:
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(element)
    return _clean("".join(parts))


def extract_standard_ebooks(parts) -> str:
    """Extract normalized main-text paragraphs from pinned XHTML parts."""
    import xml.etree.ElementTree as ET

    paragraphs = []
    skip_tags = STANDARD_EXCLUDED | STANDARD_SKIP_TAGS

    def walk(node, excluded=False):
        tag = _local(node.tag)
        if tag in skip_tags:
            excluded = True
        if tag in STANDARD_TEXT_TAGS and not excluded:
            text = _collect_text(node, skip_tags)
            if text:
                paragraphs.append(text)
            return
        for child in node:
            walk(child, excluded)

    for data in parts:
        walk(ET.fromstring(data))
    return "\n\n".join(paragraphs)


def extract_wolne_lektury(parts) -> str:
    """Extract normalized narrative paragraphs from official XML volumes."""
    import xml.etree.ElementTree as ET

    paragraphs = []
    skip_tags = WOLNE_EXCLUDED | WOLNE_SKIP_TAGS

    def walk(node, excluded=False):
        tag = _local(node.tag)
        if tag in skip_tags:
            excluded = True
        if tag in WOLNE_TEXT_TAGS and not excluded:
            text = _collect_text(node, skip_tags)
            if text:
                paragraphs.append(text)
            return
        for child in node:
            walk(child, excluded)

    for data in parts:
        walk(ET.fromstring(data))
    return "\n\n".join(paragraphs)


def normalize_paragraph(text: str) -> str:
    return _clean(unicodedata.normalize("NFC", text))


def exact_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized_key(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", "", folded, flags=re.UNICODE)


def dedup_paragraphs(text: str) -> tuple[str, dict]:
    """Drop exact and normalized duplicate paragraphs, preserving first order."""
    paragraphs = [normalize_paragraph(p) for p in text.split("\n\n") if p.strip()]
    seen_exact = set()
    seen_normalized = set()
    kept = []
    exact_duplicates = 0
    normalized_duplicates = 0
    for paragraph in paragraphs:
        key = exact_key(paragraph)
        if key in seen_exact:
            exact_duplicates += 1
            continue
        seen_exact.add(key)
        norm = normalized_key(paragraph)
        if norm and norm in seen_normalized:
            normalized_duplicates += 1
            continue
        if norm:
            seen_normalized.add(norm)
        kept.append(paragraph)
    return "\n\n".join(kept), {
        "input_paragraphs": len(paragraphs),
        "kept_paragraphs": len(kept),
        "exact_duplicates": exact_duplicates,
        "normalized_duplicates": normalized_duplicates,
    }


def _paragraphs(text: str) -> list[str]:
    return [p for p in text.split("\n\n") if p.strip()]


def _token_len(encode, text: str) -> int:
    return len(encode(text))


def chunk_text(text: str, encode, max_tokens: int = MAX_SEGMENT_TOKENS,
               encode_with_offsets=None) -> list[str]:
    """Deterministically split text into UTF-8 chunks of at most max_tokens."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    chunks = []
    for paragraph in _paragraphs(text):
        if _token_len(encode, paragraph) <= max_tokens:
            chunks.append(paragraph)
            continue
        if encode_with_offsets is None:
            raise ValueError("encode_with_offsets is required for long paragraphs")
        ids, offsets = encode_with_offsets(paragraph)
        start_char = 0
        index = 0
        while index < len(ids):
            end_index = min(index + max_tokens, len(ids))
            while end_index > index:
                end_char = offsets[end_index - 1][1]
                candidate = paragraph[start_char:end_char]
                if _token_len(encode, candidate) <= max_tokens:
                    break
                end_index -= 1
            if end_index <= index:
                raise ValueError("unable to split paragraph within token cap")
            candidate = paragraph[start_char:offsets[end_index - 1][1]]
            if candidate.strip():
                chunks.append(candidate)
            start_char = offsets[end_index - 1][1]
            index = end_index
    return chunks


def ngram_overlap(texts_by_split: dict[str, str], n: int = WORD_NGRAM) -> dict:
    """Report cross-split word n-gram overlap; no test optimization."""
    shingles = {}
    for split, text in texts_by_split.items():
        words = re.findall(r"\w+", text.casefold(), flags=re.UNICODE)
        shingles[split] = {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
    report = {}
    for split, values in shingles.items():
        others = set()
        for other, other_values in shingles.items():
            if other != split:
                others |= other_values
        overlap = len(values & others)
        report[split] = {
            "shingles": len(values),
            "overlap_with_other_splits": overlap,
            "fraction": overlap / len(values) if values else 0.0,
            "threshold": 0.001,
            "within_threshold": (overlap / len(values) if values else 0.0) < 0.001,
        }
    return report


def byte_level_mapping() -> tuple[dict, dict]:
    """GPT-2/ByteLevel byte-to-unicode map and its inverse."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) \
        + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + n)
            n += 1
    forward = {byte: chr(code) for byte, code in zip(bs, cs)}
    inverse = {char: byte for byte, char in forward.items()}
    return forward, inverse


def token_bytes_from_vocab(vocab: dict[str, int], special_ids: set[int]) -> tuple[bytes, ...]:
    """Map a ByteLevel BPE vocabulary to the stream-v1 token-byte table."""
    if not vocab:
        raise ValueError("vocabulary is empty")
    size = max(vocab.values()) + 1
    if set(vocab.values()) != set(range(size)):
        raise ValueError("vocabulary IDs are not contiguous")
    _, inverse = byte_level_mapping()
    table = [None] * size
    seen = set()
    single = set()
    by_id = {value: name for name, value in vocab.items()}
    for token_id in range(size):
        token = by_id[token_id]
        if token_id in special_ids:
            if token not in SPECIAL_TOKENS:
                raise ValueError("special ID has an unexpected token")
            table[token_id] = b""
            continue
        if token in SPECIAL_TOKENS:
            raise ValueError("special token has a content ID")
        try:
            raw = bytes(inverse[char] for char in token)
        except KeyError as exc:
            raise ValueError("token contains a non-ByteLevel character") from exc
        if not raw or raw in seen:
            raise ValueError("content token bytes are empty or duplicated")
        seen.add(raw)
        if len(raw) == 1:
            single.add(raw[0])
        table[token_id] = raw
    if single != set(range(256)):
        raise ValueError("vocabulary lacks the complete 256-byte alphabet")
    return tuple(table)


def fit_byte_level_bpe(texts, vocab_size: int = 16384,
                       special_tokens=SPECIAL_TOKENS):
    """Fit the existing HF Tokenizers ByteLevel BPE; optional dependency."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False,
                                                       use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, max_token_length=128,
        special_tokens=list(special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def verify_roundtrip(tokenizer, texts) -> dict:
    checked = 0
    for text in texts:
        encoding = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(encoding.ids, skip_special_tokens=False)
        if decoded != text:
            raise ValueError("tokenizer round-trip mismatch")
        checked += 1
    return {"texts": checked, "roundtrip": True}
