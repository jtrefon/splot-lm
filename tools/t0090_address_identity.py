"""T0090/007 isolated Engram address-identity and collision prototype.

This is an off-model, CPU-only research tool.  It does not import a model,
trainer, tokenizer backend or corpus loader, and it does not wire anything into
the default SPLOT path.  A0 is the existing raw token-ID address path.  A1 is a
bijective identity-map control.  A2 is a conservative canonical-equivalence
arm: only complete token byte strings that decode as strict UTF-8 are compared,
and only after Unicode NFC.  Incomplete fragments, unknown IDs, special IDs,
case, whitespace and cross-token segmentation retain distinct identities.

The address rows are produced by the actual M0
``splot.conditional_memory.CausalMemoryAddresser``.  The separate key walker in
this file is only an analysis oracle; it does not replace the M0 hash path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

from splot.conditional_memory import CausalMemoryAddresser, MemoryConfig

CANONICAL_RECIPE_ID = "splot-engram-address-nfc-v1"
IDENTITY_RECIPE_ID = "splot-engram-address-identity-v1"
SPECIAL_IDS = tuple(range(8))
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
BYTE_OFFSET = 8
HEADS = 4
ORDERS = (2, 3)
SEEDS = (0, 1, 2)
ROW_CAPACITIES = (64, 256, 4096)


class AddressIdentityError(ValueError):
    """Invalid vocabulary, map, recipe or address request."""


def _canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _hex_bytes(value: bytes) -> str:
    return value.hex()


def _digest_tensor(tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    hasher = hashlib.sha256()
    hasher.update(str(tuple(value.shape)).encode("ascii"))
    hasher.update(str(value.dtype).encode("ascii"))
    hasher.update(value.numpy().tobytes())
    return hasher.hexdigest()


def _state_payload(states) -> list:
    return [None if state is None else {
        "document": state.document,
        "position": state.position,
        "history": [list(item) for item in state.history],
        "ended": state.ended,
    } for state in states]


def address_result_digest(rows, mask, states, stats) -> str:
    """Stable digest over an address run, including caller-visible state."""
    payload = {
        "rows": _digest_tensor(rows),
        "mask": _digest_tensor(mask),
        "states": _state_payload(states),
        "stats": stats,
    }
    return _sha(_canonical_json(payload))


@dataclass(frozen=True)
class TokenVocabulary:
    """Fixed token-ID to byte-string table, with explicit special IDs."""

    token_bytes: tuple[bytes | None, ...]
    special_ids: tuple[int, ...] = SPECIAL_IDS
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    unknown_id: int = UNK_ID
    vocab_id: str = "synthetic-byte-vocab-v1"

    def __post_init__(self):
        object.__setattr__(self, "token_bytes", tuple(self.token_bytes))
        if not self.token_bytes:
            raise AddressIdentityError("vocabulary must not be empty")
        for index, value in enumerate(self.token_bytes):
            if value is not None and not isinstance(value, bytes):
                raise AddressIdentityError(
                    f"token {index} bytes must be bytes or None")
        specials = tuple(self.special_ids)
        if specials != tuple(sorted(set(specials))):
            raise AddressIdentityError("special IDs must be sorted and unique")
        if any(type(item) is not int or not 0 <= item < len(self.token_bytes)
               for item in specials):
            raise AddressIdentityError("special ID out of range")
        if any(self.token_bytes[item] is not None for item in specials):
            raise AddressIdentityError("special IDs must not carry byte strings")
        if self.bos_id not in specials or self.eos_id not in specials:
            raise AddressIdentityError("BOS/EOS must be special IDs")
        if self.unknown_id not in specials:
            raise AddressIdentityError("UNK must be a special ID")
        if self.bos_id == self.eos_id:
            raise AddressIdentityError("BOS and EOS must differ")
        if not isinstance(self.vocab_id, str) or not self.vocab_id:
            raise AddressIdentityError("vocab_id must be a nonempty string")

    @property
    def size(self) -> int:
        return len(self.token_bytes)

    @property
    def digest(self) -> str:
        payload = {
            "schema": "splot-address-token-vocabulary-v1",
            "vocab_id": self.vocab_id,
            "special_ids": list(self.special_ids),
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "unknown_id": self.unknown_id,
            "token_bytes_hex": [None if value is None else _hex_bytes(value)
                                for value in self.token_bytes],
        }
        return _sha(_canonical_json(payload))

    @property
    def token_bytes_total(self) -> int:
        return sum(len(value) for value in self.token_bytes
                   if value is not None)

    def ids_with_bytes(self, value: str | bytes) -> tuple[int, ...]:
        data = value.encode("utf-8") if isinstance(value, str) else bytes(value)
        return tuple(index for index, token in enumerate(self.token_bytes)
                     if token == data)

    def id_for(self, value: str | bytes | int) -> int:
        if type(value) is int:
            if not 0 <= value < self.size:
                raise AddressIdentityError(f"token ID out of range: {value}")
            return value
        matches = self.ids_with_bytes(value)
        if not matches:
            raise AddressIdentityError(
                f"token bytes absent from vocabulary: {value!r}")
        return matches[0]


@dataclass(frozen=True)
class Fixture:
    name: str
    description: str
    tokens: tuple[int, ...]
    documents: tuple[int, ...]
    positions: tuple[int, ...]
    valid: tuple[bool, ...]

    def __post_init__(self):
        if not self.tokens:
            raise AddressIdentityError("fixture must not be empty")
        length = len(self.tokens)
        if any(len(values) != length for values in
               (self.documents, self.positions, self.valid)):
            raise AddressIdentityError("fixture input length mismatch")
        if any(type(value) is not bool for value in self.valid):
            raise AddressIdentityError("fixture valid flags must be bool")

    @property
    def digest(self) -> str:
        return _sha(_canonical_json({
            "name": self.name,
            "tokens": list(self.tokens),
            "documents": list(self.documents),
            "positions": list(self.positions),
            "valid": list(self.valid),
        }))


def _fixture(name: str, description: str, documents: Sequence[Sequence[int]],
             combinations: int = 0) -> Fixture:
    tokens: list[int] = []
    docs: list[int] = []
    positions: list[int] = []
    valid: list[bool] = []
    for document, values in enumerate(documents):
        if not values:
            raise AddressIdentityError("fixture document must not be empty")
        for position, token in enumerate(values):
            tokens.append(int(token))
            docs.append(document)
            positions.append(position)
            valid.append(True)
    for _ in range(combinations):
        tokens.append(PAD_ID)
        docs.append(-1)
        positions.append(0)
        valid.append(False)
    return Fixture(name, description, tuple(tokens), tuple(docs),
                   tuple(positions), tuple(valid))


def build_fixture_vocabulary() -> TokenVocabulary:
    """Build the fixed synthetic byte vocabulary used by every fixture.

    IDs 0-7 are specials.  IDs 8-263 are the 256 single bytes.  Additional
    merged byte strings are appended in a fixed order.  Two IDs deliberately
    share ``b"duplicate-bytes"`` to separate vocabulary identity from canonical
    equality; that duplicate is a synthetic mechanism probe, not a tokenizer
    claim.
    """
    values: list[bytes | None] = [None] * BYTE_OFFSET
    values.extend(bytes([value]) for value in range(256))
    existing = {value for value in values if value is not None}
    merged = [
        # Authored Polish/English words.
        "Zaz\u0307o\u0301\u0142c\u0301".encode("utf-8"),  # NFD Zażółć
        "Za\u017c\u00f3\u0142\u0107".encode("utf-8"),
        "ge\u0328s\u0301la\u0328".encode("utf-8"),
        "g\u0119\u015bl\u0105".encode("utf-8"),
        "jaz\u0301n\u0301".encode("utf-8"),
        "ja\u017a\u0144".encode("utf-8"),
        b"sad", "s\u0105d".encode("utf-8"),
        "sa\u0328d".encode("utf-8"),
        b"laska", "\u0142aska".encode("utf-8"),
        b"Kot", b"kot", b"kota", b"kotu",
        b"alpha", b"beta", b"gamma", b"delta", b"epsilon", b"zeta",
        # NFC/NFD pairs and distinct Polish diacritics.
        "\u00e9".encode("utf-8"), "e\u0301".encode("utf-8"),
        "\u0105".encode("utf-8"), "a\u0328".encode("utf-8"),
        "\u017a".encode("utf-8"), "z\u0301".encode("utf-8"),
        "\u017c".encode("utf-8"), "z\u0307".encode("utf-8"),
        "\u0107".encode("utf-8"), "c\u0301".encode("utf-8"),
        "\u0144".encode("utf-8"), "n\u0301".encode("utf-8"),
        "\u00f3".encode("utf-8"), "o\u0301".encode("utf-8"),
        "\u015b".encode("utf-8"), "s\u0301".encode("utf-8"),
        # Case, whitespace and NFKC-visible lookalikes that must stay distinct.
        b"Z", b"z", b" ", b"  ",
        "\u2460".encode("utf-8"), b"1",
        "\ufb01".encode("utf-8"), b"fi",
        "\u00df".encode("utf-8"), b"ss",
        # Authored content controls and invalid/incomplete byte fragments.
        b"\x00", b"\n", b"\r\n", b"\t",
        b"\xff", b"\xc3", b"\x80", b"\xf0\x9f",
        # Segmentation-mismatch probes: individual tokens, never merged.
        "s\u0105".encode("utf-8"), "j\u0105".encode("utf-8"),
        "s\u0105d".encode("utf-8"), "j\u0105\u0107".encode("utf-8"),
        # Deliberate duplicate byte strings.
        b"duplicate-bytes", b"duplicate-bytes",
    ]
    for value in merged:
        if value not in existing:
            values.append(value)
            existing.add(value)
        elif value in (b"duplicate-bytes",):
            values.append(value)
    return TokenVocabulary(tuple(values))


def build_fixtures(vocab: TokenVocabulary) -> dict[str, Fixture]:
    """Return fixed authored PL/EN and synthetic collision fixtures."""
    def token(value):
        return vocab.id_for(value)

    main = _fixture(
        "main",
        "Authored PL/EN words, NFC/NFD pairs, diacritics, case, inflections, "
        "controls, invalid fragments, segmentation mismatch and padding.",
        [
            [BOS_ID, token("Za\u017c\u00f3\u0142\u0107"), token(" "),
             token("g\u0119\u015bl\u0105"), token(" "), token("ja\u017a\u0144"),
             EOS_ID],
            [BOS_ID, token(b"sad"), token(" "), token("s\u0105d"), token(" "),
             token("laska"), token(" "), token("\u0142aska"), token(" "),
             token("z"), token(" "), token("\u017a"), token(" "),
             token("\u017c"), EOS_ID],
            [BOS_ID, token("\u00e9"), token(" "), token("e\u0301"),
             token(" "), token("\u0105"), token(" "), token("a\u0328"),
             token(" "), token("\u017a"), token(" "), token("z\u0301"),
             token(" "), token("\u017c"), token(" "), token("z\u0307"),
             EOS_ID],
            [BOS_ID, token("Kot"), token(" "), token("kot"), token(" "),
             token("kota"), token(" "), token("kotu"), token("  "),
             token("Z"), token(" "), token("z"), EOS_ID],
            [BOS_ID, token(b"\xff"), token(b"\xc3"), token(b"\x80"),
             token(b"\xf0\x9f"), token(b"\x00"), token(b"\n"),
             token(b"\r\n"), EOS_ID],
            [BOS_ID, token("s\u0105"), token("d"), token(" "),
             token("s\u0105d"), token(" "), token("j\u0105"), token("\u0107"),
             token(" "), token("j\u0105\u0107"), EOS_ID],
        ],
        combinations=4,
    )
    no_alias = _fixture(
        "no_alias",
        "ASCII-only fixture with no intended canonical aliases.",
        [
            [BOS_ID, token("alpha"), token(" "), token("beta"), token(" "),
             token("gamma"), EOS_ID],
            [BOS_ID, token("delta"), token(" "), token("epsilon"), token(" "),
             token("zeta"), EOS_ID],
        ],
        combinations=2,
    )
    probes = [
        token("sad"), token("s\u0105d"), token("laska"), token("\u0142aska"),
        token("z"), token("\u017a"), token("\u017c"), token("Kot"),
        token("kot"), token("kota"), token("kotu"), token(" "), token("  "),
        token(b"\xff"), token(b"\xc3"), token(b"\x80"), token(b"\xf0\x9f"),
        token(b"\x00"), token(b"\n"), token(b"\r\n"), token("\u00e9"),
        token("e\u0301"), token("\u0105"), token("a\u0328"),
        token("\u017a"), token("z\u0301"), token("\u017c"), token("z\u0307"),
    ]
    near_collision_documents = [
        [BOS_ID, token("sad"), token(" "), value, EOS_ID]
        for value in probes
    ]
    near_collision = _fixture(
        "near_collision",
        "Adversarial fixture: repeated prefix with one-token variations, "
        "aliases, invalid fragments and whitespace to stress row loads.",
        near_collision_documents,
        combinations=2,
    )
    segmentation = _fixture(
        "segmentation",
        "Paired multi-token and single-token spellings that must not be "
        "inferred equivalent across token boundaries.",
        [
            [BOS_ID, token("s\u0105"), token("d"), EOS_ID],
            [BOS_ID, token("s\u0105d"), EOS_ID],
            [BOS_ID, token("j\u0105"), token("\u0107"), EOS_ID],
            [BOS_ID, token("j\u0105\u0107"), EOS_ID],
        ],
    )
    return {item.name: item for item in
            (main, no_alias, near_collision, segmentation)}


def _recipe_payload(recipe_id: str, canonical: bool) -> dict:
    if canonical:
        return {
            "recipe_id": recipe_id,
            "normalization_form": "NFC",
            "unicode_version": unicodedata.unidata_version,
            "decode": "utf-8-strict",
            "eligibility": "complete-nonempty-valid-utf8-token-bytes",
            "aliasing": "normalized-string-equality",
            "representative": "minimum-original-token-id",
            "forbidden": [
                "NFKC", "casefold", "accent-stripping", "stemming",
                "whitespace-collapse", "cross-token-inference",
            ],
        }
    return {
        "recipe_id": recipe_id,
        "mapping": "identity",
        "unicode_version": unicodedata.unidata_version,
    }


def _recipe_digest(recipe_id: str, canonical: bool) -> tuple[str, dict]:
    payload = _recipe_payload(recipe_id, canonical)
    return _sha(_canonical_json(payload)), payload


@dataclass(frozen=True)
class CanonicalMap:
    """Complete token-ID mapping plus pinned recipe/tokenizer digests."""

    representative: tuple[int, ...]
    groups: tuple[tuple[int, tuple[int, ...], str], ...]
    tokenizer_digest: str
    special_ids: tuple[int, ...]
    recipe_id: str
    recipe: dict
    recipe_digest: str
    unicode_version: str
    stats: dict
    map_digest: str

    @property
    def size(self) -> int:
        return len(self.representative)

    def apply(self, tokens: Iterable[int], *,
              expected_recipe_digest: str | None = None,
              expected_tokenizer_digest: str | None = None) -> tuple[int, ...]:
        if expected_recipe_digest is not None \
                and expected_recipe_digest != self.recipe_digest:
            raise AddressIdentityError("canonical recipe digest mismatch")
        if expected_tokenizer_digest is not None \
                and expected_tokenizer_digest != self.tokenizer_digest:
            raise AddressIdentityError("tokenizer digest mismatch")
        values = []
        for token in tokens:
            if type(token) is not int or not 0 <= token < self.size:
                raise AddressIdentityError(f"token ID out of range: {token!r}")
            value = self.representative[token]
            if token in self.special_ids and value != token:
                raise AddressIdentityError("special token was remapped")
            if token not in self.special_ids and value in self.special_ids:
                raise AddressIdentityError("content token mapped to special")
            values.append(value)
        return tuple(values)

    def to_payload(self) -> dict:
        return {
            "schema": "splot-engram-address-map-v1",
            "recipe_id": self.recipe_id,
            "recipe": self.recipe,
            "recipe_digest": self.recipe_digest,
            "tokenizer_digest": self.tokenizer_digest,
            "special_ids": list(self.special_ids),
            "unicode_version": self.unicode_version,
            "size": self.size,
            "representative": list(self.representative),
            "alias_groups": [
                {"representative": rep, "members": list(members),
                 "nfc_key": key}
                for rep, members, key in self.groups
            ],
            "stats": self.stats,
        }

    def to_json(self) -> dict:
        payload = self.to_payload()
        payload["map_digest"] = self.map_digest
        return payload


def _build_map(vocab: TokenVocabulary, *, canonical: bool) -> CanonicalMap:
    recipe_id = CANONICAL_RECIPE_ID if canonical else IDENTITY_RECIPE_ID
    recipe_digest, recipe = _recipe_digest(recipe_id, canonical)
    representative = list(range(vocab.size))
    decodable: dict[int, str] = {}
    changed = 0
    empty = 0
    invalid = 0
    specials = set(vocab.special_ids)
    by_key: dict[str, list[int]] = defaultdict(list)
    for token, raw in enumerate(vocab.token_bytes):
        if token in specials or raw is None:
            continue
        try:
            text = raw.decode("utf-8", "strict")
        except UnicodeDecodeError:
            invalid += 1
            continue
        if not text:
            empty += 1
            continue
        key = unicodedata.normalize("NFC", text)
        if unicodedata.normalize("NFC", key) != key:
            raise AddressIdentityError("NFC normalization is not idempotent")
        decodable[token] = key
        if key != text:
            changed += 1
        by_key[key].append(token)
    groups = []
    if canonical:
        for key, members in by_key.items():
            members = sorted(members)
            rep = members[0]
            for member in members:
                representative[member] = rep
            if len(members) > 1:
                groups.append((rep, tuple(members), key))
        groups.sort()
    stats = {
        "size": vocab.size,
        "special_ids": len(specials),
        "decoded_complete": len(decodable),
        "utf8_invalid_fragments": invalid,
        "empty_token_bytes": empty,
        "nfc_changed": changed,
        "alias_groups": len(groups),
        "aliased_ids": sum(len(members) - 1 for _, members, _ in groups),
        "identity_ids": vocab.size - sum(
            len(members) for _, members, _ in groups),
    }
    payload = {
        "schema": "splot-engram-address-map-v1",
        "recipe_id": recipe_id,
        "recipe": recipe,
        "recipe_digest": recipe_digest,
        "tokenizer_digest": vocab.digest,
        "special_ids": list(vocab.special_ids),
        "unicode_version": unicodedata.unidata_version,
        "size": vocab.size,
        "representative": representative,
        "alias_groups": [
            {"representative": rep, "members": list(members), "nfc_key": key}
            for rep, members, key in groups
        ],
        "stats": stats,
    }
    digest = _sha(_canonical_json(payload))
    return CanonicalMap(
        representative=tuple(representative),
        groups=tuple(groups),
        tokenizer_digest=vocab.digest,
        special_ids=tuple(vocab.special_ids),
        recipe_id=recipe_id,
        recipe=recipe,
        recipe_digest=recipe_digest,
        unicode_version=unicodedata.unidata_version,
        stats=stats,
        map_digest=digest,
    )


def build_canonical_map(vocab: TokenVocabulary) -> CanonicalMap:
    return _build_map(vocab, canonical=True)


def build_identity_map(vocab: TokenVocabulary) -> CanonicalMap:
    return _build_map(vocab, canonical=False)


def make_memory_config(vocab_size: int, *, seed: int, rows: int) -> MemoryConfig:
    """Actual M0 hash geometry; no table or model parameters are allocated."""
    return MemoryConfig(
        d=384, orders=ORDERS, heads=HEADS, rows=rows, row_dim=32,
        seed=seed, vocab_size=vocab_size, special_ids=SPECIAL_IDS,
        bos_id=BOS_ID, eos_id=EOS_ID, strict_handles=True)


@dataclass(frozen=True)
class AddressRun:
    rows: object
    mask: object
    states: tuple
    stats: dict
    raw_tokens: tuple[int, ...]
    hashed_tokens: tuple[int, ...]
    documents: tuple[int, ...]
    positions: tuple[int, ...]
    valid: tuple[bool, ...]
    config_digest: str
    arm: str
    fixture_name: str
    seed: int
    rows_capacity: int

    @property
    def digest(self) -> str:
        return address_result_digest(self.rows, self.mask, self.states,
                                     self.stats)


def run_arm(vocab: TokenVocabulary, canonical: CanonicalMap, arm: str,
            fixture: Fixture, *, seed: int, rows: int,
            previous=None) -> AddressRun:
    """Run A0/A1/A2 through the actual M0 addresser."""
    if arm not in ("a0", "a1", "a2"):
        raise AddressIdentityError(f"unknown arm: {arm}")
    config = make_memory_config(vocab.size, seed=seed, rows=rows)
    if arm == "a0":
        hashed = tuple(fixture.tokens)
    elif arm == "a1":
        identity = canonical if canonical.recipe_id == IDENTITY_RECIPE_ID \
            else build_identity_map(vocab)
        hashed = identity.apply(fixture.tokens,
                                expected_tokenizer_digest=vocab.digest)
    else:
        if canonical.recipe_id != CANONICAL_RECIPE_ID:
            raise AddressIdentityError("A2 requires a canonical map")
        hashed = canonical.apply(fixture.tokens,
                                 expected_recipe_digest=canonical.recipe_digest,
                                 expected_tokenizer_digest=vocab.digest)
    addresser = CausalMemoryAddresser(config)
    rows_tensor, mask, states, stats = addresser.advance(
        list(hashed), list(fixture.documents), list(fixture.positions),
        list(fixture.valid), previous=previous)
    return AddressRun(
        rows_tensor, mask, states, stats, tuple(fixture.tokens), hashed,
        tuple(fixture.documents), tuple(fixture.positions),
        tuple(fixture.valid), config.digest(), arm, fixture.name, seed, rows)


def iter_address_keys(tokens: Sequence[int], documents: Sequence[int],
                      positions: Sequence[int], valid: Sequence[bool],
                      config: MemoryConfig,
                      token_map: Sequence[int] | None = None) -> list[dict]:
    """Independent causal key walker used only for measurement.

    The returned key tuple for every order matches the window fed to the M0
    hash.  Rows themselves always come from ``CausalMemoryAddresser``.
    """
    if any(len(values) != len(tokens) for values in
           (documents, positions, valid)):
        raise AddressIdentityError("key-walker input length mismatch")
    if token_map is not None and len(token_map) != config.vocab_size:
        raise AddressIdentityError("key-walker map size mismatch")
    document = None
    position = None
    history: tuple = ()
    ended = False
    result = []
    for index, (raw_token, doc, pos, flag) in enumerate(
            zip(tokens, documents, positions, valid)):
        if type(raw_token) is not int or not 0 <= raw_token < config.vocab_size:
            raise AddressIdentityError("key-walker token out of range")
        token = raw_token if token_map is None else token_map[raw_token]
        keys = {order: None for order in config.orders}
        if not flag:
            document = None
            position = None
            history = ()
            ended = False
            result.append(keys)
            continue
        if doc != document:
            if document is not None and pos != 0:
                raise AddressIdentityError("document change must start at 0")
            if document is None and pos != 0:
                raise AddressIdentityError("chunk must start at position 0")
            document = doc
            position = pos
            history = ()
            ended = False
        else:
            if ended:
                raise AddressIdentityError("content after EOS")
            if position is None or pos != position + 1:
                raise AddressIdentityError("positions are not contiguous")
            position = pos
        if token in config.special_ids:
            if (token == config.bos_id and pos == 0
                    and config.allow_bos_sentinel):
                history = ((token, pos),)
                ended = False
            elif token == config.eos_id:
                history = ()
                ended = True
            else:
                history = ()
                ended = False
            result.append(keys)
            continue
        for order in config.orders:
            if len(history) < order - 1:
                continue
            window = history[-(order - 1):] + ((token, pos),)
            if any(item[0] in config.special_ids for item in window[:-1]):
                if not (config.allow_bos_sentinel
                        and window[0][0] == config.bos_id
                        and window[0][1] == 0):
                    continue
            keys[order] = tuple(item[0] for item in window)
        history = history + ((token, pos),)
        keep = max(config.orders) - 1
        if len(history) > keep:
            history = history[-keep:]
        result.append(keys)
    return result


def _pair_count(count: int) -> int:
    return count * (count - 1) // 2


def _prob(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _histogram(values: Iterable[int]) -> dict[str, int]:
    return {str(key): value for key, value in
            sorted(Counter(values).items()) if key >= 1}


def _validate_keys(raw_keys, canonical_keys, canonical, order, mask):
    for index, flag in enumerate(mask):
        if not flag:
            continue
        raw = raw_keys[index][order]
        mapped = canonical_keys[index][order]
        if raw is None or mapped is None:
            raise AddressIdentityError(
                "mask/key disagreement in analysis oracle")
        expected = tuple(canonical.representative[token] for token in raw)
        if mapped != expected:
            raise AddressIdentityError(
                "canonical key is not a tokenwise map of the raw key")


def analyze_address_run(vocab: TokenVocabulary, canonical: CanonicalMap,
                        run: AddressRun) -> dict:
    """Measure aliases, row collisions, loads and full-head signatures.

    Alias groups are raw-key groups that intentionally share one canonical
    key.  Physical collisions are distinct hashed keys sharing a row (or a
    full four-head signature).  They are reported separately.
    """
    key_config = make_memory_config(vocab.size, seed=run.seed, rows=1)
    raw_keys = iter_address_keys(run.raw_tokens, run.documents, run.positions,
                                 run.valid, key_config, None)
    canonical_keys = iter_address_keys(
        run.raw_tokens, run.documents, run.positions, run.valid, key_config,
        canonical.representative)
    width = len(run.raw_tokens)
    orders = []
    for order_index, order in enumerate(key_config.orders):
        mask = [bool(run.mask[0, index, order_index, 0])
                for index in range(width)]
        for head in range(1, key_config.heads):
            head_mask = [bool(run.mask[0, index, order_index, head])
                         for index in range(width)]
            if head_mask != mask:
                raise AddressIdentityError(
                    "order mask differs across heads")
        _validate_keys(raw_keys, canonical_keys, canonical, order, mask)
        raw_counter = Counter()
        canonical_counter = Counter()
        raw_to_canonical: dict[tuple, set] = defaultdict(set)
        for index, flag in enumerate(mask):
            if not flag:
                continue
            raw = raw_keys[index][order]
            mapped = canonical_keys[index][order]
            raw_counter[raw] += 1
            canonical_counter[mapped] += 1
            raw_to_canonical[mapped].add(raw)
        raw_unique = len(raw_counter)
        canonical_unique = len(canonical_counter)
        alias_sizes = [len(group) for group in raw_to_canonical.values()
                       if len(group) > 1]
        alias_extra = sum(size - 1 for size in alias_sizes)
        if canonical_unique != raw_unique - alias_extra:
            raise AddressIdentityError("alias reduction accounting mismatch")
        hashed_counter = (raw_counter if run.arm in ("a0", "a1")
                          else canonical_counter)
        hashed_unique = len(hashed_counter)
        lookups = sum(hashed_counter.values())
        heads = []
        for head in range(key_config.heads):
            row_to_keys: dict[int, set] = defaultdict(set)
            key_to_row: dict[tuple, int] = {}
            for index, flag in enumerate(mask):
                if not flag:
                    continue
                raw = raw_keys[index][order]
                mapped = canonical_keys[index][order]
                hashed = raw if run.arm in ("a0", "a1") else mapped
                row = int(run.rows[0, index, order_index, head])
                row_to_keys[row].add(hashed)
                previous = key_to_row.setdefault(hashed, row)
                if previous != row:
                    raise AddressIdentityError(
                        "one key produced multiple rows in one head")
            occupied = len(row_to_keys)
            collision_rows = sum(1 for keys in row_to_keys.values()
                                 if len(keys) > 1)
            collision_pairs = sum(_pair_count(len(keys))
                                  for keys in row_to_keys.values())
            load_sizes = [len(keys) for keys in row_to_keys.values()]
            max_load = max(load_sizes) if load_sizes else 0
            uniform_denominator = _pair_count(hashed_unique)
            weighted_denominator = (
                lookups * lookups
                - sum(weight * weight for weight in hashed_counter.values())
            ) // 2
            weighted_numerator = 0
            for keys in row_to_keys.values():
                weights = [hashed_counter[key] for key in keys]
                weighted_numerator += (
                    sum(weights) * sum(weights)
                    - sum(weight * weight for weight in weights)
                ) // 2
            heads.append({
                "head": head,
                "lookup_events": lookups,
                "raw_unique_keys": raw_unique,
                "canonical_unique_keys": canonical_unique,
                "hashed_unique_keys": hashed_unique,
                "intended_alias_groups": len(alias_sizes),
                "intended_alias_group_sizes": _histogram(alias_sizes),
                "intended_alias_extra_keys": alias_extra,
                "occupied_rows": occupied,
                "empty_rows": run.rows_capacity - occupied,
                "load_factor": occupied / run.rows_capacity,
                "row_load_histogram": _histogram(load_sizes),
                "physical_collision_rows": collision_rows,
                "physical_collision_pairs": collision_pairs,
                "max_distinct_keys_per_row": max_load,
                "uniform_key_collision_numerator": collision_pairs,
                "uniform_key_collision_denominator": uniform_denominator,
                "uniform_key_collision_probability": _prob(
                    collision_pairs, uniform_denominator),
                "lookup_weighted_collision_numerator": weighted_numerator,
                "lookup_weighted_collision_denominator": weighted_denominator,
                "lookup_weighted_distinct_key_collision_probability": _prob(
                    weighted_numerator, weighted_denominator),
                "repeated_lookup_events": lookups - hashed_unique,
                "repeated_lookup_frequency": (
                    (lookups - hashed_unique) / lookups if lookups else None),
                "hash_calls": lookups,
            })
        signature_to_keys: dict[tuple, set] = defaultdict(set)
        for index, flag in enumerate(mask):
            if not flag:
                continue
            raw = raw_keys[index][order]
            mapped = canonical_keys[index][order]
            hashed = raw if run.arm in ("a0", "a1") else mapped
            signature = tuple(
                int(run.rows[0, index, order_index, head])
                for head in range(key_config.heads))
            signature_to_keys[signature].add(hashed)
        signature_pairs = sum(_pair_count(len(keys))
                              for keys in signature_to_keys.values())
        max_signature = max((len(keys) for keys in signature_to_keys.values()),
                            default=0)
        orders.append({
            "order": order,
            "lookup_events_per_head": lookups,
            "lookup_events_total": lookups * key_config.heads,
            "raw_unique_keys": raw_unique,
            "canonical_unique_keys": canonical_unique,
            "hashed_unique_keys": hashed_unique,
            "hashed_key_kind": "raw" if run.arm in ("a0", "a1")
            else "canonical",
            "intended_alias_key_groups": len(alias_sizes),
            "intended_alias_group_sizes": _histogram(alias_sizes),
            "intended_alias_raw_keys": sum(alias_sizes),
            "intended_alias_extra_keys": alias_extra,
            "raw_repeated_lookup_events": lookups - raw_unique,
            "canonical_repeated_lookup_events": lookups - canonical_unique,
            "full_head_signature_collision_pairs": signature_pairs,
            "full_head_signature_denominator": _pair_count(hashed_unique),
            "max_keys_per_full_head_signature": max_signature,
            "heads": heads,
        })
    return {
        "schema": "splot-engram-address-analysis-v1",
        "fixture": run.fixture_name,
        "seed": run.seed,
        "rows_capacity": run.rows_capacity,
        "arm": run.arm,
        "config_digest": run.config_digest,
        "tokenizer_digest": vocab.digest,
        "canonical_map_digest": canonical.map_digest,
        "raw_sequence_digest": _sha(_canonical_json({
            "tokens": list(run.raw_tokens),
            "documents": list(run.documents),
            "positions": list(run.positions),
            "valid": list(run.valid),
        })),
        "hashed_sequence_digest": _sha(_canonical_json(
            list(run.hashed_tokens))),
        "mask_digest": _digest_tensor(run.mask),
        "rows_digest": _digest_tensor(run.rows),
        "result_digest": run.digest,
        "addresser_stats": dict(run.stats),
        "mapped_token_fetches": (
            len(run.raw_tokens) if run.arm in ("a1", "a2") else 0),
        "orders": orders,
        "totals": {
            "lookup_events": sum(order["lookup_events_total"]
                                 for order in orders),
            "hash_calls": sum(order["lookup_events_total"]
                              for order in orders),
            "occupied_rows": sum(head["occupied_rows"]
                                 for order in orders for head in order["heads"]),
            "physical_collision_pairs": sum(
                head["physical_collision_pairs"]
                for order in orders for head in order["heads"]),
            "max_distinct_keys_per_row": max(
                (head["max_distinct_keys_per_row"]
                 for order in orders for head in order["heads"]), default=0),
            "intended_alias_key_groups": sum(
                order["intended_alias_key_groups"] for order in orders),
            "intended_alias_extra_keys": sum(
                order["intended_alias_extra_keys"] for order in orders),
            "full_head_signature_collision_pairs": sum(
                order["full_head_signature_collision_pairs"]
                for order in orders),
        },
    }


def _slice_fixture(fixture: Fixture, start: int, end: int) -> Fixture:
    return Fixture(
        fixture.name, fixture.description,
        fixture.tokens[start:end], fixture.documents[start:end],
        fixture.positions[start:end], fixture.valid[start:end])


def run_matrix(vocab: TokenVocabulary, canonical: CanonicalMap,
               fixtures: dict[str, Fixture], *, seeds=SEEDS,
               capacities=ROW_CAPACITIES, arms=("a0", "a2")) -> dict:
    records = []
    paired = []
    for fixture_name in sorted(fixtures):
        fixture = fixtures[fixture_name]
        for seed in seeds:
            for capacity in capacities:
                runs = {}
                for arm in arms:
                    run = run_arm(vocab, canonical, arm, fixture,
                                  seed=seed, rows=capacity)
                    runs[arm] = run
                    records.append(
                        analyze_address_run(vocab, canonical, run))
                if "a0" in runs and "a2" in runs:
                    a0, a2 = runs["a0"], runs["a2"]
                    paired.append({
                        "fixture": fixture_name,
                        "seed": seed,
                        "rows_capacity": capacity,
                        "mask_equal": bool(torch.equal(a0.mask, a2.mask)),
                        "lookup_count_equal": (
                            a0.stats["lookups"] == a2.stats["lookups"]),
                        "raw_sequence_equal": (
                            a0.raw_tokens == a2.raw_tokens),
                        "exact_rows_equal": bool(torch.equal(a0.rows,
                                                             a2.rows)),
                        "raw_result_digest": a0.digest,
                        "canonical_result_digest": a2.digest,
                    })
    return {
        "schema": "splot-engram-matched-collision-matrix-v1",
        "seeds": list(seeds),
        "row_capacities": list(capacities),
        "arms": list(arms),
        "orders": list(ORDERS),
        "heads": HEADS,
        "fixtures": {name: fixture.digest
                     for name, fixture in sorted(fixtures.items())},
        "definitions": {
            "raw_key": "original token-ID n-gram window before A2 mapping",
            "canonical_key": "tokenwise A2 representative-ID n-gram window",
            "intended_alias": (
                "distinct raw keys that intentionally share one canonical key"),
            "physical_collision": (
                "distinct hashed keys sharing a row or full four-head "
                "signature; does not include intended aliases"),
            "uniform_key_collision_probability": (
                "pairs of distinct hashed keys sharing a row divided by all "
                "distinct-key pairs"),
            "lookup_weighted_distinct_key_collision_probability": (
                "distinct-key pairs weighted by observed lookup frequency and "
                "sharing a row, divided by all distinct-key lookup pairs"),
            "repeated_lookup_frequency": (
                "(lookup events - hashed unique keys) / lookup events"),
        },
        "paired_checks": paired,
        "records": records,
    }


def run_identity_parity(vocab: TokenVocabulary, canonical: CanonicalMap,
                        fixtures: dict[str, Fixture], *, seeds=SEEDS,
                        capacities=ROW_CAPACITIES) -> dict:
    identity = build_identity_map(vocab)
    records = []
    for fixture_name in sorted(fixtures):
        fixture = fixtures[fixture_name]
        for seed in seeds:
            for capacity in capacities:
                a0 = run_arm(vocab, canonical, "a0", fixture,
                             seed=seed, rows=capacity)
                a1 = run_arm(vocab, identity, "a1", fixture,
                             seed=seed, rows=capacity)
                rows_equal = bool(torch.equal(a0.rows, a1.rows))
                mask_equal = bool(torch.equal(a0.mask, a1.mask))
                states_equal = a0.states == a1.states
                stats_equal = a0.stats == a1.stats
                records.append({
                    "fixture": fixture_name,
                    "seed": seed,
                    "rows_capacity": capacity,
                    "identity_map_digest": identity.map_digest,
                    "rows_equal": rows_equal,
                    "mask_equal": mask_equal,
                    "states_equal": states_equal,
                    "stats_equal": stats_equal,
                    "raw_digest": a0.digest,
                    "identity_digest": a1.digest,
                    "all_equal": (rows_equal and mask_equal and states_equal
                                  and stats_equal),
                    "identity_alias_groups": identity.stats["alias_groups"],
                })
    return {
        "schema": "splot-engram-identity-parity-v1",
        "identity_map": identity.to_json(),
        "records": records,
        "all_passed": all(record["all_equal"] for record in records),
    }


def canonical_safety_checks(vocab: TokenVocabulary,
                            canonical: CanonicalMap) -> dict:
    def rep(value):
        return canonical.representative[vocab.id_for(value)]

    expected_aliases = [
        ("\u00e9", "e\u0301"),
        ("\u0105", "a\u0328"),
        ("\u017a", "z\u0301"),
        ("\u017c", "z\u0307"),
        ("\u0107", "c\u0301"),
        ("\u0144", "n\u0301"),
        ("\u00f3", "o\u0301"),
        ("\u015b", "s\u0301"),
        ("s\u0105d", "sa\u0328d"),
        ("Za\u017c\u00f3\u0142\u0107", "Zaz\u0307o\u0301\u0142c\u0301"),
        ("g\u0119\u015bl\u0105", "ge\u0328s\u0301la\u0328"),
        ("ja\u017a\u0144", "jaz\u0301n\u0301"),
        (b"duplicate-bytes", b"duplicate-bytes"),
    ]
    forbidden_aliases = [
        ("sad", "s\u0105d"),
        ("laska", "\u0142aska"),
        ("z", "\u017a"),
        ("z", "\u017c"),
        ("\u017a", "\u017c"),
        ("Kot", "kot"),
        ("kot", "kota"),
        ("kot", "kotu"),
        (" ", "  "),
        ("Z", "z"),
        ("\u2460", "1"),
        ("\ufb01", "fi"),
        ("\u00df", "ss"),
        ("s\u0105", "s\u0105d"),
        ("j\u0105", "j\u0105\u0107"),
        (b"\xff", b"\xc3"),
        (b"\xc3", b"\x80"),
        (b"\x00", b"\n"),
        (b"\n", b"\r\n"),
    ]
    alias_checks = []
    for left, right in expected_aliases:
        left_ids = vocab.ids_with_bytes(left) if isinstance(left, bytes) \
            else (vocab.id_for(left),)
        right_ids = vocab.ids_with_bytes(right) if isinstance(right, bytes) \
            else (vocab.id_for(right),)
        for left_id in left_ids:
            for right_id in right_ids:
                alias_checks.append({
                    "left": left.hex() if isinstance(left, bytes) else left,
                    "right": right.hex() if isinstance(right, bytes) else right,
                    "left_id": left_id,
                    "right_id": right_id,
                    "equal": canonical.representative[left_id]
                    == canonical.representative[right_id],
                })
    distinct_checks = []
    for left, right in forbidden_aliases:
        distinct_checks.append({
            "left": left.hex() if isinstance(left, bytes) else left,
            "right": right.hex() if isinstance(right, bytes) else right,
            "left_id": vocab.id_for(left),
            "right_id": vocab.id_for(right),
            "distinct": rep(left) != rep(right),
        })
    specials = [{
        "id": token,
        "unchanged": canonical.representative[token] == token,
        "apply_unchanged": canonical.apply([token]) == (token,),
    } for token in vocab.special_ids]
    invalid_fragments = [b"\xff", b"\xc3", b"\x80", b"\xf0\x9f"]
    fragments = [{
        "hex": value.hex(),
        "id": vocab.id_for(value),
        "unchanged": canonical.representative[vocab.id_for(value)]
        == vocab.id_for(value),
    } for value in invalid_fragments]
    identity = build_identity_map(vocab)
    return {
        "schema": "splot-engram-canonical-safety-v1",
        "expected_aliases": alias_checks,
        "forbidden_aliases": distinct_checks,
        "specials": specials,
        "invalid_fragments": fragments,
        "identity_map_alias_groups": identity.stats["alias_groups"],
        "canonical_stats": canonical.stats,
        "all_passed": (
            all(item["equal"] for item in alias_checks)
            and all(item["distinct"] for item in distinct_checks)
            and all(item["unchanged"] and item["apply_unchanged"]
                    for item in specials)
            and all(item["unchanged"] for item in fragments)
            and identity.stats["alias_groups"] == 0
        ),
    }


def causal_boundary_checks(vocab: TokenVocabulary, canonical: CanonicalMap,
                           fixtures: dict[str, Fixture]) -> dict:
    main = fixtures["main"]
    full = run_arm(vocab, canonical, "a2", main, seed=0, rows=256)
    split = 5
    first = run_arm(vocab, canonical, "a2", _slice_fixture(main, 0, split),
                    seed=0, rows=256)
    rest = run_arm(vocab, canonical, "a2", _slice_fixture(main, split,
                                                          len(main.tokens)),
                   seed=0, rows=256, previous=first.states)
    chunk_rows_equal = bool(torch.equal(full.rows[:, :split], first.rows)
                            and torch.equal(full.rows[:, split:], rest.rows))
    chunk_mask_equal = bool(torch.equal(full.mask[:, :split], first.mask)
                            and torch.equal(full.mask[:, split:], rest.mask))
    changed_tokens = [BOS_ID, vocab.id_for("sad"), vocab.id_for(" "),
                      vocab.id_for("s\u0105d"), vocab.id_for(" "),
                      vocab.id_for("laska")]
    changed = list(changed_tokens)
    changed[-1] = vocab.id_for("\u0142aska")
    base_fixture = _fixture("future", "future-perturbation",
                            [changed_tokens])
    changed_fixture = _fixture("future", "future-perturbation", [changed])
    base = run_arm(vocab, canonical, "a2", base_fixture, seed=0, rows=256)
    perturbed = run_arm(vocab, canonical, "a2", changed_fixture,
                        seed=0, rows=256)
    future_prefix_rows = bool(torch.equal(base.rows[:, :5],
                                          perturbed.rows[:, :5]))
    future_prefix_mask = bool(torch.equal(base.mask[:, :5],
                                          perturbed.mask[:, :5]))
    eos_index = next(index for index, token in enumerate(main.tokens)
                     if token == EOS_ID)
    mask_expectations = {
        "bos_all_missing": not bool(full.mask[0, 0].any()),
        "first_content_bigram_present": bool(full.mask[0, 1, 0, 0]),
        "first_content_trigram_missing": not bool(full.mask[0, 1, 1, 0]),
        "second_content_bigram_and_trigram": bool(
            full.mask[0, 2, 0, 0] and full.mask[0, 2, 1, 0]),
        "eos_all_missing": not bool(full.mask[0, eos_index].any()),
        "padding_all_missing": not bool(full.mask[0, len(main.tokens) - 4:].any()),
    }
    return {
        "schema": "splot-engram-causal-boundaries-v1",
        "fixture": main.name,
        "split_index": split,
        "chunk_rows_equal": chunk_rows_equal,
        "chunk_mask_equal": chunk_mask_equal,
        "future_prefix_rows_equal": future_prefix_rows,
        "future_prefix_mask_equal": future_prefix_mask,
        "mask_expectations": mask_expectations,
        "full_result_digest": full.digest,
        "chunk_result_digests": [first.digest, rest.digest],
        "all_passed": (
            chunk_rows_equal and chunk_mask_equal and future_prefix_rows
            and future_prefix_mask and all(mask_expectations.values())
        ),
    }


def determinism_checks(vocab: TokenVocabulary,
                       canonical: CanonicalMap) -> dict:
    canonical_rebuild = build_canonical_map(vocab)
    identity = build_identity_map(vocab)
    identity_rebuild = build_identity_map(vocab)
    fixtures = build_fixtures(vocab)
    sample = run_arm(vocab, canonical, "a2", fixtures["main"],
                     seed=0, rows=64)
    sample_rebuild = run_arm(vocab, canonical_rebuild, "a2",
                             fixtures["main"], seed=0, rows=64)
    applied = canonical.apply(fixtures["main"].tokens)
    applied_twice = canonical.apply(applied)
    idempotent = all(canonical.representative[token] == token
                     for token in canonical.representative)
    return {
        "schema": "splot-engram-determinism-v1",
        "unicode_version": unicodedata.unidata_version,
        "canonical_map_digest": canonical.map_digest,
        "canonical_map_rebuild_digest": canonical_rebuild.map_digest,
        "identity_map_digest": identity.map_digest,
        "identity_map_rebuild_digest": identity_rebuild.map_digest,
        "sample_result_digest": sample.digest,
        "sample_rebuild_result_digest": sample_rebuild.digest,
        "sequence_apply_stable": applied == applied_twice,
        "map_idempotent": idempotent,
        "all_passed": (
            canonical.map_digest == canonical_rebuild.map_digest
            and identity.map_digest == identity_rebuild.map_digest
            and sample.digest == sample_rebuild.digest
            and applied == applied_twice
            and idempotent
        ),
    }


def cost_accounting(vocab: TokenVocabulary, canonical: CanonicalMap,
                    matrix: dict, *, matrix_wall_seconds: float | None = None
                    ) -> dict:
    payload = canonical.to_json()
    representative_bytes = 4 * vocab.size
    group_bytes = 0
    for _, members, key in canonical.groups:
        encoded = key.encode("utf-8")
        group_bytes += 4 + 4 + 4 * len(members) + 4 + len(encoded)
    totals = {
        "lookup_events": 0,
        "hash_calls": 0,
        "mapped_token_fetches": 0,
        "occupied_rows": 0,
        "physical_collision_pairs": 0,
        "intended_alias_key_groups": 0,
    }
    for record in matrix["records"]:
        for key in totals:
            if key == "mapped_token_fetches":
                totals[key] += record[key]
            else:
                totals[key] += record["totals"][key]
    return {
        "schema": "splot-engram-address-cost-v1",
        "scope": (
            "Bounded deterministic CPU analysis only. No learned table is "
            "allocated, no device timing or quality measurement is claimed."),
        "vocabulary": {
            "size": vocab.size,
            "token_bytes_total": vocab.token_bytes_total,
            "tokenizer_digest": vocab.digest,
        },
        "map_storage": {
            "serialized_map_json_bytes": len(_canonical_json(payload)),
            "representative_bytes_uint32": representative_bytes,
            "alias_group_encoding_bytes": group_bytes,
            "map_digest_bytes": 32,
            "estimated_minimum_map_bytes": (
                representative_bytes + group_bytes + 32),
            "token_bytes_are_tokenizer_owned": True,
            "note": (
                "Compact binary estimate; Python object overhead, allocator "
                "rounding and tokenizer bytes are excluded."),
        },
        "lookup_overhead": {
            "a0_extra_map_fetches_per_token": 0,
            "a1_extra_map_fetches_per_token": 1,
            "a2_extra_map_fetches_per_token": 1,
            "map_fetch_is_bounded_array_index": True,
            "hash_calls_per_lookup": HEADS,
            "hash_algorithm": "blake2b-8-splotngram-mod-rows",
            "a0_and_a2_use_same_m0_hash_path": True,
            "a2_changes_key_material_not_hash_or_mask_semantics": True,
            "conceptual_extra_fetches_per_key_window": {
                str(order): order for order in ORDERS},
        },
        "learned_tables": {
            "allocated_bytes": 0,
            "allocated_parameters": 0,
            "hypothetical_fp32_table_bytes_by_capacity": {
                str(rows): len(ORDERS) * HEADS * rows * 32 * 4
                for rows in ROW_CAPACITIES},
            "note": (
                "Hypothetical only; this task does not allocate learned "
                "tables."),
        },
        "matrix_cpu_work": {
            "conditions": len(matrix["records"]),
            "lookup_events": totals["lookup_events"],
            "hash_calls": totals["hash_calls"],
            "mapped_token_fetches": totals["mapped_token_fetches"],
            "occupied_rows": totals["occupied_rows"],
            "physical_collision_pairs": totals["physical_collision_pairs"],
            "intended_alias_key_groups": totals["intended_alias_key_groups"],
            "matrix_wall_seconds": matrix_wall_seconds,
        },
    }


def stable_identity_payload(vocab: TokenVocabulary, canonical: CanonicalMap,
                            identity: CanonicalMap) -> dict:
    fixtures = build_fixtures(vocab)
    sample = run_arm(vocab, canonical, "a2", fixtures["main"],
                     seed=0, rows=64)
    return {
        "schema": "splot-engram-address-stable-identity-v1",
        "vocab_digest": vocab.digest,
        "canonical_map_digest": canonical.map_digest,
        "identity_map_digest": identity.map_digest,
        "recipe_digest": canonical.recipe_digest,
        "unicode_version": unicodedata.unidata_version,
        "sample_result_digest": sample.digest,
        "sample_rows_digest": _digest_tensor(sample.rows),
        "sample_mask_digest": _digest_tensor(sample.mask),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="T0090/007 isolated address identity digest printer")
    parser.add_argument("--identity-digest", action="store_true",
                        help="print stable vocabulary/map/address digests")
    args = parser.parse_args(argv)
    if not args.identity_digest:
        parser.print_help()
        return 2
    vocab = build_fixture_vocabulary()
    canonical = build_canonical_map(vocab)
    identity = build_identity_map(vocab)
    payload = stable_identity_payload(vocab, canonical, identity)
    sys.stdout.write(_canonical_json(payload).decode("ascii") + "\n")
    return 0


__all__ = [
    "AddressIdentityError", "AddressRun", "BOS_ID", "CanonicalMap", "EOS_ID",
    "Fixture", "ORDERS", "ROW_CAPACITIES", "SEEDS", "SPECIAL_IDS",
    "TokenVocabulary", "address_result_digest", "analyze_address_run",
    "build_canonical_map", "build_fixture_vocabulary", "build_fixtures",
    "build_identity_map", "causal_boundary_checks", "canonical_safety_checks",
    "cost_accounting", "determinism_checks", "iter_address_keys",
    "make_memory_config", "run_arm", "run_identity_parity", "run_matrix",
    "stable_identity_payload",
]


if __name__ == "__main__":
    raise SystemExit(main())
