"""CPU tests for T0095 identities, dedup index and LR schedule."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import corpus_bridge_v4 as bridge
import t0095_acquire as acquire
import t0095_common as common
import t0095_pack as pack


def _source():
    return {
        "source_id": "fixture-source",
        "source_family": "fixture-family",
        "language": "en",
        "source_url": "https://example.invalid/data",
        "revision": "sha256:" + "1" * 64,
        "license_id": "CC0-1.0",
        "license_version": "1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "license_evidence_sha256": "2" * 64,
        "license_basis": "public domain fixture",
        "attribution": "fixture contributors",
        "retrieved_utc": "2026-12-10T00:00:00Z",
    }


def _study(source):
    return {"schema": "splot-t0095-acquisition-v1", "version": 1,
            "retrieved_utc": "2026-12-10T00:00:00Z",
            "sources": {source["source_id"]: source}}


def test_identity():
    source = _source()
    study = _study(source)
    registry = bridge._validate_registry(
        pack.build_registry(study, [source["source_id"]]))
    doc = acquire.build_doc(
        source, record_id="fixture-001", text="hello world",
        item_url="https://example.invalid/item/1", language="en",
        domain="general", subdomain="fixture", genre="fixture",
        split="train", attribution=source["attribution"])
    bridge._validate_document(doc, registry, 16384, allow_adapter=False)
    table = [bytes([(index % 95) + 32]) for index in range(16384)]
    ids = [1, 2, 3, 4, 5]
    expected = b"".join(table[index] for index in ids)
    segment, digest, text, size = pack.segment_document(
        doc, ids, table, 0, 0, len(ids))
    assert text == expected.decode("ascii"), text
    assert size == len(expected)
    assert digest == hashlib.sha256(expected).hexdigest()
    bridge._validate_document(segment, registry, 16384, allow_adapter=False)
    assert segment["provenance"]["record_id"].endswith(":end")
    assert segment["group_id"] in segment["provenance"]["family_keys"]


def test_near_index_exact_for_threshold():
    import random
    rng = random.Random(7)
    index = pack.NearIndex()
    values = []
    for _ in range(200):
        value = rng.getrandbits(64)
        assert index.match(value) is None
        index.add(value, len(values))
        values.append(value)
        assert index.match(value) == len(values) - 1
    for _ in range(200):
        base = rng.choice(values)
        candidate = base
        for bit in rng.sample(range(64), 3):
            candidate ^= 1 << bit
        match = index.match(candidate)
        assert match is not None
    # Distance four is outside the bridge threshold; the exact candidate
    # comparison must not accept it at any of the four bands.
    base = values[0]
    candidate = base
    for bit in range(4):
        candidate ^= 1 << bit
    assert index.match(candidate) is None


def test_lr_schedule():
    config = common.load_config(
        ROOT / "experiments/configs/T0095/config-I0.json")
    total = 100_000
    values = [common.lr_factor(index, total, config)
              for index in range(0, total, 37)]
    assert abs(values[0] - 1 / 2000) < 1e-12
    assert abs(common.lr_factor(1999, total, config) - 1.0) < 1e-12
    assert abs(common.lr_factor(total - 1, total, config) - 0.1) < 1e-9
    post = [common.lr_factor(index, total, config) for index in range(2000, total)]
    assert all(b <= a + 1e-12 for a, b in zip(post, post[1:]))


def test_model_identity():
    config = common.load_config(
        ROOT / "experiments/configs/T0095/config-I0.json")
    common.seed_all(common.SEED)
    model, family, _ = common.build_model(config, "cpu")
    assert family == "splot"
    assert common.count_parameters(model) == 36_763_620
    digest = common.parameter_digest(model)
    assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    del model
    common.seed_all(common.SEED)
    model_again, _, _ = common.build_model(config, "cpu")
    assert common.parameter_digest(model_again) == digest
    del model_again


def main():
    test_identity()
    test_near_index_exact_for_threshold()
    test_lr_schedule()
    test_model_identity()
    print("test_t0095_corpus: 4 groups passed")


if __name__ == "__main__":
    main()
