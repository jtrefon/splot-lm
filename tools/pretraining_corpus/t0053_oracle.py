"""T0053 seeded adversarial and independent near-duplicate oracle."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

from . import provenance as prov

SEED = 20261130


def _variants(text: str) -> dict[str, str]:
    words = text.split()
    if len(words) < 60:
        words = (text + " " + text).split()
    rng = random.Random(SEED)
    deleted = words[:]
    for index in sorted(rng.sample(range(len(deleted)), max(1, len(deleted) // 10)),
                        reverse=True):
        del deleted[index]
    inserted = words[:]
    for _ in range(max(1, len(inserted) // 20)):
        inserted.insert(rng.randrange(len(inserted) + 1), rng.choice(words))
    replaced = words[:]
    for index in rng.sample(range(len(replaced)), max(1, len(replaced) // 20)):
        replaced[index] = "zamienione"
    sentences = [part.strip() for part in text.split(".") if part.strip()]
    appended = text + " Dodatkowe zdanie podsumowuje wynik bez zmiany treści."
    one_deleted = " ".join(sentences[:-1]) + "." if len(sentences) > 2 else text
    replaced_one = words[:]
    for index in rng.sample(range(len(replaced_one)), max(1, len(replaced_one) // 200)):
        replaced_one[index] = "zamienione"
    return {
        "exact": text,
        "whitespace_case": "  " + text.upper().replace(" ", "   ") + "  ",
        "append_sentence": appended,
        "delete_one_sentence": one_deleted,
        "replace_0_5pct": " ".join(replaced_one),
        "stress_delete_10pct": " ".join(deleted),
        "stress_insert_5pct": " ".join(inserted),
        "stress_replace_5pct": " ".join(replaced),
    }


def adversarial(seed: int = SEED, documents: int = 20) -> dict:
    directory = Path(tempfile.mkdtemp(prefix="splot-t0053-oracle-"))
    dedup = prov.DiskDedup(directory / "adversarial.sqlite")
    rng = random.Random(seed)
    results = Counter()
    total = Counter()
    jaccard_scores: dict[str, float] = {}
    try:
        for index in range(documents):
            base = " ".join(
                f"Dokument {index} zdanie {sentence} opisuje zjawisko {rng.randrange(10**6)}."
                for sentence in range(140))
            dedup.check_and_add(f"base-{index}", base)
            for name, variant in _variants(base).items():
                total[name] += 1
                score = prov.jaccard(_shingles(base), _shingles(variant))
                status = dedup.check_and_add(f"{index}-{name}", variant)["status"]
                if status in ("exact", "normalized", "near"):
                    results[name] += 1
                jaccard_scores[name] = max(jaccard_scores.get(name, 0.0), score)
    finally:
        dedup.close()
    return {"seed": seed, "documents": documents,
            "variants": dict(total), "detected": dict(results),
            "max_jaccard": jaccard_scores,
            "recall": {name: (results[name] / total[name] if total[name] else None)
                       for name in total}}


def _shingles(text: str) -> set[int]:
    return prov.shingle_hashes(text)


def independent_oracle(dedup_path: Path, reservoir_path: Path, *,
                       sample_size: int = 300, seed: int = SEED) -> dict:
    connection = sqlite3.connect(dedup_path)
    rows = connection.execute("SELECT doc_id, text FROM texts ORDER BY doc_id").fetchall()
    connection.close()
    rng = random.Random(seed)
    sample = rows if len(rows) <= sample_size else rng.sample(rows, sample_size)
    sample.sort()
    shingles = {doc_id: _shingles(text) for doc_id, text in sample}
    oracle_pairs = []
    ids = [doc_id for doc_id, _ in sample]
    for left_index, left in enumerate(ids):
        for right in ids[left_index + 1:]:
            score = prov.jaccard(shingles[left], shingles[right])
            if score >= 0.80:
                oracle_pairs.append({"left": left, "right": right, "jaccard": score})
    production = sqlite3.connect(dedup_path)
    production_pairs = {
        tuple(sorted((left, right)))
        for left, right in production.execute(
            "SELECT left_id, right_id FROM near_pairs").fetchall()
    }
    production.close()
    oracle_keys = {tuple(sorted((pair["left"], pair["right"]))) for pair in oracle_pairs}
    sample_keys = {tuple(sorted((left, right)))
                   for left_index, left in enumerate(ids)
                   for right in ids[left_index + 1:]}
    missed = sorted(oracle_keys - production_pairs)
    extra = sorted((production_pairs & sample_keys) - oracle_keys)
    return {
        "seed": seed,
        "sample_documents": len(sample),
        "oracle_pairs": len(oracle_keys),
        "production_pairs_in_sample": len(production_pairs & sample_keys),
        "recall": (len(oracle_keys & production_pairs) / len(oracle_keys)
                   if oracle_keys else None),
        "missed_pairs": [{"left": left, "right": right} for left, right in missed[:10]],
        "extra_pairs": [{"left": left, "right": right} for left, right in extra[:10]],
        "method": "full exact Jaccard over 13-gram shingles on a seeded sample",
        "limitations": "sample oracle; not an exhaustive all-pairs proof",
    }


def split_collision_audit(reservoir_path: Path) -> dict:
    by_hash: dict[str, set[str]] = {}
    by_component: dict[str, set[str]] = {}
    for line in Path(reservoir_path).open(encoding="utf-8"):
        record = json.loads(line)
        by_hash.setdefault(record["content_sha256"], set()).add(record["split"])
        by_component.setdefault(record["component_id"], set()).add(record["split"])
    return {
        "content_hash_cross_split": {key: sorted(value) for key, value in by_hash.items()
                                     if len(value) > 1},
        "component_cross_split": {key: sorted(value) for key, value in by_component.items()
                                  if len(value) > 1},
        "documents": sum(1 for _ in Path(reservoir_path).open(encoding="utf-8")),
        "status": "passed" if not any(len(v) > 1 for v in by_hash.values()) and
                  not any(len(v) > 1 for v in by_component.values()) else "blocked",
    }


def known_pair_oracle(seed: int = SEED) -> dict:
    """Independent oracle on a known near-duplicate pair."""
    directory = Path(tempfile.mkdtemp(prefix="splot-t0053-known-"))
    store = prov.DiskDedup(directory / "known.sqlite")
    base = " ".join(f"Zdanie {i} opisuje znane zjawisko przyrodnicze." for i in range(200))
    near = base + " Dodatkowe zdanie podsumowuje wynik."
    store.check_and_add("base", base)
    status = store.check_and_add("near", near)["status"]
    score = prov.jaccard(_shingles(base), _shingles(near))
    pairs = store.conn.execute("SELECT COUNT(*) FROM near_pairs").fetchone()[0]
    store.close()
    return {"inserted": True, "detector_status": status,
            "jaccard": score, "production_pairs": pairs,
            "status": "passed" if status == "near" and score >= 0.8 and pairs >= 1
                      else "failed"}
