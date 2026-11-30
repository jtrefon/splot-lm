"""T0053 transitive family components, prospective split and canonical handover.

The T0051 split used a single ``group_id``.  This module derives every declared
family key (author, work, edition, DGT document/parallel chunk, repository
subtree, cross-source OpenStax translation alias, cross-source author alias),
builds connected components with a union-find and splits *components* rather
than individual groups.  No component can appear in more than one split.

The split is deterministic and stratified by dominant domain.  It is allowed to
deviate from an exact 80/10/10 byte ratio to satisfy independent validation and
sealed-test coverage; the actual ratio and every domain/language/split/group
count are reported.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from . import provenance as prov

SPLIT_SALT = "splot-t0053-split-v1"
SELECT_SALT = "splot-t0053-select-v1"
MIN_HELD_BYTES = 100_000
MIN_TRAIN_TOKENS_ESTIMATE = 10_000_000
TARGET_PL_SHARE = 0.54
PL_SHARE_BAND = (0.35, 0.65)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def slug(value: str) -> str:
    value = value.casefold().replace("ł", "l").replace("Ł", "l")
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    return value or "unknown"


def priority(component_id: str, salt: str) -> str:
    return sha256_text(f"{salt}|{component_id}")


# --------------------------------------------------------------------------- #
# Family key derivation
# --------------------------------------------------------------------------- #
GROUP_AUTHORS = {
    "python-software-foundation", "openstax", "openstax-polska",
    "european-commission", "sejm-rp", "nasa",
    "united-states-geological-survey", "institute-of-education-sciences",
    "tldr-pages-contributors",
}


def derive_family_keys(item: dict) -> tuple[str, ...]:
    """Return all T0053 family keys for one T0051 SourceItem record."""
    source = item["source_id"]
    group = item["group_id"]
    keys: list[str] = [] if source == "cpython-docs" else [group]

    def add(value: str) -> None:
        if value and value not in keys:
            keys.append(value)

    if source == "wolne-lektury":
        author_slug = group.rsplit(":", 1)[-1]
        for key in item.get("family_keys", []):
            if key.startswith("wl:work:"):
                title = key[len("wl:work:"):]
                add(f"wl:work:{author_slug}:{slug(title)}")
        add(f"author:{author_slug}")
    elif source == "dgt-tm":
        for key in item.get("family_keys", []):
            if key.startswith("dgt:"):
                add(key)
    elif source == "tldr":
        # Translation/template family by command.  A repo-wide key would put
        # every command in one component and prevent a systems holdout.
        add(f"tldr:{slug(item['record_id'].split('/')[-1].rsplit('.', 1)[0])}")
    elif source == "cpython-docs":
        record = item["record_id"]
        marker = "/Doc/"
        subtree = "other"
        if marker in record:
            tail = record.split(marker, 1)[1]
            parts = [part for part in tail.split("/") if part]
            directories = parts[:-1] if len(parts) >= 2 else parts
            subtree = "/".join(directories[:2]) if directories else "other"
        add(f"repo:cpython:{slug(subtree)}")
    elif source == "openstax-pl":
        if "fizyka" in group.casefold():
            add("openstax-work:physics")
    elif source == "openstax-us":
        if "physics" in group.casefold():
            add("openstax-work:physics")
        elif "statistics" in group.casefold():
            add("openstax-work:statistics")
    elif source in ("arxiv-cc", "plos"):
        for key in item.get("family_keys", []):
            if key.startswith("author:"):
                add(key)
    # Cross-source author alias, excluding institutional authors.
    author = item.get("author") or ""
    author_slug = slug(author)
    if author and author_slug not in GROUP_AUTHORS and len(author.split()) >= 2:
        add(f"author:{author_slug}")
    return tuple(keys)


# --------------------------------------------------------------------------- #
# Union-find components
# --------------------------------------------------------------------------- #
class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            self.parent[value], value = root, self.parent[value]
        return root

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            if a > b:
                a, b = b, a
            self.parent[b] = a


@dataclass
class Component:
    component_id: str
    items: list[dict] = field(default_factory=list)
    keys: set[str] = field(default_factory=set)
    bytes: int = 0
    languages: Counter = field(default_factory=Counter)
    domains: Counter = field(default_factory=Counter)
    sources: Counter = field(default_factory=Counter)
    split: str = ""

    @property
    def dominant_domain(self) -> str:
        return self.domains.most_common(1)[0][0] if self.domains else "unknown"

    @property
    def language_set(self) -> set[str]:
        return set(self.languages)

    def add(self, item: dict) -> None:
        self.items.append(item)
        self.bytes += len(item["text"].encode("utf-8"))
        self.languages[item["language"]] += 1
        self.domains[item["domain"]] += 1
        self.sources[item["source_id"]] += 1

    def to_public(self) -> dict:
        return {
            "component_id": self.component_id,
            "split": self.split,
            "documents": len(self.items),
            "bytes": self.bytes,
            "languages": dict(sorted(self.languages.items())),
            "domains": dict(sorted(self.domains.items())),
            "sources": dict(sorted(self.sources.items())),
            "family_keys": sorted(self.keys),
            "sample_record_ids": [item["record_id"] for item in self.items[:5]],
            "sample_groups": sorted({item["group_id"] for item in self.items})[:5],
        }


def build_components(items: Iterable[dict]) -> list[Component]:
    uf = UnionFind()
    prepared = []
    for item in items:
        keys = derive_family_keys(item)
        if not keys:
            keys = (item["group_id"],)
        for key in keys[1:]:
            uf.union(keys[0], key)
        prepared.append((item, keys))
    grouped: dict[str, Component] = {}
    for item, keys in prepared:
        root = uf.find(keys[0])
        component_id = "comp:" + sha256_text(root)[:16]
        component = grouped.setdefault(component_id, Component(component_id=component_id))
        component.add(item)
        component.keys.update(keys)
    return sorted(grouped.values(), key=lambda value: value.component_id)


# --------------------------------------------------------------------------- #
# Component-level selection
# --------------------------------------------------------------------------- #
def select_components(components: list[Component], *,
                      target_pl_share: float = TARGET_PL_SHARE) -> tuple[list[Component], dict]:
    """Select whole components to keep PL near the target share.

    All English components are retained.  Non-WL Polish components are retained
    because they carry missing domains.  WL author components are added in a
    deterministic hash order until the PL budget is reached; a component that
    would overshoot the upper band is skipped rather than truncated.
    """
    english = sum(len(item["text"].encode()) for component in components
                  for item in component.items if item["language"] == "en")
    target_pl = int(english * target_pl_share / (1.0 - target_pl_share))
    upper_pl = int(english * PL_SHARE_BAND[1] / (1.0 - PL_SHARE_BAND[1]))
    selected: list[Component] = []
    pl_bytes = 0
    wl: list[Component] = []
    for component in components:
        is_wl = set(component.sources) == {"wolne-lektury"}
        if is_wl:
            wl.append(component)
            continue
        selected.append(component)
        pl_bytes += sum(len(item["text"].encode()) for item in component.items
                        if item["language"] == "pl")
    wl.sort(key=lambda value: priority(value.component_id, SELECT_SALT))
    skipped = []
    for component in wl:
        if not component.languages.get("pl", 0):
            selected.append(component)
            continue
        component_pl = sum(len(item["text"].encode()) for item in component.items
                           if item["language"] == "pl")
        if pl_bytes >= target_pl:
            skipped.append(component)
            continue
        if pl_bytes + component_pl > upper_pl and pl_bytes > 0:
            skipped.append(component)
            continue
        selected.append(component)
        pl_bytes += component_pl
    selected.sort(key=lambda value: value.component_id)
    if not any(set(c.sources) == {"wolne-lektury"} for c in selected):
        # Never drop literature entirely; add the smallest WL component.
        smallest = min(wl, key=lambda value: value.bytes) if wl else None
        if smallest is not None:
            selected.append(smallest)
            skipped = [c for c in skipped if c.component_id != smallest.component_id]
            selected.sort(key=lambda value: value.component_id)
    report = {
        "english_bytes": english,
        "target_pl_bytes": target_pl,
        "upper_pl_bytes": upper_pl,
        "selected_pl_bytes": sum(len(item["text"].encode()) for c in selected
                                 for item in c.items if item["language"] == "pl"),
        "selected_en_bytes": sum(len(item["text"].encode()) for c in selected
                                 for item in c.items if item["language"] == "en"),
        "selected_components": len(selected),
        "skipped_wl_components": len(skipped),
        "skipped_wl_bytes": sum(c.bytes for c in skipped),
        "skipped_wl_ids": [c.component_id for c in skipped],
        "policy": ("all EN + all non-WL PL; WL author components in hash order "
                   "until the PL target; no truncation of a component"),
    }
    return selected, report


# --------------------------------------------------------------------------- #
# Stratified split
# --------------------------------------------------------------------------- #
def _assign_domain(components: list[Component]) -> dict[str, str]:
    """Reserve the smallest validation/test components, then fill byte quotas.

    Reserving before quota filling prevents a large collected-works author,
    merged edition or repository subtree from becoming the first test
    component.  Components above 35% of their dominant domain stay in train
    unless they are the only available independent group.
    """
    by_domain: dict[str, list[Component]] = defaultdict(list)
    for component in components:
        by_domain[component.dominant_domain].append(component)
    assignment: dict[str, str] = {}
    for domain, group in by_domain.items():
        ordered = sorted(group, key=lambda value: (value.bytes,
                                                    priority(value.component_id, SPLIT_SALT)))
        total = sum(value.bytes for value in ordered)
        if len(ordered) == 1:
            assignment[ordered[0].component_id] = "train"
            continue
        large_cutoff = total * 0.35
        assignment[ordered[0].component_id] = "validation"
        used_val = ordered[0].bytes
        if len(ordered) >= 3:
            assignment[ordered[1].component_id] = "test"
            used_test = ordered[1].bytes
            rest = ordered[2:]
        else:
            used_test = 0
            rest = ordered[1:]
        # Optional second independent validation group only when it is small.
        if len(ordered) >= 4 and ordered[2].bytes <= max(2 * MIN_HELD_BYTES, total * 0.20):
            assignment[ordered[2].component_id] = "validation"
            used_val += ordered[2].bytes
            rest = ordered[3:]
        val_quota = max(MIN_HELD_BYTES, int(total * 0.10))
        test_quota = max(MIN_HELD_BYTES, int(total * 0.10))
        tolerance = lambda quota: max(100_000, quota // 2)
        for component in sorted(rest, key=lambda value: (value.bytes,
                                                          priority(value.component_id, SPLIT_SALT))):
            val_remaining = val_quota - used_val
            test_remaining = test_quota - used_test
            if component.bytes > large_cutoff:
                assignment[component.component_id] = "train"
            elif val_remaining > 0 and component.bytes <= val_remaining + tolerance(val_quota):
                assignment[component.component_id] = "validation"
                used_val += component.bytes
            elif test_remaining > 0 and component.bytes <= test_remaining + tolerance(test_quota):
                assignment[component.component_id] = "test"
                used_test += component.bytes
            else:
                assignment[component.component_id] = "train"
    return assignment

def _split_bytes(components: list[Component], assignment: dict[str, str]) -> dict:
    result = {split: {"pl": 0, "en": 0, "bytes": 0, "documents": 0}
              for split in ("train", "validation", "test")}
    for component in components:
        split = assignment[component.component_id]
        for item in component.items:
            result[split]["bytes"] += len(item["text"].encode())
            result[split][item["language"]] = result[split].get(item["language"], 0) + len(item["text"].encode())
            result[split]["documents"] += 1
    return result


def _repair_held(components: list[Component], assignment: dict[str, str]) -> dict:
    """Move deterministic train components into validation/test if short."""
    moves = []
    for split in ("validation", "test"):
        for language in ("pl", "en"):
            current = sum(len(item["text"].encode()) for c in components
                          if assignment[c.component_id] == split
                          for item in c.items if item["language"] == language)
            if current >= MIN_HELD_BYTES:
                continue
            need = MIN_HELD_BYTES - current
            candidates = [c for c in components
                          if assignment[c.component_id] == "train"
                          and c.languages.get(language, 0)]
            candidates.sort(key=lambda c: (abs(c.bytes - need), priority(c.component_id, SPLIT_SALT)))
            for component in candidates:
                if need <= 0:
                    break
                # Keep at least 70% in train after the repair.
                train_bytes = sum(c.bytes for c in components if assignment[c.component_id] == "train")
                total = sum(c.bytes for c in components)
                if train_bytes - component.bytes < 0.70 * total:
                    break
                assignment[component.component_id] = split
                added = sum(len(item["text"].encode()) for item in component.items
                            if item["language"] == language)
                need -= added
                moves.append({"component_id": component.component_id, "to": split,
                              "language": language, "bytes": component.bytes})
    return {"moves": moves, "split_bytes": _split_bytes(components, assignment)}



def _repair_domain_coverage(components: list[Component], assignment: dict[str, str]) -> list[dict]:
    """Move the smallest train component to cover missing test domains and a
    second validation group where feasible, without exceeding held budgets."""
    total = sum(c.bytes for c in components)
    train_bytes = lambda: sum(c.bytes for c in components if assignment[c.component_id] == "train")
    split_bytes = lambda split: sum(c.bytes for c in components if assignment[c.component_id] == split)
    domains = sorted({c.dominant_domain for c in components})
    moves = []

    def candidates(domain: str):
        return sorted((c for c in components
                       if c.dominant_domain == domain and assignment[c.component_id] == "train"
                       and c.bytes <= 1_000_000),
                      key=lambda c: (c.bytes, priority(c.component_id, SPLIT_SALT)))

    test_domains = {c.dominant_domain for c in components if assignment[c.component_id] == "test"}
    for domain in domains:
        if domain in test_domains:
            continue
        for component in candidates(domain):
            if split_bytes("test") + component.bytes > 0.15 * total:
                break
            if train_bytes() - component.bytes < 0.70 * total:
                break
            assignment[component.component_id] = "test"
            moves.append({"component_id": component.component_id, "to": "test",
                          "reason": "missing_test_domain", "domain": domain,
                          "bytes": component.bytes})
            test_domains.add(domain)
            break

    val_groups = defaultdict(set)
    for component in components:
        if assignment[component.component_id] == "validation":
            val_groups[component.dominant_domain].add(component.component_id)
    for domain in domains:
        if len(val_groups[domain]) >= 2:
            continue
        for component in candidates(domain):
            if split_bytes("validation") + component.bytes > 0.14 * total:
                break
            if train_bytes() - component.bytes < 0.70 * total:
                break
            assignment[component.component_id] = "validation"
            val_groups[domain].add(component.component_id)
            moves.append({"component_id": component.component_id, "to": "validation",
                          "reason": "second_validation_group", "domain": domain,
                          "bytes": component.bytes})
            break
    return moves

def stratified_split(components: list[Component]) -> tuple[dict[str, str], dict]:
    assignment = _assign_domain(components)
    coverage_moves = _repair_domain_coverage(components, assignment)
    repair = _repair_held(components, assignment)
    repair["coverage_moves"] = coverage_moves
    split_bytes = _split_bytes(components, assignment)
    domains = defaultdict(lambda: {"validation": set(), "test": set(), "train": set()})
    for component in components:
        domains[component.dominant_domain][assignment[component.component_id]].add(component.component_id)
    report = {
        "split_bytes": split_bytes,
        "domain_components": {domain: {split: len(ids) for split, ids in values.items()}
                              for domain, values in sorted(domains.items())},
        "repair": repair,
        "component_count": len(components),
        "components_per_split": dict(Counter(assignment.values())),
        "policy": ("dominant-domain stratified component assignment; 10% quotas "
                   "for large domains, one validation and one test component for "
                   "mid-sized domains; deterministic repair for held bytes"),
    }
    return assignment, report


# --------------------------------------------------------------------------- #
# Admission, dedup, build
# --------------------------------------------------------------------------- #
def load_items(paths: Iterable[Path]) -> Iterator[dict]:
    for path in sorted(paths):
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def admit_and_dedup(items: Iterable[dict], dedup_path: Path) -> tuple[list[dict], dict]:
    dedup = prov.DiskDedup(dedup_path)
    admitted, stats = [], {"seen": 0, "admitted": 0, "rejected": 0,
                           "exact": 0, "normalized": 0, "near": 0,
                           "reject_reasons": Counter()}
    try:
        for raw in items:
            stats["seen"] += 1
            try:
                value = prov.SourceItem.from_json(json.dumps(raw, ensure_ascii=False))
            except Exception as exc:
                stats["rejected"] += 1
                stats["reject_reasons"][f"parse:{type(exc).__name__}"] += 1
                continue
            text, _ = prov.redact(prov.clean_text(value.text))
            value = prov.SourceItem(**{**value.__dict__, "text": text})
            reasons = prov.validate_item(value)
            if reasons:
                stats["rejected"] += 1
                for reason in reasons:
                    stats["reject_reasons"][reason["code"]] += 1
                continue
            result = dedup.check_and_add(value.doc_id, text)
            if result["status"] != "admitted":
                stats[result["status"]] += 1
                stats["rejected"] += 1
                continue
            raw = dict(raw)
            raw["text"] = text
            raw["doc_id"] = value.doc_id
            raw["family_keys"] = list(derive_family_keys(raw))
            admitted.append(raw)
            stats["admitted"] += 1
    finally:
        dedup.close()
    stats["reject_reasons"] = dict(stats["reject_reasons"])
    return admitted, stats


def build(items: Iterable[dict], out_dir: Path | str, *,
          dedup_path: Path | str) -> dict:
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"attempt output already exists: {out_dir}")
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        raise FileExistsError(f"temporary output already exists: {tmp}")
    tmp.mkdir(parents=True)
    admitted, dedup_stats = admit_and_dedup(items, Path(dedup_path))
    components = build_components(admitted)
    selected, selection = select_components(components)
    assignment, split_report = stratified_split(selected)
    selected_ids = {component.component_id for component in selected}
    by_doc = {}
    for component in selected:
        component.split = assignment[component.component_id]
        for item in component.items:
            by_doc[item["doc_id"]] = (component, item)
    records = []
    for component in selected:
        for item in component.items:
            records.append((component, item))
    records.sort(key=lambda pair: pair[1]["doc_id"])
    with (tmp / "reservoir.jsonl").open("w", encoding="utf-8") as handle:
        for component, item in records:
            value = prov.SourceItem.from_json(json.dumps(item, ensure_ascii=False))
            record = value.to_record(split=component.split)
            record["component_id"] = component.component_id
            record["provenance"]["component_id"] = component.component_id
            record["provenance"]["family_keys"] = sorted(component.keys)
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    public_components = [component.to_public() for component in selected]
    coverage = coverage_from_records((component, item) for component, item in records)
    summary = {
        "schema": "splot-T0053-build-v1",
        "dedup": dedup_stats,
        "selection": selection,
        "split": split_report,
        "components": public_components,
        "coverage": coverage,
        "selected_components": len(selected),
        "admitted_documents": len(admitted),
        "selected_documents": len(records),
        "skipped_components": len(components) - len(selected),
        "selected_component_ids": sorted(selected_ids),
    }
    (tmp / "build-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    (tmp / "coverage.json").write_text(
        json.dumps(coverage, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    (tmp / "components.json").write_text(
        json.dumps(public_components, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, out_dir)
    return summary


def coverage_from_records(pairs: Iterable[tuple[Component, dict]]) -> dict:
    by_cell = defaultdict(lambda: {"documents": 0, "bytes": 0})
    by_split_language = defaultdict(lambda: {"documents": 0, "bytes": 0})
    by_split_domain = defaultdict(lambda: {"documents": 0, "bytes": 0})
    sources = defaultdict(lambda: {"documents": 0, "bytes": 0})
    domains = defaultdict(lambda: {"documents": 0, "bytes": 0})
    groups = defaultdict(set)
    validation_groups = defaultdict(set)
    test_groups = defaultdict(set)
    languages = defaultdict(lambda: {"documents": 0, "bytes": 0})
    total = 0
    for component, item in pairs:
        size = len(item["text"].encode("utf-8"))
        split, language, domain = component.split, item["language"], item["domain"]
        key = f"{language}|{domain}|{split}"
        by_cell[key]["documents"] += 1
        by_cell[key]["bytes"] += size
        by_split_language[f"{split}|{language}"]["documents"] += 1
        by_split_language[f"{split}|{language}"]["bytes"] += size
        by_split_domain[f"{split}|{domain}"]["documents"] += 1
        by_split_domain[f"{split}|{domain}"]["bytes"] += size
        sources[item["source_id"]]["documents"] += 1
        sources[item["source_id"]]["bytes"] += size
        domains[domain]["documents"] += 1
        domains[domain]["bytes"] += size
        groups[domain].add(component.component_id)
        if split == "validation":
            validation_groups[domain].add(component.component_id)
        elif split == "test":
            test_groups[domain].add(component.component_id)
        languages[language]["documents"] += 1
        languages[language]["bytes"] += size
        total += size
    split_lang = {split: {language: by_split_language[f"{split}|{language}"]
                          for language in ("pl", "en", "code", "mixed")}
                  for split in ("train", "validation", "test")}
    train_natural = split_lang["train"]["pl"]["bytes"] + split_lang["train"]["en"]["bytes"]
    held = {split: {"pl": split_lang[split]["pl"]["bytes"],
                    "en": split_lang[split]["en"]["bytes"]}
            for split in ("validation", "test")}
    missing = [f"{language}:{domain}" for language in ("pl", "en")
               for domain in sorted(domains)
               if by_cell.get(f"{language}|{domain}|train", {}).get("documents", 0) == 0
               and by_cell.get(f"{language}|{domain}|validation", {}).get("documents", 0) == 0
               and by_cell.get(f"{language}|{domain}|test", {}).get("documents", 0) == 0]
    return {
        "schema": "splot-T0053-coverage-v1",
        "documents": sum(value["documents"] for value in languages.values()),
        "bytes": total,
        "languages": dict(sorted(languages.items())),
        "split_language": split_lang,
        "train_natural_language_bytes": train_natural,
        "train_pl_share": (split_lang["train"]["pl"]["bytes"] / train_natural) if train_natural else None,
        "validation_only": held["validation"],
        "test_only": held["test"],
        "by_language_domain_split": dict(sorted(by_cell.items())),
        "by_split_language": dict(sorted(by_split_language.items())),
        "by_split_domain": dict(sorted(by_split_domain.items())),
        "sources": dict(sorted(sources.items())),
        "domains": dict(sorted(domains.items())),
        "domain_count": len(domains),
        "group_count_by_domain": {domain: len(ids) for domain, ids in sorted(groups.items())},
        "validation_groups_by_domain": {domain: len(ids) for domain, ids in sorted(validation_groups.items())},
        "test_groups_by_domain": {domain: len(ids) for domain, ids in sorted(test_groups.items())},
        "domains_with_validation": sum(1 for value in validation_groups.values() if value),
        "domains_with_validation_and_test": sum(1 for domain in domains
                                                if validation_groups[domain] and test_groups[domain]),
        "domains_with_two_validation_groups": sum(1 for value in validation_groups.values() if len(value) >= 2),
        "missing_language_domains": missing,
        "top_source": _top_source(sources, total),
    }


def _top_source(sources: dict, total: int) -> dict:
    if not sources:
        return {"source_id": None, "bytes": 0, "share": None}
    source, value = max(sources.items(), key=lambda pair: pair[1]["bytes"])
    return {"source_id": source, "bytes": value["bytes"],
            "share": value["bytes"] / total if total else None}


def coverage_gate(coverage: dict, *, min_train_tokens_estimate: int = MIN_TRAIN_TOKENS_ESTIMATE,
                  bytes_per_token: float = 3.9,
                  component_disjointness: bool = False) -> dict:
    checks = {
        "validation_pl": coverage["validation_only"]["pl"] >= MIN_HELD_BYTES,
        "validation_en": coverage["validation_only"]["en"] >= MIN_HELD_BYTES,
        "test_pl": coverage["test_only"]["pl"] >= MIN_HELD_BYTES,
        "test_en": coverage["test_only"]["en"] >= MIN_HELD_BYTES,
        "validation_domains": coverage["domains_with_validation"] >= 8,
        "train_tokens_estimate": coverage["train_natural_language_bytes"] / bytes_per_token >= min_train_tokens_estimate,
        "train_pl_share": coverage["train_pl_share"] is not None
                          and PL_SHARE_BAND[0] <= coverage["train_pl_share"] <= PL_SHARE_BAND[1],
        "component_disjointness": component_disjointness,
    }
    return {"status": "passed" if all(checks.values()) else "blocked",
            "checks": checks,
            "train_tokens_estimate": int(coverage["train_natural_language_bytes"] / bytes_per_token),
            "validation_only": coverage["validation_only"],
            "test_only": coverage["test_only"],
            "domains_with_validation": coverage["domains_with_validation"],
            "domains_with_two_validation_groups": coverage["domains_with_two_validation_groups"],
            "train_pl_share": coverage["train_pl_share"]}
