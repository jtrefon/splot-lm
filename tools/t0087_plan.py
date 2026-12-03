"""T0087 attempt-003 prospective fixed balanced 100M schedule.

Builds a deterministic, group-level 100M-token training schedule from the
independently admitted stream.  The policy is fixed before any result: PL 40% /
EN 60%, domain table below, proportional group allocation with largest
remainder and deterministic redistribution.  No training is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DOMAIN_TARGET = {
    "life_science": 0.28,
    "literature": 0.20,
    "social_science": 0.14,
    "history": 0.10,
    "physical_science": 0.08,
    "math": 0.06,
    "education": 0.05,
    "geography": 0.03,
    "systems": 0.03,
    "engineering": 0.01,
    "general": 0.02,
}
LANGUAGE_TARGET = {"pl": 0.40, "en": 0.60}
TARGET = 100_000_000


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    manifest = load(args.stream / "manifest.json")
    if sha((args.stream / "manifest.json").read_bytes()) != args.manifest_sha256:
        raise SystemExit("manifest hash mismatch")
    groups = {row["group_id"]: row for row in manifest["groups"]
              if row["split"] == "train"}
    # Aggregate group domain/language from the document pages.
    group_cells = defaultdict(Counter)
    for page in manifest["document_pages"]:
        if page["split"] != "train":
            continue
        raw = (args.stream / page["path"]).read_bytes()
        if sha(raw) != page["sha256"]:
            raise SystemExit("document page hash mismatch")
        for line in raw.splitlines():
            row = json.loads(line)
            if row["group_id"] not in groups:
                continue
            group_cells[row["group_id"]][(row["domain"], row["language"])] += \
                row["token_count"]
    # Available tokens per (domain, language) cell.
    available = Counter()
    cell_groups = defaultdict(list)
    for group_id, row in groups.items():
        cells = group_cells.get(group_id)
        if not cells:
            continue
        cell, tokens = max(cells.items(), key=lambda item: item[1])
        domain, language = cell
        if language not in LANGUAGE_TARGET:
            language = "en"
        if domain not in DOMAIN_TARGET:
            domain = "general"
        available[(domain, language)] += tokens
        cell_groups[(domain, language)].append((group_id, row, tokens))
    raw_target = {}
    for domain, domain_share in DOMAIN_TARGET.items():
        for language, language_share in LANGUAGE_TARGET.items():
            raw_target[(domain, language)] = (TARGET * domain_share
                                              * language_share)
    target = Counter({cell: int(value) for cell, value in raw_target.items()})
    remainder = TARGET - sum(target.values())
    for cell in sorted(raw_target,
                       key=lambda value: (-(raw_target[value] - int(raw_target[value])),
                                          value))[:remainder]:
        target[cell] += 1
    # Fixed redistribution order: PL domains first (to protect the PL gate),
    # then EN domains, each in the declared table order.
    order = []
    for language in ("pl", "en"):
        for domain in DOMAIN_TARGET:
            order.append((domain, language))
    allocated = Counter()
    remaining = Counter()
    for cell in order:
        desired = target[cell]
        take = min(desired, available[cell])
        allocated[cell] = take
        remaining[cell] = desired - take
    deficit = sum(remaining.values())
    surplus_cells = [cell for cell in order if available[cell] > allocated[cell]]
    while deficit > 0 and surplus_cells:
        progressed = False
        for cell in surplus_cells:
            spare = available[cell] - allocated[cell]
            if spare <= 0:
                continue
            add = min(spare, deficit)
            allocated[cell] += add
            deficit -= add
            progressed = True
            if deficit == 0:
                break
        if not progressed:
            break
    # Proportional group allocation with largest remainder.
    plan_groups = []
    for cell in order:
        quota = allocated[cell]
        candidates = sorted(cell_groups.get(cell, []),
                            key=lambda item: (item[1]["source_id"], item[0]))
        total = sum(item[2] for item in candidates)
        if quota <= 0 or total <= 0:
            continue
        if quota >= total:
            for group_id, row, tokens in candidates:
                plan_groups.append({
                    "group_id": group_id, "source_id": row["source_id"],
                    "domain": cell[0], "language": cell[1],
                    "available_tokens": tokens, "quota_tokens": tokens,
                })
            continue
        exact = []
        used = 0
        for group_id, row, tokens in candidates:
            raw_quota = quota * tokens / total
            base = min(tokens, int(raw_quota))
            exact.append([group_id, row, tokens, base, raw_quota - base])
            used += base
        remainder = quota - used
        for item in sorted(exact, key=lambda value: (-value[4], value[0])):
            if remainder <= 0:
                break
            if item[3] < item[2]:
                item[3] += 1
                remainder -= 1
        for group_id, row, tokens, group_quota, _ in exact:
            if group_quota:
                plan_groups.append({
                    "group_id": group_id, "source_id": row["source_id"],
                    "domain": cell[0], "language": cell[1],
                    "available_tokens": tokens, "quota_tokens": group_quota,
                })
    total_quota = sum(row["quota_tokens"] for row in plan_groups)
    plan = {
        "schema": "splot-t0087-plan-v1",
        "target_tokens": TARGET,
        "allocated_tokens": total_quota,
        "shortfall": max(0, TARGET - total_quota),
        "domain_target": DOMAIN_TARGET,
        "language_target": LANGUAGE_TARGET,
        "allocated_by_cell": {f"{domain}:{language}": value
                              for (domain, language), value in sorted(allocated.items())
                              if value},
        "available_by_cell": {f"{domain}:{language}": value
                              for (domain, language), value in sorted(available.items())
                              if value},
        "groups": sorted(plan_groups,
                         key=lambda row: (row["domain"], row["language"],
                                          row["source_id"], row["group_id"])),
        "selection_rule": ("Within each group take contiguous packed segments in "
                           "block/segment order until quota_tokens; no replacement."),
        "training_performed": False,
    }
    plan_sha = sha(canonical(plan).encode("utf-8"))
    summary = {
        "schema": "splot-t0087-plan-summary-v1",
        "plan_sha256": plan_sha,
        "target_tokens": TARGET,
        "allocated_tokens": total_quota,
        "shortfall": max(0, TARGET - total_quota),
        "feasible": total_quota == TARGET,
        "groups": len(plan["groups"]),
        "domains": len(DOMAIN_TARGET),
        "languages": len(LANGUAGE_TARGET),
        "allocated_by_cell": plan["allocated_by_cell"],
        "available_by_cell": plan["available_by_cell"],
        "training_performed": False,
    }
    write(args.out / "plan.json", plan)
    write(args.out / "plan-summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if total_quota != TARGET:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
