#!/usr/bin/env python3
"""Verify T0090/004 evidence and index entry remain byte-identical."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

PRESERVED = "a7afaed4fae4647be1c17271ace325b918409316"
PATH = "experiments/results/T0090/attempt-004"
INDEX = "experiments/results/INDEX.md"


def _git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    current_tree = _git("rev-parse", f"HEAD:{PATH}")
    preserved_tree = _git("rev-parse", f"{PRESERVED}:{PATH}")
    current_index = _git("show", f"HEAD:{INDEX}")
    preserved_index = _git("show", f"{PRESERVED}:{INDEX}")
    row = next((line for line in current_index.splitlines()
                if line.startswith("| T0090 | 004 |")), None)
    preserved_row = next((line for line in preserved_index.splitlines()
                          if line.startswith("| T0090 | 004 |")), None)
    checks = {
        "directory_tree_identical": current_tree == preserved_tree,
        "index_entry_identical": row is not None and row == preserved_row,
        "preserved_tree": current_tree == preserved_tree,
    }
    result = {
        "schema": "splot-T0090-preservation-v1",
        "attempt": 5,
        "preserved_head": PRESERVED,
        "current_tree": current_tree,
        "preserved_tree": preserved_tree,
        "index_entry": row,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"checks": checks, "tree": current_tree}, indent=2))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
