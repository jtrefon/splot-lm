#!/usr/bin/env python3
"""Write the T0093 source/config pin manifest used by the supervisor.

The manifest is generated from the exact working tree that will run, hashed
with SHA-256, and passed to ``t0093_supervisor.py --pin-manifest``.  The
supervisor refuses to launch if any pinned byte changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_FILES = (
    "configs/experiments/splot-nano-v16384-fp32-chunk64.json",
    "src/splot/dense.py",
    "src/splot/gdn.py",
    "src/splot/long_context.py",
    "src/splot/moe.py",
    "src/splot/sparse.py",
    "tools/t0093_fidelity.py",
    "tools/t0093_frontier.py",
    "tools/t0093_footprint.py",
    "tools/t0093_full_prefix_oracle.py",
    "tools/t0093_low_footprint.py",
    "tools/t0093_oracle.py",
    "tools/t0093_policy.py",
    "tools/t0093_precision.py",
    "tools/t0093_progress.py",
    "tools/t0093_stored_oracle.py",
    "tools/t0093_study.py",
    "tools/t0093_supervisor.py",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--files", nargs="*", default=None)
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    files = list(args.files) if args.files else list(DEFAULT_FILES)
    manifest = {
        "schema": "splot-T0093-pin-manifest-v4",
        "scope": "worker runtime source/config, tools and independent oracle",
        "files": {},
    }
    for name in files:
        path = root / name
        if not path.is_file():
            raise SystemExit(f"missing pinned file: {name}")
        manifest["files"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(args.out).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
