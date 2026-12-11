#!/usr/bin/env python3
"""Write the T0096 source/config pin manifest used before CPU/MPS runs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_FILES = (
    "configs/experiments/splot-nano-v16384-fp32-chunk64.json",
    "configs/experiments/splot-smoke-synthetic-fp32-chunk64.json",
    "src/splot/dense.py",
    "src/splot/gdn.py",
    "src/splot/long_context.py",
    "src/splot/moe.py",
    "src/splot/retention.py",
    "src/splot/sparse.py",
    "tools/t0093_fidelity.py",
    "tools/t0093_policy.py",
    "tools/t0093_progress.py",
    "tools/t0093_supervisor.py",
    "tools/t0094_policy.py",
    "tools/t0094_retained_oracle.py",
    "tools/t0094_traces.py",
    "tools/t0096_checkpoint.py",
    "tools/t0096_learned.py",
    "tools/t0096_model_probe.py",
    "tools/t0096_oracle.py",
    "tools/t0096_pin.py",
    "tools/t0096_policy.py",
    "tools/t0096_preregister.py",
    "tools/t0096_study.py",
    "tools/t0096_traces.py",
    "tools/test_t0096_checkpoint.py",
    "tools/test_t0096_learned.py",
    "tools/test_t0096_policy.py",
    "tools/test_t0096_study.py",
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
        "schema": "splot-T0096-pin-manifest-v1",
        "scope": "checkpoint harness, precision retention, traces, tests",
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
