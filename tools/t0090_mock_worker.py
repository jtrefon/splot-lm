#!/usr/bin/env python3
"""Lightweight T0090 supervisor fault-injection worker (stdlib only)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _write(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n")
    os.replace(temporary, target)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", required=True)
    args = parser.parse_args()
    contract = json.loads(Path(args.contract).read_text())
    progress = Path(contract["progress_path"])
    result = Path(contract["result_path"])
    mode = contract.get("mode", "sleep")
    sleep = float(contract.get("sleep", 5))
    child = None
    buffer = None
    try:
        if mode == "spawn":
            child = subprocess.Popen([sys.executable, "-c",
                                      "import time; time.sleep(60)"])
        if mode == "rss":
            buffer = bytearray(int(contract.get("mb", 64)) * 1024 * 1024)
            for index in range(len(buffer)):
                buffer[index] = 1
        if not contract.get("no_heartbeat", False):
            _write(progress, {"stage": "running",
                              "updated_monotonic": time.monotonic()})
        time.sleep(sleep)
        _write(result, {"status": "completed", "mode": mode,
                        "child_pid": child.pid if child else None,
                        "buffer_bytes": len(buffer) if buffer else 0})
        return 0
    finally:
        if child is not None and child.poll() is None:
            child.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
