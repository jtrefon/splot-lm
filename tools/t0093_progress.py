#!/usr/bin/env python3
"""Atomic heartbeat/progress writer for T0093 workers.

The supervisor treats a heartbeat as valid only when its sequence advances and
its actual progress value advances.  Rewriting an unchanged file therefore
cannot reset the watchdog.  Every record carries the supervisor-issued run ID
and the writer PID so a stale or foreign file is rejected.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


class ProgressError(RuntimeError):
    """Progress telemetry could not be written or is invalid."""


class ProgressWriter:
    def __init__(self, path, run_id: str):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ProgressError("run_id required")
        self.path = Path(path)
        self.run_id = run_id
        self.pid = os.getpid()
        self.sequence = 0
        self.started = time.monotonic()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, stage: str, done: int, total: int, **extra):
        if not isinstance(stage, str) or not stage.strip():
            raise ProgressError("stage required")
        if type(done) is not int or type(total) is not int or total < 0 \
                or done < 0:
            raise ProgressError("invalid progress values")
        self.sequence += 1
        payload = {
            "schema": "splot-T0093-progress-v2",
            "run_id": self.run_id,
            "pid": self.pid,
            "heartbeat_seq": self.sequence,
            "stage": stage,
            "done": done,
            "total": total,
            "elapsed_s": time.monotonic() - self.started,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        payload.update(extra)
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            temporary.write_text(json.dumps(
                payload, sort_keys=True, allow_nan=False) + "\n")
            os.replace(temporary, self.path)
        except Exception as exc:  # fail closed: supervisor must see staleness
            raise ProgressError(f"progress write failed: {exc}") from exc
        return payload
