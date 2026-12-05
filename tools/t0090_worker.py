#!/usr/bin/env python3
"""T0090 attempt-005 supervised benchmark worker.

This worker is launched by t0090_supervisor in its own process group. It sets an
MPS per-process allocator fraction when the contract device is MPS, writes a
continuous heartbeat, runs the existing benchmark in-process, and records
process RSS HWM plus post-step device samples. The samples are not claimed as
true device peaks.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

GIB = 1024 ** 3


def _write(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, target)


def _rss_bytes():
    """Process-lifetime RSS high-water mark reported by ru_maxrss."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value) if sys.platform == "darwin" else int(value) * 1024


def _live_rss_bytes():
    """Current resident set size; distinct from the ru_maxrss HWM."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(os.getpid())],
                capture_output=True, text=True, timeout=1, check=True).stdout
            return int(out.strip()) * 1024
        page = os.sysconf("SC_PAGE_SIZE")
        with open("/proc/self/statm", encoding="ascii") as stream:
            return int(stream.read().split()[1]) * page
    except Exception:
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    args = parser.parse_args(argv)
    contract = json.loads(args.contract.read_text())
    required = {"task_id", "issue", "device", "cap_bytes", "benchmark_args",
                "result_path", "progress_path"}
    if not isinstance(contract, dict) or not required <= set(contract):
        raise SystemExit("invalid supervisor contract")
    if contract["device"] not in ("cpu", "mps"):
        raise SystemExit("unsupported device")
    stop = threading.Event()
    progress = Path(contract["progress_path"])
    started = time.monotonic()
    state = {"stage": "starting", "progress": 0, "rss_bytes": 0,
             "rss_hwm_bytes": 0, "rss_live_bytes": 0, "mps_current": 0,
             "mps_driver": 0, "mps_error": None,
             "mps_sample_monotonic": None}

    def heartbeat():
        while not stop.wait(1.0):
            if contract["device"] == "mps" and state["stage"] == "benchmark":
                torch_module = sys.modules.get("torch")
                if torch_module is not None:
                    try:
                        state["mps_current"] = int(
                            torch_module.mps.current_allocated_memory())
                        state["mps_driver"] = int(
                            torch_module.mps.driver_allocated_memory())
                        state["mps_error"] = None
                        state["mps_sample_monotonic"] = time.monotonic()
                    except Exception as exc:
                        state["mps_error"] = (
                            f"{type(exc).__name__}: {exc}")
                        state["mps_sample_monotonic"] = None
            state["rss_hwm_bytes"] = _rss_bytes()
            live = _live_rss_bytes()
            if live is not None:
                state["rss_live_bytes"] = live
            state["rss_bytes"] = state["rss_hwm_bytes"]
            payload = dict(state)
            payload.update({"updated_monotonic": time.monotonic(),
                            "pid": os.getpid(), "elapsed_s":
                            time.monotonic() - started})
            try:
                _write(progress, payload)
            except Exception:
                return

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    result = {"status": "failed", "device": contract["device"],
              "error": None, "benchmark_exit": None}
    try:
        import torch
        if contract["device"] == "mps":
            if not (torch.backends.mps.is_built()
                    and torch.backends.mps.is_available()):
                raise RuntimeError("MPS unavailable")
            cap = int(contract["cap_bytes"])
            recommended = int(torch.mps.recommended_max_memory())
            if cap <= 0 or cap >= recommended:
                raise RuntimeError("invalid MPS cap fraction")
            setter = getattr(torch.mps, "set_per_process_memory_fraction",
                             None)
            if setter is None:
                raise RuntimeError(
                    "MPS set_per_process_memory_fraction unsupported")
            setter(cap / recommended)
            result["mps_cap_bytes"] = cap
            result["mps_recommended_bytes"] = recommended
        state["progress"] = 1
        state["stage"] = "benchmark"
        state["rss_hwm_bytes"] = _rss_bytes()
        state["rss_bytes"] = state["rss_hwm_bytes"]
        if contract["device"] == "mps":
            state["mps_current"] = int(torch.mps.current_allocated_memory())
            state["mps_driver"] = int(torch.mps.driver_allocated_memory())
            state["mps_sample_monotonic"] = time.monotonic()
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import t0090_readiness_benchmark as benchmark
        code = benchmark.main(list(contract["benchmark_args"]))
        result["benchmark_exit"] = int(code)
        result["status"] = "completed" if code == 0 else "failed"
        state["progress"] = 2
        state["stage"] = "completed" if code == 0 else "failed"
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-4000:]
        state["stage"] = "failed"
    finally:
        stop.set()
        thread.join(timeout=2.0)
        result["elapsed_s"] = time.monotonic() - started
        result["process_max_rss_bytes"] = _rss_bytes()
        result["process_rss_scope"] = (
            "ru_maxrss process-lifetime high-water mark, not an interval peak")
        result["mps_samples"] = {
            "current": state["mps_current"],
            "driver": state["mps_driver"],
            "error": state["mps_error"],
            "sample_monotonic": state["mps_sample_monotonic"],
            "scope": "sampled heartbeat interval, not a true peak",
        }
        _write(contract["result_path"], result)
        final = dict(state)
        final.update({"updated_monotonic": time.monotonic(),
                      "pid": os.getpid(), "elapsed_s":
                      time.monotonic() - started,
                      "process_max_rss_bytes": result["process_max_rss_bytes"]})
        try:
            _write(progress, final)
        except Exception:
            pass
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
