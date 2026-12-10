#!/usr/bin/env python3
"""Independent owned-process supervisor for T0093 workers.

The supervisor never imports torch.  It verifies a pinned worker/source/config
manifest, samples real host memory and swap, process-group RSS and worker
heartbeats, and terminates only its own process group when a reserve, cap,
pressure, telemetry, heartbeat, progress or owner-stop gate fails.

Telemetry is fail-closed: a missing or malformed field is a violation, never a
zero.  Heartbeats must advance both a monotonic sequence and an actual progress
value; re-reading an unchanged file cannot reset the watchdog.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2
UNIT = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3, "T": 1024 ** 4}


class TelemetryError(RuntimeError):
    """Host or process telemetry is unavailable or malformed."""


class ProgressError(RuntimeError):
    """Worker progress is missing, stale or inconsistent."""


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def _sysctl(name):
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True,
                                       timeout=3).strip()
    except Exception as exc:
        raise TelemetryError(f"sysctl {name} unavailable: {exc}") from exc


def parse_swapusage(text: str) -> dict:
    """Parse ``sysctl vm.swapusage`` including its binary unit suffixes."""
    values = {}
    for key in ("total", "used", "free"):
        match = re.search(
            rf"\b{key}\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?)\b", text)
        if not match:
            raise TelemetryError(f"vm.swapusage missing {key}")
        number = float(match.group(1))
        if number < 0:
            raise TelemetryError("vm.swapusage negative value")
        values[key] = int(round(number * UNIT[match.group(2)]))
    total, used, free = values["total"], values["used"], values["free"]
    if total == 0 and used == 0 and free == 0:
        # A genuinely disabled/empty swap area is valid; missing keys and
        # negative values are not.  Do not fall back to zero on parse failure.
        return {"total_bytes": 0, "used_bytes": 0, "free_bytes": 0,
                "used_fraction": 0.0}
    if total <= 0:
        raise TelemetryError("vm.swapusage total is not positive")
    if abs(total - (used + free)) > max(MIB, total // 100):
        raise TelemetryError("vm.swapusage total != used + free")
    return {"total_bytes": total, "used_bytes": used, "free_bytes": free,
            "used_fraction": used / total}


def parse_vm_stat(text: str, page_size: int | None = None) -> dict:
    """Parse ``vm_stat`` and return available bytes plus cumulative counters."""
    header = re.search(r"page size of\s+([0-9]+)\s+bytes", text)
    if page_size is None:
        if not header:
            raise TelemetryError("vm_stat page size missing")
        page_size = int(header.group(1))
    if type(page_size) is not int or page_size <= 0:
        raise TelemetryError("invalid page size")
    values = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().rstrip(".")
        try:
            values[key.strip()] = int(value.replace(",", ""))
        except ValueError:
            continue
    required = ("Pages free", "Pages inactive", "Pages speculative",
                "Pageouts", "Swapouts")
    missing = [key for key in required if key not in values]
    if missing:
        raise TelemetryError("vm_stat missing " + ", ".join(missing))
    negative = [key for key in required if values[key] < 0]
    if negative:
        raise TelemetryError("vm_stat negative counter " + ", ".join(negative))
    if page_size <= 0:
        raise TelemetryError("invalid vm_stat page size")
    available = (values["Pages free"] + values["Pages inactive"]
                 + values["Pages speculative"]) * page_size
    if available <= 0:
        raise TelemetryError("vm_stat available bytes not positive")
    return {
        "page_size": page_size,
        "available_bytes": available,
        "free_pages": values["Pages free"],
        "inactive_pages": values["Pages inactive"],
        "speculative_pages": values["Pages speculative"],
        "purgeable_pages": values.get("Pages purgeable"),
        "pageouts": values["Pageouts"],
        "swapouts": values["Swapouts"],
    }


def read_telemetry() -> dict:
    """Read host memory, swap and pressure as one fail-closed sample."""
    swap_text = _sysctl("vm.swapusage")
    swap = parse_swapusage(swap_text)
    try:
        vm_text = subprocess.check_output(["/usr/bin/vm_stat"], text=True,
                                          timeout=3)
    except Exception as exc:
        raise TelemetryError(f"vm_stat unavailable: {exc}") from exc
    vm = parse_vm_stat(vm_text)
    try:
        level = int(_sysctl("kern.memorystatus_level"))
    except (TypeError, ValueError) as exc:
        raise TelemetryError("memorystatus_level malformed") from exc
    if not 0 <= level <= 100:
        raise TelemetryError("memorystatus_level out of range")
    try:
        pressure = int(_sysctl("kern.memorystatus_vm_pressure_level"))
    except (TypeError, ValueError) as exc:
        raise TelemetryError("vm_pressure_level malformed") from exc
    if pressure not in (1, 2, 4):
        raise TelemetryError("vm_pressure_level out of range")
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "available_bytes": vm["available_bytes"],
        "page_size": vm["page_size"],
        "pageouts": vm["pageouts"],
        "swapouts": vm["swapouts"],
        "swap_total_bytes": swap["total_bytes"],
        "swap_used_bytes": swap["used_bytes"],
        "swap_free_bytes": swap["free_bytes"],
        "swap_used_fraction": swap["used_fraction"],
        "memorystatus_level": level,
        "memorystatus_vm_pressure_level": pressure,
        "purgeable_pages": vm["purgeable_pages"],
    }


def read_process_group(pgid: int, leader_pid: int | None = None) -> dict:
    """Return summed RSS and PIDs for an owned process group."""
    try:
        text = subprocess.check_output(
            ["ps", "-axo", "pid=,pgid=,rss=,stat="], text=True,
            timeout=3)
    except Exception as exc:
        raise TelemetryError(f"ps unavailable: {exc}") from exc
    rss = 0
    pids = []
    states = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            pid, group, kib = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if group != pgid:
            continue
        pids.append(pid)
        states[pid] = parts[3]
        rss += kib * 1024
    alive = bool(pids)
    if leader_pid is not None and alive and leader_pid not in pids:
        raise TelemetryError("leader PID missing from its process group")
    return {"pgid": pgid, "pids": pids, "states": states,
            "rss_bytes": rss, "alive": alive}


def _footprint_mb(pid: int):
    """Return the process ``top``/``footprint`` MEM footprint in MB.

    ``footprint`` is the same phys_footprint metric used by ``top -stats mem``
    and the host memguard, but it returns in ~0.03 s instead of ~1 s.  Fall back
    to ``top`` if the faster tool is unavailable.  Returns ``(value, source)``.
    """
    try:
        out = subprocess.check_output(
            ["/usr/bin/footprint", str(pid)], text=True, timeout=8,
            stderr=subprocess.DEVNULL)
        match = re.search(
            r"Footprint:\s*([0-9]+(?:\.[0-9]+)?)\s*([BKMG]B?|B)\b", out)
        if match:
            value = float(match.group(1))
            factor = {"B": 1 / MIB, "KB": 1 / 1024, "MB": 1, "GB": 1024,
                      "K": 1 / 1024, "M": 1, "G": 1024}[match.group(2)]
            return value * factor, "footprint"
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["top", "-l", "1", "-pid", str(pid), "-stats", "mem"],
            text=True, timeout=8)
    except Exception:
        return None, None
    for line in reversed(out.splitlines()):
        text = line.strip()
        match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([BKMG])", text)
        if not match:
            continue
        value = float(match.group(1))
        factor = {"B": 1 / MIB, "K": 1 / 1024, "M": 1, "G": 1024}[
            match.group(2)]
        return value * factor, "top"
    return None, None


class ProgressMonitor:
    """Validate monotonic heartbeat sequence and actual progress."""

    def __init__(self, run_id: str, started: float):
        self.run_id = run_id
        self.started = started
        self.last_seq = None
        self.last_payload = None
        self.last_progress = None
        self.last_seq_time = None
        self.last_progress_time = None
        self.last_pid = None

    def update(self, payload, now: float, allowed_pids):
        if not isinstance(payload, dict):
            raise ProgressError("progress is not an object")
        for key in ("run_id", "pid", "heartbeat_seq", "stage", "done",
                    "total"):
            if key not in payload:
                raise ProgressError(f"progress missing {key}")
        if payload["run_id"] != self.run_id:
            raise ProgressError("progress run_id mismatch")
        pid = payload["pid"]
        if type(pid) is not int or pid not in allowed_pids:
            raise ProgressError("progress pid outside owned process group")
        sequence = payload["heartbeat_seq"]
        if type(sequence) is not int or sequence <= 0:
            raise ProgressError("progress heartbeat_seq invalid")
        stage = payload["stage"]
        done = payload["done"]
        total = payload["total"]
        if not isinstance(stage, str) or not stage:
            raise ProgressError("progress stage invalid")
        if type(done) is not int or type(total) is not int \
                or done < 0 or total < 0:
            raise ProgressError("progress values invalid")
        progress = (stage, payload.get("rung"), done, total)
        if self.last_seq is not None and sequence < self.last_seq:
            raise ProgressError("progress heartbeat_seq reset")
        if self.last_seq is not None and sequence == self.last_seq:
            # A re-read of the same atomic file is normal and must not reset
            # either watchdog.  A changed payload with the same sequence is a
            # counter bug and fails closed.
            if payload == self.last_payload:
                return self.last_progress
            raise ProgressError("progress heartbeat_seq did not advance")
        self.last_seq = sequence
        self.last_payload = dict(payload)
        self.last_seq_time = now
        self.last_pid = pid
        if progress != self.last_progress:
            self.last_progress = progress
            self.last_progress_time = now
        return progress

    def violation(self, now: float, *, startup_timeout: float,
                  heartbeat_timeout: float, progress_timeout: float):
        if self.last_seq is None:
            if now - self.started > startup_timeout:
                return "no initial worker heartbeat"
            return None
        if now - self.last_seq_time > heartbeat_timeout:
            return "worker heartbeat stale"
        if self.last_progress_time is not None \
                and now - self.last_progress_time > progress_timeout:
            return "worker progress stalled"
        return None


def evaluate_sample(sample: dict, limits: dict, history: list):
    """Return a list of fail-closed policy violations for one sample."""
    violations = []
    telemetry = sample.get("telemetry")
    if telemetry is None:
        violations.append("host telemetry unavailable")
    else:
        if telemetry["available_bytes"] < limits["reserve_bytes"]:
            violations.append("available host memory below reserve")
        if telemetry["memorystatus_level"] < limits["min_memorystatus"]:
            violations.append("memory pressure level below floor")
        if telemetry.get("memorystatus_vm_pressure_level") != 1:
            violations.append("macOS memory pressure is not normal")
        if telemetry["swap_used_bytes"] > limits["preflight_swap_used_bytes"] \
                + limits["max_swap_growth_bytes"]:
            violations.append("swap usage growth above cap")
        if limits.get("max_swap_used_bytes") \
                and telemetry["swap_used_bytes"] > limits["max_swap_used_bytes"]:
            violations.append("swap usage above cap")
    rss = sample.get("rss_bytes")
    if rss is None:
        violations.append("process-group RSS unavailable")
    elif rss > limits["max_rss_bytes"]:
        violations.append("process-group RSS above cap")
    mps = sample.get("mps_driver_bytes")
    if mps is not None and mps > limits["mps_cap_bytes"]:
        violations.append("MPS driver memory above cap")
    if sample.get("footprint_checked"):
        footprint = sample.get("footprint_mb")
        if footprint is None:
            violations.append("process footprint telemetry unavailable")
        elif footprint > limits["max_footprint_mb"]:
            violations.append("process footprint above cap")
    cache = sample.get("cache_bytes")
    if cache is not None and limits.get("cache_cap_bytes") \
            and cache > limits["cache_cap_bytes"]:
        violations.append("cache bytes above cap")
    if telemetry is not None:
        history.append((sample["t"], telemetry["pageouts"],
                        telemetry["swapouts"]))
        window = limits["pageout_window_s"]
        while len(history) > 2 and sample["t"] - history[1][0] > window:
            history.pop(0)
        if len(history) >= 2:
            elapsed = history[-1][0] - history[0][0]
            if elapsed > 0:
                delta = max(0, history[-1][1] - history[0][1])
                rate = delta * telemetry["page_size"] / elapsed
                sample["pageout_rate_bytes_s"] = rate
                if rate > limits["max_pageout_bytes_s"]:
                    violations.append("sustained pageout rate above cap")
                swap_delta = max(0, history[-1][2] - history[0][2])
                swap_rate = swap_delta * telemetry["page_size"] / elapsed
                sample["swapout_rate_bytes_s"] = swap_rate
                if swap_rate > limits["max_swapout_bytes_s"]:
                    violations.append("sustained swapout rate above cap")
    if sample.get("owner_stop"):
        violations.append("owner stop requested")
    return violations


def verify_pin_manifest(path: Path, root: Path) -> dict:
    """Verify a JSON manifest of pinned source/config SHA-256 values."""
    try:
        data = json.loads(Path(path).read_text())
        files = data["files"]
    except Exception as exc:
        raise TelemetryError(f"pin manifest invalid: {exc}") from exc
    if not isinstance(files, dict) or not files:
        raise TelemetryError("pin manifest has no files")
    verified = {}
    for relative, expected in sorted(files.items()):
        if not isinstance(relative, str) or not isinstance(expected, str) \
                or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise TelemetryError("pin manifest entry invalid")
        target = (root / relative).resolve()
        try:
            target.relative_to(root.resolve())
        except ValueError as exc:
            raise TelemetryError("pin manifest path escapes root") from exc
        if not target.is_file():
            raise TelemetryError(f"pinned file missing: {relative}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise TelemetryError(f"pinned digest mismatch: {relative}")
        verified[relative] = actual
    return verified


def baseline(seconds: float, poll: float, limits: dict) -> dict:
    """Sample a short idle window and require normal, stable counters."""
    if seconds <= 0:
        raise TelemetryError("baseline window must be positive")
    samples = []
    started = time.monotonic()
    while time.monotonic() - started < seconds:
        samples.append(read_telemetry())
        time.sleep(min(poll, max(0.05, seconds)))
    first, last = samples[0], samples[-1]
    available_min = min(item["available_bytes"] for item in samples)
    level_min = min(item["memorystatus_level"] for item in samples)
    pageout_bytes = max(0, last["pageouts"] - first["pageouts"]) \
        * first["page_size"]
    swap_growth = max(0, last["swap_used_bytes"] - first["swap_used_bytes"])
    elapsed = max(1e-9, seconds)
    result = {
        "samples": len(samples),
        "available_min_bytes": available_min,
        "available_max_bytes": max(item["available_bytes"]
                                   for item in samples),
        "memorystatus_min": level_min,
        "pageout_bytes": pageout_bytes,
        "pageout_rate_bytes_s": pageout_bytes / elapsed,
        "swap_growth_bytes": swap_growth,
        "swap_used_bytes": last["swap_used_bytes"],
        "first": first,
        "last": last,
    }
    if available_min < limits["admission_available_bytes"]:
        result["violation"] = "baseline available memory below admission envelope"
    elif level_min < limits["min_memorystatus"]:
        result["violation"] = "baseline memory pressure below floor"
    elif swap_growth > limits["max_swap_growth_bytes"]:
        result["violation"] = "baseline swap growth above cap"
    elif pageout_bytes / elapsed > limits["max_pageout_bytes_s"]:
        result["violation"] = "baseline pageout rate above cap"
    return result


def terminate_group(pgid: int, grace: float = 15.0) -> dict:
    """Terminate only the owned process group, with bounded escalation."""
    sent = []
    try:
        os.killpg(pgid, signal.SIGTERM)
        sent.append("SIGTERM")
    except (ProcessLookupError, PermissionError):
        return {"sent": sent, "exited": True}
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            info = read_process_group(pgid)
        except TelemetryError:
            break
        if not info["alive"]:
            return {"sent": sent, "exited": True}
        time.sleep(0.2)
    try:
        os.killpg(pgid, signal.SIGKILL)
        sent.append("SIGKILL")
    except (ProcessLookupError, PermissionError):
        pass
    return {"sent": sent, "exited": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--worker-args", required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--pin-manifest", required=True)
    parser.add_argument("--envelope-gb", type=float, required=True)
    parser.add_argument("--reserve-gb", type=float, default=3.0)
    parser.add_argument("--max-rss-gb", type=float, default=8.0)
    parser.add_argument("--max-footprint-mb", type=float, default=6000.0)
    parser.add_argument("--footprint-every", type=float, default=5.0)
    parser.add_argument("--mps-cap-gb", type=float, default=6.0)
    parser.add_argument("--cache-cap-gb", type=float, default=0.0)
    parser.add_argument("--min-memorystatus", type=int, default=25)
    parser.add_argument("--max-swap-growth-gb", type=float, default=1.0)
    parser.add_argument("--max-swap-used-gb", type=float, default=0.0)
    parser.add_argument("--max-pageout-mb-s", type=float, default=8.0)
    parser.add_argument("--max-swapout-mb-s", type=float, default=8.0)
    parser.add_argument("--pageout-window", type=float, default=30.0)
    parser.add_argument("--baseline-seconds", type=float, default=5.0)
    parser.add_argument("--heartbeat-timeout", type=float, default=900.0)
    parser.add_argument("--progress-timeout", type=float, default=1800.0)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--owner-stop", default=None)
    parser.add_argument("--poll", type=float, default=1.0)
    parser.add_argument("--log-every", type=float, default=15.0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    progress_path = Path(args.progress)
    if progress_path.exists():
        progress_path.unlink()
    worker = Path(args.worker).resolve()
    if not worker.is_file():
        raise SystemExit("worker missing")
    root = worker.parents[1]
    run_id = args.run_id or uuid.uuid4().hex
    limits = {
        "envelope_bytes": int(args.envelope_gb * GIB),
        "reserve_bytes": int(args.reserve_gb * GIB),
        "admission_available_bytes": int(
            (args.envelope_gb + args.reserve_gb) * GIB),
        "max_rss_bytes": int(args.max_rss_gb * GIB),
        "max_footprint_mb": args.max_footprint_mb,
        "footprint_every_s": args.footprint_every,
        "mps_cap_bytes": int(args.mps_cap_gb * GIB),
        "cache_cap_bytes": int(args.cache_cap_gb * GIB) if args.cache_cap_gb else 0,
        "min_memorystatus": args.min_memorystatus,
        "preflight_swap_used_bytes": 0,
        "max_swap_growth_bytes": int(args.max_swap_growth_gb * GIB),
        "max_swap_used_bytes": int(args.max_swap_used_gb * GIB)
        if args.max_swap_used_gb else 0,
        "max_pageout_bytes_s": int(args.max_pageout_mb_s * MIB),
        "max_swapout_bytes_s": int(args.max_swapout_mb_s * MIB),
        "pageout_window_s": args.pageout_window,
    }
    preflight = {
        "schema": "splot-T0093-supervisor-v2",
        "run_id": run_id,
        "worker": str(worker.relative_to(root)),
        "worker_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
        "limits": limits,
        "owner_stop": args.owner_stop,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        preflight["pins"] = verify_pin_manifest(
            Path(args.pin_manifest), root) if args.pin_manifest else {}
        preflight["telemetry"] = read_telemetry()
        limits["preflight_swap_used_bytes"] = preflight[
            "telemetry"]["swap_used_bytes"]
        preflight["baseline"] = baseline(
            args.baseline_seconds, min(args.poll, 0.5), limits)
    except TelemetryError as exc:
        preflight["status"] = "blocked"
        preflight["reason"] = str(exc)
        _write(out / "supervised.json", preflight)
        return 1
    if preflight["baseline"].get("violation"):
        preflight["status"] = "blocked"
        preflight["reason"] = preflight["baseline"]["violation"]
        _write(out / "supervised.json", preflight)
        return 1
    command = [sys.executable, str(worker),
               *shlex.split(args.worker_args)]
    if "--run-id" not in command:
        command += ["--run-id", run_id]
    if "--mps-cap-gb" not in command:
        command += ["--mps-cap-gb", str(args.mps_cap_gb)]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(root / path) for path in ("src", "tools", "tools/rep"))
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    stdout_path = out / "worker.stdout.txt"
    stderr_path = out / "worker.stderr.txt"
    log_path = out / "supervisor.jsonl"
    with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
        process = subprocess.Popen(command, cwd=root, env=env,
                                   stdout=stdout, stderr=stderr,
                                   start_new_session=True)
    started = time.monotonic()
    monitor = ProgressMonitor(run_id, started)
    history = []
    samples = []
    sample_count = 0
    max_rss = 0
    max_mps = 0
    max_cache = 0
    max_footprint = 0.0
    violations = []
    last_logged = -1e9
    last_footprint = -1e9
    last_progress = None
    seen_pids = {process.pid}
    while process.poll() is None:
        now = time.monotonic()
        sample = {"t": round(now - started, 3)}
        try:
            sample["telemetry"] = read_telemetry()
        except TelemetryError as exc:
            sample["telemetry"] = None
            sample["telemetry_error"] = str(exc)
        try:
            group = read_process_group(process.pid, process.pid)
            sample["rss_bytes"] = group["rss_bytes"]
            sample["pids"] = group["pids"]
            allowed = set(group["pids"]) | {process.pid}
            seen_pids.update(group["pids"])
        except TelemetryError as exc:
            sample["rss_bytes"] = None
            sample["process_error"] = str(exc)
            allowed = set(seen_pids) | {process.pid}
        progress = _read_json(progress_path)
        if progress is not None:
            try:
                monitor.update(progress, now, allowed)
                last_progress = progress
                sample["heartbeat_seq"] = progress.get("heartbeat_seq")
                sample["stage"] = progress.get("stage")
                sample["done"] = progress.get("done")
                sample["total"] = progress.get("total")
                sample["mps_driver_bytes"] = progress.get("mps_driver")
                sample["mps_current_bytes"] = progress.get("mps_current")
                sample["cache_bytes"] = progress.get("cache_bytes")
                if sample["mps_driver_bytes"] is not None:
                    max_mps = max(max_mps, int(sample["mps_driver_bytes"]))
                if sample["cache_bytes"] is not None:
                    max_cache = max(max_cache, int(sample["cache_bytes"]))
            except ProgressError as exc:
                violations.append(str(exc))
        if now - last_footprint >= args.footprint_every:
            sample["footprint_mb"], sample["footprint_source"] = \
                _footprint_mb(process.pid)
            sample["footprint_checked"] = True
            last_footprint = now
            if sample["footprint_mb"] is not None:
                max_footprint = max(max_footprint, sample["footprint_mb"])
        sample["owner_stop"] = bool(
            args.owner_stop and Path(args.owner_stop).exists())
        if sample["rss_bytes"] is not None:
            max_rss = max(max_rss, sample["rss_bytes"])
        sample["violations"] = evaluate_sample(sample, limits, history)
        heartbeat = monitor.violation(
            now, startup_timeout=args.startup_timeout,
            heartbeat_timeout=args.heartbeat_timeout,
            progress_timeout=args.progress_timeout)
        if heartbeat:
            sample["violations"].append(heartbeat)
        if sample["violations"]:
            violations.extend(sample["violations"])
        sample_count += 1
        if sample["violations"] or now - last_logged >= args.log_every:
            samples.append(sample)
            with log_path.open("a") as handle:
                handle.write(json.dumps(sample, sort_keys=True,
                                        allow_nan=False) + "\n")
            last_logged = now
        if violations:
            break
        time.sleep(args.poll)
    final_progress = _read_json(progress_path)
    if final_progress is not None:
        try:
            monitor.update(final_progress, time.monotonic(),
                           seen_pids | {process.pid})
            last_progress = final_progress
        except ProgressError as exc:
            violations.append(str(exc))
    termination = None
    if violations and process.poll() is None:
        termination = terminate_group(process.pid)
    exit_code = process.wait()
    try:
        final_telemetry = read_telemetry()
    except TelemetryError as exc:
        final_telemetry = {"error": str(exc)}
    completed = (exit_code == 0 and not violations
                 and monitor.last_progress is not None
                 and monitor.last_progress[0] == "completed")
    if not violations and not completed:
        violations.append("worker did not report completed progress")
    result = dict(preflight)
    result.update({
        "status": "completed" if completed else "failed",
        "exit_code": exit_code,
        "violation": violations[0] if violations else None,
        "violations": violations,
        "termination": termination,
        "wall_seconds": time.monotonic() - started,
        "max_rss_bytes": max_rss,
        "max_footprint_mb": max_footprint,
        "max_mps_driver_bytes": max_mps,
        "max_cache_bytes": max_cache,
        "sample_count": sample_count,
        "samples": samples,
        "last_progress": last_progress,
        "final_telemetry": final_telemetry,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    _write(out / "supervised.json", result)
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
