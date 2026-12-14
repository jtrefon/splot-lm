#!/usr/bin/env python3
"""T0107 Stage A: isolated fail-closed process-tree supervisor.

This task-local supervisor repairs the monitoring and teardown gaps exposed by
T0106.  It enumerates only the owned session/process tree, tracks stable
process identities (PID + start identity), aggregates current RSS and peak RSS
per process, validates fresh host telemetry independently, enforces explicit
admission reserve/caps, verifies a per-run worker handshake and strictly
advancing heartbeat timestamp/sequence, and terminates only verified owned
processes on stop.  It never restarts a stopped worker and writes evidence
atomically.

No real model checkpoint or accelerator is used by this module.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "splot-T0107-supervisor-v2"
ADMISSION_SCHEMA = "splot-T0107-admission-v1"
HEARTBEAT_SCHEMA = "splot-T0107-heartbeat-v1"
HANDSHAKE_SCHEMA = "splot-T0107-handshake-v1"
TELEMETRY_SCHEMA = "splot-T0107-telemetry-v1"

MIB = 1024 ** 2
GIB = 1024 ** 3


class TelemetryError(RuntimeError):
    """Host or process telemetry is missing, malformed or unsafe."""


@dataclass(frozen=True)
class SafetyPolicy:
    """Explicit workload-sized admission reserve and runtime caps."""
    cap_aggregate_rss_bytes: int = 256 * MIB
    cap_process_rss_bytes: int = 128 * MIB
    min_memory_level_pct: int = 30
    reserve_memory_bytes: int = 1024 * MIB
    min_disk_free_bytes: int = 20 * 1000 ** 3
    max_swap_growth_bytes: int = 512 * MIB
    heartbeat_timeout_s: float = 240.0
    handshake_timeout_s: float = 60.0
    host_telemetry_max_age_s: float = 5.0
    max_clock_skew_s: float = 5.0
    sample_interval_s: float = 1.0
    grace_s: float = 3.0

    def required_admission_headroom_bytes(self) -> int:
        return int(self.cap_aggregate_rss_bytes + self.reserve_memory_bytes)

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Atomic and strict JSON helpers


def _reject_constant(value):
    raise ValueError("nonfinite JSON constant: " + str(value))


def read_json_strict(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + str(key))
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      parse_constant=_reject_constant,
                      object_pairs_hook=unique)


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False) + "\n", encoding="utf-8")
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_jsonl_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def safe_json(value):
    """Convert non-finite values to explicit strings so evidence is writable."""
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {str(key): safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def sanitize_text(text, *roots):
    text = str(text)
    for root in sorted({str(item) for item in roots if item},
                       key=len, reverse=True):
        text = text.replace(root, "<PRIVATE>")
    text = text.replace(str(Path.home()), "<HOME>")
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", text)
    text = re.sub(r"/private/[^/\s]+", "<PRIVATE>", text)
    return text


def sanitize_log_file(path, *roots, max_bytes=256 * 1024):
    """Sanitize and bound a worker log without retaining private paths."""
    path = Path(path)
    if not path.is_file():
        return {"present": False, "truncated": False, "bytes": 0}
    raw = path.read_bytes()
    truncated = len(raw) > max_bytes
    text = raw[-max_bytes:].decode("utf-8", errors="replace") if truncated \
        else raw.decode("utf-8", errors="replace")
    clean = sanitize_text(text, *roots)
    if truncated:
        clean = "[truncated to final %d bytes]\n" % max_bytes + clean
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(clean, encoding="utf-8")
    os.replace(temporary, path)
    return {"present": True, "truncated": truncated, "bytes": len(raw)}


def utc(epoch=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() if epoch is None else epoch))


# ---------------------------------------------------------------------------
# Independent host telemetry


def _run_text(command, timeout=5.0):
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=timeout, env={"LC_ALL": "C",
                                                      "PATH": os.environ.get(
                                                          "PATH", ""),
                                                      "SYSTEMROOT":
                                                          os.environ.get(
                                                              "SYSTEMROOT", "")})
    except Exception as exc:
        raise TelemetryError(f"command failed: {type(exc).__name__}") from exc
    if result.returncode != 0:
        raise TelemetryError(f"command exit {result.returncode}")
    return result.stdout


def parse_memory_level(text):
    try:
        value = int(str(text).strip())
    except (TypeError, ValueError) as exc:
        raise TelemetryError("invalid memory level") from exc
    return value


def parse_swap_used_bytes(text):
    match = re.search(r"used\s*=\s*([0-9.]+)([KMG])", str(text))
    if not match:
        raise TelemetryError("missing swap usage")
    value = float(match.group(1))
    if not math.isfinite(value) or value < 0:
        raise TelemetryError("invalid swap usage")
    unit = {"K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}[match.group(2)]
    return int(value * unit)


def parse_vm_stat(text):
    text = str(text)
    size_match = re.search(r"page size of\s+(\d+)\s+bytes", text)
    if not size_match:
        raise TelemetryError("missing vm_stat page size")
    page_size = int(size_match.group(1))
    if page_size <= 0:
        raise TelemetryError("invalid vm_stat page size")
    fields = {}
    for name in ("Pages free", "Pages inactive", "Pages speculative"):
        match = re.search(re.escape(name) + r":\s+([0-9]+)\.", text)
        if not match:
            raise TelemetryError("missing vm_stat field: " + name)
        fields[name] = int(match.group(1))
    available_pages = sum(fields.values())
    return {"page_size_bytes": page_size,
            "available_memory_bytes": available_pages * page_size,
            "vm_stat_fields": fields}


def _linux_meminfo():
    """Linux fallback used by hosted CPU tests; missing fields fail closed."""
    text = Path("/proc/meminfo").read_text(encoding="utf-8")
    values = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            values[key] = int(parts[0]) * 1024
        except ValueError:
            continue
    required = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
    if any(key not in values for key in required):
        raise TelemetryError("missing /proc/meminfo fields")
    total = values["MemTotal"]
    available = max(0, min(total, values["MemAvailable"]))
    swap_used = max(0, values["SwapTotal"] - values["SwapFree"])
    level = int(max(0, min(100, round(
        100.0 * available / max(total, 1)))))
    return {
        "memory_level_pct": level,
        "total_memory_bytes": total,
        "available_memory_bytes": available,
        "available_memory_method": "proc_meminfo_MemAvailable",
        "page_size_bytes": int(os.sysconf("SC_PAGE_SIZE")),
        "vm_stat_fields": {"MemTotal_bytes": total,
                           "MemAvailable_bytes": available},
        "swap_used_bytes": swap_used,
        "sources": ["proc:meminfo", "shutil.disk_usage"],
    }


def sample_host(now=None):
    """Independently sample memory, pressure level, swap, disk and VM stats."""
    ts = time.time() if now is None else float(now)
    try:
        level = parse_memory_level(_run_text(
            ["sysctl", "-n", "kern.memorystatus_level"]))
        swap = parse_swap_used_bytes(_run_text(
            ["sysctl", "-n", "vm.swapusage"]))
        total = int(_run_text(["sysctl", "-n", "hw.memsize"]).strip())
        vm = parse_vm_stat(_run_text(["vm_stat"]))
        disk = int(shutil.disk_usage(ROOT).free)
        values = {
            "memory_level_pct": level,
            "total_memory_bytes": total,
            "available_memory_bytes": vm["available_memory_bytes"],
            "available_memory_method": "vm_stat free+inactive+speculative",
            "page_size_bytes": vm["page_size_bytes"],
            "vm_stat_fields": vm["vm_stat_fields"],
            "swap_used_bytes": swap,
            "disk_free_bytes": disk,
            "sources": ["sysctl:kern.memorystatus_level",
                        "sysctl:vm.swapusage", "sysctl:hw.memsize",
                        "vm_stat", "shutil.disk_usage"],
        }
    except TelemetryError:
        if platform.system() != "Linux":
            raise
        values = _linux_meminfo()
        values["disk_free_bytes"] = int(shutil.disk_usage(ROOT).free)
    return {"schema": TELEMETRY_SCHEMA, "ts": ts, "utc": utc(ts), **values}


HOST_REQUIRED = ("ts", "memory_level_pct", "total_memory_bytes",
                 "available_memory_bytes", "swap_used_bytes",
                 "disk_free_bytes")


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def validate_host_sample(sample, now=None, policy=None):
    """Return explicit errors for missing, malformed, nonfinite or stale data."""
    policy = policy or SafetyPolicy()
    errors = []
    if not isinstance(sample, dict):
        return ["sample_not_object"]
    for key in HOST_REQUIRED:
        if key not in sample or sample.get(key) is None:
            errors.append("missing:" + key)
        elif not _finite_number(sample.get(key)):
            errors.append("invalid:" + key)
        elif float(sample[key]) < 0:
            errors.append("negative:" + key)
    if errors:
        return errors
    ts = float(sample["ts"])
    now = time.time() if now is None else float(now)
    if abs(now - ts) > policy.host_telemetry_max_age_s:
        errors.append("stale_host_telemetry")
    if ts - now > policy.max_clock_skew_s:
        errors.append("future_host_timestamp")
    level = float(sample["memory_level_pct"])
    if level > 100:
        errors.append("invalid:memory_level_pct_range")
    return errors


def evaluate_admission(sample, policy, now=None):
    """Explicit admission gate: reserve + aggregate cap, pressure, swap, disk."""
    errors = validate_host_sample(sample, now=now, policy=policy)
    reasons = list(errors)
    if not errors:
        if float(sample["memory_level_pct"]) < policy.min_memory_level_pct:
            reasons.append("memory_headroom")
        if float(sample["available_memory_bytes"]) \
                < policy.required_admission_headroom_bytes():
            reasons.append("available_memory_below_cap_plus_reserve")
        if float(sample["disk_free_bytes"]) < policy.min_disk_free_bytes:
            reasons.append("disk_floor")
    record = {
        "schema": ADMISSION_SCHEMA,
        "admitted": not reasons,
        "reasons": reasons,
        "policy": policy.as_dict(),
        "required_headroom_bytes": policy.required_admission_headroom_bytes(),
        "sample": safe_json(sample),
        "checked_utc": utc(now),
        "note": ("Lightweight fixture admission only; admission does not "
                 "qualify a heavy/real-checkpoint workload, which requires "
                 "separate review and fresh owner authorization."),
    }
    if not errors:
        record["headroom_bytes"] = int(
            float(sample["available_memory_bytes"])
            - policy.required_admission_headroom_bytes())
    return record


def host_stop_reason(sample, baseline_swap_bytes, policy, now=None,
                     previous_ts=None):
    """Fail-closed runtime stop reason from an independent host sample."""
    errors = validate_host_sample(sample, now=now, policy=policy)
    if errors:
        if any(item.startswith("stale_host") or
               item.startswith("future_host") for item in errors):
            return "stale_host_telemetry"
        if any(item.startswith("missing:") for item in errors):
            return "missing_host_telemetry"
        return "invalid_host_telemetry"
    ts = float(sample["ts"])
    if previous_ts is not None and ts <= float(previous_ts):
        return "stale_host_telemetry"
    if float(sample["memory_level_pct"]) < policy.min_memory_level_pct:
        return "memory_headroom"
    if float(sample["available_memory_bytes"]) < policy.reserve_memory_bytes:
        return "available_memory_below_reserve"
    if float(sample["swap_used_bytes"]) \
            > float(baseline_swap_bytes) + policy.max_swap_growth_bytes:
        return "swap_growth"
    if float(sample["disk_free_bytes"]) < policy.min_disk_free_bytes:
        return "disk_floor"
    return None


# ---------------------------------------------------------------------------
# Process snapshot and stable identity


def parse_ps_output(text):
    rows = []
    for line in str(text).splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 6)
        if len(parts) < 7:
            raise TelemetryError("malformed ps row")
        try:
            pid, ppid, pgid, sess, rss_kb = (int(item) for item in
                                             parts[:4] + [parts[5]])
        except (ValueError, IndexError) as exc:
            raise TelemetryError("noninteger ps row") from exc
        if min(pid, ppid, sess, rss_kb) < 0 or pgid < 0:
            raise TelemetryError("negative ps field")
        state = str(parts[4]).strip()
        if not state:
            raise TelemetryError("missing process state")
        start_id = " ".join(parts[6].split())
        if not start_id:
            raise TelemetryError("missing process start identity")
        rows.append({"pid": pid, "ppid": ppid, "pgid": pgid,
                     "sess": sess, "state": state, "rss_bytes": rss_kb * 1024,
                     "start_id": start_id})
    if not rows:
        raise TelemetryError("empty process snapshot")
    return rows


def snapshot_processes():
    last_error = None
    for columns in (
            "pid=,ppid=,pgid=,sess=,stat=,rss=,lstart=",
            "pid=,ppid=,pgid=,sid=,stat=,rss=,lstart="):
        try:
            text = _run_text(["ps", "-ax", "-o", columns], timeout=5.0)
            return parse_ps_output(text)
        except TelemetryError as exc:
            last_error = exc
    raise last_error or TelemetryError("process snapshot failed")


def _pid_identity(proc):
    return f"{int(proc['pid'])}:{proc['start_id']}"


class ProcessTree:
    """Owned process tree tracked by stable (pid, start_id) identities."""

    def __init__(self, root_pid, root_start_id):
        self.root_pid = int(root_pid)
        self.root_start_id = str(root_start_id)
        self.root_identity = f"{self.root_pid}:{self.root_start_id}"
        self.known_owned = set()
        self.last_seen_by_pid = {}
        self.peak_rss_by_process = {}
        self.max_aggregate_rss_bytes = 0
        self.max_process_rss_bytes = 0
        self.pid_reuse_events = []
        self.orphans_seen = set()
        self.orphans_detected = []
        self.snapshots = 0

    @staticmethod
    def _plausible_child(proc):
        # ps provides a stable start string; rejecting an empty one is enough
        # for identity safety.  Start-time ordering is not assumed across
        # platforms, so PID reuse is excluded by exact identity matching and
        # the root-PID-reuse guard below.
        return bool(str(proc.get("start_id", "")).strip())

    def update(self, snapshot):
        self.snapshots += 1
        procs = {}
        # Zombies are already exited processes awaiting reaping by their
        # parent; they are not live owned work and carry no RSS.
        live_snapshot = [row for row in snapshot
                         if not str(row.get("state", "S")).startswith("Z")]
        for raw in live_snapshot:
            if "pid" not in raw or "start_id" not in raw:
                raise TelemetryError("process row missing identity")
            proc = dict(raw)
            pid = int(proc["pid"])
            proc["pid"] = pid
            proc["ppid"] = int(proc.get("ppid", 0))
            proc["pgid"] = int(proc.get("pgid", 0))
            proc["sess"] = int(proc.get("sess", 0))
            proc["rss_bytes"] = int(proc.get("rss_bytes", 0))
            proc["state"] = str(proc.get("state", "S"))
            proc["start_id"] = str(proc["start_id"])
            if proc["rss_bytes"] < 0:
                raise TelemetryError("negative process RSS")
            if pid in procs:
                raise TelemetryError("duplicate PID in snapshot")
            old = self.last_seen_by_pid.get(pid)
            if old is not None and old != proc["start_id"]:
                self.pid_reuse_events.append({
                    "pid": pid, "old_start_id": old,
                    "new_start_id": proc["start_id"],
                    "ignored_by_identity": True})
            procs[pid] = proc
        present_identities = {_pid_identity(proc): proc
                              for proc in procs.values()}
        owned = set()
        if self.root_identity in present_identities:
            owned.add(self.root_identity)
        for identity in self.known_owned:
            if identity in present_identities:
                owned.add(identity)
        # Owned session/process group members, excluding a PID-reused leader
        # and children of a still-present but unowned (reused) parent.
        for pid, proc in procs.items():
            ident = _pid_identity(proc)
            if pid == self.root_pid and ident != self.root_identity:
                continue
            if proc["pgid"] == self.root_pid or proc["sess"] == self.root_pid:
                parent_proc = procs.get(proc["ppid"])
                if parent_proc is not None and ident not in owned:
                    parent_ident = _pid_identity(parent_proc)
                    if parent_ident not in owned:
                        continue
                if self._plausible_child(proc):
                    owned.add(ident)
        changed = True
        while changed:
            changed = False
            owned_pids = {int(identity.split(":", 1)[0])
                          for identity in owned}
            for pid, proc in procs.items():
                ident = _pid_identity(proc)
                if ident in owned:
                    continue
                if proc["ppid"] not in owned_pids:
                    continue
                if proc["ppid"] == self.root_pid and pid == self.root_pid \
                        and ident != self.root_identity:
                    continue
                if self._plausible_child(proc):
                    owned.add(ident)
                    changed = True
        # Update known set and peaks.
        owned_procs = []
        aggregate = 0
        process_rss = {}
        for identity in sorted(owned):
            proc = present_identities[identity]
            self.known_owned.add(identity)
            rss = max(0, int(proc["rss_bytes"]))
            aggregate += rss
            process_rss[identity] = rss
            peak = max(self.peak_rss_by_process.get(identity, 0), rss)
            self.peak_rss_by_process[identity] = peak
            self.max_process_rss_bytes = max(self.max_process_rss_bytes, peak)
            owned_procs.append({
                "identity": identity, "pid": proc["pid"],
                "ppid": proc["ppid"], "pgid": proc["pgid"],
                "sess": proc["sess"], "state": proc.get("state", "S"),
                "rss_bytes": rss, "start_id": proc["start_id"],
                "root": identity == self.root_identity})
        self.max_aggregate_rss_bytes = max(self.max_aggregate_rss_bytes,
                                           aggregate)
        owned_pids = {int(identity.split(":", 1)[0]) for identity in owned}
        orphans = []
        for item in owned_procs:
            if item["identity"] == self.root_identity:
                continue
            if item["ppid"] not in owned_pids:
                orphans.append(item["identity"])
        self.orphans_seen.update(orphans)
        if orphans or (owned and self.root_identity not in owned):
            record = {"utc": utc(), "orphan_identities": sorted(orphans),
                      "root_present": self.root_identity in owned,
                      "owned_identities": sorted(owned)}
            if not self.orphans_detected or \
                    self.orphans_detected[-1]["orphan_identities"] != record[
                        "orphan_identities"]:
                self.orphans_detected.append(record)
        for pid, proc in procs.items():
            self.last_seen_by_pid[pid] = proc["start_id"]
        return {
            "owned": owned_procs,
            "owned_count": len(owned_procs),
            "aggregate_rss_bytes": aggregate,
            "process_rss_bytes": process_rss,
            "max_aggregate_rss_bytes": self.max_aggregate_rss_bytes,
            "max_process_rss_bytes": self.max_process_rss_bytes,
            "peak_rss_by_process": dict(self.peak_rss_by_process),
            "root_present": self.root_identity in owned,
            "orphan_identities": sorted(orphans),
            "orphans_seen": sorted(self.orphans_seen),
            "orphans_detected": len(self.orphans_detected),
            "pid_reuse_events": list(self.pid_reuse_events),
        }


def process_stop_reason(tree_report, policy):
    if tree_report["aggregate_rss_bytes"] > policy.cap_aggregate_rss_bytes:
        return "aggregate_rss_cap"
    if tree_report["max_process_rss_bytes"] > policy.cap_process_rss_bytes:
        return "process_rss_cap"
    return None


# ---------------------------------------------------------------------------
# Handshake and heartbeat protocol


def write_handshake(work, run_id, pid=None, now=None):
    ts = time.time() if now is None else float(now)
    payload = {"schema": HANDSHAKE_SCHEMA, "run_id": str(run_id),
               "pid": int(os.getpid() if pid is None else pid),
               "timestamp": ts, "utc": utc(ts)}
    write_json_atomic(Path(work) / "handshake.json", payload)
    return payload


def write_heartbeat(work, run_id, sequence, stage="running", rows=None,
                    now=None):
    ts = time.time() if now is None else float(now)
    payload = {"schema": HEARTBEAT_SCHEMA, "run_id": str(run_id),
               "sequence": int(sequence), "timestamp": ts, "utc": utc(ts),
               "stage": stage, "rows": rows}
    write_json_atomic(Path(work) / "heartbeat.json", payload)
    return payload


def validate_handshake(path, run_id, expected_pid, now, policy):
    path = Path(path)
    if not path.is_file():
        return None, "missing_handshake"
    try:
        payload = read_json_strict(path)
    except Exception:
        return None, "invalid_handshake"
    if not isinstance(payload, dict):
        return None, "invalid_handshake"
    if payload.get("run_id") != str(run_id):
        return None, "stale_handshake_run_id"
    if payload.get("pid") != int(expected_pid):
        return None, "wrong_handshake_pid"
    ts = payload.get("timestamp")
    if not _finite_number(ts):
        return None, "invalid_handshake_timestamp"
    age = float(now) - float(ts)
    if age > policy.handshake_timeout_s:
        return None, "stale_handshake_timestamp"
    if age < -policy.max_clock_skew_s:
        return None, "future_handshake_timestamp"
    return payload, None


def validate_heartbeat(path, run_id, now, policy, previous=None):
    path = Path(path)
    if not path.is_file():
        return None, "missing_heartbeat"
    try:
        payload = read_json_strict(path)
    except Exception:
        return None, "invalid_heartbeat"
    if not isinstance(payload, dict):
        return None, "invalid_heartbeat"
    if payload.get("run_id") != str(run_id):
        return None, "stale_heartbeat_run_id"
    sequence = payload.get("sequence")
    if not isinstance(sequence, int) or isinstance(sequence, bool) \
            or sequence < 0:
        return None, "invalid_heartbeat_sequence"
    ts = payload.get("timestamp")
    if not _finite_number(ts):
        return None, "invalid_heartbeat_timestamp"
    age = float(now) - float(ts)
    if age > policy.heartbeat_timeout_s:
        return None, "stale_heartbeat"
    if age < -policy.max_clock_skew_s:
        return None, "future_heartbeat_timestamp"
    if previous is not None:
        seq_prev = int(previous["sequence"])
        ts_prev = float(previous["timestamp"])
        if sequence > seq_prev and float(ts) > ts_prev:
            return payload, None
        if sequence == seq_prev and float(ts) == ts_prev:
            # Rewriting the same bytes (even with a new mtime) is not
            # advancement; allow up to the heartbeat timeout, then fail closed.
            if age > policy.heartbeat_timeout_s:
                return None, "stale_heartbeat"
            return payload, None
        if sequence <= seq_prev:
            return None, "heartbeat_sequence_not_advancing"
        if float(ts) <= ts_prev:
            return None, "heartbeat_timestamp_not_advancing"
    return payload, None


# ---------------------------------------------------------------------------
# Bounded teardown of verified owned identities only


def terminate_owned(tree, snapshotter, deadline_grace_s, kill_grace_s=2.0,
                    signal_fn=None, sleep_fn=time.sleep, clock=time.time):
    """Terminate only verified owned identities; never unrelated processes."""
    signal_fn = signal_fn or os.kill
    report = {"term_signaled": [], "kill_signaled": [],
              "skipped_pid_reuse": [], "forced_kill": False,
              "owned_remaining": [], "already_exited": False,
              "kill_scope": "verified_owned_identities"}
    try:
        snapshot = snapshotter()
        initial = tree.update(snapshot)
    except Exception as exc:
        report["telemetry_error"] = type(exc).__name__
        return report
    if not initial["owned"]:
        report["already_exited"] = True
        return report
    report["initial_owned"] = [item["identity"]
                               for item in initial["owned"]]

    def send(sig, bucket):
        try:
            report_now = tree.update(snapshotter())
        except Exception as exc:
            report["telemetry_error"] = type(exc).__name__
            return []
        current = {}
        try:
            raw = snapshotter()
            for proc in raw:
                current[int(proc["pid"])] = f"{int(proc['pid'])}:" \
                    f"{proc['start_id']}"
        except Exception:
            pass
        signaled = []
        for item in report_now["owned"]:
            identity = item["identity"]
            pid = int(item["pid"])
            # Re-verify identity immediately before signalling.  A PID whose
            # start identity changed is never signalled.
            if current and current.get(pid) != identity:
                if pid in current and current[pid] != identity:
                    report["skipped_pid_reuse"].append(
                        {"identity": identity, "current": current[pid]})
                continue
            try:
                signal_fn(pid, sig)
                signaled.append(identity)
                bucket.append(identity)
            except ProcessLookupError:
                continue
            except PermissionError:
                report["telemetry_error"] = "permission_denied"
                continue
        return signaled

    send(signal.SIGTERM, report["term_signaled"])
    until = clock() + max(0.0, deadline_grace_s)
    while clock() < until:
        try:
            current = tree.update(snapshotter())
        except Exception:
            break
        if not current["owned"]:
            break
        # Term newly spawned descendants during the bounded grace window.
        for item in current["owned"]:
            if item["identity"] not in report["term_signaled"]:
                send(signal.SIGTERM, report["term_signaled"])
                break
        sleep_fn(min(0.05, max(0.0, until - clock())))
    try:
        remaining = tree.update(snapshotter())
    except Exception:
        remaining = {"owned": []}
    if remaining["owned"]:
        report["forced_kill"] = True
        send(signal.SIGKILL, report["kill_signaled"])
        kill_until = clock() + max(0.0, kill_grace_s)
        while clock() < kill_until:
            try:
                if not tree.update(snapshotter())["owned"]:
                    break
            except Exception:
                break
            sleep_fn(min(0.05, max(0.0, kill_until - clock())))
        try:
            for item in tree.update(snapshotter())["owned"]:
                if item["identity"] not in report["kill_signaled"]:
                    send(signal.SIGKILL, report["kill_signaled"])
        except Exception:
            pass
    try:
        final = tree.update(snapshotter())
        report["owned_remaining"] = [item["identity"]
                                     for item in final["owned"]]
    except Exception:
        report["owned_remaining"] = ["telemetry_unavailable"]
    report["orphans_remaining"] = list(report["owned_remaining"])
    return report


# ---------------------------------------------------------------------------
# Supervisor loop


def supervise_command(command, work, deadline, label="stage", policy=None,
                      host_sampler=sample_host, snapshotter=snapshot_processes,
                      clock=time.time, sleep_fn=time.sleep,
                      popen=subprocess.Popen, signal_fn=None,
                      env_overrides=None):
    policy = policy or SafetyPolicy()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    admission_sample = host_sampler(clock())
    admission = evaluate_admission(admission_sample, policy, now=clock())
    write_json_atomic(work / "admission.json", admission)
    telemetry_path = work / "telemetry.jsonl"
    telemetry_path.unlink(missing_ok=True)
    run_id = uuid.uuid4().hex
    supervisor_path = work / "supervisor.json"
    if not admission["admitted"]:
        summary = {
            "schema": SCHEMA, "stage": label, "run_id": run_id,
            "status": "blocked", "stop_reason": "pre_spawn_admission",
            "admission_reasons": admission["reasons"],
            "worker_exit_code": None, "samples": 0,
            "spawned": False, "automatic_restart": False,
            "deadline": float(deadline), "deadline_utc": utc(deadline),
            "finished_utc": utc(clock()), "policy": policy.as_dict(),
        }
        write_json_atomic(supervisor_path, summary)
        return 2, summary
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        summary = {"schema": SCHEMA, "stage": label, "run_id": run_id,
                   "status": "blocked", "stop_reason": "missing_command",
                   "spawned": False, "automatic_restart": False,
                   "finished_utc": utc(clock()), "policy": policy.as_dict()}
        write_json_atomic(supervisor_path, summary)
        return 2, summary
    baseline_swap = float(admission_sample["swap_used_bytes"])
    worker_dir = work / ("run-" + run_id)
    worker_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src:tools:tools/rep",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "SPLOT_T0107_RUN_ID": run_id,
                "SPLOT_T0107_WORK": str(worker_dir),
                "SPLOT_T0107_DEADLINE": str(float(deadline))})
    if env_overrides:
        env.update({str(key): str(value)
                    for key, value in env_overrides.items()})
    log_path = worker_dir / "worker.log"
    log_handle = log_path.open("w", encoding="utf-8")
    spawned_at = clock()
    try:
        proc = popen(command, cwd=str(ROOT), env=env, stdout=log_handle,
                     stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        log_handle.close()
    root_identity = None
    root_snapshot_error = None
    for _ in range(20):
        try:
            rows = snapshotter()
            current = {int(row["pid"]): row for row in rows}
            if proc.pid in current:
                root_identity = f"{proc.pid}:{current[proc.pid]['start_id']}"
                break
        except Exception as exc:
            root_snapshot_error = type(exc).__name__
        sleep_fn(0.02)
    if root_identity is None:
        termination = {"root_identity_unavailable": True,
                       "telemetry_error": root_snapshot_error}
        try:
            proc.terminate()
        except Exception:
            pass
        summary = {
            "schema": SCHEMA, "stage": label, "run_id": run_id,
            "status": "blocked",
            "stop_reason": "process_identity_unavailable",
            "worker_exit_code": proc.poll(), "samples": 0,
            "spawned": True, "automatic_restart": False,
            "termination": termination,
            "deadline": float(deadline), "deadline_utc": utc(deadline),
            "finished_utc": utc(clock()), "policy": policy.as_dict(),
        }
        write_json_atomic(supervisor_path, summary)
        return 2, summary
    tree = ProcessTree(proc.pid, root_identity.split(":", 1)[1])
    stop_reason = None
    samples = 0
    heartbeat_previous = None
    heartbeat_seen = False
    handshake_seen = None
    last_host_ts = None
    last_tree = None
    last_host = None
    last_heartbeat = None
    last_handshake_error = None
    last_heartbeat_error = None
    try:
        while True:
            now = clock()
            if now >= float(deadline):
                stop_reason = "deadline"
                break
            worker_exited = proc.poll() is not None
            tree_error = None
            try:
                last_tree = tree.update(snapshotter())
            except Exception as exc:
                tree_error = type(exc).__name__
                last_tree = {"owned": [], "owned_count": 0,
                             "aggregate_rss_bytes": None,
                             "max_aggregate_rss_bytes": 0,
                             "max_process_rss_bytes": 0,
                             "root_present": False,
                             "orphan_identities": [],
                             "orphans_seen": [], "orphans_detected": 0,
                             "pid_reuse_events": list(tree.pid_reuse_events)}
            host_error = None
            try:
                last_host = host_sampler(now)
            except Exception as exc:
                host_error = type(exc).__name__
                last_host = None
            handshake = None
            if handshake_seen is None:
                handshake, handshake_error = validate_handshake(
                    worker_dir / "handshake.json", run_id, proc.pid, now,
                    policy)
                if handshake is not None:
                    handshake_seen = handshake
                else:
                    last_handshake_error = handshake_error
                    if handshake_error not in ("missing_handshake",):
                        stop_reason = handshake_error
            heartbeat = None
            heartbeat_error = None
            if handshake_seen is not None:
                heartbeat, heartbeat_error = validate_heartbeat(
                    worker_dir / "heartbeat.json", run_id, now, policy,
                    previous=None if (worker_exited and not heartbeat_seen)
                    else heartbeat_previous)
                if heartbeat is None and heartbeat_seen and worker_exited \
                        and heartbeat_error in (
                            "heartbeat_sequence_not_advancing",
                            "heartbeat_timestamp_not_advancing"):
                    heartbeat_error = None
                if heartbeat is not None:
                    if not heartbeat_seen or worker_exited is False:
                        heartbeat_seen = True
                        heartbeat_previous = heartbeat
                        last_heartbeat = heartbeat
                else:
                    if heartbeat_error is not None:
                        last_heartbeat_error = heartbeat_error
                    if not worker_exited and heartbeat_error in (
                            "heartbeat_sequence_not_advancing",
                            "heartbeat_timestamp_not_advancing",
                            "stale_heartbeat",
                            "invalid_heartbeat",
                            "invalid_heartbeat_timestamp",
                            "invalid_heartbeat_sequence",
                            "future_heartbeat_timestamp",
                            "stale_heartbeat_run_id"):
                        stop_reason = heartbeat_error
                    elif not heartbeat_seen and heartbeat_error in (
                            "invalid_heartbeat",
                            "invalid_heartbeat_timestamp",
                            "invalid_heartbeat_sequence",
                            "stale_heartbeat_run_id",
                            "future_heartbeat_timestamp"):
                        stop_reason = heartbeat_error
            host_reason = None
            if host_error is not None:
                host_reason = "missing_host_telemetry"
            elif last_host is not None:
                host_reason = host_stop_reason(
                    last_host, baseline_swap, policy, now=now,
                    previous_ts=last_host_ts)
            tree_reason = None
            if tree_error is not None:
                tree_reason = "missing_process_telemetry"
            elif last_tree.get("aggregate_rss_bytes") is not None:
                tree_reason = process_stop_reason(last_tree, policy)
            if stop_reason is None and host_reason:
                stop_reason = host_reason
            if stop_reason is None and tree_reason:
                stop_reason = tree_reason
            if stop_reason is None and last_tree.get("owned_count", 0) > 0 \
                    and not last_tree.get("root_present", False):
                stop_reason = "orphan_after_parent_exit"
            if stop_reason is None and last_tree.get(
                    "orphan_identities") and worker_exited:
                stop_reason = "orphan_after_parent_exit"
            row = {
                "schema": TELEMETRY_SCHEMA, "phase": "running",
                "sample": samples, "run_id": run_id,
                "elapsed_s": now - spawned_at,
                "host": safe_json(last_host) if last_host is not None
                else None,
                "host_error": host_error, "host_stop_reason": host_reason,
                "process_tree": safe_json(last_tree),
                "process_error": tree_error,
                "process_stop_reason": tree_reason,
                "handshake": safe_json(handshake_seen),
                "handshake_error": last_handshake_error,
                "heartbeat": safe_json(heartbeat),
                "heartbeat_error": heartbeat_error,
                "heartbeat_seen": heartbeat_seen,
                "heartbeat_count": (0 if heartbeat_previous is None else 1),
                "stop_reason_so_far": stop_reason,
            }
            append_jsonl_atomic(telemetry_path, row)
            samples += 1
            if last_host is not None and not validate_host_sample(
                    last_host, now=now, policy=policy):
                last_host_ts = float(last_host["ts"])
            if stop_reason is not None:
                break
            # Completion booklet requires both handshake and heartbeat.
            if proc.poll() is not None:
                # Re-snapshot after reaping the root; the previous snapshot
                # may still list the now-reaped root zombie as present.
                try:
                    last_tree = tree.update(snapshotter())
                except Exception:
                    pass
                if not last_tree.get("owned_count"):
                    # Re-check final handshake/heartbeat written just before
                    # a rapid exit; stale run_id is never accepted.
                    if handshake_seen is None:
                        handshake, handshake_error = validate_handshake(
                            worker_dir / "handshake.json", run_id, proc.pid,
                            clock(), policy)
                        if handshake is not None:
                            handshake_seen = handshake
                        else:
                            last_handshake_error = handshake_error
                            stop_reason = handshake_error \
                                if handshake_error != "missing_handshake" \
                                else "missing_handshake"
                    if handshake_seen is not None and not heartbeat_seen:
                        heartbeat, heartbeat_error = validate_heartbeat(
                            worker_dir / "heartbeat.json", run_id, clock(),
                            policy, previous=heartbeat_previous)
                        if heartbeat is not None:
                            heartbeat_seen = True
                            heartbeat_previous = heartbeat
                            last_heartbeat = heartbeat
                        else:
                            last_heartbeat_error = heartbeat_error
                            stop_reason = heartbeat_error \
                                if heartbeat_error != "missing_heartbeat" \
                                else "missing_heartbeat"
                    break
                stop_reason = "orphan_after_parent_exit"
                break
            # Missing handshake/heartbeat timeouts.
            if handshake_seen is None \
                    and now - spawned_at > policy.handshake_timeout_s:
                stop_reason = "missing_handshake_timeout"
                break
            if handshake_seen is not None and not heartbeat_seen \
                    and now - spawned_at > policy.heartbeat_timeout_s:
                stop_reason = "missing_heartbeat_timeout"
                break
            sleep_fn(min(policy.sample_interval_s,
                         max(0.0, float(deadline) - clock())))
    finally:
        termination = None
        if stop_reason is not None:
            termination = terminate_owned(
                tree, snapshotter, policy.grace_s, signal_fn=signal_fn,
                sleep_fn=sleep_fn, clock=clock)
            try:
                proc.wait(timeout=max(0.1, policy.grace_s))
            except Exception:
                pass
        else:
            try:
                proc.wait(timeout=max(0.1, policy.grace_s))
            except Exception:
                termination = terminate_owned(
                    tree, snapshotter, policy.grace_s, signal_fn=signal_fn,
                    sleep_fn=sleep_fn, clock=clock)
        # If any owned process somehow remains, kill it boundedly.
        if proc.poll() is None:
            extra = terminate_owned(
                tree, snapshotter, min(policy.grace_s, 1.0),
                signal_fn=signal_fn, sleep_fn=sleep_fn, clock=clock)
            if termination is None:
                termination = extra
        sanitize_log_file(log_path, work, ROOT, Path.home())
        final_host = None
        final_host_error = None
        try:
            final_host = host_sampler(clock())
        except Exception as exc:
            final_host_error = type(exc).__name__
        try:
            final_tree = tree.update(snapshotter())
        except Exception:
            final_tree = last_tree or {"owned": [], "owned_count": 0}
        final_row = {
            "schema": TELEMETRY_SCHEMA, "phase": "final",
            "sample": samples, "run_id": run_id,
            "host": safe_json(final_host) if final_host is not None
            else None,
            "host_error": final_host_error,
            "process_tree": safe_json(final_tree),
            "termination": safe_json(termination),
            "finished_utc": utc(clock()),
        }
        append_jsonl_atomic(telemetry_path, final_row)
        telemetry_rows = []
        if telemetry_path.is_file():
            for line in telemetry_path.read_text(
                    encoding="utf-8").splitlines():
                if line.strip():
                    telemetry_rows.append(json.loads(line))
        running_hosts = [row["host"] for row in telemetry_rows
                         if row.get("host")]
        complete = (
            stop_reason is None
            and proc.returncode == 0
            and handshake_seen is not None
            and heartbeat_seen
            and not (termination or {}).get("owned_remaining")
            and not final_tree.get("owned_count")
            and final_host_error is None
        )
        if stop_reason is None and not complete:
            if proc.returncode != 0:
                stop_reason = "worker_exit_nonzero"
            elif handshake_seen is None:
                stop_reason = last_handshake_error or "missing_handshake"
            elif not heartbeat_seen:
                stop_reason = last_heartbeat_error or "missing_heartbeat"
            elif final_tree.get("owned_count"):
                stop_reason = "owned_processes_remaining"
            elif final_host_error is not None:
                stop_reason = "missing_host_telemetry"
            else:
                stop_reason = "incomplete"
        summary = {
            "schema": SCHEMA, "stage": label, "run_id": run_id,
            "status": "complete" if complete else "blocked",
            "stop_reason": stop_reason,
            "spawned": True, "automatic_restart": False,
            "worker_exit_code": proc.returncode,
            "worker_pid": proc.pid, "root_identity": root_identity,
            "samples": samples,
            "heartbeat_seen": heartbeat_seen,
            "heartbeat_last_sequence": (
                last_heartbeat.get("sequence")
                if last_heartbeat else None),
            "heartbeat_last_timestamp": (
                last_heartbeat.get("timestamp")
                if last_heartbeat else None),
            "heartbeat_error": last_heartbeat_error,
            "handshake_seen": handshake_seen is not None,
            "handshake_error": last_handshake_error,
            "admission_admitted": True,
            "policy": policy.as_dict(),
            "min_memory_level_pct": min(
                (float(row["memory_level_pct"]) for row in running_hosts),
                default=None),
            "min_available_memory_bytes": min(
                (float(row["available_memory_bytes"])
                 for row in running_hosts), default=None),
            "max_swap_used_bytes": max(
                (float(row["swap_used_bytes"]) for row in running_hosts),
                default=0),
            "swap_baseline_bytes": baseline_swap,
            "max_swap_growth_bytes": (
                max((float(row["swap_used_bytes"]) for row in running_hosts),
                    default=baseline_swap) - baseline_swap),
            "min_disk_free_bytes": min(
                (float(row["disk_free_bytes"]) for row in running_hosts),
                default=None),
            "max_aggregate_rss_bytes": max(
                (row["process_tree"].get("max_aggregate_rss_bytes", 0)
                 for row in telemetry_rows
                 if isinstance(row.get("process_tree"), dict)), default=0),
            "max_process_rss_bytes": max(
                (row["process_tree"].get("max_process_rss_bytes", 0)
                 for row in telemetry_rows
                 if isinstance(row.get("process_tree"), dict)), default=0),
            "orphans_detected": len(tree.orphans_seen),
            "pid_reuse_events": list(tree.pid_reuse_events),
            "termination": safe_json(termination),
            "buffers": {
                "telemetry_samples": samples,
                "worker_dir": "run-" + run_id,
            },
            "deadline": float(deadline), "deadline_utc": utc(deadline),
            "finished_utc": utc(clock()),
        }
        write_json_atomic(supervisor_path, summary)
    return 0 if summary["status"] == "complete" else 2, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--label", default="stage")
    parser.add_argument("--cap-rss-bytes", type=int, default=None)
    parser.add_argument("--cap-process-rss-bytes", type=int, default=None)
    parser.add_argument("--min-memory-level", type=int, default=None)
    parser.add_argument("--reserve-memory-bytes", type=int, default=None)
    parser.add_argument("--min-disk-free-bytes", type=int, default=None)
    parser.add_argument("--max-swap-growth-bytes", type=int, default=None)
    parser.add_argument("--heartbeat-timeout", type=float, default=None)
    parser.add_argument("--handshake-timeout", type=float, default=None)
    parser.add_argument("--sample-interval", type=float, default=None)
    parser.add_argument("--grace", type=float, default=None)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    values = asdict(SafetyPolicy())
    overrides = {
        "cap_aggregate_rss_bytes": args.cap_rss_bytes,
        "cap_process_rss_bytes": args.cap_process_rss_bytes,
        "min_memory_level_pct": args.min_memory_level,
        "reserve_memory_bytes": args.reserve_memory_bytes,
        "min_disk_free_bytes": args.min_disk_free_bytes,
        "max_swap_growth_bytes": args.max_swap_growth_bytes,
        "heartbeat_timeout_s": args.heartbeat_timeout,
        "handshake_timeout_s": args.handshake_timeout,
        "sample_interval_s": args.sample_interval,
        "grace_s": args.grace,
    }
    for key, value in overrides.items():
        if value is not None:
            values[key] = value
    policy = SafetyPolicy(**values)
    code, summary = supervise_command(
        args.command, args.work, args.deadline, label=args.label,
        policy=policy)
    print(json.dumps({"status": summary["status"],
                      "stop_reason": summary["stop_reason"],
                      "worker_exit_code": summary.get("worker_exit_code"),
                      "samples": summary.get("samples")}, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
