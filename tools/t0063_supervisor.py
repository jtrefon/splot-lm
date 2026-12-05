"""T0063 hardened CPU supervisor and fail-closed worker contract.

Standard library only.  This module replaces the T0061 prototype for new work
without rewriting T0061 evidence.  It launches one owned child in a new session,
samples independent host and process telemetry at <=1 s, and terminates only the
identity-verified owned process group on deadline, host pressure, swap, RSS,
growth, heartbeat, output, scratch or owner-stop violations.

The supervisor is an independent external process guard.  It is not an OS-wide
memory limit, not a GPU/MPS allocator, and not proof that a later MPS workload is
safe.  Polling and killpg cleanup are defence in depth.  A worker can still
escape only if it deliberately changes session/group; the worker contract rejects
that and the remaining limitation is documented in the T0063 evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2
DEFAULT_MAX_RSS = 2 * GIB
DEFAULT_MIN_AVAILABLE = 4 * GIB
DEFAULT_START_AVAILABLE = 6 * GIB
DEFAULT_MAX_SWAP = 3 * GIB
DEFAULT_MAX_SWAP_GROWTH = 1 * GIB
DEFAULT_MAX_RSS_GROWTH_PER_S = 512 * MIB
DEFAULT_MAX_OUTPUT = 4 * MIB
DEFAULT_MAX_LOG = 8 * MIB
DEFAULT_MAX_SCRATCH = 512 * MIB


class InterlockError(ValueError):
    pass


class TelemetryError(RuntimeError):
    pass


def _finite(value, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise InterlockError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise InterlockError(f"{name} must be finite")
    return value


@dataclass(frozen=True)
class Limits:
    deadline_s: float | None = 30.0
    task_window_s: float | None = 60.0
    sample_s: float = 0.25
    max_sample_wall_s: float = 1.0
    max_sample_staleness_s: float = 1.0
    max_owned_rss_bytes: int = DEFAULT_MAX_RSS
    min_available_bytes: int = DEFAULT_MIN_AVAILABLE
    start_available_bytes: int = DEFAULT_START_AVAILABLE
    max_swap_used_bytes: int = DEFAULT_MAX_SWAP
    max_swap_growth_bytes: int = DEFAULT_MAX_SWAP_GROWTH
    max_rss_growth_bytes_per_s: int = DEFAULT_MAX_RSS_GROWTH_PER_S
    heartbeat_timeout_s: float = 5.0
    heartbeat_grace_s: float = 1.0
    grace_s: float = 1.0
    max_output_bytes: int = DEFAULT_MAX_OUTPUT
    max_log_bytes: int = DEFAULT_MAX_LOG
    max_scratch_bytes: int = DEFAULT_MAX_SCRATCH
    completion_driven: bool = False
    progress_stall_s: float = 0.0
    max_pageout_growth: int | None = None
    mps_sample_staleness_s: float = 2.5

    def validate(self) -> None:
        if not isinstance(self.completion_driven, bool):
            raise InterlockError("completion_driven must be boolean")
        sample = _finite(self.sample_s, "sample_s")
        if not (0 < sample <= 1.0):
            raise InterlockError("sample_s must be in (0,1]")
        if self.completion_driven:
            if self.deadline_s is not None or self.task_window_s is not None:
                raise InterlockError(
                    "completion-driven mode does not accept an elapsed "
                    "deadline or task window")
            if not (0 < _finite(self.progress_stall_s,
                                "progress_stall_s") <= 3600):
                raise InterlockError(
                    "progress_stall_s must be in (0,3600]")
            if _finite(self.heartbeat_timeout_s,
                       "heartbeat_timeout_s") <= 0:
                raise InterlockError("heartbeat_timeout_s must be positive")
        else:
            deadline = _finite(self.deadline_s, "deadline_s")
            window = _finite(self.task_window_s, "task_window_s")
            if not (0 < window <= 3600):
                raise InterlockError("task_window_s must be in (0,3600]")
            if not (0 < deadline <= window):
                raise InterlockError(
                    "deadline_s must be positive and <= task_window_s")
            if not (0 < _finite(self.heartbeat_timeout_s,
                                "heartbeat_timeout_s") <= deadline):
                raise InterlockError(
                    "heartbeat_timeout_s must be in (0,deadline]")
        if not (0 < _finite(self.max_sample_wall_s, "max_sample_wall_s") <= 1.0):
            raise InterlockError("max_sample_wall_s must be in (0,1]")
        if not (0 < _finite(self.max_sample_staleness_s, "max_sample_staleness_s") <= 2.0):
            raise InterlockError("max_sample_staleness_s must be in (0,2]")
        if not (0 < int(self.max_owned_rss_bytes) <= DEFAULT_MAX_RSS):
            raise InterlockError("max_owned_rss_bytes must be positive and <=2 GiB")
        if not (DEFAULT_MIN_AVAILABLE <= int(self.min_available_bytes) <= DEFAULT_START_AVAILABLE):
            raise InterlockError("min_available_bytes must be >=4 GiB")
        if not (DEFAULT_START_AVAILABLE <= int(self.start_available_bytes) <= 64 * GIB):
            raise InterlockError("start_available_bytes must be >=6 GiB")
        if int(self.max_swap_used_bytes) <= 0:
            raise InterlockError("max_swap_used_bytes must be positive")
        if int(self.max_swap_growth_bytes) <= 0:
            raise InterlockError("max_swap_growth_bytes must be positive")
        if int(self.max_rss_growth_bytes_per_s) <= 0:
            raise InterlockError("max_rss_growth_bytes_per_s must be positive")
        if not (0 <= _finite(self.heartbeat_grace_s, "heartbeat_grace_s") <= 10):
            raise InterlockError("heartbeat_grace_s must be in [0,10]")
        if not (0 <= _finite(self.grace_s, "grace_s") <= 10):
            raise InterlockError("grace_s must be in [0,10]")
        if not (0 < int(self.max_output_bytes) <= 16 * MIB):
            raise InterlockError("max_output_bytes must be in (0,16 MiB]")
        if not (0 < int(self.max_log_bytes) <= 16 * MIB):
            raise InterlockError("max_log_bytes must be in (0,16 MiB]")
        if not (0 < int(self.max_scratch_bytes) <= DEFAULT_MAX_SCRATCH):
            raise InterlockError("max_scratch_bytes must be in (0,512 MiB]")
        if self.max_pageout_growth is not None:
            if type(self.max_pageout_growth) is not int \
                    or self.max_pageout_growth < 0:
                raise InterlockError(
                    "max_pageout_growth must be a nonnegative integer or None")
        if not (0 < _finite(self.mps_sample_staleness_s,
                            "mps_sample_staleness_s") <= 10):
            raise InterlockError(
                "mps_sample_staleness_s must be in (0,10]")


@dataclass(frozen=True)
class HostSample:
    observed_monotonic: float
    total_bytes: int
    available_bytes: int
    pressure_normal: bool
    pressure_level: int
    swap_used_bytes: int
    latency_s: float
    available_source: str
    pressure_source: str
    level_percent: float
    pageouts: int | None = None
    swapouts: int | None = None


@dataclass(frozen=True)
class GroupMember:
    pid: int
    ppid: int
    pgid: int
    rss_bytes: int
    state: str
    start_time: str


@dataclass(frozen=True)
class GroupSample:
    observed_monotonic: float
    members: tuple
    total_rss_bytes: int


def validate_host_sample(sample: HostSample, now: float, limits: Limits) -> None:
    """Fail closed on stale, future, non-finite or internally inconsistent data."""
    if not isinstance(sample, HostSample):
        raise TelemetryError("host sample type invalid")
    for name in ("observed_monotonic", "latency_s", "level_percent"):
        value = getattr(sample, name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise TelemetryError(f"host sample {name} non-finite")
    if sample.observed_monotonic > now + 1e-6:
        raise TelemetryError("host sample timestamp in the future")
    if now - sample.observed_monotonic > limits.max_sample_staleness_s:
        raise TelemetryError("host sample stale")
    if not (0 <= sample.latency_s <= limits.max_sample_wall_s):
        raise TelemetryError("host sample latency outside bound")
    for name in ("total_bytes", "available_bytes", "swap_used_bytes"):
        value = getattr(sample, name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise TelemetryError(f"host sample {name} non-finite")
    if sample.total_bytes <= 0 or sample.available_bytes < 0:
        raise TelemetryError("host sample memory size invalid")
    if sample.available_bytes > sample.total_bytes:
        raise TelemetryError("host sample available exceeds total")
    if sample.swap_used_bytes < 0:
        raise TelemetryError("host sample swap negative")
    for name in ("pageouts", "swapouts"):
        value = getattr(sample, name)
        if value is not None and (type(value) is not int or value < 0):
            raise TelemetryError(f"host sample {name} invalid")
    if not isinstance(sample.pressure_normal, bool):
        raise TelemetryError("host pressure flag invalid")


class HostTelemetry:
    """Independent host telemetry; never derives available bytes from pressure."""

    def __init__(self, runner=subprocess.run, platform=None):
        self._runner = runner
        self.platform = platform or sys.platform
        if self.platform == "darwin":
            self.total_bytes = int(self._sysctl("hw.memsize"))
        else:
            self.total_bytes = self._linux_meminfo()["MemTotal"] * 1024

    def _run(self, argv):
        started = time.monotonic()
        try:
            out = self._runner(argv, capture_output=True, text=True, timeout=0.4,
                               check=True)
        except Exception as exc:
            raise TelemetryError(f"telemetry command failed: {Path(argv[0]).name}") from exc
        elapsed = time.monotonic() - started
        if elapsed > 0.75:
            raise TelemetryError("telemetry subprocess exceeded 0.75 s")
        return out.stdout

    def _sysctl(self, name: str) -> str:
        value = self._run(["/usr/sbin/sysctl", "-n", name]).strip()
        if not value:
            raise TelemetryError(f"sysctl {name} empty")
        return value

    @staticmethod
    def _linux_meminfo(path=Path("/proc/meminfo")) -> dict:
        values = {}
        try:
            lines = path.read_text().splitlines()
        except Exception as exc:
            raise TelemetryError("linux meminfo unavailable") from exc
        for line in lines:
            key, rest = line.split(":", 1)
            values[key] = int(rest.split()[0])
        if "MemTotal" not in values or "MemAvailable" not in values:
            raise TelemetryError("linux meminfo incomplete")
        return values

    @staticmethod
    def _parse_vm_stat(text: str):
        match = __import__("re").search(r"page size of (\d+) bytes", text)
        if not match:
            raise TelemetryError("vm_stat page size missing")
        page = int(match.group(1))
        values = {}
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            digits = "".join(ch for ch in rest.split(".")[0] if ch.isdigit())
            if digits:
                values[key.strip()] = int(digits)
        required = ("Pages free", "Pages inactive", "Pages speculative",
                    "Pages wired down", "Pages active")
        if any(k not in values for k in required):
            raise TelemetryError("vm_stat fields incomplete")
        return page, values

    def sample(self) -> HostSample:
        started = time.monotonic()
        pageouts = swapouts = None
        if self.platform == "darwin":
            page, vm = self._parse_vm_stat(self._run(["/usr/bin/vm_stat"]))
            pageouts = int(vm["Pageouts"]) if "Pageouts" in vm else None
            swapouts = int(vm["Swapouts"]) if "Swapouts" in vm else None
            # Conservative reclaimable estimate.  Purgeable pages are excluded
            # because their accounting overlaps other VM categories.
            available = (vm["Pages free"] + vm["Pages inactive"] +
                         vm["Pages speculative"]) * page
            raw_level = self._sysctl("kern.memorystatus_vm_pressure_level")
            try:
                pressure_level = int(raw_level)
            except ValueError as exc:
                raise TelemetryError("invalid vm pressure level") from exc
            # 1 = normal, 2 = warning, 4 = critical on installed macOS.
            pressure_normal = pressure_level == 1
            level_raw = self._sysctl("kern.memorystatus_level")
            try:
                level = float(level_raw)
            except ValueError as exc:
                raise TelemetryError("invalid memorystatus level") from exc
            if not math.isfinite(level) or not (0 <= level <= 100):
                raise TelemetryError("memorystatus level out of range")
            swap_text = self._sysctl("vm.swapusage")
            import re
            match = re.search(r"used\s*=\s*([0-9.]+)M", swap_text)
            if not match:
                raise TelemetryError("swap usage missing")
            swap_used = int(float(match.group(1)) * MIB)
            available_source = "darwin_vm_stat_free_inactive_speculative"
            pressure_source = "darwin_kern_memorystatus_vm_pressure_level"
        else:
            info = self._linux_meminfo()
            available = info["MemAvailable"] * 1024
            swap_used = max(0, (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) * 1024)
            level = 100.0 * available / max(self.total_bytes, 1)
            pressure_level = 1 if available >= 0.25 * self.total_bytes else 2
            pressure_normal = pressure_level == 1
            available_source = "linux_meminfo_memavailable"
            pressure_source = "linux_memavailable_fraction_fallback"
        latency = time.monotonic() - started
        if latency > 0.75:
            raise TelemetryError("aggregate host telemetry exceeded 0.75 s")
        return HostSample(time.monotonic(), self.total_bytes, int(available),
                          bool(pressure_normal), int(pressure_level),
                          int(swap_used), latency, available_source,
                          pressure_source, float(level), pageouts, swapouts)


class GroupTelemetry:
    """Read-only process-group membership and RSS via ps."""

    def __init__(self, runner=subprocess.run):
        self._runner = runner

    def snapshot(self, pgid: int) -> GroupSample:
        started = time.monotonic()
        try:
            out = self._runner(["ps", "-Ao", "pid=,ppid=,pgid=,rss=,stat=,lstart="],
                               capture_output=True, text=True, timeout=0.4, check=True)
        except Exception as exc:
            raise TelemetryError("process-group telemetry failed") from exc
        members = []
        for line in out.stdout.splitlines():
            parts = line.split(None, 5)
            if len(parts) != 6:
                continue
            try:
                pid, ppid, group, rss_kb = (int(parts[i]) for i in range(4))
            except ValueError:
                continue
            if group != pgid:
                continue
            members.append(GroupMember(pid, ppid, group, rss_kb * 1024,
                                       parts[4], parts[5].strip()))
        if time.monotonic() - started > 0.75:
            raise TelemetryError("process-group telemetry exceeded 0.75 s")
        return GroupSample(time.monotonic(), tuple(members),
                           sum(m.rss_bytes for m in members))


def _scratch_bytes(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
        except OSError:
            continue
    return total


class Supervisor:
    """Owned-group supervisor with an independent deadline/stop watchdog."""

    def __init__(self, limits: Limits, telemetry=None, group_telemetry=None,
                 clock=time.monotonic, sleep=time.sleep):
        limits.validate()
        self.limits = limits
        self.telemetry = telemetry or HostTelemetry()
        self.group_telemetry = group_telemetry or GroupTelemetry()
        self.clock = clock
        self.sleep = sleep
        self._identities: dict[int, str] = {}

    def preflight(self) -> dict:
        if not hasattr(self.telemetry, "sample"):
            return {"allowed": False, "blockers": ["telemetry_unavailable"],
                    "error": "telemetry has no sample method", "sample": None,
                    "limits": asdict(self.limits)}
        try:
            sample = self.telemetry.sample()
            now = self.clock()
            validate_host_sample(sample, now, self.limits)
        except Exception as exc:
            return {"allowed": False, "blockers": ["telemetry_missing"],
                    "error": f"{type(exc).__name__}: {exc}", "sample": None,
                    "limits": asdict(self.limits)}
        blockers = []
        if sample.available_bytes < self.limits.start_available_bytes:
            blockers.append("start_available_below_6GiB")
        if not sample.pressure_normal:
            blockers.append("host_pressure_not_normal")
        if sample.swap_used_bytes > self.limits.max_swap_used_bytes:
            blockers.append("swap_above_limit")
        if self.limits.max_pageout_growth is not None \
                and sample.pageouts is None:
            blockers.append("pageouts_unavailable")
        return {"allowed": not blockers, "blockers": blockers,
                "sample": asdict(sample), "limits": asdict(self.limits),
                "validated_at_monotonic": now}

    def run_contract(self, contract: "WorkerContract", *, cwd=None, env=None,
                     stdout_path=None, stderr_path=None, log_path=None,
                     progress_path=None, owner_stop_path=None, scratch_dir=None) -> dict:
        validate_worker_contract(contract)
        worker = Path(contract.worker_path)
        if not worker.is_file():
            raise InterlockError("worker path missing")
        digest = hashlib.sha256(worker.read_bytes()).hexdigest()
        if digest != contract.worker_sha256:
            raise InterlockError("worker hash mismatch")
        if contract.argv and contract.argv[0] not in ("", sys.executable):
            raise InterlockError("worker contract may not select an arbitrary interpreter")
        argv = [sys.executable, str(worker)] + list(contract.worker_args)
        return self.run(argv, cwd=cwd, env=env, stdout_path=stdout_path,
                        stderr_path=stderr_path, log_path=log_path,
                        progress_path=progress_path, owner_stop_path=owner_stop_path,
                        scratch_dir=scratch_dir, contract=contract)

    def run(self, argv, *, cwd=None, env=None, stdout_path=None, stderr_path=None,
            log_path=None, progress_path=None, owner_stop_path=None,
            scratch_dir=None, contract=None) -> dict:
        if isinstance(argv, str):
            raise InterlockError("argv must be a list, not a shell string")
        if not argv or not all(isinstance(x, str) and x for x in argv):
            raise InterlockError("nonempty string argv required")
        if any(ch in argv[0] for ch in "<>|&;`$"):
            raise InterlockError("shell metacharacters are not accepted")
        log_path = Path(log_path) if log_path else None
        progress_path = Path(progress_path) if progress_path else None
        owner_stop_path = Path(owner_stop_path) if owner_stop_path else None
        scratch_dir = Path(scratch_dir) if scratch_dir else None
        if self.limits.completion_driven and progress_path is None:
            raise InterlockError(
                "completion-driven mode requires a progress path")
        stale_progress_removed = False
        if self.limits.completion_driven and progress_path is not None \
                and progress_path.exists():
            progress_path.unlink()
            stale_progress_removed = True
        if owner_stop_path and owner_stop_path.exists():
            result = {"status": "blocked", "reason": ["owner_stop_present"],
                      "preflight": None, "pid": None, "pgid": None,
                      "exit_code": None, "max_owned_rss_bytes": 0,
                      "samples": 0, "log_path": str(log_path) if log_path else None}
            self._log(log_path, {"event": "blocked", **result})
            return result
        pre = self.preflight()
        if not pre["allowed"]:
            result = {"status": "blocked", "reason": pre["blockers"],
                      "preflight": pre, "pid": None, "pgid": None,
                      "exit_code": None, "max_owned_rss_bytes": 0,
                      "samples": 0, "log_path": str(log_path) if log_path else None}
            self._log(log_path, {"event": "blocked", **result})
            return result
        stdout_path = Path(stdout_path) if stdout_path else None
        stderr_path = Path(stderr_path) if stderr_path else None
        for path in (stdout_path, stderr_path):
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
        out = err = None
        child = None
        pgid = None
        start = self.clock()
        self._run_started_at = start
        max_rss = 0
        samples = 0
        reason = None
        status = "failed"
        exit_code = None
        watchdog_stop = threading.Event()
        watch = {"trigger": None, "at": None}
        baseline_swap = pre["sample"]["swap_used_bytes"]
        baseline_pageouts = pre["sample"].get("pageouts")
        baseline_swapouts = pre["sample"].get("swapouts")
        start_available = pre["sample"]["available_bytes"]
        history = []
        progress_state = {"value": None, "stage": None, "at": start,
                          "updates": 0}
        try:
            out = stdout_path.open("wb") if stdout_path else subprocess.DEVNULL
            err = stderr_path.open("wb") if stderr_path else subprocess.DEVNULL
            child = subprocess.Popen(argv, cwd=cwd, env=env, stdout=out, stderr=err,
                                     start_new_session=True, close_fds=True, shell=False)
            pgid = os.getpgid(child.pid)
            if pgid != child.pid:
                raise InterlockError("child did not become process-group leader")
            self._capture_identity(pgid)
            self._log(log_path, {"event": "launch", "pid": child.pid, "pgid": pgid,
                                 "monotonic": start, "limits": asdict(self.limits),
                                 "preflight": pre,
                                 "worker_contract": asdict(contract) if contract else None})
            threading.Thread(target=self._watchdog,
                             args=(start, owner_stop_path, watchdog_stop, watch),
                             daemon=True).start()
            while True:
                if child.poll() is not None:
                    status = "completed" if child.returncode == 0 else "failed"
                    reason = f"exit_{child.returncode}"
                    break
                now = self.clock()
                if watchdog_stop.is_set():
                    status, reason = "terminated", watch["trigger"] or "watchdog"
                    break
                if not self.limits.completion_driven \
                        and now - start >= self.limits.deadline_s:
                    status, reason = "terminated", "deadline"
                    break
                sample_started = self.clock()
                try:
                    sample = self.telemetry.sample()
                    group = self.group_telemetry.snapshot(pgid)
                except Exception as exc:
                    status, reason = "terminated", "telemetry_error"
                    self._log(log_path, {"event": "telemetry_error",
                                         "error": f"{type(exc).__name__}: {exc}"})
                    break
                sample_wall = self.clock() - sample_started
                if sample_wall > self.limits.max_sample_wall_s:
                    status, reason = "terminated", "telemetry_latency"
                    break
                try:
                    validate_host_sample(sample, self.clock(), self.limits)
                except Exception as exc:
                    status, reason = "terminated", "telemetry_invalid"
                    self._log(log_path, {"event": "telemetry_invalid",
                                         "error": f"{type(exc).__name__}: {exc}"})
                    break
                self._capture_identity(pgid, group)
                samples += 1
                max_rss = max(max_rss, group.total_rss_bytes)
                history.append((self.clock(), group.total_rss_bytes))
                if group.total_rss_bytes > self.limits.max_owned_rss_bytes:
                    status, reason = "terminated", "owned_rss_cap"
                    break
                if group.total_rss_bytes == 0:
                    # The child can exit between the poll at the top of the
                    # loop and the ps snapshot. A zombie has zero RSS. Only
                    # a confirmed Popen exit may turn this into completion;
                    # missing telemetry for a live child remains fail-closed.
                    code = child.poll()
                    if watchdog_stop.is_set():
                        status, reason = "terminated", watch["trigger"] or "watchdog"
                    elif code is not None:
                        status = "completed" if code == 0 else "failed"
                        reason = f"exit_{code}"
                    else:
                        status, reason = "terminated", "owned_group_missing"
                    break
                if sample.available_bytes < self.limits.min_available_bytes:
                    status, reason = "terminated", "host_available_below_4GiB"
                    break
                if not sample.pressure_normal:
                    status, reason = "terminated", "host_pressure_not_normal"
                    break
                if sample.swap_used_bytes > self.limits.max_swap_used_bytes:
                    status, reason = "terminated", "swap_above_limit"
                    break
                if sample.swap_used_bytes - baseline_swap > self.limits.max_swap_growth_bytes:
                    status, reason = "terminated", "swap_growth"
                    break
                if self.limits.max_pageout_growth is not None:
                    if sample.pageouts is None \
                            or baseline_pageouts is None:
                        status, reason = "terminated", "pageouts_unavailable"
                        break
                    if sample.pageouts < baseline_pageouts:
                        status, reason = "terminated", "pageout_counter_regressed"
                        break
                    if sample.pageouts - baseline_pageouts \
                            > self.limits.max_pageout_growth:
                        status, reason = "terminated", "pageout_growth"
                        break
                if sample.swapouts is not None and baseline_swapouts is not None \
                        and sample.swapouts < baseline_swapouts:
                    status, reason = "terminated", "swapout_counter_regressed"
                    break
                if self._rss_growth_exceeded(history):
                    status, reason = "terminated", "rss_growth"
                    break
                if owner_stop_path and owner_stop_path.exists():
                    status, reason = "terminated", "owner_stop"
                    break
                if progress_path is not None:
                    progress = None
                    ok, hb_reason, stage, progress = self._heartbeat_state(
                        progress_path, now,
                        expected_pid=child.pid
                        if self.limits.completion_driven else None)
                    if not ok:
                        status, reason = "terminated", hb_reason
                        break
                    if self.limits.completion_driven:
                        if progress is None:
                            if stage is None and now - start \
                                    <= self.limits.heartbeat_grace_s:
                                pass
                            else:
                                status, reason = (
                                    "terminated", "progress_field_missing")
                                break
                        if progress_state["value"] is None:
                            progress_state.update(
                                value=progress, stage=stage, at=now,
                                updates=progress_state["updates"] + 1)
                        elif progress < progress_state["value"]:
                            status, reason = (
                                "terminated", "progress_regressed")
                            break
                        elif progress > progress_state["value"] \
                                or stage != progress_state["stage"]:
                            progress_state.update(
                                value=progress, stage=stage, at=now,
                                updates=progress_state["updates"] + 1)
                        elif now - progress_state["at"] \
                                > self.limits.progress_stall_s:
                            status, reason = (
                                "terminated", "progress_stalled")
                            break
                else:
                    stage = None
                if self._size_exceeded(stdout_path, self.limits.max_output_bytes):
                    status, reason = "terminated", "stdout_cap"
                    break
                if self._size_exceeded(stderr_path, self.limits.max_output_bytes):
                    status, reason = "terminated", "stderr_cap"
                    break
                if log_path and self._size_exceeded(log_path, self.limits.max_log_bytes):
                    status, reason = "terminated", "log_cap"
                    break
                if scratch_dir and scratch_dir.exists():
                    try:
                        if _scratch_bytes(scratch_dir) > self.limits.max_scratch_bytes:
                            status, reason = "terminated", "scratch_cap"
                            break
                    except OSError:
                        status, reason = "terminated", "scratch_unreadable"
                        break
                self._log(log_path, {"event": "sample", "t": self.clock() - start,
                                     "rss": group.total_rss_bytes,
                                     "available": sample.available_bytes,
                                     "level": sample.level_percent,
                                     "pressure": sample.pressure_level,
                                     "swap": sample.swap_used_bytes,
                                     "pageouts": sample.pageouts,
                                     "swapouts": sample.swapouts,
                                     "sample_wall": sample_wall,
                                     "stage": stage,
                                     "progress": (progress_state["value"]
                                                  if self.limits.completion_driven
                                                  else None),
                                     "progress_updates":
                                         progress_state["updates"],
                                     "members": len(group.members)})
                if self.limits.completion_driven:
                    self.sleep(self.limits.sample_s)
                else:
                    remaining = self.limits.deadline_s - (
                        self.clock() - start)
                    self.sleep(min(self.limits.sample_s,
                                   max(0.01, remaining)))
        except KeyboardInterrupt:
            status, reason = "interrupted", "keyboard_interrupt"
            self._log(log_path, {"event": "interrupt", "t": self.clock() - start})
            raise
        except InterlockError:
            status, reason = "error", "interlock_error"
            raise
        except Exception as exc:
            status, reason = "error", f"supervisor_error:{type(exc).__name__}"
            self._log(log_path, {"event": "error",
                                 "error": f"{type(exc).__name__}: {exc}"})
        finally:
            watchdog_stop.set()
            cleanup = {"remaining": None, "terminated": False}
            if child is not None and pgid is not None:
                try:
                    cleanup = self._cleanup_group(child, pgid)
                except Exception as exc:
                    cleanup = {"remaining": None, "terminated": False,
                               "error": f"{type(exc).__name__}: {exc}"}
                try:
                    exit_code = child.wait(timeout=max(0.2, self.limits.grace_s + 1))
                except Exception:
                    exit_code = child.poll()
                if status == "completed" and exit_code not in (0, None):
                    status = "failed"
                if status == "completed" and cleanup.get("remaining") != 0:
                    status = "terminated"
                    reason = ("cleanup_unverified" if cleanup.get("remaining") is None
                              else "descendants_remaining")
            for stream in (out, err):
                if stream not in (None, subprocess.DEVNULL):
                    try:
                        stream.close()
                    except Exception:
                        pass
            result = {"status": status, "reason": reason, "pid": child.pid if child else None,
                      "pgid": pgid, "exit_code": exit_code,
                      "max_owned_rss_bytes": max_rss, "samples": samples,
                      "max_owned_rss_scope":
                          "supervisor interval samples, not process "
                          "lifetime HWM",
                      "elapsed_s": self.clock() - start, "cleanup": cleanup,
                      "completion_driven": self.limits.completion_driven,
                      "progress_updates": progress_state["updates"],
                      "final_progress": progress_state["value"],
                      "stale_progress_removed": stale_progress_removed,
                      "start_available_bytes": start_available,
                      "baseline_swap_bytes": baseline_swap,
                      "baseline_pageouts": baseline_pageouts,
                      "baseline_swapouts": baseline_swapouts,
                      "stdout_path": str(stdout_path) if stdout_path else None,
                      "stderr_path": str(stderr_path) if stderr_path else None,
                      "log_path": str(log_path) if log_path else None}
            self._log(log_path, {"event": "stop", **result})
        return result

    def _watchdog(self, start, owner_stop_path, stop_event, watch):
        while not stop_event.wait(0.1):
            if not self.limits.completion_driven \
                    and self.clock() - start >= self.limits.deadline_s:
                watch["trigger"], watch["at"] = "deadline", self.clock()
                stop_event.set()
                return
            if owner_stop_path and owner_stop_path.exists():
                watch["trigger"], watch["at"] = "owner_stop", self.clock()
                stop_event.set()
                return

    def _capture_identity(self, pgid, group=None):
        group = group or self.group_telemetry.snapshot(pgid)
        for member in group.members:
            if member.pgid == pgid:
                self._identities.setdefault(member.pid, member.start_time)

    def _known_members(self, group):
        return [m for m in group.members
                if self._identities.get(m.pid) == m.start_time]

    def _rss_growth_exceeded(self, history):
        if len(history) < 3:
            return False
        t_now, rss_now = history[-1]
        for t_old, rss_old in reversed(history[:-1]):
            elapsed = max(t_now - t_old, 1e-9)
            if elapsed >= 0.2:
                rate = (rss_now - rss_old) / elapsed
                return rate > self.limits.max_rss_growth_bytes_per_s
        return False

    @staticmethod
    def _size_exceeded(path, limit):
        try:
            return path is not None and path.exists() and path.stat().st_size > limit
        except OSError:
            return False

    def _heartbeat_state(self, path, now, expected_pid=None):
        path = Path(path)
        if not path.exists():
            # A short startup grace is allowed; after that the heartbeat is mandatory.
            if now - self._started_at > self.limits.heartbeat_grace_s:
                return False, "progress_missing", None, None
            return True, None, None, None
        try:
            payload = json.loads(path.read_text())
        except Exception:
            return False, "progress_invalid", None, None
        if not isinstance(payload, dict) or not isinstance(payload.get("stage"), str) or not payload["stage"]:
            return False, "progress_stage_missing", None, None
        if expected_pid is not None:
            if type(payload.get("pid")) is not int:
                return False, "progress_pid_missing", None, None
            if payload["pid"] != expected_pid:
                return False, "progress_owner_mismatch", None, None
        stamp = payload.get("updated_monotonic")
        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
            return False, "progress_timestamp_invalid", None, None
        if stamp > now + 0.25:
            return False, "progress_timestamp_future", None, None
        if now - stamp > self.limits.heartbeat_timeout_s:
            return False, "progress_stale", None, None
        progress = payload.get("progress")
        if progress is not None:
            if type(progress) is not int or progress < 0:
                return False, "progress_field_invalid", payload["stage"], None
        elif self.limits.completion_driven:
            return False, "progress_field_missing", payload["stage"], None
        return True, None, payload["stage"], progress

    def _heartbeat(self, path, now, expected_pid=None):
        ok, reason, stage, _ = self._heartbeat_state(
            path, now, expected_pid=expected_pid)
        return ok, reason, stage

    def _cleanup_group(self, child, pgid):
        """Terminate only identity-verified owned members; verify none remain."""
        # Reap our own leader if it exited. A zombie cannot be killed by
        # SIGTERM/SIGKILL; leaving it unreaped makes cleanup falsely report
        # a surviving member. Still inspect and clean up actual descendants.
        child.poll()
        group = self.group_telemetry.snapshot(pgid)
        self._capture_identity(pgid, group)
        known = self._known_members(group)
        if not known:
            return {"remaining": 0, "terminated": False, "identity_verified": True}
        terminated = False
        self._signal_known(pgid, known, signal.SIGTERM)
        terminated = True
        deadline = self.clock() + self.limits.grace_s
        while self.clock() < deadline:
            child.poll()
            group = self.group_telemetry.snapshot(pgid)
            self._capture_identity(pgid, group)
            if not self._known_members(group):
                return {"remaining": 0, "terminated": terminated,
                        "identity_verified": True}
            self.sleep(0.05)
        child.poll()
        group = self.group_telemetry.snapshot(pgid)
        self._capture_identity(pgid, group)
        known = self._known_members(group)
        if known:
            self._signal_known(pgid, known, signal.SIGKILL)
        end = self.clock() + 1.0
        while self.clock() < end:
            child.poll()
            group = self.group_telemetry.snapshot(pgid)
            self._capture_identity(pgid, group)
            if not self._known_members(group):
                return {"remaining": 0, "terminated": True, "identity_verified": True}
            self.sleep(0.05)
        child.poll()
        group = self.group_telemetry.snapshot(pgid)
        return {"remaining": len(self._known_members(group)), "terminated": terminated,
                "identity_verified": True, "members": [asdict(m) for m in group.members]}

    def _signal_known(self, pgid, known, sig):
        leader = any(m.pid == pgid and self._identities.get(m.pid) == m.start_time
                     for m in known)
        if leader and all(self._identities.get(m.pid) == m.start_time
                          for m in self.group_telemetry.snapshot(pgid).members):
            try:
                os.killpg(pgid, sig)
                return
            except (ProcessLookupError, PermissionError):
                pass
        for member in known:
            if self._identities.get(member.pid) == member.start_time:
                try:
                    os.kill(member.pid, sig)
                except ProcessLookupError:
                    pass

    @property
    def _started_at(self):
        # Set by run() via a per-call attribute; kept as a property for clarity.
        return getattr(self, "_run_started_at", 0.0)

    def _log(self, path, record):
        if not path:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


@dataclass(frozen=True)
class WorkerContract:
    task_id: str
    worker_path: str
    worker_sha256: str
    device: str = "cpu"
    allow_subprocess: bool = False
    allow_session_change: bool = False
    argv: tuple = (sys.executable,)
    worker_args: tuple = ()


def validate_worker_contract(contract: WorkerContract) -> None:
    if not isinstance(contract, WorkerContract):
        raise InterlockError("worker contract type invalid")
    if not contract.task_id or not contract.worker_path or not contract.worker_sha256:
        raise InterlockError("worker contract identity incomplete")
    if len(contract.worker_sha256) != 64 or any(c not in "0123456789abcdef" for c in contract.worker_sha256.lower()):
        raise InterlockError("worker sha256 invalid")
    if contract.allow_subprocess:
        raise InterlockError("worker contract may not allow subprocess escape")
    if contract.allow_session_change:
        raise InterlockError("worker contract may not allow session/group changes")
    if contract.device not in ("cpu", "mps"):
        raise InterlockError("worker device unapproved")


def limits_from_dict(data: dict) -> Limits:
    allowed = {f.name for f in Limits.__dataclass_fields__.values()}
    unknown = set(data) - allowed
    if unknown:
        raise InterlockError("unknown limit fields: " + ",".join(sorted(unknown)))
    return Limits(**data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contract", type=Path, required=True)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--log", type=Path)
    p.add_argument("--progress", type=Path)
    p.add_argument("--owner-stop", type=Path)
    p.add_argument("--stdout", type=Path)
    p.add_argument("--stderr", type=Path)
    p.add_argument("--scratch", type=Path)
    a = p.parse_args()
    data = json.loads(a.contract.read_text())
    limits = limits_from_dict(data.get("limits", {}))
    worker = a.worker
    contract = WorkerContract(
        task_id=data["task_id"], worker_path=str(worker),
        worker_sha256=data.get("worker_sha256") or hashlib.sha256(worker.read_bytes()).hexdigest(),
        device=data.get("device", "cpu"),
        allow_subprocess=bool(data.get("allow_subprocess", False)),
        allow_session_change=bool(data.get("allow_session_change", False)),
        argv=(sys.executable,), worker_args=tuple(data.get("worker_args", [])))
    result = Supervisor(limits).run_contract(
        contract, cwd=Path.cwd(), log_path=a.log, progress_path=a.progress,
        owner_stop_path=a.owner_stop, stdout_path=a.stdout, stderr_path=a.stderr,
        scratch_dir=a.scratch)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
