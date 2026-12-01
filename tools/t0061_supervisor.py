"""T0061 independent CPU resource supervisor and fail-closed launch interlock.

Standard library only. The supervisor launches an owned child in a new process
group, samples read-only host/process telemetry at <=1 s, and terminates only
that group on deadline, RSS, host-availability, swap, progress or owner-stop
violations. It is a CPU development gate, not proof of OS-wide memory isolation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2
DEFAULT_MAX_RSS = 2 * GIB
DEFAULT_MIN_AVAILABLE = 4 * GIB
DEFAULT_START_AVAILABLE = 6 * GIB
DEFAULT_MAX_SWAP = 3 * GIB
DEFAULT_MPS_CAP = 4 * GIB


class InterlockError(ValueError):
    pass


class TelemetryError(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    deadline_s: float = 30.0
    sample_s: float = 0.25
    max_owned_rss_bytes: int = DEFAULT_MAX_RSS
    min_available_bytes: int = DEFAULT_MIN_AVAILABLE
    start_available_bytes: int = DEFAULT_START_AVAILABLE
    max_swap_used_bytes: int = DEFAULT_MAX_SWAP
    heartbeat_timeout_s: float = 10.0
    heartbeat_grace_s: float = 5.0
    grace_s: float = 2.0
    max_output_bytes: int = 4 * MIB

    def validate(self) -> None:
        if not (0 < self.deadline_s <= 3600):
            raise InterlockError("deadline_s must be finite and <=3600")
        if not (0 < self.sample_s <= 1.0):
            raise InterlockError("sample_s must be in (0,1]")
        if not (0 < self.max_owned_rss_bytes <= DEFAULT_MAX_RSS):
            raise InterlockError("max_owned_rss_bytes must be positive and <=2 GiB")
        if self.min_available_bytes < DEFAULT_MIN_AVAILABLE:
            raise InterlockError("min_available_bytes must be >=4 GiB")
        if self.start_available_bytes < self.min_available_bytes:
            raise InterlockError("start_available_bytes must be >= min_available_bytes")
        if self.max_swap_used_bytes <= 0:
            raise InterlockError("max_swap_used_bytes must be positive")
        if self.heartbeat_timeout_s <= 0 or self.heartbeat_grace_s < 0:
            raise InterlockError("heartbeat limits invalid")
        if self.grace_s < 0 or self.max_output_bytes <= 0:
            raise InterlockError("grace/output limits invalid")


@dataclass
class HostSample:
    monotonic: float
    total_bytes: int
    available_bytes: int
    level_percent: float
    swap_used_bytes: int
    pressure_normal: bool


class HostTelemetry:
    """Read-only host and owned-process-group telemetry."""

    def __init__(self):
        if sys.platform == "darwin":
            self.total_bytes = int(self._sysctl("hw.memsize"))
        else:
            self.total_bytes = self._linux_meminfo()["MemTotal"] * 1024

    @staticmethod
    def _sysctl(name: str) -> str:
        try:
            out = subprocess.run(["sysctl", "-n", name], capture_output=True,
                                 text=True, timeout=2, check=True)
        except Exception as exc:
            raise TelemetryError(f"sysctl {name} failed: {type(exc).__name__}") from exc
        value = out.stdout.strip()
        if not value:
            raise TelemetryError(f"sysctl {name} empty")
        return value

    @staticmethod
    def _linux_meminfo() -> dict:
        values = {}
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, rest = line.split(":", 1)
                values[key] = int(rest.split()[0])
        except Exception as exc:
            raise TelemetryError("linux meminfo unavailable") from exc
        if "MemTotal" not in values or "MemAvailable" not in values:
            raise TelemetryError("linux meminfo incomplete")
        return values

    def sample(self) -> HostSample:
        if sys.platform == "darwin":
            try:
                level = float(self._sysctl("kern.memorystatus_level"))
            except (TypeError, ValueError) as exc:
                raise TelemetryError("invalid memorystatus level") from exc
            if not math.isfinite(level) or not (0 <= level <= 100):
                raise TelemetryError("memorystatus level out of range")
            try:
                swap = self._sysctl("vm.swapusage")
                match = re.search(r"used\s*=\s*([0-9.]+)M", swap)
                if not match:
                    raise TelemetryError("swap usage missing")
                swap_used = int(float(match.group(1)) * MIB)
            except Exception as exc:
                if isinstance(exc, TelemetryError):
                    raise
                raise TelemetryError("swap telemetry failed") from exc
            available = int(self.total_bytes * level / 100.0)
        else:
            info = self._linux_meminfo()
            available = info["MemAvailable"] * 1024
            level = 100.0 * available / max(self.total_bytes, 1)
            swap_used = max(0, (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) * 1024)
        return HostSample(time.monotonic(), self.total_bytes, available,
                          level, swap_used, level >= 25.0)

    def owned_rss_bytes(self, pgid: int) -> int:
        try:
            out = subprocess.run(["ps", "-Ao", "pgid=,rss="], capture_output=True,
                                 text=True, timeout=2, check=True)
        except Exception as exc:
            raise TelemetryError("process-tree telemetry failed") from exc
        total = 0
        found = False
        for line in out.stdout.splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                group, rss_kb = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if group == pgid:
                total += rss_kb * 1024
                found = True
        if not found:
            raise TelemetryError("owned process group not found")
        return total


class Supervisor:
    def __init__(self, limits: Limits, telemetry=None, clock=time.monotonic):
        limits.validate()
        self.limits = limits
        self.telemetry = telemetry or HostTelemetry()
        self.clock = clock

    def preflight(self) -> dict:
        try:
            sample = self.telemetry.sample()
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
        return {"allowed": not blockers, "blockers": blockers,
                "sample": asdict(sample), "limits": asdict(self.limits)}

    def run(self, argv, *, cwd=None, env=None, stdout_path=None, stderr_path=None,
            log_path=None, progress_path=None, owner_stop_path=None) -> dict:
        pre = self.preflight()
        log_path = Path(log_path) if log_path else None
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
        out = stdout_path.open("wb") if stdout_path else subprocess.DEVNULL
        err = stderr_path.open("wb") if stderr_path else subprocess.DEVNULL
        child = subprocess.Popen(argv, cwd=cwd, env=env, stdout=out, stderr=err,
                                 start_new_session=True, close_fds=True)
        pgid = os.getpgid(child.pid)
        start = self.clock()
        max_rss = 0
        samples = 0
        reason = None
        status = "failed"
        self._log(log_path, {"event": "launch", "pid": child.pid, "pgid": pgid,
                             "limits": asdict(self.limits), "preflight": pre})
        try:
            while True:
                rc = child.poll()
                if rc is not None:
                    status = "completed" if rc == 0 else "failed"
                    reason = f"exit_{rc}"
                    break
                now = self.clock()
                if now - start > self.limits.deadline_s:
                    status, reason = "terminated", "deadline"
                    break
                try:
                    sample = self.telemetry.sample()
                    rss = self.telemetry.owned_rss_bytes(pgid)
                except Exception:
                    status, reason = "terminated", "telemetry_missing"
                    break
                samples += 1
                max_rss = max(max_rss, rss)
                if rss > self.limits.max_owned_rss_bytes:
                    status, reason = "terminated", "owned_rss_cap"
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
                if owner_stop_path and Path(owner_stop_path).exists():
                    status, reason = "terminated", "owner_stop"
                    break
                if progress_path:
                    p = Path(progress_path)
                    if not p.exists():
                        if now - start > self.limits.heartbeat_grace_s:
                            status, reason = "terminated", "progress_missing"
                            break
                    else:
                        try:
                            payload = json.loads(p.read_text())
                            stamp = float(payload.get("updated_monotonic"))
                            if not math.isfinite(stamp) or now - stamp > self.limits.heartbeat_timeout_s:
                                status, reason = "terminated", "progress_stale"
                                break
                        except Exception:
                            status, reason = "terminated", "progress_invalid"
                            break
                if stdout_path and stdout_path.exists() and stdout_path.stat().st_size > self.limits.max_output_bytes:
                    status, reason = "terminated", "stdout_cap"
                    break
                if stderr_path and stderr_path.exists() and stderr_path.stat().st_size > self.limits.max_output_bytes:
                    status, reason = "terminated", "stderr_cap"
                    break
                self._log(log_path, {"event": "sample", "t": now - start,
                                     "rss": rss, "available": sample.available_bytes,
                                     "level": sample.level_percent,
                                     "swap": sample.swap_used_bytes})
                time.sleep(min(self.limits.sample_s, max(0.01, self.limits.deadline_s - (now - start))))
            if status in ("terminated", "failed") and child.poll() is None:
                self._terminate(child, pgid)
            try:
                exit_code = child.wait(timeout=self.limits.grace_s + 1)
            except subprocess.TimeoutExpired:
                self._terminate(child, pgid)
                exit_code = child.wait(timeout=2)
            if status == "completed" and exit_code != 0:
                status = "failed"
            result = {"status": status, "reason": reason, "pid": child.pid,
                      "pgid": pgid, "exit_code": exit_code,
                      "max_owned_rss_bytes": max_rss, "samples": samples,
                      "elapsed_s": self.clock() - start,
                      "stdout_path": str(stdout_path) if stdout_path else None,
                      "stderr_path": str(stderr_path) if stderr_path else None,
                      "log_path": str(log_path) if log_path else None}
            self._log(log_path, {"event": "stop", **result})
            return result
        finally:
            if stdout_path:
                out.close()
            if stderr_path:
                err.close()

    def _terminate(self, child, pgid):
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = self.clock() + self.limits.grace_s
        while child.poll() is None and self.clock() < deadline:
            time.sleep(0.05)
        if child.poll() is None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    @staticmethod
    def _log(path, record):
        if not path:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def evaluate_contract(contract: dict) -> dict:
    """Static fail-closed launch contract. Does not launch anything."""
    blockers = []
    if int(contract.get("panel_domains", 0)) < 8:
        blockers.append("panel_domains_below_8")
    if not contract.get("rights_verified"):
        blockers.append("rights_unverified")
    telemetry = contract.get("telemetry", {})
    if not telemetry.get("verified"):
        blockers.append("telemetry_unverified")
    if telemetry.get("start_available_bytes", 0) < DEFAULT_START_AVAILABLE:
        blockers.append("start_available_below_6GiB")
    if not contract.get("owner_approved"):
        blockers.append("owner_not_approved")
    device = contract.get("device")
    if device not in ("cpu", "mps"):
        blockers.append("device_unapproved")
    if device == "mps":
        if not contract.get("mps_approved"):
            blockers.append("mps_not_separately_approved")
        allocator = contract.get("allocator", {})
        cap = allocator.get("cap_bytes")
        watermark = allocator.get("watermark_ratio")
        if not isinstance(cap, (int, float)) or not math.isfinite(cap) or not (0 < cap <= DEFAULT_MPS_CAP):
            blockers.append("allocator_cap_invalid")
        if not isinstance(watermark, (int, float)) or not math.isfinite(watermark) or not (0 < watermark < 1):
            blockers.append("watermark_invalid")
        if allocator.get("fallback_cpu") or allocator.get("unlimited"):
            blockers.append("allocator_fallback_or_unlimited")
        if not contract.get("per_arm_isolation"):
            blockers.append("per_arm_isolation_missing")
        if not contract.get("external_supervisor"):
            blockers.append("external_supervisor_missing")
    budget = contract.get("budget", {})
    wall = budget.get("all_arm_wall_s")
    window = budget.get("window_s")
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (wall, window)):
        blockers.append("budget_missing")
    elif wall > window:
        blockers.append("budget_exceeds_window")
    if not budget.get("includes_validation_checkpoint_cleanup"):
        blockers.append("budget_incomplete")
    return {"allowed": not blockers, "blockers": blockers}


def launch_if_allowed(contract: dict, launcher, *args, **kwargs):
    decision = evaluate_contract(contract)
    if not decision["allowed"]:
        return {"status": "blocked", **decision}
    return launcher(*args, **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deadline", type=float, default=30.0)
    p.add_argument("--sample", type=float, default=0.25)
    p.add_argument("--max-rss-mib", type=int, default=2048)
    p.add_argument("--min-available-mib", type=int, default=4096)
    p.add_argument("--start-available-mib", type=int, default=6144)
    p.add_argument("--max-swap-mib", type=int, default=3072)
    p.add_argument("--progress", type=Path)
    p.add_argument("--owner-stop", type=Path)
    p.add_argument("--stdout", type=Path)
    p.add_argument("--stderr", type=Path)
    p.add_argument("--log", type=Path)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not a.command:
        p.error("command required after --")
    limits = Limits(a.deadline, a.sample, a.max_rss_mib * MIB,
                    a.min_available_mib * MIB, a.start_available_mib * MIB,
                    a.max_swap_mib * MIB)
    result = Supervisor(limits).run(a.command, stdout_path=a.stdout,
                                    stderr_path=a.stderr, log_path=a.log,
                                    progress_path=a.progress,
                                    owner_stop_path=a.owner_stop)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
