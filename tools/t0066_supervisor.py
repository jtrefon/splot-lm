"""T0066 independent host/GPU supervisor with separate stage and liveness for one owned foreground worker.

Standard library only.  The supervisor launches a child in a new process group,
samples read-only host, GPU and owned-process telemetry at <=1 s, and terminates
only that group on deadline, RSS/VRAM, host-availability, swap, progress or
owner-stop violations.  It is a bounded development gate, not proof of OS-wide
isolation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2


class InterlockError(ValueError):
    pass


class TelemetryError(RuntimeError):
    pass


@dataclass(frozen=True)
class Limits:
    deadline_s: float = 600.0
    sample_s: float = 0.5
    max_owned_rss_bytes: int = 8 * GIB
    min_host_available_bytes: int = 4 * GIB
    start_host_available_bytes: int = 12 * GIB
    max_swap_used_bytes: int = 3 * GIB
    min_gpu_free_bytes: int = 4 * GIB
    start_gpu_free_bytes: int = 20 * GIB
    max_own_gpu_bytes: int = 18 * GIB
    heartbeat_timeout_s: float = 30.0
    heartbeat_grace_s: float = 15.0
    stage_timeout_s: float = 180.0
    stage_grace_s: float = 15.0
    grace_s: float = 2.0
    max_output_bytes: int = 4 * MIB
    require_gpu: bool = True

    def validate(self) -> None:
        if not (0 < self.deadline_s <= 3600):
            raise InterlockError("deadline_s must be finite and <=3600")
        if not (0 < self.sample_s <= 1.0):
            raise InterlockError("sample_s must be in (0,1]")
        if not (0 < self.max_owned_rss_bytes <= 16 * GIB):
            raise InterlockError("max_owned_rss_bytes must be in (0,16 GiB]")
        if self.min_host_available_bytes < 4 * GIB:
            raise InterlockError("min_host_available_bytes must be >=4 GiB")
        if self.start_host_available_bytes < self.min_host_available_bytes:
            raise InterlockError("start host availability below reserve")
        if self.max_swap_used_bytes <= 0:
            raise InterlockError("max_swap_used_bytes must be positive")
        if self.min_gpu_free_bytes < 4 * GIB:
            raise InterlockError("min_gpu_free_bytes must be >=4 GiB")
        if self.start_gpu_free_bytes < self.min_gpu_free_bytes:
            raise InterlockError("start GPU free below reserve")
        if self.max_own_gpu_bytes <= 0 or self.max_own_gpu_bytes > 18 * GIB:
            raise InterlockError("max_own_gpu_bytes must be in (0,18 GiB]")
        if self.heartbeat_timeout_s <= 0 or self.heartbeat_grace_s < 0:
            raise InterlockError("heartbeat limits invalid")
        if self.stage_timeout_s <= 0 or self.stage_grace_s < 0:
            raise InterlockError("stage limits invalid")
        if self.grace_s < 0 or self.max_output_bytes <= 0:
            raise InterlockError("grace/output limits invalid")


@dataclass
class HostSample:
    monotonic: float
    total_bytes: int
    available_bytes: int
    swap_used_bytes: int


@dataclass
class GpuSample:
    total_bytes: int
    free_bytes: int
    used_bytes: int


class HostTelemetry:
    def __init__(self):
        self.total_bytes = self._meminfo()["MemTotal"] * 1024

    @staticmethod
    def _meminfo() -> dict:
        try:
            values = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, rest = line.split(":", 1)
                values[key] = int(rest.split()[0])
        except Exception as exc:
            raise TelemetryError("linux meminfo unavailable") from exc
        if "MemTotal" not in values or "MemAvailable" not in values:
            raise TelemetryError("linux meminfo incomplete")
        return values

    def sample(self) -> HostSample:
        info = self._meminfo()
        return HostSample(
            time.monotonic(), self.total_bytes, info["MemAvailable"] * 1024,
            max(0, (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) * 1024))

    def owned_rss_bytes(self, pgid: int) -> int:
        try:
            out = subprocess.run(["ps", "-Ao", "pgid=,rss="],
                                 capture_output=True, text=True, timeout=2,
                                 check=True)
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


class GpuTelemetry:
    @staticmethod
    def available() -> bool:
        return bool(subprocess.run(["which", "nvidia-smi"],
                                   capture_output=True).returncode == 0)

    @staticmethod
    def sample() -> GpuSample:
        try:
            out = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=memory.total,memory.free,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=True)
            first = out.stdout.strip().splitlines()[0]
            total, free, used = (int(value.strip()) * MIB
                                 for value in first.split(","))
        except Exception as exc:
            raise TelemetryError("GPU telemetry failed") from exc
        return GpuSample(total, free, used)

    @staticmethod
    def owned_gpu_bytes(pgid: int) -> int:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3, check=True)
        except Exception as exc:
            raise TelemetryError("GPU process telemetry failed") from exc
        total = 0
        for line in out.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 2 or not parts[0]:
                continue
            try:
                pid, used = int(parts[0]), int(parts[1]) * MIB
            except ValueError:
                continue
            try:
                if os.getpgid(pid) == pgid:
                    total += used
            except ProcessLookupError:
                continue
        return total


class Supervisor:
    def __init__(self, limits: Limits, host=None, gpu=None,
                 clock=time.monotonic):
        limits.validate()
        self.limits = limits
        self.host = host or HostTelemetry()
        self.gpu = gpu or GpuTelemetry()
        self.clock = clock

    def preflight(self) -> dict:
        blockers = []
        try:
            host = self.host.sample()
        except Exception as exc:
            return {"allowed": False, "blockers": ["host_telemetry_missing"],
                    "error": f"{type(exc).__name__}: {exc}",
                    "limits": asdict(self.limits)}
        if host.available_bytes < self.limits.start_host_available_bytes:
            blockers.append("start_host_available_below_limit")
        if host.swap_used_bytes > self.limits.max_swap_used_bytes:
            blockers.append("swap_above_limit")
        gpu = None
        if self.limits.require_gpu:
            available = getattr(self.gpu, "available", GpuTelemetry.available)
            if not available():
                blockers.append("gpu_telemetry_missing")
            else:
                try:
                    gpu = self.gpu.sample()
                except Exception:
                    blockers.append("gpu_telemetry_missing")
                else:
                    if gpu.free_bytes < self.limits.start_gpu_free_bytes:
                        blockers.append("start_gpu_free_below_limit")
        return {"allowed": not blockers, "blockers": blockers,
                "host": asdict(host), "gpu": None if gpu is None else asdict(gpu),
                "limits": asdict(self.limits)}

    def run(self, argv, *, cwd=None, env=None, stdout_path=None,
            stderr_path=None, log_path=None, progress_path=None,
            stage_path=None, liveness_path=None, owner_stop_path=None) -> dict:
        pre = self.preflight()
        log_path = Path(log_path) if log_path else None
        if not pre["allowed"]:
            result = {"status": "blocked", "reason": pre["blockers"],
                      "preflight": pre, "pid": None, "pgid": None,
                      "exit_code": None, "max_owned_rss_bytes": 0,
                      "max_owned_gpu_bytes": 0, "samples": 0}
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
        max_rss = max_gpu = 0
        samples = 0
        reason = None
        status = "failed"
        self._log(log_path, {"event": "launch", "pid": child.pid,
                             "pgid": pgid, "limits": asdict(self.limits),
                             "preflight": pre})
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
                    host = self.host.sample()
                    rss = self.host.owned_rss_bytes(pgid)
                    gpu = (self.gpu.sample()
                           if self.limits.require_gpu else None)
                    own_gpu = (self.gpu.owned_gpu_bytes(pgid)
                               if self.limits.require_gpu else 0)
                except Exception:
                    status, reason = "terminated", "telemetry_missing"
                    break
                samples += 1
                max_rss = max(max_rss, rss)
                max_gpu = max(max_gpu, own_gpu)
                if rss > self.limits.max_owned_rss_bytes:
                    status, reason = "terminated", "owned_rss_cap"
                    break
                if host.available_bytes < self.limits.min_host_available_bytes:
                    status, reason = "terminated", "host_available_below_reserve"
                    break
                if host.swap_used_bytes > self.limits.max_swap_used_bytes:
                    status, reason = "terminated", "swap_above_limit"
                    break
                if gpu is not None:
                    if gpu.free_bytes < self.limits.min_gpu_free_bytes:
                        status, reason = "terminated", "gpu_free_below_reserve"
                        break
                    if own_gpu > self.limits.max_own_gpu_bytes:
                        status, reason = "terminated", "owned_gpu_cap"
                        break
                if liveness_path:
                    path = Path(liveness_path)
                    if not path.exists():
                        if now - start > self.limits.heartbeat_grace_s:
                            status, reason = "terminated", "liveness_missing"
                            break
                    else:
                        try:
                            payload = json.loads(path.read_text())
                            stamp = float(payload.get("updated_monotonic"))
                            if not math.isfinite(stamp) \
                                    or now - stamp > self.limits.heartbeat_timeout_s:
                                status, reason = "terminated", "liveness_stale"
                                break
                        except Exception:
                            status, reason = "terminated", "liveness_invalid"
                            break
                stage = stage_path or progress_path
                if stage:
                    path = Path(stage)
                    if not path.exists():
                        if now - start > self.limits.stage_grace_s:
                            status, reason = "terminated", "stage_missing"
                            break
                    else:
                        try:
                            payload = json.loads(path.read_text())
                            stamp = float(payload.get("updated_monotonic"))
                            if not math.isfinite(stamp) \
                                    or now - stamp > self.limits.stage_timeout_s:
                                status, reason = "terminated", "stage_stale"
                                break
                        except Exception:
                            status, reason = "terminated", "stage_invalid"
                            break
                if owner_stop_path and Path(owner_stop_path).exists():
                    status, reason = "terminated", "owner_stop"
                    break
                if progress_path:
                    path = Path(progress_path)
                    if not path.exists():
                        if now - start > self.limits.heartbeat_grace_s:
                            status, reason = "terminated", "progress_missing"
                            break
                    else:
                        try:
                            payload = json.loads(path.read_text())
                            stamp = float(payload.get("updated_monotonic"))
                            if not math.isfinite(stamp) \
                                    or now - stamp > self.limits.heartbeat_timeout_s:
                                status, reason = "terminated", "progress_stale"
                                break
                        except Exception:
                            status, reason = "terminated", "progress_invalid"
                            break
                if stdout_path and stdout_path.exists() \
                        and stdout_path.stat().st_size > self.limits.max_output_bytes:
                    status, reason = "terminated", "stdout_cap"
                    break
                if stderr_path and stderr_path.exists() \
                        and stderr_path.stat().st_size > self.limits.max_output_bytes:
                    status, reason = "terminated", "stderr_cap"
                    break
                self._log(log_path, {
                    "event": "sample", "t": now - start, "rss": rss,
                    "host_available": host.available_bytes,
                    "swap": host.swap_used_bytes,
                    "gpu_free": None if gpu is None else gpu.free_bytes,
                    "own_gpu": own_gpu,
                })
                time.sleep(min(self.limits.sample_s,
                               max(0.01, self.limits.deadline_s
                                   - (now - start))))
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
                      "max_owned_rss_bytes": max_rss,
                      "max_owned_gpu_bytes": max_gpu,
                      "samples": samples,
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
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", type=float, default=600.0)
    parser.add_argument("--sample", type=float, default=0.5)
    parser.add_argument("--max-rss-gib", type=float, default=8.0)
    parser.add_argument("--min-host-available-gib", type=float, default=4.0)
    parser.add_argument("--start-host-available-gib", type=float, default=12.0)
    parser.add_argument("--max-swap-gib", type=float, default=3.0)
    parser.add_argument("--min-gpu-free-gib", type=float, default=4.0)
    parser.add_argument("--start-gpu-free-gib", type=float, default=20.0)
    parser.add_argument("--max-own-gpu-gib", type=float, default=18.0)
    parser.add_argument("--no-require-gpu", action="store_true")
    parser.add_argument("--progress", type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--liveness", type=Path)
    parser.add_argument("--stage-timeout", type=float, default=180.0)
    parser.add_argument("--owner-stop", type=Path)
    parser.add_argument("--stdout", type=Path)
    parser.add_argument("--stderr", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("command required after --")
    limits = Limits(
        deadline_s=args.deadline, sample_s=args.sample,
        max_owned_rss_bytes=int(args.max_rss_gib * GIB),
        min_host_available_bytes=int(args.min_host_available_gib * GIB),
        start_host_available_bytes=int(args.start_host_available_gib * GIB),
        max_swap_used_bytes=int(args.max_swap_gib * GIB),
        min_gpu_free_bytes=int(args.min_gpu_free_gib * GIB),
        start_gpu_free_bytes=int(args.start_gpu_free_gib * GIB),
        max_own_gpu_bytes=int(args.max_own_gpu_gib * GIB),
        require_gpu=not args.no_require_gpu,
        stage_timeout_s=args.stage_timeout)
    result = Supervisor(limits).run(
        command, stdout_path=args.stdout, stderr_path=args.stderr,
        log_path=args.log, progress_path=args.progress,
        stage_path=args.stage, liveness_path=args.liveness,
        owner_stop_path=args.owner_stop)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
