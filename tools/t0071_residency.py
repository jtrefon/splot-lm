"""T0071 physical expert-residency trace reader and bounded cache replay.

Standard library only. The trace schema is the D0039 experimental contract:
physical `(pool, expert)` weights are shared across recurrent depths; logical
depth/state is not a second copy. Shared experts, router and non-expert weights
are reported as a separate always-resident baseline.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_EVENTS = 32768
MAX_ROWS = 512
MAX_INVENTORY = 256
TOP_K_MAX = 16
PHASES = ("prefill", "decode", "teacher_forced", "verify", "rollback", "bonus")
HEADER_KEYS = {"schema", "checkpoint_sha256", "config_sha256", "manifest_sha256",
               "synthetic", "expert_inventory", "shared_bytes", "non_expert_bytes",
               "workload_id", "expected_event_count"}
EVENT_KEYS = {"seq", "request", "phase", "pool", "depth", "assignments",
              "logical_tokens"}
HEX = set("0123456789abcdef")


class TraceError(ValueError):
    pass


class ReplayError(ValueError):
    pass


class OracleLimit(RuntimeError):
    pass


def _strict_json(line, where):
    def hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise TraceError(f"duplicate key at {where}: {key}")
            result[key] = value
        return result
    try:
        return json.loads(line, object_pairs_hook=hook)
    except TraceError:
        raise
    except Exception as exc:
        raise TraceError(f"invalid JSON at {where}") from exc


def _hex(value, name):
    if not isinstance(value, str) or len(value) != 64 or set(value.lower()) - HEX:
        raise TraceError(f"{name} must be a 64-character lowercase hex digest")


def _int(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise TraceError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class Header:
    checkpoint_sha256: str
    config_sha256: str
    manifest_sha256: str
    synthetic: bool
    inventory: dict
    shared_bytes: int
    non_expert_bytes: int
    workload_id: str
    expected_event_count: int
    trace_sha256: str = ""

    @property
    def all_expert_bytes(self):
        return sum(item["bytes"] for item in self.inventory.values())

    @property
    def total_weight_bytes(self):
        return self.all_expert_bytes + self.shared_bytes + self.non_expert_bytes


class TraceReader:
    def __init__(self, path, *, max_file_bytes=MAX_FILE_BYTES,
                 max_events=MAX_EVENTS, max_rows=MAX_ROWS,
                 max_inventory=MAX_INVENTORY, expected_identity=None):
        self.path = Path(path)
        if not self.path.is_file():
            raise TraceError("trace path missing")
        size = self.path.stat().st_size
        if size > max_file_bytes:
            raise TraceError("trace exceeds file cap")
        self.max_events = max_events
        self.max_rows = max_rows
        self.max_inventory = max_inventory
        self.header = None
        self._event_count = 0
        self._trace_hash = hashlib.sha256()
        self._parse_header()
        if expected_identity is not None:
            for key in ("checkpoint_sha256", "config_sha256", "manifest_sha256"):
                if expected_identity.get(key) != getattr(self.header, key):
                    raise TraceError(f"trace identity mismatch: {key}")

    def _lines(self):
        with self.path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if len(line.encode("utf-8")) > 1024 * 1024:
                    raise TraceError("trace line exceeds cap")
                self._trace_hash.update(line.encode("utf-8"))
                yield number, line

    def _parse_header(self):
        iterator = self._lines()
        try:
            number, line = next(iterator)
        except StopIteration as exc:
            raise TraceError("trace is empty") from exc
        value = _strict_json(line, f"line {number}")
        if not isinstance(value, dict) or set(value) != HEADER_KEYS:
            raise TraceError("header keys are invalid")
        if value["schema"] != "splot.expert-residency.v1":
            raise TraceError("trace schema mismatch")
        for key in ("checkpoint_sha256", "config_sha256", "manifest_sha256"):
            _hex(value[key], key)
        if type(value["synthetic"]) is not bool:
            raise TraceError("synthetic must be boolean")
        if not isinstance(value["workload_id"], str) or not value["workload_id"]:
            raise TraceError("workload_id missing")
        _int(value["shared_bytes"], "shared_bytes")
        _int(value["non_expert_bytes"], "non_expert_bytes")
        _int(value["expected_event_count"], "expected_event_count", 1)
        if value["expected_event_count"] > self.max_events:
            raise TraceError("event count exceeds cap")
        raw_inventory = value["expert_inventory"]
        if not isinstance(raw_inventory, list) or not (
                1 <= len(raw_inventory) <= self.max_inventory):
            raise TraceError("expert inventory size invalid")
        inventory = {}
        for item in raw_inventory:
            if not isinstance(item, dict) or set(item) != {"pool", "expert", "bytes"}:
                raise TraceError("inventory entry keys invalid")
            pool, expert, size = item["pool"], item["expert"], item["bytes"]
            _int(pool, "inventory pool")
            _int(expert, "inventory expert")
            _int(size, "inventory bytes", 1)
            key = (pool, expert)
            if key in inventory:
                raise TraceError("duplicate inventory entry")
            inventory[key] = {"bytes": size, "pool": pool, "expert": expert}
        self.header = Header(
            checkpoint_sha256=value["checkpoint_sha256"],
            config_sha256=value["config_sha256"],
            manifest_sha256=value["manifest_sha256"],
            synthetic=value["synthetic"],
            inventory=inventory,
            shared_bytes=value["shared_bytes"],
            non_expert_bytes=value["non_expert_bytes"],
            workload_id=value["workload_id"],
            expected_event_count=value["expected_event_count"])
        self._iterator = iterator

    def iter_events(self):
        expected = self.header.expected_event_count
        seen = 0
        last_request = -1
        for number, line in self._iterator:
            value = _strict_json(line, f"line {number}")
            if not isinstance(value, dict) or set(value) != EVENT_KEYS:
                raise TraceError("event keys are invalid")
            _int(value["seq"], "seq")
            if value["seq"] != seen:
                raise TraceError("event sequence is not contiguous")
            _int(value["request"], "request")
            if value["request"] < last_request:
                raise TraceError("request boundary moved backwards")
            last_request = value["request"]
            if value["phase"] not in PHASES:
                raise TraceError("phase invalid")
            _int(value["pool"], "pool")
            _int(value["depth"], "depth")
            _int(value["logical_tokens"], "logical_tokens")
            assignments = value["assignments"]
            if not isinstance(assignments, list) or len(assignments) != value["logical_tokens"]:
                raise TraceError("assignments length mismatch")
            if len(assignments) > self.max_rows:
                raise TraceError("assignments exceed row cap")
            cleaned = []
            for row in assignments:
                if not isinstance(row, list) or not row or len(row) > TOP_K_MAX:
                    raise TraceError("assignment row invalid")
                if any(type(expert) is not int or expert < 0 for expert in row):
                    raise TraceError("expert id invalid")
                if len(set(row)) != len(row):
                    raise TraceError("top-k row has duplicate expert")
                for expert in row:
                    if (value["pool"], expert) not in self.header.inventory:
                        raise TraceError("expert not in inventory")
                cleaned.append(tuple(row))
            seen += 1
            yield {"seq": value["seq"], "request": value["request"],
                   "phase": value["phase"], "pool": value["pool"],
                   "depth": value["depth"], "assignments": tuple(cleaned),
                   "logical_tokens": value["logical_tokens"]}
        if seen != expected:
            raise TraceError("event count does not match header")
        self._event_count = seen
        self.header = Header(**{**self.header.__dict__,
                                "trace_sha256": self._trace_hash.hexdigest()})

    def read_all(self):
        events = list(self.iter_events())
        return self.header, events

    def validate(self):
        count = sum(1 for _ in self.iter_events())
        return {"events": count, "trace_sha256": self.header.trace_sha256,
                "inventory": len(self.header.inventory),
                "all_expert_bytes": self.header.all_expert_bytes,
                "total_weight_bytes": self.header.total_weight_bytes}


@dataclass
class ReplayResult:
    policy: str
    capacity_bytes: int
    events: int = 0
    calls: int = 0
    unique_requests: int = 0
    unique_hits: int = 0
    unique_misses: int = 0
    assignment_requests: int = 0
    assignment_hits: int = 0
    assignment_misses: int = 0
    evictions: int = 0
    transferred_bytes: int = 0
    peak_resident_bytes: int = 0
    infeasible_calls: int = 0
    per_pool: dict = field(default_factory=dict)
    per_depth: dict = field(default_factory=dict)
    per_phase: dict = field(default_factory=dict)
    transfer_model: dict | None = None

    def summary(self):
        return {
            "policy": self.policy, "capacity_bytes": self.capacity_bytes,
            "events": self.events, "calls": self.calls,
            "unique_requests": self.unique_requests,
            "unique_hits": self.unique_hits,
            "unique_misses": self.unique_misses,
            "unique_hit_rate": (self.unique_hits / self.unique_requests
                                if self.unique_requests else None),
            "assignment_requests": self.assignment_requests,
            "assignment_hits": self.assignment_hits,
            "assignment_misses": self.assignment_misses,
            "assignment_hit_rate": (self.assignment_hits / self.assignment_requests
                                    if self.assignment_requests else None),
            "evictions": self.evictions,
            "transferred_bytes": self.transferred_bytes,
            "peak_resident_bytes": self.peak_resident_bytes,
            "infeasible_calls": self.infeasible_calls,
            "per_pool": self.per_pool, "per_depth": self.per_depth,
            "per_phase": self.per_phase,
            "transfer_model": self.transfer_model,
        }


class ResidencyReplay:
    """Exact deterministic byte-budget LRU with pinned atomic call sets."""

    def __init__(self, header, capacity_bytes, *, policy="persistent",
                 on_infeasible="error"):
        if not isinstance(header, Header):
            raise ReplayError("header required")
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ReplayError("capacity must be positive integer bytes")
        if policy not in ("reset", "persistent"):
            raise ReplayError("policy must be reset or persistent")
        if on_infeasible not in ("error", "stream"):
            raise ReplayError("on_infeasible must be error or stream")
        self.header = header
        self.capacity = capacity_bytes
        self.policy = policy
        self.on_infeasible = on_infeasible
        self._cache = OrderedDict()
        self._used = 0
        self._clock = 0
        self._last_request = None
        self.result = ReplayResult(policy=policy, capacity_bytes=capacity_bytes)

    def _touch(self, key):
        self._clock += 1
        self._cache[key] = (self._cache[key][0], self._clock)
        self._cache.move_to_end(key)

    def _add_group(self, group, value_key, *, hit):
        item = self.result.__dict__[group].setdefault(
            value_key, {"unique_requests": 0, "unique_hits": 0,
                        "unique_misses": 0, "assignment_requests": 0,
                        "assignment_hits": 0, "assignment_misses": 0,
                        "transferred_bytes": 0, "evictions": 0})
        return item

    def _record(self, event, request, preexisting, assignment_counts):
        result = self.result
        result.events += 1
        result.calls += 1
        result.unique_requests += len(request)
        result.assignment_requests += sum(assignment_counts.values())
        for group, key in (("per_pool", str(event["pool"])),
                           ("per_depth", str(event["depth"])),
                           ("per_phase", event["phase"])):
            item = result.__dict__[group].setdefault(key, {
                "events": 0, "unique_requests": 0, "unique_hits": 0,
                "unique_misses": 0, "assignment_requests": 0,
                "assignment_hits": 0, "assignment_misses": 0,
                "transferred_bytes": 0, "evictions": 0})
            item["events"] += 1
            item["unique_requests"] += len(request)
            item["assignment_requests"] += sum(assignment_counts.values())
            for expert, count in assignment_counts.items():
                if expert in preexisting:
                    item["assignment_hits"] += count
                    result.assignment_hits += count
                else:
                    item["assignment_misses"] += count
                    result.assignment_misses += count
        for expert in request:
            weight = self.header.inventory[expert]["bytes"]
            if expert in preexisting:
                result.unique_hits += 1
                for group, key in (("per_pool", str(event["pool"])),
                                   ("per_depth", str(event["depth"])),
                                   ("per_phase", event["phase"])):
                    result.__dict__[group][key]["unique_hits"] += 1
            else:
                result.unique_misses += 1
                result.transferred_bytes += weight
                for group, key in (("per_pool", str(event["pool"])),
                                   ("per_depth", str(event["depth"])),
                                   ("per_phase", event["phase"])):
                    entry = result.__dict__[group][key]
                    entry["unique_misses"] += 1
                    entry["transferred_bytes"] += weight

    def consume(self, event):
        if event["request"] != self._last_request:
            if self.policy == "reset":
                self._cache.clear(); self._used = 0
            self._last_request = event["request"]
        request = set()
        counts = {}
        for row in event["assignments"]:
            for expert in row:
                key = (event["pool"], expert)
                request.add(key)
                counts[key] = counts.get(key, 0) + 1
        request = sorted(request)
        missing = [key for key in request if key not in self._cache]
        required_bytes = sum(self.header.inventory[key]["bytes"] for key in request)
        if required_bytes > self.capacity:
            self.result.infeasible_calls += 1
            if self.on_infeasible == "error":
                raise ReplayError("request set exceeds capacity")
            # Declared streaming fallback: transfer all requested bytes and
            # leave no expert resident (explicitly not a cache hit).
            self.result.unique_requests += len(request)
            self.result.assignment_requests += sum(counts.values())
            self.result.unique_misses += len(request)
            self.result.assignment_misses += sum(counts.values())
            self.result.transferred_bytes += required_bytes
            return
        preexisting = set(request) & set(self._cache)
        # Evict before transfer; pinned requested experts are never evicted.
        while self._used + sum(self.header.inventory[key]["bytes"] for key in missing) > self.capacity:
            candidates = [key for key in self._cache if key not in request]
            if not candidates:
                raise ReplayError("no evictable unpinned expert")
            victim = min(candidates, key=lambda key: (self._cache[key][1], key))
            weight = self.header.inventory[victim]["bytes"]
            del self._cache[victim]
            self._used -= weight
            self.result.evictions += 1
            for group, key_name in (("per_pool", str(event["pool"])),
                                    ("per_depth", str(event["depth"])),
                                    ("per_phase", event["phase"])):
                self.result.__dict__[group][key_name]["evictions"] += 1
        for key in missing:
            weight = self.header.inventory[key]["bytes"]
            self._cache[key] = (weight, 0)
            self._used += weight
            self.result.peak_resident_bytes = max(self.result.peak_resident_bytes, self._used)
        self._record(event, request, preexisting, counts)
        for key in request:
            self._touch(key)
        self.result.peak_resident_bytes = max(self.result.peak_resident_bytes, self._used)

    def run(self, events):
        for event in events:
            self.consume(event)
        return self.result

    def result_summary(self):
        return self.result.summary()


def all_resident_comparator(header):
    return {"transferred_bytes": 0, "evictions": 0,
            "resident_expert_bytes": header.all_expert_bytes,
            "shared_bytes": header.shared_bytes,
            "non_expert_bytes": header.non_expert_bytes,
            "total_weight_bytes": header.total_weight_bytes}


def transfer_model(result, *, latency_s, bandwidth_bytes_per_s):
    if latency_s < 0 or bandwidth_bytes_per_s <= 0:
        raise ReplayError("invalid calibrated transfer model")
    serialized = result.calls * latency_s + result.transferred_bytes / bandwidth_bytes_per_s
    return {"calibrated_latency_s": latency_s,
            "calibrated_bandwidth_bytes_per_s": bandwidth_bytes_per_s,
            "serialized_estimate_s": serialized,
            "optimistic_overlap_estimate_s": max(
                latency_s, result.transferred_bytes / bandwidth_bytes_per_s),
            "note": "calibrated input required; not a measured end-to-end speed"}


def optimal_transfers(events, header, capacity, *, max_states=200000):
    """Bounded exhaustive clairvoyant optimum for tiny heterogenous traces."""
    events = list(events)
    states = 0

    def request_set(event):
        return frozenset((event["pool"], expert)
                         for row in event["assignments"] for expert in row)

    def size(state):
        return sum(header.inventory[key]["bytes"] for key in state)

    from functools import lru_cache
    @lru_cache(maxsize=None)
    def solve(index, resident):
        nonlocal states
        states += 1
        if states > max_states:
            raise OracleLimit("oracle state cap exceeded")
        if index == len(events):
            return 0
        required = request_set(events[index])
        if size(required) > capacity:
            raise ReplayError("oracle request set exceeds capacity")
        current = set(resident)
        missing = required - current
        cost = sum(header.inventory[key]["bytes"] for key in missing)
        candidates = current - required
        best = None
        for keep_count in range(len(candidates) + 1):
            for keep in itertools.combinations(sorted(candidates), keep_count):
                new_state = frozenset(set(keep) | set(required))
                if size(new_state) > capacity:
                    continue
                value = cost + solve(index + 1, new_state)
                if best is None or value < best:
                    best = value
        return best

    value = solve(0, frozenset())
    return {"optimal_transferred_bytes": value, "states": states,
            "events": len(events), "capacity_bytes": capacity,
            "note": "bounded exhaustive optimum; not a general Belady proof"}


def shuffled_events(events, seed=42):
    result = [dict(event) for event in events]
    random.Random(seed).shuffle(result)
    for index, event in enumerate(result):
        event["seq"] = index
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--capacity-bytes", type=int, required=True)
    parser.add_argument("--policy", choices=("reset", "persistent"),
                        default="persistent")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--latency-s", type=float)
    parser.add_argument("--bandwidth-bytes-per-s", type=float)
    args = parser.parse_args(argv)
    reader = TraceReader(args.trace)
    header, events = reader.read_all()
    result = ResidencyReplay(header, args.capacity_bytes,
                             policy=args.policy).run(events)
    output = {"schema": "splot.expert-residency-replay.v1",
              "trace_sha256": header.trace_sha256,
              "workload_id": header.workload_id,
              "synthetic": header.synthetic,
              "all_resident": all_resident_comparator(header),
              "replay": result.summary()}
    if args.oracle:
        output["oracle"] = optimal_transfers(events, header, args.capacity_bytes)
    if (args.latency_s is None) != (args.bandwidth_bytes_per_s is None):
        raise ReplayError("latency and bandwidth must be supplied together")
    if args.latency_s is not None:
        output["transfer_model"] = transfer_model(
            result, latency_s=args.latency_s,
            bandwidth_bytes_per_s=args.bandwidth_bytes_per_s)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "completed", "out": str(args.out)},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
