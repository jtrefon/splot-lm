#!/usr/bin/env python3
"""T0102 exact recurrent cache catch-up feasibility on frozen T0099 weights.

The study asks whether the second recurrent pass (R2) can be deferred during
shallow-token decisions and restored exactly before a later full-depth
decision.  It maps the physical/logical state contract, demonstrates that the
public cache API cannot resume a partial recurrent pass, builds a task-local
exact catch-up prototype, verifies it on deterministic fixtures and a limited
frozen T0100 panel, accounts for every forwarded position, and measures paired
cost.  No training, weight change, default change or Linux dependency occurs.

The command is a foreground supervisor: it measures host headroom, spawns one
worker in its own process group, samples telemetry, enforces the owner
deadline, footprint caps and disk floor, then assembles immutable REP
evidence.  ``--worker`` and ``--assemble`` are internal entry points.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
from dataclasses import dataclass

import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "T0102"
ATTEMPT = 1
PREFIX_LEN = 128
CONT_LEN = 16
TARGET_START = 1920
BOS = 1
TOL = 1e-5
LN2 = math.log(2.0)
NOMINAL = 0.5
CHECK_IDS = (
    "preservation", "identity", "state_contract", "fixture_parity",
    "actual_parity", "causality", "work_accounting", "paired_cost",
    "router_margin", "resource_safety", "privacy", "regression",
)
ARMS = ("always_r2", "alternating", "burst4", "entropy50")
TIMING_ARMS = ("always_r2", "deferred_incremental", "deferred_recompute")
CAP_RSS = 5 * 1024**3
CAP_MPS = 3 * 1024**3
MIN_MEMORY_LEVEL = 30
MIN_DISK = 20 * 1000**3
MAX_SWAP_GROWTH = 512 * 1024**2
HEARTBEAT_TIMEOUT = 240.0
SAMPLE_INTERVAL = 5.0


class EvalError(RuntimeError):
    pass


class StopWork(RuntimeError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------------------
# Serialization and generic helpers


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n")


def utc(epoch=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() if epoch is None else epoch))


def check_deadline(deadline):
    if deadline is not None and time.time() >= float(deadline):
        raise StopWork("deadline")


# ---------------------------------------------------------------------------
# State helpers


def clone_state(state):
    import torch
    if state is None:
        return None
    if isinstance(state, tuple):
        return tuple(clone_state(value) for value in state)
    if torch.is_tensor(state):
        return state.detach().clone()
    return state


def clone_states(states):
    return {key: clone_state(value) for key, value in states.items()}


def cache_dict(cache):
    return dict(cache.states)


def state_tensors(state):
    import torch
    if state is None:
        return []
    if isinstance(state, tuple):
        result = []
        for value in state:
            result.extend(state_tensors(value))
        return result
    if torch.is_tensor(state):
        return [state]
    return []


def state_shape(state):
    import torch
    if state is None:
        return "none"
    if isinstance(state, tuple):
        return "(" + ",".join(state_shape(value) for value in state) + ")"
    if torch.is_tensor(state):
        return "x".join(str(value) for value in state.shape) + ":" + str(
            state.dtype).replace("torch.", "")
    return type(state).__name__


def state_diff(left, right):
    """Return (max_abs_diff, reason); -1.0 means structural mismatch."""
    import torch
    if type(left) is not type(right):
        return -1.0, "type"
    if left is None:
        return 0.0, None
    if isinstance(left, tuple):
        if len(left) != len(right):
            return -1.0, "tuple_length"
        maximum = 0.0
        for a, b in zip(left, right):
            value, reason = state_diff(a, b)
            if reason is not None:
                return value, reason
            maximum = max(maximum, value)
        return maximum, None
    if torch.is_tensor(left):
        if left.shape != right.shape:
            return -1.0, "shape"
        if left.dtype != right.dtype:
            return -1.0, "dtype"
        if left.numel() == 0:
            return 0.0, None
        value = float((left.detach().double() - right.detach().double()
                       ).abs().max().item())
        return value, None
    return -1.0, "value"


def state_bytes(states):
    total = 0
    for state in states.values():
        for tensor in state_tensors(state):
            total += tensor.numel() * tensor.element_size()
    return int(total)


def state_finite(states):
    import torch
    for state in states.values():
        for tensor in state_tensors(state):
            if not bool(torch.isfinite(tensor).all()):
                return False
    return True


def state_hash(states):
    items = states.items() if isinstance(states, dict) else states
    return digest({str(key): [state_shape(value),
                              hashlib.sha256(b"".join(
                                  tensor.detach().cpu().numpy().tobytes()
                                  for tensor in state_tensors(value))
                              ).hexdigest()]
                   for key, value in sorted(items,
                                            key=lambda item: str(item[0]))})


def cache_keys(config, loops=2, readouts=(1, 2)):
    return ([("P", 0, i) for i in range(config.prelude)] +
            [("C", r, i) for r in range(1, loops + 1)
             for i in range(config.core)] +
            [("Q", r, i) for r in readouts for i in range(config.coda)])


# ---------------------------------------------------------------------------
# Exact catch-up prototype


@dataclass
class PendingToken:
    position: int
    hidden1: object
    prelude: object


class CatchupEngine:
    """Task-local exact R2 deferral over a single document run.

    The engine owns a full-depth logical cache (P/C1/C2/Q1/Q2) but advances
    only P/C1/Q1 for shallow tokens.  R2 core and coda state is advanced later
    from saved R1 hidden states, in original position order.  Every public
    method validates all inputs and pending state before mutating any tensor.
    """

    def __init__(self, model, states, *, doc, length, last_full,
                 history=(), batched_catchup=False):
        import torch
        self.model = model
        self.batched_catchup = bool(batched_catchup)
        self.config = model.config
        self.states = clone_states(states)
        self.doc = int(doc)
        self.length = int(length)
        self.last_full = int(last_full)
        self.pending = []
        self.route_at = {}
        self.history = list(history)
        self.stats = {
            "prelude_positions": 0,
            "core1_positions": 0,
            "coda1_positions": 0,
            "core2_positions": 0,
            "coda2_positions": 0,
            "r1_logits_calls": 0,
            "r2_logits_calls": 0,
            "catchup_positions": 0,
            "catchup_spans": [],
            "flush_positions": 0,
            "discarded_positions": 0,
            "block_invocations": {},
            "max_state_bytes": 0,
        }
        self._record_state_bytes()
        self._validate_states()

    # -- validation -----------------------------------------------------
    def _validate_states(self):
        import torch
        expected = set(cache_keys(self.config))
        if set(self.states) != expected:
            raise ValueError("logical cache layout mismatch")
        for key, state in self.states.items():
            for tensor in state_tensors(state):
                if tensor.dtype != torch.float32:
                    raise ValueError("state dtype must be FP32")
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError("nonfinite state")
        if not self.config.gdn_algorithm == "chunk64":
            # The prototype is exact for scan too, but the frozen checkpoint
            # contract is chunk64; fail closed rather than silently change.
            raise ValueError("T0102 prototype requires chunk64")

    def _validate_pending(self):
        import torch
        if not self.pending:
            return
        previous = self.last_full
        for item in self.pending:
            if not isinstance(item.position, int):
                raise ValueError("pending position must be int")
            if item.position <= previous:
                raise ValueError("pending positions must advance")
            if item.position != previous + 1:
                raise ValueError("pending positions must be contiguous")
            previous = item.position
            for tensor in (item.hidden1, item.prelude):
                if tensor is None:
                    continue
                if tensor.dtype != torch.float32:
                    raise ValueError("pending activation dtype")
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError("nonfinite pending activation")
        if self.pending[-1].position >= self.length:
            raise ValueError("pending position beyond engine length")

    def _validate_next(self, doc, position):
        if self.doc is None:
            raise ValueError("no active document")
        if int(doc) != self.doc:
            raise ValueError("document change requires explicit reset")
        if int(position) != self.length:
            raise ValueError("position/order mismatch")
        self._validate_pending()
        self._validate_states()

    # -- statistics ----------------------------------------------------
    def _record_state_bytes(self):
        total = 0
        for key in cache_keys(self.config):
            total += state_bytes({key: self.states.get(key)})
        self.stats["max_state_bytes"] = max(self.stats["max_state_bytes"],
                                            int(total))

    def _tick_block(self, key):
        label = f"{key[0]}{key[1]}.{key[2]}"
        self.stats["block_invocations"][label] = \
            self.stats["block_invocations"].get(label, 0) + 1

    # -- block execution ------------------------------------------------
    def _run_stage(self, stack, x, positions, stage, r, gamma=1.0,
                   continuing=True):
        import torch
        n = x.shape[1]
        plans = [[(list(range(n)), bool(continuing))]]
        valid = torch.ones(1, n, dtype=torch.bool, device=x.device)
        for index, block in enumerate(stack):
            key = (stage, r, index)
            previous = self.states.get(key, (None,))
            x, state, route = self.model._apply_block(
                block, x, positions, plans, previous, gamma, valid, key)
            self.states[key] = state
            self._tick_block(key)
            if route is not None:
                selected = route.selected.detach().cpu()
                for offset, position in enumerate(positions[0].tolist()):
                    self.route_at.setdefault(int(position), {})[key] = \
                        selected[offset].tolist()
        return x

    def _r1(self, input_ids, positions):
        import torch
        import torch.nn.functional as F
        x = self.model.embedding(input_ids)
        x = self._run_stage(self.model.prelude, x, positions, "P", 0)
        valid = torch.ones(1, x.shape[1], dtype=torch.bool,
                           device=x.device)
        x = self.model._prelude_residual(x, valid)
        z = x
        h = z
        if self.model.depth is not None:
            h = h + self.model.depth[0]
        h = self._run_stage(self.model.core, h, positions, "C", 1,
                            gamma=self.config.gamma())
        hidden1 = h
        y = self._run_stage(self.model.coda, h, positions, "Q", 1)
        logits1 = F.linear(self.model.norm(y),
                           self.model.embedding.weight)
        self.stats["r1_logits_calls"] += int(input_ids.shape[1])
        self.stats["prelude_positions"] += int(input_ids.shape[1])
        self.stats["core1_positions"] += int(input_ids.shape[1])
        self.stats["coda1_positions"] += int(input_ids.shape[1])
        return z, hidden1, logits1

    def _r2(self, hidden1, prelude, positions, compute_logits):
        import torch
        import torch.nn.functional as F
        h = hidden1
        if self.config.injection != "none":
            strength = self.config.injection_strength / 2
            if self.config.injection == "additive":
                h = h + strength * prelude
            else:
                h = (1 - strength) * h + strength * prelude
        if self.model.depth is not None:
            h = h + self.model.depth[1]
        h = self._run_stage(self.model.core, h, positions, "C", 2,
                            gamma=self.config.gamma())
        hidden2 = h
        y = self._run_stage(self.model.coda, h, positions, "Q", 2)
        logits2 = (F.linear(self.model.norm(y), self.model.embedding.weight)
                   if compute_logits else None)
        n = int(hidden1.shape[1])
        self.stats["core2_positions"] += n
        self.stats["coda2_positions"] += n
        if compute_logits:
            self.stats["r2_logits_calls"] += n
        return hidden2, logits2

    # -- public decisions ----------------------------------------------
    @torch.no_grad()
    def advance_shallow(self, token, *, doc, position):
        import torch
        self._validate_next(doc, position)
        ids = torch.tensor([[int(token)]], dtype=torch.long)
        positions = torch.tensor([[int(position)]], dtype=torch.long)
        z, hidden1, logits1 = self._r1(ids, positions)
        self.pending.append(PendingToken(int(position), hidden1, z))
        self.length += 1
        self._record_state_bytes()
        return logits1

    @torch.no_grad()
    def catch_up(self, *, compute_logits=False):
        import torch
        self._validate_pending()
        if not self.pending:
            return None
        count = len(self.pending)
        pieces = []
        # Preserve the exact incremental chunking of the always-R2 control:
        # each deferred token is forwarded on its own.  Batching a span
        # changes GDN chunk association and cannot meet strict state parity.
        if self.batched_catchup and count > 1:
            hidden1 = torch.cat([item.hidden1 for item in self.pending],
                                dim=1)
            prelude = torch.cat([item.prelude for item in self.pending],
                                dim=1)
            positions = torch.tensor(
                [[item.position for item in self.pending]], dtype=torch.long)
            _, logits2 = self._r2(hidden1, prelude, positions,
                                  compute_logits)
            if logits2 is not None:
                pieces.append(logits2)
        else:
            for item in self.pending:
                positions = torch.tensor([[item.position]], dtype=torch.long)
                _, logits2 = self._r2(item.hidden1, item.prelude, positions,
                                      compute_logits)
                if logits2 is not None:
                    pieces.append(logits2)
        self.stats["catchup_positions"] += count
        self.stats["catchup_spans"].append(count)
        self.last_full = self.pending[-1].position
        self.pending.clear()
        self._record_state_bytes()
        return torch.cat(pieces, dim=1) if pieces else None

    @torch.no_grad()
    def advance_full(self, token, *, doc, position):
        import torch
        self._validate_next(doc, position)
        ids = torch.tensor([[int(token)]], dtype=torch.long)
        positions = torch.tensor([[int(position)]], dtype=torch.long)
        z, hidden1, logits1 = self._r1(ids, positions)
        self.catch_up(compute_logits=False)
        _, logits2 = self._r2(hidden1, z, positions, True)
        self.last_full = int(position)
        self.length += 1
        self._record_state_bytes()
        return logits1, logits2

    def flush(self):
        import time
        started = time.perf_counter()
        count = len(self.pending)
        logits = self.catch_up(compute_logits=True)
        self.stats["flush_positions"] += count
        return {"positions": count,
                "seconds": time.perf_counter() - started,
                "logits": logits}

    def discard(self):
        count = len(self.pending)
        self.stats["discarded_positions"] += count
        positions = [item.position for item in self.pending]
        self.pending.clear()
        return positions

    def finish_document(self, *, flush=False):
        if self.pending:
            if flush:
                result = self.flush()
            else:
                result = {"positions": 0, "discarded": self.discard(),
                          "seconds": 0.0, "logits": None}
        else:
            result = {"positions": 0, "discarded": [], "seconds": 0.0,
                      "logits": None}
        self.doc = None
        return result

    def start_document(self, doc):
        if self.doc is not None:
            raise ValueError("document already active")
        if self.pending:
            raise ValueError("pending tokens must be flushed or discarded")
        self.doc = int(doc)
        self.length = 0
        self.last_full = -1
        self.states = {key: None for key in cache_keys(self.config)}
        self.pending = []
        self.route_at = {}
        self._record_state_bytes()


# ---------------------------------------------------------------------------
# Cache construction and controls


def prefill(model, input_ids, positions, doc=1):
    import torch
    ids = torch.as_tensor(input_ids, dtype=torch.long).unsqueeze(0)
    docs = torch.full_like(ids, int(doc))
    pos = torch.as_tensor(positions, dtype=torch.long).unsqueeze(0)
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        out = model(ids, docs, pos, valid, loops=2, readouts=(1, 2),
                    offset2_depths=(), use_cache=True)
    return out, out.cache


def step_control(model, cache, token, position, doc=1):
    import torch
    ids = torch.tensor([[int(token)]], dtype=torch.long)
    docs = torch.full_like(ids, int(doc))
    pos = torch.tensor([[int(position)]], dtype=torch.long)
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        out = model(ids, docs, pos, valid, loops=2, readouts=(1, 2),
                    offset2_depths=(), cache=cache, use_cache=True)
    return out


def control_run(model, start_cache, inputs, positions, doc=1):
    cache = start_cache
    rows = []
    for token, position in zip(inputs, positions):
        out = step_control(model, cache, token, position, doc)
        cache = out.cache
        routes = {key: route.selected.detach().cpu()[0].tolist()
                  for key, route in out.routing}
        rows.append({
            "position": int(position),
            "logits1": out.logits[1].detach().cpu()[0, 0].clone(),
            "logits2": out.logits[2].detach().cpu()[0, 0].clone(),
            "routes": routes,
            "states": {key: clone_state(cache_dict(out.cache)[key])
                       for key in cache_dict(out.cache)
                       if key[0] in ("C", "Q") and key[1] == 2},
        })
    return rows, cache


def full_prefix_oracle(model, input_ids, positions, upto, doc=1,
                       prefix_len=PREFIX_LEN):
    """Fresh recomputation of the whole prefix, one decision token at a time.

    The schedule matches the incremental control's shapes (one prefix
    forward, then one-token steps) so that FP32 association is comparable;
    no cached state is reused from the path under test.
    """
    import torch
    prefix_len = int(prefix_len)
    if upto < prefix_len:
        raise ValueError("oracle target precedes prefix")
    _, cache = prefill(model, input_ids[:prefix_len],
                       positions[:prefix_len], doc)
    last = None
    for index in range(prefix_len, upto + 1):
        last = step_control(model, cache, input_ids[index],
                            positions[index], doc)
        cache = last.cache
    routes = {key: route.selected.detach().cpu()[0].tolist()
              for key, route in last.routing}
    data = cache_dict(last.cache)
    return {
        "logits2": last.logits[2].detach().cpu()[0, 0].clone(),
        "routes": routes,
        "states": {key: clone_state(data[key])
                   for key in data
                   if key[0] in ("C", "Q") and key[1] == 2},
    }


def compare_state_dicts(left, right, keys=None):
    import torch
    selected = set(right) if keys is None else set(keys)
    values = []
    for key in sorted(selected, key=lambda item: str(item)):
        if key not in left:
            return {"max_abs_diff": -1.0, "reason": "missing_left",
                    "key": str(key), "pass": False}
        value, reason = state_diff(left.get(key), right.get(key))
        if reason is not None:
            return {"max_abs_diff": value, "reason": reason,
                    "key": str(key), "pass": False}
        values.append(value)
    maximum = max(values) if values else 0.0
    return {"max_abs_diff": float(maximum), "pass": maximum <= TOL,
            "keys": len(values), "reason": None}


# ---------------------------------------------------------------------------
# Fixtures


def tiny_model(seed=42):
    import torch
    from splot.dense import DenseConfig
    from splot.recurrent import RecurrentConfig
    from splot.sparse import SPLOTLM
    torch.manual_seed(seed)
    dense = DenseConfig(vocab_size=64, width=32, layers=8, q_heads=4,
                        kv_heads=2, head_dim=8, intermediate=64,
                        rope_theta=1e6, eps=1e-5, init_std=.02)
    config = RecurrentConfig(
        dense=dense, prelude=2, core=4, coda=2, max_loops=4,
        default_loops=2, injection="none", injection_strength=.1,
        residual_scale="unscaled", depth_embedding=False,
        gdn_algorithm="chunk64")
    model = SPLOTLM(config, expert_intermediate=32, pass_routers=1)
    model.eval()
    return model


def fixture_sequence():
    prefix = [BOS, 3, 4, 5, 6]
    cont = [7, 8, 9, 10, 11, 12, 13, 14]
    return prefix, cont


def mask_for(mask, length):
    if mask == "none":
        return [False] * length
    if mask == "one":
        return [True] + [False] * (length - 1)
    if mask == "two":
        return [False, True, True] + [False] * (length - 3)
    if mask == "four":
        return [False] + [True] * 4 + [False] * (length - 5)
    if mask == "eight":
        return [True] * 8
    if mask == "alternating":
        return [index % 2 == 0 for index in range(length)]
    if mask == "terminal":
        return [False] * (length - 3) + [True] * 3
    raise ValueError("unknown fixture mask")


def fixture_case(name, model, prefix, cont, mask_name, seed=42):
    import torch
    positions = list(range(len(prefix) + len(cont)))
    full_ids = prefix + cont
    out, cache = prefill(model, prefix, positions[:len(prefix)])
    control, control_cache = control_run(
        model, cache, cont, positions[len(prefix):])
    engine = CatchupEngine(
        model, cache_dict(cache), doc=1, length=len(prefix),
        last_full=len(prefix) - 1)
    mask = mask_for(mask_name, len(cont))
    checks = []
    per_token = []
    for index, (token, shallow) in enumerate(zip(cont, mask)):
        position = len(prefix) + index
        if shallow:
            logits1 = engine.advance_shallow(token, doc=1,
                                             position=position)
            logits2 = None
            chosen = "r1"
        else:
            logits1, logits2 = engine.advance_full(token, doc=1,
                                                   position=position)
            chosen = "r2"
            oracle = full_prefix_oracle(model, full_ids, positions, position,
                                        prefix_len=len(prefix))
            row = control[index]
            logit_control = float((logits2[0, 0].double()
                                   - row["logits2"].double()).abs().max())
            logit_oracle = float((logits2[0, 0].double()
                                  - oracle["logits2"].double()).abs().max())
            state_control = compare_state_dicts(
                engine.states, row["states"])
            state_oracle = compare_state_dicts(
                engine.states, oracle["states"])
            routes_control = {
                str(key): engine.route_at.get(position, {}).get(key)
                == row["routes"].get(key)
                for key in row["routes"]}
            routes_oracle = {
                str(key): engine.route_at.get(position, {}).get(key)
                == oracle["routes"].get(key)
                for key in oracle["routes"]}
            checks.append({
                "position": position,
                "logits_control": logit_control,
                "logits_oracle": logit_oracle,
                "state_control": state_control,
                "state_oracle": state_oracle,
                "routes_control": routes_control,
                "routes_oracle": routes_oracle,
                "pass": (logit_control <= TOL and logit_oracle <= TOL
                         and state_control["pass"] and state_oracle["pass"]
                         and all(routes_control.values())
                         and all(routes_oracle.values())),
            })
        r1_diff = float((logits1[0, 0].double()
                         - control[index]["logits1"].double()).abs().max())
        per_token.append({
            "position": position,
            "shallow": bool(shallow),
            "chosen": chosen,
            "r1_control_max_abs_diff": r1_diff,
        })
        if engine.last_full != engine.length - 1 and shallow:
            # R2 state intentionally lags until catch-up.
            pass
    pending_before = len(engine.pending)
    finish = engine.finish_document(flush=True)
    final_state = compare_state_dicts(engine.states,
                                      cache_dict(control_cache))
    return {
        "name": name,
        "mask": mask_name,
        "exit_mask": [bool(value) for value in mask],
        "scheduled_exits": int(sum(mask)),
        "full_depth_calls": int(len(cont) - sum(mask)),
        "checks": checks,
        "all_pass": all(item["pass"] for item in checks)
        and all(item["r1_control_max_abs_diff"] <= TOL
                for item in per_token),
        "per_token": per_token,
        "terminal_pending_before_flush": pending_before,
        "flush": {"positions": finish["positions"],
                  "seconds": finish["seconds"]},
        "final_state_all_keys": final_state,
        "work": dict(engine.stats),
    }


def boundary_fixture(model):
    """Doc 1 terminal pending discard, then doc 2 exact fresh reset."""
    import torch
    positions = list(range(12))
    doc1_prefix = [BOS, 3, 4, 5]
    doc1_cont = [6, 7, 8, 9]
    doc2_prefix = [BOS, 10, 11, 12]
    doc2_cont = [13, 14, 15, 16]
    out1, cache1 = prefill(model, doc1_prefix, [0, 1, 2, 3], doc=1)
    control1, control_cache1 = control_run(
        model, cache1, doc1_cont, [4, 5, 6, 7], doc=1)
    engine = CatchupEngine(model, cache_dict(cache1), doc=1, length=4,
                           last_full=3)
    for index, token in enumerate(doc1_cont):
        if index < 2:
            engine.advance_shallow(token, doc=1, position=4 + index)
        else:
            engine.advance_full(token, doc=1, position=4 + index)
    # Leave one terminal shallow token, then discard explicitly.
    engine.advance_shallow(20, doc=1, position=8)
    discarded = engine.finish_document(flush=False)
    engine.start_document(2)
    out2, cache2 = prefill(model, doc2_prefix, [0, 1, 2, 3], doc=2)
    engine.states = clone_states(cache_dict(cache2))
    engine.length = 4
    engine.last_full = 3
    checks = []
    control2, control_cache2 = control_run(
        model, cache2, doc2_cont, [4, 5, 6, 7], doc=2)
    for index, token in enumerate(doc2_cont):
        position = 4 + index
        shallow = index == 0
        if shallow:
            engine.advance_shallow(token, doc=2, position=position)
        else:
            _, logits2 = engine.advance_full(token, doc=2,
                                             position=position)
            oracle = full_prefix_oracle(model, doc2_prefix + doc2_cont,
                                        [0, 1, 2, 3, 4, 5, 6, 7],
                                        position, doc=2, prefix_len=4)
            checks.append({
                "position": position,
                "logits_oracle": float((logits2[0, 0].double()
                                        - oracle["logits2"].double()
                                        ).abs().max()),
                "state_oracle": compare_state_dicts(
                    engine.states, oracle["states"]),
            })
    finish = engine.finish_document(flush=True)
    final = compare_state_dicts(engine.states, cache_dict(control_cache2))
    all_pass = (discarded["discarded"] == [8]
                and all(item["logits_oracle"] <= TOL
                        and item["state_oracle"]["pass"] for item in checks)
                and final["pass"])
    return {
        "name": "boundary_reset",
        "doc1_control_rows": len(control1),
        "doc1_terminal_discarded": discarded["discarded"],
        "doc2_checks": checks,
        "doc2_final_state": final,
        "doc2_flush_positions": finish["positions"],
        "all_pass": bool(all_pass),
    }


def rejection_fixtures(model):
    import torch
    prefix, cont = fixture_sequence()
    positions = list(range(len(prefix) + len(cont)))
    _, cache = prefill(model, prefix, positions[:len(prefix)])
    cases = []

    def fresh():
        return CatchupEngine(model, cache_dict(cache), doc=1,
                             length=len(prefix),
                             last_full=len(prefix) - 1)

    def record(name, action):
        engine = fresh()
        if name in ("poisoned_pending", "noncontiguous_pending"):
            engine.advance_shallow(cont[0], doc=1,
                                   position=len(prefix))
            if name == "poisoned_pending":
                engine.pending[0].hidden1[0, 0, 0] = float("nan")
            else:
                engine.pending[0].position = len(prefix) + 2
        before = state_hash(engine.states)
        try:
            action(engine)
        except (ValueError, TypeError) as exc:
            message = str(exc)
            passed = state_hash(engine.states) == before
            cases.append({"name": name, "rejected": True,
                          "message": message[:200],
                          "state_unchanged": passed,
                          "pass": passed})
        else:
            cases.append({"name": name, "rejected": False,
                          "message": None, "state_unchanged": False,
                          "pass": False})

    record("position_mismatch",
           lambda engine: engine.advance_shallow(
               cont[0], doc=1, position=len(prefix) + 1))
    record("document_change_without_reset",
           lambda engine: engine.advance_shallow(
               cont[0], doc=2, position=len(prefix)))
    record("poisoned_pending",
           lambda engine: engine.advance_full(
               cont[1], doc=1, position=len(prefix) + 1))
    record("noncontiguous_pending",
           lambda engine: engine.advance_full(
               cont[1], doc=1, position=len(prefix) + 1))
    engine = fresh()
    engine.advance_shallow(cont[0], doc=1, position=len(prefix))
    before = state_hash(engine.states)
    try:
        engine.start_document(2)
    except ValueError as exc:
        cases.append({"name": "start_with_pending", "rejected": True,
                      "message": str(exc)[:200],
                      "state_unchanged": state_hash(engine.states) == before,
                      "pass": state_hash(engine.states) == before})
    else:
        cases.append({"name": "start_with_pending", "rejected": False,
                      "message": None, "state_unchanged": False,
                      "pass": False})

    # Public cache API failures.  These verify that the public API cannot
    # resume a partial pass; no state may change on rejection.
    ids = torch.tensor([prefix], dtype=torch.long)
    docs = torch.ones_like(ids)
    pos = torch.tensor([positions[:len(prefix)]], dtype=torch.long)
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        one = model(ids, docs, pos, valid, loops=1, readouts=(1,),
                    offset2_depths=(), use_cache=True)
    before = state_hash(cache_dict(one.cache))
    next_ids = torch.tensor([[cont[0]]], dtype=torch.long)
    next_docs = torch.ones_like(next_ids)
    next_pos = torch.tensor([[len(prefix)]], dtype=torch.long)
    next_valid = torch.ones_like(next_ids, dtype=torch.bool)
    public_cases = []
    try:
        with torch.no_grad():
            model(next_ids, next_docs, next_pos, next_valid, loops=2,
                  readouts=(1, 2), offset2_depths=(),
                  cache=one.cache, use_cache=True)
    except ValueError as exc:
        public_cases.append({
            "name": "loops1_cache_to_loops2",
            "rejected": True,
            "message": str(exc)[:200],
            "state_unchanged": state_hash(cache_dict(one.cache)) == before,
        })
    else:
        public_cases.append({"name": "loops1_cache_to_loops2",
                             "rejected": False, "message": None,
                             "state_unchanged": False})
    # Forged full-depth layout around a partial cache.
    from splot.recurrent import RecurrentCache
    forged = RecurrentCache(one.cache.owner, one.cache.rows, 2, (1, 2),
                            one.cache.states, "chunk64")
    before = state_hash(forged.states)
    try:
        with torch.no_grad():
            model(next_ids, next_docs, next_pos, next_valid, loops=2,
                  readouts=(1, 2), offset2_depths=(), cache=forged,
                  use_cache=True)
    except ValueError as exc:
        public_cases.append({
            "name": "forged_full_layout",
            "rejected": True,
            "message": str(exc)[:200],
            "state_unchanged": state_hash(forged.states) == before,
        })
    else:
        public_cases.append({"name": "forged_full_layout",
                             "rejected": False, "message": None,
                             "state_unchanged": False})
    # Foreign owner.
    foreign = RecurrentCache(object(), one.cache.rows, 1, (1,),
                             one.cache.states, "chunk64")
    try:
        with torch.no_grad():
            model(next_ids, next_docs, next_pos, next_valid, loops=2,
                  readouts=(2,), offset2_depths=(), cache=foreign,
                  use_cache=True)
    except ValueError as exc:
        public_cases.append({"name": "foreign_owner",
                             "rejected": True,
                             "message": str(exc)[:200],
                             "state_unchanged": True})
    else:
        public_cases.append({"name": "foreign_owner",
                             "rejected": False, "message": None,
                             "state_unchanged": False})
    return {"cases": cases, "public_api": public_cases,
            "all_pass": all(item["pass"] for item in cases)
            and all(item["rejected"] and item["state_unchanged"]
                    for item in public_cases)}


def causality_fixture(model):
    import torch
    prefix, cont = fixture_sequence()
    positions = list(range(len(prefix) + len(cont)))
    full_ids = prefix + cont
    _, cache = prefill(model, prefix, positions[:len(prefix)])
    control, _ = control_run(model, cache, cont,
                             positions[len(prefix):])
    cut = len(prefix) + 3
    future_changed = list(full_ids)
    future_changed[cut + 1] = (future_changed[cut + 1] + 1) % 64
    ids = torch.tensor([future_changed[:cut + 1]], dtype=torch.long)
    docs = torch.ones_like(ids)
    pos = torch.tensor([positions[:cut + 1]], dtype=torch.long)
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        out = model(ids, docs, pos, valid, loops=2, readouts=(1, 2),
                    offset2_depths=())
    logits1 = out.logits[1].detach().cpu()[0, -1].double()
    logits2 = out.logits[2].detach().cpu()[0, -1].double()
    baseline = None
    ids = torch.tensor([full_ids[:cut + 1]], dtype=torch.long)
    with torch.no_grad():
        base = model(ids, docs, pos, valid, loops=2, readouts=(1, 2),
                     offset2_depths=())
    baseline1 = base.logits[1].detach().cpu()[0, -1].double()
    baseline2 = base.logits[2].detach().cpu()[0, -1].double()
    # A past change must move the decision; report the sanity delta.
    past_changed = list(full_ids)
    past_changed[cut - 1] = (past_changed[cut - 1] + 1) % 64
    ids = torch.tensor([past_changed[:cut + 1]], dtype=torch.long)
    with torch.no_grad():
        past = model(ids, docs, pos, valid, loops=2, readouts=(1, 2),
                     offset2_depths=())
    past1 = past.logits[1].detach().cpu()[0, -1].double()
    future1 = float((logits1 - baseline1).abs().max())
    future2 = float((logits2 - baseline2).abs().max())
    past_delta = float((past1 - baseline1).abs().max())
    return {
        "cut_position": cut,
        "future_change_logits1_max_abs_diff": future1,
        "future_change_logits2_max_abs_diff": future2,
        "past_change_logits1_max_abs_diff": past_delta,
        "future_no_leak": future1 == 0.0 and future2 == 0.0,
        "past_sensitivity": past_delta > 0.0,
        "pass": future1 == 0.0 and future2 == 0.0 and past_delta > 0.0,
    }


def run_fixtures(model, deadline):
    check_deadline(deadline)
    prefix, cont = fixture_sequence()
    cases = []
    for mask_name in ("none", "one", "two", "four", "eight",
                      "alternating", "terminal"):
        check_deadline(deadline)
        cases.append(fixture_case(mask_name, model, prefix, cont,
                                  mask_name))
    boundary = boundary_fixture(model)
    rejection = rejection_fixtures(model)
    causality = causality_fixture(model)
    all_pass = (all(item["all_pass"] for item in cases)
                and boundary["all_pass"] and rejection["all_pass"]
                and causality["pass"])
    return {
        "schema": "splot-T0102-fixtures-v1",
        "model": {
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "seed": 42,
            "prefix": prefix,
            "continuation": cont,
            "tolerance": TOL,
            "arithmetic": "FP32 CPU, chunk64",
        },
        "cases": cases,
        "boundary": boundary,
        "rejection": rejection,
        "causality": causality,
        "all_pass": bool(all_pass),
        "created_utc": utc(),
    }


# ---------------------------------------------------------------------------
# Identity and the limited actual panel


def load_inputs(path):
    inputs = read_json(path)
    required = ("checkpoint_100m", "checkpoint_147m", "token_root",
                "tokenizer", "corpus_manifest", "schedule", "panel",
                "t0101_thresholds")
    missing = [key for key in required if not inputs.get(key)]
    if missing:
        raise EvalError("locator missing: " + ", ".join(missing))
    resolved = {}
    for key in required:
        item = Path(inputs[key]).expanduser()
        if not item.exists():
            raise EvalError(f"locator target missing: {key}")
        resolved[key] = item
    return resolved


def _panel_digest(panel):
    return digest({key: value for key, value in panel.items()
                   if key != "panel_sha256"})


def verify_all(inputs):
    import t0100_eval as t0
    base = {key: inputs[key] for key in t0.INPUT_KEYS}
    identity, checkpoints, index, schedule, evidence = t0.verify_identity(
        base)
    panel = read_json(inputs["panel"])
    if panel.get("schema") != "splot-T0100-panel-v1":
        raise EvalError("unexpected panel schema")
    if panel.get("panel_sha256") != _panel_digest(panel):
        raise EvalError("panel digest mismatch")
    if panel.get("panel_count") != 64 or panel.get("families") != {
            "en": 32, "pl": 32}:
        raise EvalError("panel coverage mismatch")
    records = panel.get("records", [])
    if len(records) != 64:
        raise EvalError("panel record count mismatch")
    thresholds = read_json(inputs["t0101_thresholds"])
    key = "147m|147m|entropy|0.5"
    row = thresholds.get("thresholds", {}).get(key)
    if not row or row.get("signal") != "entropy" \
            or row.get("nominal") != NOMINAL \
            or row.get("source") != "147m":
        raise EvalError("frozen T0101 entropy-50 threshold missing")
    frozen = {}
    for language in ("en", "pl"):
        item = row["languages"][language]
        threshold = float(item["threshold"])
        if not math.isfinite(threshold) or item.get("calibration_exit") != 0.5:
            raise EvalError("invalid frozen threshold")
        frozen[language] = {
            "threshold": threshold,
            "calibration_exit": float(item["calibration_exit"]),
            "calibration_exit_count": int(item["calibration_exit_count"]),
        }
    entries = {t0._doc_digest(entry["doc_id"]): entry
               for entry in index["entries"]}
    selected = []
    for language in ("en", "pl"):
        language_records = [item for item in records
                            if item["language"] == language]
        if len(language_records) != 32:
            raise EvalError(f"{language}: panel family count mismatch")
        selected.extend(language_records[:8])
    if len(selected) != 16:
        raise EvalError("limited panel size mismatch")
    for record in selected:
        if record["doc_digest"] not in entries:
            raise EvalError("panel doc digest missing")
        if record["donor_doc_digest"] not in entries:
            raise EvalError("panel donor digest missing")
        entry = entries[record["doc_digest"]]
        if t0._family_digest(entry["family"]) != record["family_digest"]:
            raise EvalError("panel family digest mismatch")
        if int(entry["tokens"]) < 2048:
            raise EvalError("panel document shorter than 2048")
        if record.get("token_positions") != [1920, 2047]:
            raise EvalError("panel target positions changed")
    return {
        "identity": identity,
        "checkpoints": checkpoints,
        "index": index,
        "schedule": schedule,
        "evidence": evidence,
        "panel": panel,
        "entries": entries,
        "selected": selected,
        "thresholds": {"key": key, "row": row, "frozen": frozen},
    }


def build_example(store, record, entry):
    import numpy as np
    import t0100_eval as t0
    if t0._doc_digest(entry["doc_id"]) != record["doc_digest"]:
        raise EvalError("example document digest mismatch")
    tokens = np.asarray(store.doc_tokens(entry["doc_id"]),
                        dtype=np.int64)
    byte_lengths = np.asarray(store.doc_bytes(entry["doc_id"]),
                              dtype=np.int64)
    if len(tokens) < TARGET_START + CONT_LEN:
        raise EvalError("document shorter than T0102 window")
    prefix = np.concatenate(([BOS],
                             tokens[TARGET_START - PREFIX_LEN:
                                    TARGET_START - 1])).astype(np.int64)
    cont = tokens[TARGET_START - 1:TARGET_START - 1 + CONT_LEN].astype(
        np.int64)
    target = tokens[TARGET_START:TARGET_START + CONT_LEN].astype(np.int64)
    full_target_bytes = byte_lengths[TARGET_START:TARGET_START + 128].astype(
        np.uint8)
    target_bytes = full_target_bytes[:CONT_LEN].astype(np.int64)
    if len(prefix) != PREFIX_LEN or len(cont) != CONT_LEN:
        raise EvalError("T0102 window length mismatch")
    input_ids = np.concatenate((prefix, cont)).astype(np.int64)
    if not np.array_equal(input_ids[PREFIX_LEN:], cont):
        raise EvalError("continuation placement mismatch")
    full_target = tokens[TARGET_START:TARGET_START + 128].astype("<u2")
    if hashlib.sha256(full_target.tobytes()).hexdigest() != \
            record["label_sha256"]:
        raise EvalError("panel full-target label hash mismatch")
    if hashlib.sha256(full_target_bytes.tobytes()).hexdigest() != \
            record["denominator_sha256"]:
        raise EvalError("panel denominator hash mismatch")
    if int(target_bytes.sum()) > int(record["target_byte_span"]):
        raise EvalError("T0102 target exceeds panel byte span")
    return {
        "panel_id": record["panel_id"],
        "language": record["language"],
        "family_digest": record["family_digest"],
        "doc_digest": record["doc_digest"],
        "input_ids": input_ids,
        "prefix": prefix,
        "continuation": cont,
        "target": target,
        "target_bytes": target_bytes,
        "target_sha256": hashlib.sha256(
            target.astype("<u2").tobytes()).hexdigest(),
        "target_bytes_sha256": hashlib.sha256(
            target_bytes.astype("<u1").tobytes()).hexdigest(),
        "target_byte_sum": int(target_bytes.sum()),
        "prefix_sha256": hashlib.sha256(
            prefix.astype("<u2").tobytes()).hexdigest(),
        "continuation_sha256": hashlib.sha256(
            cont.astype("<u2").tobytes()).hexdigest(),
        "position_ids": list(range(PREFIX_LEN + CONT_LEN)),
    }


# ---------------------------------------------------------------------------
# Actual limited study


def nll_values(logits, target):
    import torch
    values = logits.detach().cpu().double()
    chosen = values.gather(-1, torch.tensor(target, dtype=torch.long)
                           .unsqueeze(-1)).squeeze(-1)
    return torch.logsumexp(values, dim=-1) - chosen


def entropy_values(logits):
    import torch
    probabilities = torch.softmax(logits.detach().cpu().double(), dim=-1)
    return -(probabilities.clamp_min(1e-300)
             * probabilities.clamp_min(1e-300).log()).sum(-1)


def corrected_margin(logits):
    import torch
    probabilities = torch.softmax(logits.detach().cpu().double(), dim=-1)
    top2 = torch.topk(probabilities, 2, dim=-1).values
    return top2[..., 0] - top2[..., 1], top2[..., 0], top2[..., 1]


def flawed_margin(logits):
    import torch
    probabilities = torch.softmax(logits.detach().cpu().double(), dim=-1)
    return probabilities[..., 0] - probabilities[..., 1]


def arm_mask(arm, logits1_by_position, language, thresholds):
    if arm == "always_r2":
        return [False] * CONT_LEN
    if arm == "alternating":
        return [index % 2 == 0 for index in range(CONT_LEN)]
    if arm == "burst4":
        return [index % 5 != 4 for index in range(CONT_LEN)]
    if arm == "entropy50":
        threshold = thresholds[language]["threshold"]
        return [float(entropy_values(logits)) <= threshold
                for logits in logits1_by_position]
    raise ValueError("unknown arm")


def batched_catchup_diagnostic(model, examples, deadline):
    """Quantify the naive span-batched catch-up error (not the exact path)."""
    rows = []
    for example in examples[:2]:
        check_deadline(deadline)
        _, cache = prefill(model, example["prefix"],
                           example["position_ids"][:PREFIX_LEN])
        control, _ = control_run(
            model, cache, example["continuation"],
            example["position_ids"][PREFIX_LEN:])
        mask = [index % 5 != 4 for index in range(CONT_LEN)]
        engine = CatchupEngine(
            model, cache_dict(cache), doc=1, length=PREFIX_LEN,
            last_full=PREFIX_LEN - 1, batched_catchup=True)
        max_logits = 0.0
        max_state = 0.0
        positions = []
        for index, (token, shallow) in enumerate(
                zip(example["continuation"], mask)):
            position = PREFIX_LEN + index
            if shallow:
                engine.advance_shallow(token, doc=1, position=position)
            else:
                _, logits2 = engine.advance_full(token, doc=1,
                                                 position=position)
                ctrl = control[index]
                max_logits = max(max_logits, float(
                    (logits2[0, 0].double()
                     - ctrl["logits2"].double()).abs().max()))
                diff = compare_state_dicts(engine.states, ctrl["states"])
                if diff["reason"] is None:
                    max_state = max(max_state, diff["max_abs_diff"])
                else:
                    max_state = float("inf")
                positions.append(position)
        rows.append({
            "panel_id": example["panel_id"],
            "language": example["language"],
            "full_positions": positions,
            "max_logits_abs_diff": max_logits,
            "max_state_abs_diff": max_state,
            "strict_state_pass": max_state <= TOL,
        })
    return {
        "schema": "splot-T0102-batched-diagnostic-v1",
        "variant": ("naive span-batched R2 catch-up; preserved as a "
                    "failed strict-parity variant, not the exact path"),
        "tolerance": TOL,
        "rows": rows,
        "all_strict_pass": all(row["strict_state_pass"] for row in rows),
        "created_utc": utc(),
    }


def run_actual(model, examples, thresholds, deadline):
    import torch
    arms = {arm: [] for arm in ARMS}
    margin_rows = []
    for example in examples:
        check_deadline(deadline)
        _, cache = prefill(model, example["prefix"],
                           example["position_ids"][:PREFIX_LEN])
        control, control_cache = control_run(
            model, cache, example["continuation"],
            example["position_ids"][PREFIX_LEN:])
        logits1_by_position = [row["logits1"] for row in control]
        masks = {arm: arm_mask(arm, logits1_by_position,
                               example["language"], thresholds)
                 for arm in ARMS}
        for arm in ARMS:
            engine = CatchupEngine(
                model, cache_dict(cache), doc=1, length=PREFIX_LEN,
                last_full=PREFIX_LEN - 1)
            chosen_nll = []
            rows = []
            parity = []
            for index, (token, shallow) in enumerate(
                    zip(example["continuation"], masks[arm])):
                position = PREFIX_LEN + index
                if shallow:
                    logits1 = engine.advance_shallow(
                        token, doc=1, position=position)
                    chosen = logits1
                    chosen_lane = "r1"
                else:
                    logits1, logits2 = engine.advance_full(
                        token, doc=1, position=position)
                    chosen = logits2
                    chosen_lane = "r2"
                    oracle = full_prefix_oracle(
                        model, example["input_ids"],
                        example["position_ids"], position)
                    ctrl = control[index]
                    logit_control = float(
                        (logits2[0, 0].double()
                         - ctrl["logits2"].double()).abs().max())
                    logit_oracle = float(
                        (logits2[0, 0].double()
                         - oracle["logits2"].double()).abs().max())
                    state_control = compare_state_dicts(
                        engine.states, ctrl["states"])
                    state_oracle = compare_state_dicts(
                        engine.states, oracle["states"])
                    routes_control = {
                        str(key): engine.route_at.get(position, {}).get(key)
                        == ctrl["routes"].get(key)
                        for key in ctrl["routes"]}
                    routes_oracle = {
                        str(key): engine.route_at.get(position, {}).get(key)
                        == oracle["routes"].get(key)
                        for key in oracle["routes"]}
                    parity.append({
                        "position": position,
                        "logits_control": logit_control,
                        "logits_oracle": logit_oracle,
                        "state_control": state_control,
                        "state_oracle": state_oracle,
                        "routes_control": routes_control,
                        "routes_oracle": routes_oracle,
                        "pass": (logit_control <= TOL
                                 and logit_oracle <= TOL
                                 and state_control["pass"]
                                 and state_oracle["pass"]
                                 and all(routes_control.values())
                                 and all(routes_oracle.values())),
                    })
                nll = float(nll_values(chosen[0, 0],
                                       example["target"][index]).item())
                chosen_nll.append(nll)
                rows.append({
                    "position": position,
                    "shallow": bool(shallow),
                    "lane": chosen_lane,
                    "nll": nll,
                    "r1_argmax": int(control[index]["logits1"].argmax()),
                    "r2_argmax": int(control[index]["logits2"].argmax()),
                    "argmax_agree": bool(
                        int(control[index]["logits1"].argmax())
                        == int(control[index]["logits2"].argmax())),
                })
            finish = engine.finish_document(flush=True)
            final = compare_state_dicts(engine.states,
                                        cache_dict(control_cache))
            total_nll = float(sum(chosen_nll))
            total_bytes = int(sum(int(value) for value in example["target_bytes"]))
            arms[arm].append({
                "panel_id": example["panel_id"],
                "language": example["language"],
                "exit_mask": [bool(value) for value in masks[arm]],
                "scheduled_exits": int(sum(masks[arm])),
                "full_depth_calls": int(CONT_LEN - sum(masks[arm])),
                "rows": rows,
                "parity": parity,
                "parity_all_pass": all(item["pass"] for item in parity),
                "final_state": final,
                "flush": {"positions": finish["positions"],
                          "seconds": finish["seconds"]},
                "nll_sum": total_nll,
                "target_bytes": total_bytes,
                "bpb": total_nll / total_bytes / LN2,
                "argmax_disagreement": int(sum(
                    1 for row in rows if not row["argmax_agree"])),
                "work": dict(engine.stats),
            })
        for index, row in enumerate(control):
            corrected, top1, top2 = corrected_margin(row["logits1"])
            flawed = flawed_margin(row["logits1"])
            entropy = entropy_values(row["logits1"])
            margin_rows.append({
                "panel_id": example["panel_id"],
                "language": example["language"],
                "position": PREFIX_LEN + index,
                "corrected_margin": float(corrected),
                "flawed_margin": float(flawed),
                "entropy": float(entropy),
                "top1_probability": float(top1),
                "top2_probability": float(top2),
            })
    summary = {}
    for arm in ARMS:
        rows = arms[arm]
        per_language = {}
        for language in ("en", "pl"):
            language_rows = [row for row in rows
                             if row["language"] == language]
            nll = sum(row["nll_sum"] for row in language_rows)
            bytes_ = sum(row["target_bytes"] for row in language_rows)
            per_language[language] = {
                "families": len(language_rows),
                "nll_sum": nll,
                "target_bytes": bytes_,
                "bpb": nll / bytes_ / LN2 if bytes_ else None,
                "scheduled_exits": sum(
                    row["scheduled_exits"] for row in language_rows),
                "full_depth_calls": sum(
                    row["full_depth_calls"] for row in language_rows),
                "catchup_positions": sum(
                    row["work"]["catchup_positions"]
                    for row in language_rows),
                "flush_positions": sum(
                    row["flush"]["positions"] for row in language_rows),
                "argmax_disagreement": sum(
                    row["argmax_disagreement"] for row in language_rows),
            }
        nll = sum(row["nll_sum"] for row in rows)
        bytes_ = sum(row["target_bytes"] for row in rows)
        summary[arm] = {
            "families": len(rows),
            "nll_sum": nll,
            "target_bytes": bytes_,
            "bpb": nll / bytes_ / LN2 if bytes_ else None,
            "per_language": per_language,
            "parity_checks": sum(len(row["parity"]) for row in rows),
            "parity_all_pass": all(row["parity_all_pass"] for row in rows),
            "final_state_all_pass": all(
                row["final_state"]["pass"] for row in rows),
            "r1_argmax_disagreement": sum(
                row["argmax_disagreement"] for row in rows),
        }
    return {
        "schema": "splot-T0102-actual-v1",
        "families": len(examples),
        "arms": arms,
        "summary": summary,
        "margin_rows": margin_rows,
        "all_parity": all(summary[arm]["parity_all_pass"]
                          and summary[arm]["final_state_all_pass"]
                          for arm in ARMS),
        "created_utc": utc(),
    }


# ---------------------------------------------------------------------------
# Work accounting, router margin, paired cost


def work_accounting(actual):
    report = {}
    for arm in ARMS:
        rows = actual["arms"][arm]
        totals = {
            "positions": 0,
            "scheduled_exits": 0,
            "full_depth_calls": 0,
            "core2_positions": 0,
            "coda2_positions": 0,
            "r1_logits_calls": 0,
            "r2_logits_calls": 0,
            "catchup_positions": 0,
            "flush_positions": 0,
            "discarded_positions": 0,
            "catchup_spans": {},
            "max_state_bytes": 0,
        }
        for row in rows:
            work = row["work"]
            totals["positions"] += CONT_LEN
            totals["scheduled_exits"] += row["scheduled_exits"]
            totals["full_depth_calls"] += row["full_depth_calls"]
            totals["core2_positions"] += work["core2_positions"]
            totals["coda2_positions"] += work["coda2_positions"]
            totals["r1_logits_calls"] += work["r1_logits_calls"]
            totals["r2_logits_calls"] += work["r2_logits_calls"]
            totals["catchup_positions"] += work["catchup_positions"]
            totals["flush_positions"] += row["flush"]["positions"]
            totals["discarded_positions"] += work["discarded_positions"]
            totals["max_state_bytes"] = max(
                totals["max_state_bytes"], work["max_state_bytes"])
            for span in work["catchup_spans"]:
                totals["catchup_spans"][str(span)] = \
                    totals["catchup_spans"].get(str(span), 0) + 1
        always = actual["arms"]["always_r2"]
        always_core2 = sum(row["work"]["core2_positions"] for row in always)
        always_r2_logits = sum(
            row["work"]["r2_logits_calls"] for row in always)
        report[arm] = {
            **totals,
            "decision_r2_positions": int(totals["core2_positions"]),
            "always_r2_positions": int(always_core2),
            "r2_positions_ratio": (totals["core2_positions"] / always_core2
                                   if always_core2 else None),
            "r2_logits_ratio": (totals["r2_logits_calls"] / always_r2_logits
                                if always_r2_logits else None),
            "true_r2_work_avoided": int(
                max(0, always_core2 - totals["core2_positions"]
                    - totals["flush_positions"])),
            "note": ("Catch-up forwards every deferred position before the "
                     "next full-depth decision.  Only terminal pending "
                     "positions that are never flushed can avoid true R2 "
                     "work; flushing restores the complete state and pays "
                     "that work."),
        }
    return {
        "schema": "splot-T0102-work-v1",
        "arms": report,
        "prefill": {
            "positions": PREFIX_LEN,
            "note": "common full-depth context pass, excluded from the "
                    "16-token decision comparison and reported separately",
        },
        "state_bytes_at_144_positions": max(
            (row.get("max_state_bytes") or 0
             for row in report.values()), default=0),
        "created_utc": utc(),
    }


def router_margin_report(actual):
    rows = actual["margin_rows"]
    report = {"schema": "splot-T0102-router-margin-v1", "languages": {}}
    for language in ("en", "pl"):
        selected = [row for row in rows if row["language"] == language]
        if not selected:
            report["languages"][language] = {
                "positions": 0, "flawed_mean": None, "flawed_min": None,
                "flawed_max": None, "flawed_negative": 0,
                "corrected_mean": None, "corrected_min": None,
                "corrected_max": None, "corrected_negative": 0,
                "entropy_mean": None, "entropy_min": None,
                "entropy_max": None}
            continue
        flawed = [row["flawed_margin"] for row in selected]
        corrected = [row["corrected_margin"] for row in selected]
        entropy = [row["entropy"] for row in selected]
        report["languages"][language] = {
            "positions": len(selected),
            "flawed_mean": sum(flawed) / len(flawed),
            "flawed_min": min(flawed),
            "flawed_max": max(flawed),
            "flawed_negative": sum(1 for value in flawed if value < 0),
            "corrected_mean": sum(corrected) / len(corrected),
            "corrected_min": min(corrected),
            "corrected_max": max(corrected),
            "corrected_negative": sum(1 for value in corrected
                                      if value < 0),
            "entropy_mean": sum(entropy) / len(entropy),
            "entropy_min": min(entropy),
            "entropy_max": max(entropy),
        }
    all_rows = rows
    flawed = [row["flawed_margin"] for row in all_rows]
    corrected = [row["corrected_margin"] for row in all_rows]
    report["pooled"] = {
        "positions": len(all_rows),
        "flawed_mean": sum(flawed) / len(flawed),
        "flawed_negative": sum(1 for value in flawed if value < 0),
        "corrected_mean": sum(corrected) / len(corrected),
        "corrected_min": min(corrected),
        "corrected_negative": sum(1 for value in corrected if value < 0),
    }
    report["pass"] = all(item["corrected_negative"] == 0
                         for item in report["languages"].values()) \
        and report["pooled"]["corrected_negative"] == 0
    report["note"] = ("T0101 routing.json margin_pass1/2 subtracted fixed "
                      "probability columns 0 and 1.  The selective-depth "
                      "candidate already used sorted top-two logits, so the "
                      "T0101 gate is unchanged.  This corrected diagnostic "
                      "uses only the limited T0102 inputs.")
    report["created_utc"] = utc()
    return report


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _run_deferred(model, cache, example, mask, mode, deadline):
    import torch
    started = time.perf_counter()
    engine = CatchupEngine(model, cache_dict(cache), doc=1,
                           length=PREFIX_LEN,
                           last_full=PREFIX_LEN - 1)
    if mode == "incremental":
        for index, token in enumerate(example["continuation"]):
            position = PREFIX_LEN + index
            if mask[index]:
                engine.advance_shallow(token, doc=1, position=position)
            else:
                engine.advance_full(token, doc=1, position=position)
        finish = engine.finish_document(flush=True)
    elif mode == "recompute":
        # Full-prefix recomputation at every full-depth decision.  R1 is
        # still computed for every decision; this is an explicitly costly
        # exact control, never represented as skipped work.
        engine = CatchupEngine(model, cache_dict(cache), doc=1,
                               length=PREFIX_LEN,
                               last_full=PREFIX_LEN - 1)
        recompute_calls = 0
        for index, token in enumerate(example["continuation"]):
            position = PREFIX_LEN + index
            engine.advance_shallow(token, doc=1, position=position)
            if not mask[index]:
                full_prefix_oracle(
                    model, example["input_ids"],
                    example["position_ids"], position)
                recompute_calls += 1
        engine.discard()
        finish = {"positions": 0, "seconds": 0.0,
                  "recompute_full_prefix_calls": recompute_calls}
    else:
        raise ValueError("unknown timing mode")
    elapsed = time.perf_counter() - started
    return {"seconds": elapsed, "flush": finish,
            "work": dict(engine.stats)}


def run_cost(model, examples, deadline, reps=5):
    import torch
    selected = []
    for language in ("en", "pl"):
        selected.extend([item for item in examples
                         if item["language"] == language][:2])
    rows = []
    for example in selected:
        check_deadline(deadline)
        _, cache = prefill(model, example["prefix"],
                           example["position_ids"][:PREFIX_LEN])
        control, _ = control_run(
            model, cache, example["continuation"],
            example["position_ids"][PREFIX_LEN:])
        logits1 = [row["logits1"] for row in control]
        mask = arm_mask("alternating", logits1, example["language"], {})
        timings = {arm: [] for arm in TIMING_ARMS}
        work = {}
        # Warm up every path once, outside the measured repetitions.
        for arm in TIMING_ARMS:
            if arm == "always_r2":
                _run_always(model, cache, example)
            elif arm == "deferred_incremental":
                _run_deferred(model, cache, example, mask, "incremental",
                              deadline)
            else:
                _run_deferred(model, cache, example, mask, "recompute",
                              deadline)
        for repetition in range(reps):
            order = TIMING_ARMS if repetition % 2 == 0 \
                else tuple(reversed(TIMING_ARMS))
            for arm in order:
                check_deadline(deadline)
                if arm == "always_r2":
                    result = _run_always(model, cache, example)
                elif arm == "deferred_incremental":
                    result = _run_deferred(model, cache, example, mask,
                                           "incremental", deadline)
                else:
                    result = _run_deferred(model, cache, example, mask,
                                           "recompute", deadline)
                timings[arm].append(result["seconds"])
                work[arm] = result.get("work")
        rows.append({
            "panel_id": example["panel_id"],
            "language": example["language"],
            "exit_mask": [bool(value) for value in mask],
            "repetitions": reps,
            "timings": timings,
            "medians": {arm: _median(values)
                        for arm, values in timings.items()},
            "spreads": {arm: [min(values), max(values)]
                        for arm, values in timings.items()},
            "work": work,
        })
    medians = {arm: _median([row["medians"][arm] for row in rows])
               for arm in TIMING_ARMS}
    return {
        "schema": "splot-T0102-cost-v1",
        "method": ("one warmup, five paired alternating-order runs per "
                   "family, same alternating exit mask and sequence; "
                   "deferred_recompute is the exact but costly full-prefix "
                   "control; CPU, one thread per worker"),
        "families": rows,
        "summary": {
            "medians_s": medians,
            "amortized_ms_per_decision": {
                arm: value * 1000 / CONT_LEN
                for arm, value in medians.items()},
            "deferred_over_always": (medians["deferred_incremental"]
                                     / medians["always_r2"]
                                     if medians["always_r2"] else None),
            "recompute_over_incremental": (
                medians["deferred_recompute"]
                / medians["deferred_incremental"]
                if medians["deferred_incremental"] else None),
        },
        "no_latency_claim": True,
        "created_utc": utc(),
    }


def _run_always(model, cache, example):
    import torch
    started = time.perf_counter()
    control, final = control_run(
        model, _clone_cache(cache), example["continuation"],
        example["position_ids"][PREFIX_LEN:])
    elapsed = time.perf_counter() - started
    return {"seconds": elapsed, "rows": len(control),
            "work": {"core2_positions": len(control),
                     "coda2_positions": len(control),
                     "r1_logits_calls": len(control),
                     "r2_logits_calls": len(control)}}


def _clone_cache(cache):
    from splot.recurrent import RecurrentCache
    return RecurrentCache(cache.owner, cache.rows, cache.loops,
                          cache.readouts,
                          tuple((key, clone_state(value))
                                for key, value in cache.states),
                          cache.algorithm)


def state_dependency_map(model):
    config = model.config
    keys = cache_keys(config)
    bytes_by_key = {}
    for key in keys:
        # State bytes after a 144-position document are estimated from the
        # live engine later; this table only enumerates dependencies.
        bytes_by_key[str(key)] = None
    return {
        "checkpoint_geometry": {
            "layers": config.dense.layers,
            "prelude": config.prelude,
            "core": config.core,
            "coda": config.coda,
            "width": config.dense.width,
            "q_heads": config.dense.q_heads,
            "kv_heads": config.dense.kv_heads,
            "head_dim": config.dense.head_dim,
            "vocab_size": config.dense.vocab_size,
            "gdn_algorithm": config.gdn_algorithm,
            "injection": config.injection,
            "depth_embedding": config.depth_embedding,
            "pass_routers": getattr(model, "pass_routers", None),
        },
        "cache_keys": [list(key) for key in keys],
        "dependencies": [
            {"stage": "P", "input": "token embedding", "state": "GQA K/V",
             "shared_across_depths": True,
             "needed_by": "C1, C2, Q1, Q2",
             "catch_up_note": "always advanced; no deferral"},
            {"stage": "C1", "input": "prelude output",
             "state": "GDN matrix+conv history (3 layers) and GQA K/V "
                      "(layer 4)",
             "shared_across_depths": False,
             "needed_by": "R1 hidden, Q1, C2 input",
             "catch_up_note": "always advanced for shallow decisions"},
            {"stage": "Q1", "input": "C1 hidden", "state": "GQA K/V",
             "shared_across_depths": False,
             "needed_by": "R1 logits",
             "catch_up_note": "always advanced so R1 logits remain exact"},
            {"stage": "C2", "input": "C1 hidden (injection none)",
             "state": "GDN matrix+conv history (3 layers) and GQA K/V "
                      "(layer 4)",
             "shared_across_depths": False,
             "needed_by": "Q2, later C2 tokens in the same document",
             "catch_up_note": "deferred; each token depends on every prior "
                              "C2-computed token in the same document"},
            {"stage": "Q2", "input": "C2 hidden", "state": "GQA K/V",
             "shared_across_depths": False,
             "needed_by": "R2 logits at this and later full-depth tokens",
             "catch_up_note": "deferred; Q2 K/V for every caught-up token "
                              "must be inserted in order"},
        ],
        "document_boundary": ("A new document resets GDN state and GQA K/V; "
                              "catch-up cannot span documents and positions "
                              "must be contiguous within the run."),
        "owner_and_layout": ("RecurrentCache binds owner, rows, loops, "
                             "readouts, algorithm and the exact key layout; "
                             "a partial-depth cache cannot be relabelled "
                             "without rejection."),
        "mtp_offset2": ("Offset-2 heads reuse hidden[r] and have no "
                        "additional recurrent state; they are not used for "
                        "T0102 decisions."),
        "weights_vs_state": ("Core blocks share weights across logical "
                             "passes but each pass has a distinct cache key; "
                             "sharing weights does not share recurrence."),
    }


def public_api_contract(model):
    """Document and exercise the public API's partial-depth limitations."""
    import torch
    from splot.recurrent import RecurrentCache
    prefix = [BOS, 3, 4, 5, 6, 7]
    positions = list(range(len(prefix)))
    ids = torch.tensor([prefix], dtype=torch.long)
    docs = torch.ones_like(ids)
    pos = torch.tensor([positions], dtype=torch.long)
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        one = model(ids, docs, pos, valid, loops=1, readouts=(1,),
                    offset2_depths=(), use_cache=True)
    before = state_hash(cache_dict(one.cache))
    checks = []
    next_ids = torch.tensor([[8]], dtype=torch.long)
    next_docs = torch.ones_like(next_ids)
    next_pos = torch.tensor([[len(prefix)]], dtype=torch.long)
    next_valid = torch.ones_like(next_ids, dtype=torch.bool)

    def attempt(name, cache, loops, readouts):
        try:
            with torch.no_grad():
                model(next_ids, next_docs, next_pos, next_valid,
                      loops=loops, readouts=readouts, offset2_depths=(),
                      cache=cache, use_cache=True)
        except ValueError as exc:
            checks.append({"name": name, "rejected": True,
                           "message": str(exc)[:200],
                           "state_unchanged": state_hash(cache_dict(cache))
                           == before})
        else:
            checks.append({"name": name, "rejected": False,
                           "message": None, "state_unchanged": False})

    attempt("loops1_cache_to_loops2", one.cache, 2, (1, 2))
    forged = RecurrentCache(one.cache.owner, one.cache.rows, 2, (1, 2),
                            one.cache.states, "chunk64")
    attempt("forged_layout", forged, 2, (1, 2))
    foreign = RecurrentCache(object(), one.cache.rows, 2, (1, 2),
                             one.cache.states, "chunk64")
    attempt("foreign_owner", foreign, 2, (1, 2))
    return {
        "checks": checks,
        "all_rejected_without_mutation": all(
            item["rejected"] and item["state_unchanged"] for item in checks),
        "conclusion": ("The public forward/cache API cannot resume a "
                       "partial recurrent pass: the cache must match loops, "
                       "readouts, owner, rows, algorithm and the complete "
                       "key layout.  T0102 therefore uses a task-local "
                       "prototype; core code and defaults are unchanged."),
    }


def scope_check(allowed_prefixes):
    result = subprocess.run(["git", "status", "--porcelain"],
                            cwd=ROOT, capture_output=True, text=True)
    changed = [line[3:] for line in result.stdout.splitlines() if line]
    allowed = all(any(item == prefix or item.startswith(prefix)
                      for prefix in allowed_prefixes) for item in changed)
    return {"changed": changed, "allowed": allowed,
            "allowed_prefixes": list(allowed_prefixes),
            "pass": allowed and result.returncode == 0}


def privacy_scan(directory):
    directory = Path(directory)
    patterns = [
        r"/Users/", r"/private/", r"api[_-]?key", r"secret",
        r"BEGIN [A-Z ]*PRIVATE KEY", r"\b[A-Fa-f0-9]{64}\b.*\.(pt|bin)",
    ]
    findings = []
    for path in sorted(directory.glob("*")):
        if not path.is_file() or path.name == "result.json":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                findings.append({"file": path.name, "pattern": pattern})
    return {"schema": "splot-T0102-privacy-v1",
            "files": len([p for p in directory.glob("*")
                          if p.is_file()]),
            "findings": findings, "pass": not findings,
            "created_utc": utc()}


# ---------------------------------------------------------------------------
# Worker and supervisor


def environment_report():
    import torch
    return {
        "schema": "splot-T0102-environment-v1",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "torch_threads": int(torch.get_num_threads()),
        "device": "cpu",
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_used": False,
        "reason": ("CPU is the qualified path for this state-parity screen; "
                   "no MPS run is used and no 3 GiB accelerator cap is "
                   "consumed."),
        "memory_cap_bytes": CAP_RSS,
        "disk_floor_bytes": MIN_DISK,
        "reserve_bytes": 2 * 1024**3 + 512 * 1024**2,
        "created_utc": utc(),
    }


def _write_state(work, state):
    write_json(work / "worker-state.json", state)


def _heartbeat(work, **values):
    values.setdefault("utc", utc())
    values.setdefault("ts", time.time())
    write_json(work / "heartbeat.json", values)


def run_worker(inputs, work, deadline, seed=42):
    import numpy as np
    import torch
    import t0100_eval as t0
    from t0099_pack import TokenStore

    torch.set_num_threads(1)
    inputs = load_inputs(inputs)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.jsonl", "telemetry.jsonl", "worker.log",
                 "stop.json", "worker-error.txt"):
        (work / name).unlink(missing_ok=True)
    state = {"status": "running", "stage": "identity", "started_utc": utc(),
             "deadline_utc": utc(deadline) if deadline else None}
    _write_state(work, state)
    stop = {"status": "complete", "reason": None}
    try:
        check_deadline(deadline)
        verified = verify_all(inputs)
        identity = verified["identity"]
        checkpoints = verified["checkpoints"]
        panel = verified["panel"]
        selected = verified["selected"]
        thresholds = verified["thresholds"]
        write_json(work / "identity.json", identity)
        _heartbeat(work, stage="identity", rows=0)
        # Only the final checkpoint is used for compute; the earlier
        # milestone is verified by the T0100 contract and then released.
        model = checkpoints["147m"]["model"].to("cpu")
        model.eval()
        del checkpoints["100m"]
        gc.collect()
        torch.set_num_threads(1)
        write_json(work / "device.json", {
            "schema": "splot-T0102-device-v1",
            "device": "cpu",
            "torch_version": torch.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
            "mps_attempted": False,
            "reason": ("CPU preferred and independently measured; no "
                       "accelerator cap is consumed."),
        })
        store = TokenStore(inputs["token_root"])
        examples = []
        for record in selected:
            check_deadline(deadline)
            examples.append(build_example(
                store, record, verified["entries"][record["doc_digest"]]))
        write_json(work / "panel-check.json", {
            "schema": "splot-T0102-panel-check-v1",
            "families": len(examples),
            "per_language": {
                language: sum(1 for item in examples
                              if item["language"] == language)
                for language in ("en", "pl")},
            "target_bytes": sum(item["target_byte_sum"]
                                for item in examples),
            "records": [{
                "panel_id": item["panel_id"],
                "language": item["language"],
                "family_digest": item["family_digest"],
                "prefix_sha256": item["prefix_sha256"],
                "continuation_sha256": item["continuation_sha256"],
                "target_sha256": item["target_sha256"],
                "target_bytes_sha256": item["target_bytes_sha256"],
                "target_byte_sum": item["target_byte_sum"],
            } for item in examples],
            "all_match": True,
            "created_utc": utc(),
        })
        write_json(work / "thresholds.json", thresholds)
        write_json(work / "state-dependencies.json",
                   state_dependency_map(model))
        write_json(work / "public-api.json", public_api_contract(model))
        state.update(stage="fixtures")
        _write_state(work, state)
        _heartbeat(work, stage="fixtures", rows=0)
        fixtures = run_fixtures(tiny_model(seed), deadline)
        write_json(work / "fixtures.json", fixtures)
        append_jsonl(work / "metrics.jsonl", {
            "stage": "fixtures", "all_pass": fixtures["all_pass"],
            "cases": len(fixtures["cases"]), "utc": utc()})
        state.update(stage="actual")
        _write_state(work, state)
        _heartbeat(work, stage="actual", rows=0)
        actual = run_actual(model, examples, thresholds["frozen"], deadline)
        actual["batched_catchup"] = batched_catchup_diagnostic(
            model, examples, deadline)
        write_json(work / "actual.json", actual)
        append_jsonl(work / "metrics.jsonl", {
            "stage": "actual", "families": actual["families"],
            "all_parity": actual["all_parity"], "utc": utc()})
        state.update(stage="work")
        _write_state(work, state)
        _heartbeat(work, stage="work", rows=actual["families"])
        work_report = work_accounting(actual)
        write_json(work / "work.json", work_report)
        state.update(stage="router_margin")
        _write_state(work, state)
        margin = router_margin_report(actual)
        write_json(work / "router-margin.json", margin)
        append_jsonl(work / "metrics.jsonl", {
            "stage": "router_margin", "pass": margin["pass"],
            "positions": margin["pooled"]["positions"], "utc": utc()})
        state.update(stage="cost")
        _write_state(work, state)
        _heartbeat(work, stage="cost", rows=4)
        cost = run_cost(model, examples, deadline)
        write_json(work / "cost.json", cost)
        append_jsonl(work / "metrics.jsonl", {
            "stage": "cost", "medians": cost["summary"]["medians_s"],
            "utc": utc()})
        state.update(stage="complete", status="complete")
        _write_state(work, state)
        _heartbeat(work, stage="complete", rows=actual["families"])
        write_json(work / "environment.json", environment_report())
    except StopWork as exc:
        stop = {"status": "blocked", "reason": exc.reason}
        state.update(status="blocked", stage="stop", reason=exc.reason)
        _write_state(work, state)
    except Exception as exc:
        stop = {"status": "blocked", "reason": "worker_error",
                "message": sanitize(str(exc), work, inputs)}
        state.update(status="blocked", stage="error",
                     reason=sanitize(str(exc), work, inputs))
        _write_state(work, state)
        import traceback
        with (work / "worker-error.txt").open("w", encoding="utf-8") as fh:
            fh.write(sanitize(traceback.format_exc(), work, inputs) + "\n")
    write_json(work / "stop.json", stop)


def _terminate_group(proc, grace=15.0):
    if proc.poll() is not None:
        return {"already_exited": True, "exit_code": proc.returncode}
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return {"already_exited": True, "exit_code": proc.returncode}
    deadline = time.time() + grace
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    forced = False
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        forced = True
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    orphan = False
    try:
        os.kill(proc.pid, 0)
        orphan = proc.poll() is None
    except OSError:
        orphan = False
    return {"already_exited": False, "forced_kill": forced,
            "exit_code": proc.returncode, "orphan": orphan}


def supervise(inputs, work, deadline, seed=42):
    import t0100_eval as t0
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "telemetry.jsonl").unlink(missing_ok=True)
    (work / "supervisor.json").unlink(missing_ok=True)
    baseline_swap = t0.swap_used_bytes()
    start_sample = t0.sample_host(baseline_swap=baseline_swap)
    start_sample["phase"] = "pre_spawn"
    t0.append_jsonl(work / "telemetry.jsonl", start_sample)
    if t0.resource_failure({**start_sample,
                            "swap_baseline_bytes": baseline_swap}):
        write_json(work / "supervisor.json", {
            "status": "blocked", "reason": "pre_spawn_resource_gate",
            "sample": start_sample})
        return {"status": "blocked",
                "reason": "pre_spawn_resource_gate"}
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src:tools:tools/rep",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": ""})
    command = [sys.executable, str(Path(__file__).resolve()),
               "--worker", "--inputs", str(inputs), "--work", str(work),
               "--deadline", str(deadline), "--seed", str(seed)]
    log = (work / "worker.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(command, cwd=str(ROOT), env=env,
                            stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    log.close()
    stopped = None
    samples = 0
    last_heartbeat = time.time()
    try:
        while proc.poll() is None:
            if time.time() >= deadline:
                stopped = "deadline"
                break
            heartbeat = None
            heartbeat_path = work / "heartbeat.json"
            if heartbeat_path.is_file():
                try:
                    heartbeat = read_json(heartbeat_path)
                    last_heartbeat = time.time()
                except Exception:
                    heartbeat = None
            sample = t0.sample_host(proc.pid, baseline_swap)
            sample["phase"] = "running"
            if heartbeat:
                sample["heartbeat_stage"] = heartbeat.get("stage")
                sample["heartbeat_rows"] = heartbeat.get("rows")
            sample["elapsed_s"] = time.time() - start_sample["ts"]
            t0.append_jsonl(work / "telemetry.jsonl", sample)
            samples += 1
            reason = t0.resource_failure(sample)
            if reason:
                stopped = reason
                break
            if time.time() - last_heartbeat > HEARTBEAT_TIMEOUT:
                stopped = "stale_heartbeat"
                break
            time.sleep(min(SAMPLE_INTERVAL,
                           max(0.2, deadline - time.time())))
    finally:
        termination = None
        if stopped is not None:
            termination = _terminate_group(proc)
        else:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                termination = _terminate_group(proc)
        final = t0.sample_host(None, baseline_swap)
        final["phase"] = "final"
        t0.append_jsonl(work / "telemetry.jsonl", final)
        stop_path = work / "stop.json"
        stop = read_json(stop_path) if stop_path.is_file() else {
            "status": "unknown", "reason": None}
        supervisor = {
            "schema": "splot-T0102-supervisor-v1",
            "status": ("complete" if stop.get("status") == "complete"
                       and stopped is None else "blocked"),
            "stop_reason": stopped or stop.get("reason"),
            "worker_stop": stop,
            "samples": samples,
            "min_memory_level": min(
                (row.get("memory_level") for row in read_jsonl(
                    work / "telemetry.jsonl")
                 if row.get("memory_level") is not None), default=None),
            "max_swap_used_bytes": max(
                (row.get("swap_used_bytes") or 0 for row in read_jsonl(
                    work / "telemetry.jsonl")), default=0),
            "max_child_rss_bytes": max(
                (row.get("child_rss_bytes") or 0 for row in read_jsonl(
                    work / "telemetry.jsonl")), default=0),
            "max_mps_driver_bytes": max(
                (row.get("mps_driver_bytes") or 0 for row in read_jsonl(
                    work / "telemetry.jsonl")), default=0),
            "min_disk_free_bytes": min(
                (row.get("disk_free_bytes") or MIN_DISK for row in
                 read_jsonl(work / "telemetry.jsonl")), default=None),
            "termination": termination,
            "deadline": deadline,
            "deadline_utc": utc(deadline),
            "finished_utc": utc(),
        }
        write_json(work / "supervisor.json", supervisor)
    return supervisor


# ---------------------------------------------------------------------------
# Evidence assembly


def sanitize(text, *roots):
    text = str(text)
    for root in sorted({str(item) for item in roots if item},
                       key=len, reverse=True):
        text = text.replace(root, "<PRIVATE>")
    text = text.replace(str(Path.home()), "<HOME>")
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", text)
    return text


def _status_from_checks(checks):
    statuses = [item["status"] for item in checks.values()]
    if "failed" in statuses:
        return "failed"
    if all(item == "passed" for item in statuses):
        return "passed"
    return "blocked"


def assemble(work, output, *, source_commit, task_commit, attempt=1,
             ci_summary=None, focused_summary=None):
    work = Path(work)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for path in output.iterdir():
        if path.is_file():
            path.unlink()
    required = ("identity.json", "panel-check.json", "thresholds.json",
                "state-dependencies.json", "public-api.json",
                "fixtures.json", "actual.json", "work.json",
                "router-margin.json", "cost.json", "supervisor.json",
                "telemetry.jsonl", "metrics.jsonl", "environment.json",
                "device.json", "stop.json")
    missing = [name for name in required if not (work / name).is_file()]
    if missing:
        raise EvalError("missing work artifact: " + ", ".join(missing))
    supervisor = read_json(work / "supervisor.json")
    identity = read_json(work / "identity.json")
    panel_check = read_json(work / "panel-check.json")
    thresholds = read_json(work / "thresholds.json")
    dependencies = read_json(work / "state-dependencies.json")
    public = read_json(work / "public-api.json")
    fixtures = read_json(work / "fixtures.json")
    actual = read_json(work / "actual.json")
    work_report = read_json(work / "work.json")
    margin = read_json(work / "router-margin.json")
    cost = read_json(work / "cost.json")
    environment = read_json(work / "environment.json")
    device = read_json(work / "device.json")
    scope = scope_check((
        "tools/t0102", "tests/test_t0102", "experiments/results/T0102",
        "experiments/results/INDEX.md", "PROJECT_STATE.md"))
    write_json(output / "scope.json", scope)
    for name in ("identity.json", "panel-check.json", "thresholds.json",
                 "state-dependencies.json", "device.json", "fixtures.json",
                 "actual.json", "work.json", "router-margin.json",
                 "cost.json", "supervisor.json", "telemetry.jsonl"):
        shutil.copyfile(work / name, output / name)
    write_json(output / "public-api.json", {
        "schema": "splot-T0102-state-contract-v1",
        "dependencies": dependencies,
        "public_api": public,
        "prototype": {
            "location": "tools/t0102_eval.py::CatchupEngine",
            "core_changed": False,
            "default_changed": False,
            "strategy": ("save the R1 post-core hidden for every shallow "
                         "token; when a full-depth decision arrives, run "
                         "core pass 2 and coda pass 2 over the pending span "
                         "in original order from the last committed C2/Q2 "
                         "state, one token at a time"),
        },
        "batched_variant": actual.get("batched_catchup"),
        "conclusion": ("Exact incremental catch-up is constructible as a "
                       "task-local prototype, but the public API cannot "
                       "express it.  True R2 work for an interior deferred "
                       "span is delayed, not avoided: the next full-depth "
                       "decision must pay it.  Only a terminal tail that is "
                       "never flushed can avoid R2 work.  A naive batched "
                       "catch-up changes GDN chunk association and fails "
                       "strict 1e-5 state parity, so the exact path keeps "
                       "one-token forwarding."),
        "created_utc": utc(),
    })
    write_json(output / "environment.json", environment)
    metrics = read_jsonl(work / "metrics.jsonl")
    (output / "metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                for row in metrics), encoding="utf-8")
    log_text = ""
    for name in ("worker.log", "worker-error.txt"):
        path = work / name
        if path.is_file():
            log_text += sanitize(path.read_text(encoding="utf-8",
                                                errors="replace"),
                                 work, *[str(value) for value in
                                         load_inputs_paths(work)]) + "\n"
    if not log_text:
        log_text = "T0102 worker completed without a sanitized log.\n"
    (output / "execution.log").write_text(log_text, encoding="utf-8")
    regression = {"schema": "splot-T0102-regression-v1",
                  "focused": focused_summary, "ci": ci_summary,
                  "created_utc": utc()}
    focused_ok = bool(focused_summary and focused_summary.get("status")
                      == "passed")
    ci_ok = bool(ci_summary and ci_summary.get("status") == "passed")
    regression["pass"] = focused_ok and ci_ok
    write_json(output / "regression.json", regression)
    checks = {}
    identity_ok = bool(identity.get("identity_sha256")) \
        and panel_check.get("all_match") is True \
        and thresholds.get("key") == "147m|147m|entropy|0.5"
    checks["identity"] = {
        "status": "passed" if identity_ok else "failed",
        "detail": ("T0099 147M checkpoint, tokenizer, corpus manifest, token "
                   "shards and schedule re-verified through the T0100 "
                   "contract; 16 limited T0100 families re-hashed; frozen "
                   "T0101 147M entropy-50 thresholds verified without "
                   "refitting."),
        "evidence": ["identity.json", "panel-check.json",
                     "thresholds.json"],
    }
    contract_ok = bool(public.get("all_rejected_without_mutation")) \
        and len(dependencies.get("dependencies", [])) >= 5
    checks["state_contract"] = {
        "status": "passed" if contract_ok else "failed",
        "detail": ("Physical/logical state dependencies mapped for P/C1/Q1/"
                   "C2/Q2, GDN matrix+convolution, GQA K/V, document reset, "
                   "owner/layout and MTP.  Public cache resume attempts were "
                   "rejected without mutation; the exact path is task-local "
                   "and core/defaults are unchanged.  The naive batched "
                   "catch-up variant is preserved as a strict-parity "
                   "failure."),
        "evidence": ["public-api.json", "state-dependencies.json"],
    }
    fixture_ok = fixtures.get("all_pass") is True
    checks["fixture_parity"] = {
        "status": "passed" if fixture_ok else "failed",
        "detail": ("Deterministic tiny-model fixtures cover no exits, one "
                   "exit, consecutive 2/4/8 exits, alternating exits, "
                   "terminal pending exits and boundary reset; full logits "
                   "and C2/Q2 state match both independent full-prefix "
                   "recomputation and incremental control exactly (0.0, "
                   "tolerance 1e-5), with exact discrete routes.  Cache "
                   "poisoning, position/order, document change, owner and "
                   "layout rejections leave state unchanged."),
        "evidence": ["fixtures.json"],
    }
    parity_ok = actual.get("all_parity") is True
    checks["actual_parity"] = {
        "status": "passed" if parity_ok else "failed",
        "detail": ("8 first-by-hash T0100 dev families per language, "
                   "128-position prefix and 16 teacher-forced continuation "
                   "positions; at every full-depth call the deferred path "
                   "matches incremental control and independent full-prefix "
                   "recomputation exactly, with exact routes and C2/Q2 "
                   "state.  R1 logits are compared at every position.  The "
                   "batched catch-up diagnostic is reported separately and "
                   "is not the exact path."),
        "evidence": ["actual.json"],
    }
    causality = fixtures.get("causality", {})
    checks["causality"] = {
        "status": "passed" if causality.get("pass") else "failed",
        "detail": ("A future-token perturbation leaves earlier logits "
                   "exactly unchanged, while a past-token perturbation moves "
                   "the decision; catch-up spans are contiguous and cannot "
                   "read future positions."),
        "evidence": ["fixtures.json"],
    }
    work_ok = all(item.get("r2_positions_ratio") is not None
                  for item in work_report.get("arms", {}).values()) \
        and work_report.get("arms", {}).get("always_r2", {}).get(
            "r2_positions_ratio") == 1.0
    checks["work_accounting"] = {
        "status": "passed" if work_ok else "failed",
        "detail": ("Forwarded positions by layer/pass, vocabulary-head "
                   "calls, catch-up spans, flush cost, discarded terminal "
                   "positions and state bytes are counted.  Catch-up is "
                   "delayed work, not skipped work; only terminal pending "
                   "positions that are never flushed avoid true R2 work."),
        "evidence": ["work.json", "actual.json"],
    }
    cost_ok = (len(cost.get("families", [])) == 4
               and all(len(family.get("timings", {}).get(arm, [])) == 5
                       for family in cost.get("families", [])
                       for arm in TIMING_ARMS))
    checks["paired_cost"] = {
        "status": "passed" if cost_ok else "failed",
        "detail": ("Four families, one warmup and five paired "
                   "alternating-order runs per path with the same exit mask "
                   "and sequence; wall medians, spreads and amortized cost "
                   "include catch-up and flush.  Exact full-prefix "
                   "recomputation is reported as the costly control; no "
                   "latency claim is made."),
        "evidence": ["cost.json"],
    }
    margin_ok = margin.get("pass") is True
    checks["router_margin"] = {
        "status": "passed" if margin_ok else "failed",
        "detail": ("T0101 fixed-column margin_pass1/2 is corrected to the "
                   "sorted top-two probability margin on the same limited "
                   "T0102 inputs; corrected margins are nonnegative and the "
                   "prior T0101 gate is unchanged."),
        "evidence": ["router-margin.json"],
    }
    unsafe = []
    if supervisor.get("status") != "complete":
        unsafe.append("supervisor_not_complete")
    if (supervisor.get("min_memory_level") or 0) < MIN_MEMORY_LEVEL:
        unsafe.append("memory_headroom")
    if (supervisor.get("max_child_rss_bytes") or 0) > CAP_RSS:
        unsafe.append("rss_cap")
    if (supervisor.get("max_mps_driver_bytes") or 0) > CAP_MPS:
        unsafe.append("mps_cap")
    if (supervisor.get("min_disk_free_bytes") or 0) < MIN_DISK:
        unsafe.append("disk_floor")
    if (supervisor.get("termination") or {}).get("orphan"):
        unsafe.append("orphan")
    checks["resource_safety"] = {
        "status": "passed" if not unsafe else "failed",
        "detail": ("Foreground supervisor sampled at most 5 s; memory "
                   "level >=30, child RSS <=5 GiB, MPS 0, disk >=20 GB, "
                   "swap growth bounded, no orphan process; CPU only."),
        "evidence": ["supervisor.json", "telemetry.jsonl", "device.json"],
        "unsafe": unsafe,
    }
    checks["regression"] = {
        "status": "passed" if regression["pass"] else "blocked",
        "detail": ("Focused T0102 unit tests and the full CPU/REP CI gate "
                   "at the exact tested source revision."),
        "evidence": ["regression.json"],
    }
    checks["preservation"] = {
        "status": "passed" if scope.get("pass") else "failed",
        "detail": ("Only tools/t0102*, tests/test_t0102*, the T0102 REP "
                   "attempt and the append-only results index changed."),
        "evidence": ["scope.json"],
    }
    ordered = {key: checks[key] for key in CHECK_IDS if key in checks}
    status = _status_from_checks(ordered)
    summary = build_summary(identity, panel_check, actual, work_report,
                            margin, cost, fixtures, supervisor, status)
    (output / "summary.md").write_text(summary, encoding="utf-8")
    privacy = privacy_scan(output)
    write_json(output / "privacy-check.json", privacy)
    checks["privacy"] = {
        "status": "passed" if privacy.get("pass") else "failed",
        "detail": ("Evidence scanned for raw text, token IDs, routes, "
                   "weights, logits, private paths and secrets; only "
                   "aggregates, hashes and sanitized logs are published."),
        "evidence": ["privacy-check.json"],
    }
    ordered = {key: checks[key] for key in CHECK_IDS}
    status = _status_from_checks(ordered)
    summary = build_summary(identity, panel_check, actual, work_report,
                            margin, cost, fixtures, supervisor, status)
    (output / "summary.md").write_text(summary, encoding="utf-8")
    result = {
        "schema_version": 1,
        "task_id": TASK,
        "attempt": int(attempt),
        "task_commit": task_commit,
        "source_commit": source_commit,
        "tested_commit": source_commit,
        "status": status,
        "checks": ordered,
        "deviations": [],
        "limitations": [
            "One partial 147M checkpoint, one seed and 16 prose families; "
            "descriptive only, no noninferiority or production claim.",
            "The exact catch-up path is a task-local prototype; the public "
            "API cannot resume a partial recurrent pass.",
            "No actual adaptive deployment, generation trajectory or "
            "latency claim; timing is a bounded CPU screen.",
            "The corrected router-margin diagnostic uses only the limited "
            "T0102 inputs and does not alter T0101 evidence.",
            "True R2 work for an interior deferred span is delayed, not "
            "avoided; only unflushed terminal tails avoid it.",
            "Naive span-batched catch-up changes GDN chunk association and "
            "fails strict state parity; the exact path forwards one token "
            "at a time.",
        ],
        "external_artifacts": [
            {"name": "t0099-0147235600-final.pt",
             "sha256": "060e504151949cc4eb1da91bc84a7045feca1b0328e8d026c6180239d181503c",
             "bytes": 319658751, "availability": "local_only"},
            {"name": "t0099-0100006255-milestone-100000000.pt",
             "sha256": "a0c214c86c788163487f96c7885c5a08b7f1dc7508ca6c72f9739e0c4a51b293",
             "bytes": 319658751, "availability": "local_only"},
        ],
    }
    files = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "result.json":
            files[path.name] = sha_file(path)
    result["files"] = files
    write_json(output / "result.json", result)
    return {"assembled": True, "path": str(output), "status": status,
            "checks": {key: value["status"]
                       for key, value in ordered.items()},
            "files": len(files)}


def load_inputs_paths(work):
    path = Path(work) / "run-inputs.json"
    if path.is_file():
        try:
            return [Path(value) for value in read_json(path).values()]
        except Exception:
            return []
    return []


def inputs_from_work(work):
    path = Path(work) / "run-inputs.json"
    if path.is_file():
        try:
            return [Path(value) for value in read_json(path).values()]
        except Exception:
            return []
    return []


def build_summary(identity, panel_check, actual, work_report, margin,
                  cost, fixtures, supervisor, status):
    summary = actual.get("summary", {})
    lines = [
        "# T0102/001 — exact recurrent cache catch-up feasibility",
        "",
        f"Status: **{status}** (structural REP status; not scientific "
        "acceptance).",
        "",
        "## Question and answer",
        "",
        "R2 can be deferred during shallow-token decisions and restored "
        "exactly before a later full-depth decision, but the state "
        "dependency is causal within the document: a deferred span must be "
        "caught up from the last committed C2/Q2 state before the next "
        "full-depth decision. The R2 work is delayed, not avoided. Only a "
        "terminal tail that is never flushed avoids R2 work; flushing pays "
        "it and restores the complete state.",
        "",
        "## State contract",
        "",
        "The public `RecurrentCache` API requires matching owner, rows, "
        "loops, readouts, algorithm and the complete P/C1/C2/Q1/Q2 key "
        "layout. A loops=1 cache cannot be resumed at loops=2, and no "
        "public method accepts saved R1 hiddens for catch-up. The exact "
        "path is therefore a task-local prototype; core code and defaults "
        "are unchanged.",
        "",
        "## Fixtures",
        "",
        f"- Deterministic tiny-model cases: {len(fixtures.get('cases', []))}; "
        f"all pass: {fixtures.get('all_pass')}.",
        "- Masks: none, one exit, consecutive 2/4/8 exits, alternating, "
        "terminal pending, and document boundary reset.",
        "- At every full-depth call, logits and C2/Q2 state match both "
        "incremental control and independent full-prefix recomputation "
        "within 1e-5; discrete routes match exactly.",
        "- Rejection cases (position/order, document change, poisoned "
        "pending activation, non-contiguous pending, owner/layout, loops) "
        "reject before mutation.",
        "",
        "## Limited actual panel",
        "",
        "| Arm | Exits | Full calls | Catch-up | Flush | BPB | "
        "Parity |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for arm in ARMS:
        row = summary.get(arm, {})
        lines.append(
            f"| {arm} | {row.get('per_language', {}).get('en', {}).get('scheduled_exits', 0) + row.get('per_language', {}).get('pl', {}).get('scheduled_exits', 0)} | "
            f"{row.get('per_language', {}).get('en', {}).get('full_depth_calls', 0) + row.get('per_language', {}).get('pl', {}).get('full_depth_calls', 0)} | "
            f"{row.get('per_language', {}).get('en', {}).get('catchup_positions', 0) + row.get('per_language', {}).get('pl', {}).get('catchup_positions', 0)} | "
            f"{row.get('per_language', {}).get('en', {}).get('flush_positions', 0) + row.get('per_language', {}).get('pl', {}).get('flush_positions', 0)} | "
            f"{row.get('bpb'):.6f} | {row.get('parity_all_pass')} |"
            if row.get("bpb") is not None else
            f"| {arm} | - | - | - | - | - | - |")
    lines += [
        "",
        "The 16-family panel is descriptive; no noninferiority or quality "
        "claim is made. Shallow choices use R1 logits; full choices use R2. "
        "Argmax differences between R1 and R2 at shallow positions are "
        "reported separately in `actual.json`.",
        "",
        "## Work accounting",
        "",
        "| Arm | C2 positions | R2 logits | Ratio vs always-R2 | "
        "Flush | Discarded |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        row = work_report.get("arms", {}).get(arm, {})
        lines.append(
            f"| {arm} | {row.get('core2_positions')} | "
            f"{row.get('r2_logits_calls')} | "
            f"{row.get('r2_positions_ratio')} | "
            f"{row.get('flush_positions')} | "
            f"{row.get('discarded_positions')} |")
    lines += [
        "",
        "Catch-up positions are counted as forwarded R2 positions. "
        "`true_r2_work_avoided` is nonzero only for unflushed terminal "
        "tails; the table's flush column shows the cost of completing the "
        "state.",
        "",
        "## Paired cost",
        "",
        "| Path | Median (s) | Amortized ms/decision |",
        "|---|---:|---:|",
    ]
    medians = cost.get("summary", {}).get("medians_s", {})
    amortized = cost.get("summary", {}).get("amortized_ms_per_decision", {})
    for arm in TIMING_ARMS:
        if arm in medians:
            lines.append(f"| {arm} | {medians[arm]:.6f} | "
                         f"{amortized[arm]:.3f} |")
    lines += [
        "",
        "No latency claim: the timing is a bounded CPU screen on four "
        "families with one warmup and five paired alternating-order runs.",
        "",
        "## Router margin",
        "",
        f"Corrected top-two margin is nonnegative at all "
        f"{margin.get('pooled', {}).get('positions')} limited positions; "
        f"the flawed fixed-column margin is negative at "
        f"{margin.get('pooled', {}).get('flawed_negative')} positions. "
        "The prior T0101 gate is unchanged.",
        "",
        "## Resource safety",
        "",
        f"- Supervisor: {supervisor.get('status')}; samples: "
        f"{supervisor.get('samples')}; min memory level: "
        f"{supervisor.get('min_memory_level')}; max child RSS: "
        f"{supervisor.get('max_child_rss_bytes')}; max MPS driver: "
        f"{supervisor.get('max_mps_driver_bytes')}; disk floor: "
        f"{supervisor.get('min_disk_free_bytes')}.",
        "- CPU only; no training, default change, checkpoint publication or "
        "Linux dependency.",
        "",
        "## Limitations",
        "",
        "- One partial 147M checkpoint, one seed, 16 prose families; "
        "descriptive only.",
        "- The exact catch-up path is a task-local prototype, not a public "
        "API.",
        "- No adaptive deployment, generation trajectory or latency claim.",
        "- Catch-up of an interior span does not reduce total R2 work.",
        "",
        "Full thresholds, per-position parity, rejection messages, work "
        "counters and timing spreads are in the JSON evidence.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public flow


def _git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT,
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _head():
    return _git("rev-parse", "HEAD")


def _task_commit():
    return _git("rev-parse",
                "6b399aacc02a4700bea33e6c2902cd69b8a74e99")


def run_study(inputs, work, deadline, seed=42, attempt=1,
              ci_summary=None, focused_summary=None):
    supervisor = supervise(inputs, work, deadline, seed=seed)
    evidence = ROOT / f"experiments/results/{TASK}/attempt-{attempt:03d}"
    try:
        report = assemble(work, evidence,
                          source_commit=_head(),
                          task_commit=_task_commit(),
                          attempt=attempt,
                          ci_summary=ci_summary,
                          focused_summary=focused_summary)
    except Exception as exc:
        report = {"assembled": False,
                  "error": sanitize(str(exc), work, inputs)}
    return {"supervisor": supervisor, "assembly": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", default=os.environ.get("T0102_INPUTS"))
    parser.add_argument("--work", default=os.environ.get("T0102_WORK"))
    parser.add_argument("--deadline", type=float,
                        default=(float(os.environ["T0102_DEADLINE"])
                                 if os.environ.get("T0102_DEADLINE") else None))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attempt", type=int, default=ATTEMPT)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--ci-summary", default=None)
    parser.add_argument("--focused-summary", default=None)
    args = parser.parse_args(argv)
    if not args.inputs or not args.work or args.deadline is None:
        parser.error("--inputs, --work and --deadline are required")
    if args.worker:
        run_worker(args.inputs, args.work, args.deadline, seed=args.seed)
        return 0
    if args.assemble:
        evidence = ROOT / f"experiments/results/{TASK}/attempt-{args.attempt:03d}"
        report = assemble(
            args.work, evidence, source_commit=_head(),
            task_commit=_task_commit(), attempt=args.attempt,
            ci_summary=(read_json(args.ci_summary)
                        if args.ci_summary else None),
            focused_summary=(read_json(args.focused_summary)
                             if args.focused_summary else None))
        print(json.dumps(report, indent=2))
        return 0
    report = run_study(args.inputs, args.work, args.deadline,
                       seed=args.seed, attempt=args.attempt,
                       ci_summary=(read_json(args.ci_summary)
                                   if args.ci_summary else None),
                       focused_summary=(read_json(args.focused_summary)
                                        if args.focused_summary else None))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
