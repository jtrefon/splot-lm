"""Explicit, bounded CUDA-graph execution for the FP32 GDN chunk64 kernel.

The default SPLOT path is eager.  A model opts in by constructing a
:class:`DeltaGraphPool` and attaching it to its :class:`GatedDeltaNet` layers.
The pool owns a bounded set of fixed-shape graph callables, each with private
static buffers.  A graph is used at most once per optimizer step, so a later
forward cannot overwrite saved activations needed by an earlier backward.
Unsupported calls fall back to the eager kernel and record a reason.

This module never patches ``splot.gdn.delta_chunk64`` or any other module-level
symbol.  It is deliberately independent of the training harness.
"""
from __future__ import annotations

import gc
import random
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

GIB = 1024 ** 3
MIB = 1024 ** 2
DEFAULT_CAP_BYTES = 18 * GIB
DEFAULT_RESERVE_BYTES = 4 * GIB
DEFAULT_SAFETY_BYTES = 512 * MIB
MIN_HEADROOM_BYTES = 256 * MIB
MAX_STEP_HISTORY = 1024

# The allocator cap is process-wide per device.  Keep the lowest cap requested
# by any pool so a second pool cannot silently raise the budget.
_CAP_BYTES: dict[int, int] = {}


def _cuda_device(device) -> torch.device:
    value = torch.device(device)
    if value.type != "cuda":
        raise ValueError("delta graph pool requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    index = value.index
    if index is None:
        index = torch.cuda.current_device()
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError("invalid CUDA device index")
    return torch.device("cuda", index)


def _autocast_active(device_type: str) -> bool:
    try:
        return bool(torch.is_autocast_enabled(device_type))
    except TypeError:
        return bool(torch.is_autocast_enabled()) if device_type == "cuda" else False


class _DeltaCall(nn.Module):
    """Stateless wrapper used only as the graph-capture target."""

    def __init__(self, function: Callable):
        super().__init__()
        self.function = function

    def forward(self, q, k, v, g, beta, state):
        return self.function(q, k, v, g, beta, state)


@dataclass(frozen=True)
class GuardInputs:
    """Pure description of one candidate call, testable without CUDA."""

    active: bool
    poisoned: bool
    training: bool
    grad_enabled: bool
    inference_mode: bool
    autocast: bool
    device_type: str
    device_index: int | None
    pool_device_index: int | None
    stream_ok: bool
    q_shape: tuple
    q_dtype: torch.dtype
    q_stride: tuple
    k_shape: tuple
    k_stride: tuple
    v_shape: tuple
    v_stride: tuple
    g_shape: tuple
    g_stride: tuple
    beta_shape: tuple
    beta_stride: tuple
    state_shape: tuple
    state_dtype: torch.dtype
    state_stride: tuple
    inputs_require_grad: bool
    length: int
    heads: int
    dim: int
    index: int
    pool_size: int
    k_dtype: torch.dtype
    v_dtype: torch.dtype
    g_dtype: torch.dtype
    beta_dtype: torch.dtype
    all_device_indices: tuple
    state_requires_grad: bool
    expected_state_requires_grad: bool


def guard_reason(value: GuardInputs) -> str | None:
    """Return a stable fallback reason, or ``None`` when a graph is safe."""
    if value.poisoned:
        return "pool_poisoned"
    if not value.active:
        return "step_not_active"
    if not value.training:
        return "model_eval"
    if not value.grad_enabled:
        return "grad_disabled"
    if value.inference_mode:
        return "inference_mode"
    if value.autocast:
        return "autocast"
    if value.device_type != "cuda":
        return "device_not_cuda"
    if any(index != value.pool_device_index
           for index in value.all_device_indices):
        return "device_index_mismatch"
    if not value.stream_ok:
        return "stream_mismatch"
    shape = (value.length, value.heads, value.dim)
    if (value.q_shape != shape or value.k_shape != shape
            or value.v_shape != shape):
        return "qkv_shape_mismatch"
    if value.g_shape != (value.length, value.heads):
        return "gate_shape_mismatch"
    if value.beta_shape != (value.length, value.heads):
        return "beta_shape_mismatch"
    if value.state_shape != (value.heads, value.dim, value.dim):
        return "state_shape_mismatch"
    if any(dtype != torch.float32 for dtype in
           (value.q_dtype, value.k_dtype, value.v_dtype, value.g_dtype,
            value.beta_dtype, value.state_dtype)):
        return "dtype_not_fp32"
    def row_major(stride, rows, row_width):
        # Allow gaps between rows (the fused QKV view has them) but reject
        # transposes, negative strides and overlapping rows.
        return (len(stride) == 2 and stride[-1] == 1
                and stride[0] >= rows * row_width)

    def matrix_major(stride, rows, cols):
        return (len(stride) == 3 and stride[-1] == 1
                and stride[1] >= cols and stride[0] >= rows * stride[1])

    if (not matrix_major(value.q_stride, value.heads, value.dim)
            or not matrix_major(value.k_stride, value.heads, value.dim)
            or not matrix_major(value.v_stride, value.heads, value.dim)):
        return "qkv_layout_unsupported"
    if (not row_major(value.g_stride, value.heads, 1)
            or not row_major(value.beta_stride, value.heads, 1)):
        return "gate_layout_unsupported"
    if not matrix_major(value.state_stride, value.dim, value.dim):
        return "state_layout_unsupported"
    if not value.inputs_require_grad:
        return "inputs_do_not_require_grad"
    if value.state_requires_grad != value.expected_state_requires_grad:
        return "state_grad_mismatch"
    if value.index >= value.pool_size:
        return "pool_exhausted"
    return None


class DeltaGraphPool:
    """Bounded, per-model pool of fixed-shape delta graph callables."""

    def __init__(self, *, length: int, heads: int, dim: int, pool_size: int,
                 eager: Callable, device="cuda", budget_bytes: int | None = None,
                 capture_limit_bytes: int | None = None,
                 reserve_bytes: int = DEFAULT_RESERVE_BYTES,
                 safety_bytes: int = DEFAULT_SAFETY_BYTES,
                 state_requires_grad: bool = False,
                 warmup_iters: int = 1, capture: bool = True):
        if not all(type(value) is int and value > 0
                   for value in (length, heads, dim, pool_size)):
            raise ValueError("invalid delta graph dimensions")
        if not callable(eager):
            raise TypeError("eager delta function must be callable")
        if budget_bytes is not None and (
                type(budget_bytes) is not int or budget_bytes <= 0):
            raise ValueError("budget_bytes must be a positive integer")
        if capture_limit_bytes is not None and (
                type(capture_limit_bytes) is not int
                or capture_limit_bytes <= 0):
            raise ValueError("capture_limit_bytes must be a positive integer")
        if reserve_bytes < 0 or safety_bytes < 0 or warmup_iters < 1:
            raise ValueError("invalid capture budget")
        if type(state_requires_grad) is not bool:
            raise ValueError("state_requires_grad must be boolean")
        self.length = length
        self.heads = heads
        self.dim = dim
        self.requested_slots = pool_size
        self.eager = eager
        self.device = _cuda_device(device) if capture else torch.device(device)
        self.device_index = (self.device.index if self.device.type == "cuda"
                             else None)
        self.budget_bytes = budget_bytes
        self.capture_limit_bytes = capture_limit_bytes
        self.capture_used_bytes: int | None = None
        self.free_before_bytes: int | None = None
        self.free_after_bytes: int | None = None
        self.reserve_bytes = reserve_bytes
        self.safety_bytes = safety_bytes
        self.state_requires_grad = state_requires_grad
        self.warmup_iters = warmup_iters
        self.first_slot_estimate_bytes: int | None = None
        self.discarded_slots = 0
        self.graphs: list = []
        self.slot_bytes: list[int] = []
        self.capture_errors: list[str] = []
        self.capture_seconds = 0.0
        self.capture_stream: int | None = None
        self.reserved_before_bytes: int | None = None
        self.reserved_after_bytes: int | None = None
        self.allocated_before_bytes: int | None = None
        self.allocated_after_bytes: int | None = None
        self.peak_allocated_bytes: int | None = None
        self.peak_reserved_bytes: int | None = None
        self.cap_bytes: int | None = None
        self.stopped_reason: str | None = None
        self.rng_preserved = True
        self._state = "idle"
        self._poisoned = False
        self._index = 0
        self._pending = 0
        self._calls = 0
        self._graph_calls = 0
        self._fallback_calls = 0
        self._inactive_calls = 0
        self._inactive_reasons: Counter = Counter()
        self._replay_errors: list[str] = []
        self._steps = 0
        self._step_calls = 0
        self._step_graph_calls = 0
        self._step_fallbacks: Counter = Counter()
        self._fallback_reasons: Counter = Counter()
        self._step_history: list[dict] = []
        if capture:
            self._capture()

    # ------------------------------------------------------------------ capture
    def _snapshot_rng(self) -> dict:
        return {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": (torch.cuda.get_rng_state_all()
                     if self.device.type == "cuda" else None),
        }

    def _restore_rng(self, state: dict) -> None:
        random.setstate(state["python"])
        torch.set_rng_state(state["torch"])
        if state["cuda"] is not None:
            torch.cuda.set_rng_state_all(state["cuda"])

    def _sample_args(self) -> list[torch.Tensor]:
        q = torch.randn(self.length, self.heads, self.dim,
                        device=self.device) * 0.2
        k = torch.randn(self.length, self.heads, self.dim,
                        device=self.device) * 0.2
        v = torch.randn(self.length, self.heads, self.dim,
                        device=self.device) * 0.2
        g = -torch.rand(self.length, self.heads,
                        device=self.device) * 0.01
        beta = torch.rand(self.length, self.heads,
                          device=self.device) * 0.5
        state = torch.randn(self.heads, self.dim, self.dim,
                            device=self.device) * 0.01
        inputs = [value.clone().requires_grad_()
                  for value in (q, k, v, g, beta)]
        state = state.clone()
        if self.state_requires_grad:
            state.requires_grad_()
        inputs.append(state)
        return inputs

    def _apply_allocator_cap(self, total: int) -> int:
        requested = self.budget_bytes or DEFAULT_CAP_BYTES
        cap = min(requested, DEFAULT_CAP_BYTES, total)
        previous = _CAP_BYTES.get(self.device_index)
        if previous is None or cap < previous:
            fraction = max(0.0, min(1.0, cap / total))
            torch.cuda.set_per_process_memory_fraction(fraction, self.device)
            _CAP_BYTES[self.device_index] = cap
        self.cap_bytes = _CAP_BYTES[self.device_index]
        return self.cap_bytes

    def _capture(self) -> None:
        if self.device.type != "cuda":
            raise ValueError("graph capture requires CUDA")
        # Release cached warmup blocks first so graph growth is measurable and
        # the capture allowance is not hidden by allocator cache reuse.
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        if self.budget_bytes is None:
            budget = reserved + max(0, free - self.reserve_bytes)
        else:
            budget = self.budget_bytes
        budget = min(budget, total)
        if budget < reserved + MIN_HEADROOM_BYTES:
            raise RuntimeError(
                "insufficient CUDA headroom for bounded graph capture")
        effective_cap = self._apply_allocator_cap(total)
        self.budget_bytes = min(budget, effective_cap)
        self.reserved_before_bytes = reserved
        self.allocated_before_bytes = torch.cuda.memory_allocated(self.device)
        usage_before = max(self.reserved_before_bytes,
                           self.allocated_before_bytes)
        free_before, _ = torch.cuda.mem_get_info(self.device)
        self.free_before_bytes = free_before
        if self.capture_limit_bytes is None:
            self.capture_limit_bytes = max(0, self.budget_bytes - usage_before)
        if self.capture_limit_bytes <= 0:
            raise RuntimeError("no bounded capture allowance remains")
        first_estimate = max(128 * MIB,
                             self.length * self.heads * self.dim * 4 * 64)
        self.first_slot_estimate_bytes = first_estimate
        if (usage_before + first_estimate + self.safety_bytes
                > self.budget_bytes):
            self.stopped_reason = "insufficient_capture_budget"
            raise RuntimeError("insufficient capture budget before first slot")
        if (free_before - first_estimate - self.safety_bytes
                < self.reserve_bytes):
            self.stopped_reason = "insufficient_free_reserve"
            raise RuntimeError("insufficient free GPU reserve before capture")
        rng = self._snapshot_rng()
        started = time.perf_counter()
        try:
            for slot in range(self.requested_slots):
                allocated_now = torch.cuda.memory_allocated(self.device)
                reserved_now = torch.cuda.memory_reserved(self.device)
                free_now, _ = torch.cuda.mem_get_info(self.device)
                usage = max(allocated_now, reserved_now)
                capture_used = max(0, usage - usage_before,
                                   free_before - free_now)
                estimate = (self.slot_bytes[-1] if self.slot_bytes
                            else first_estimate)
                if (capture_used + estimate + self.safety_bytes
                        > self.capture_limit_bytes):
                    self.stopped_reason = "capture_limit"
                    break
                if (usage + estimate + self.safety_bytes
                        > self.budget_bytes):
                    self.stopped_reason = "budget"
                    break
                if (free_now - estimate - self.safety_bytes
                        < self.reserve_bytes):
                    self.stopped_reason = "free_reserve"
                    break
                before = usage
                try:
                    graph = torch.cuda.make_graphed_callables(
                        _DeltaCall(self.eager), tuple(self._sample_args()),
                        num_warmup_iters=self.warmup_iters)
                    torch.cuda.synchronize(self.device)
                except torch.cuda.OutOfMemoryError as exc:
                    self._poisoned = True
                    self.capture_errors.append(f"oom_at_slot_{slot}")
                    self.stopped_reason = "capture_oom"
                    raise RuntimeError(
                        "CUDA graph capture OOM; refusing partial pool") from exc
                except Exception as exc:
                    self._poisoned = True
                    self.capture_errors.append(
                        f"{type(exc).__name__}:{exc}")
                    self.stopped_reason = "capture_error"
                    raise RuntimeError(
                        "CUDA graph capture failed; refusing partial pool") from exc
                after = max(torch.cuda.memory_allocated(self.device),
                            torch.cuda.memory_reserved(self.device))
                free_after, _ = torch.cuda.mem_get_info(self.device)
                capture_used = max(0, after - usage_before,
                                   free_before - free_after)
                if (capture_used + self.safety_bytes
                        > self.capture_limit_bytes
                        or after + self.safety_bytes > self.budget_bytes):
                    del graph
                    self.discarded_slots += 1
                    self.stopped_reason = ("capture_limit"
                                           if capture_used + self.safety_bytes
                                           > self.capture_limit_bytes
                                           else "budget")
                    gc.collect()
                    torch.cuda.empty_cache()
                    break
                self.graphs.append(graph)
                self.slot_bytes.append(max(0, after - before))
        finally:
            self._restore_rng(rng)
            self.capture_seconds = time.perf_counter() - started
        if not self.graphs:
            raise RuntimeError("no bounded graph slot was retained")
        if self.stopped_reason is None:
            self.stopped_reason = ("requested_slots"
                                   if len(self.graphs) == self.requested_slots
                                   else "unknown")
        self.capture_stream = torch.cuda.current_stream(self.device).cuda_stream
        self.reserved_after_bytes = torch.cuda.memory_reserved(self.device)
        self.allocated_after_bytes = torch.cuda.memory_allocated(self.device)
        free_after, _ = torch.cuda.mem_get_info(self.device)
        self.free_after_bytes = free_after
        self.capture_used_bytes = max(
            0, max(self.reserved_after_bytes, self.allocated_after_bytes)
            - max(self.reserved_before_bytes, self.allocated_before_bytes),
            free_before - free_after)
        self.peak_allocated_bytes = torch.cuda.max_memory_allocated(self.device)
        self.peak_reserved_bytes = torch.cuda.max_memory_reserved(self.device)

    # ------------------------------------------------------------------ lifetime
    def begin_step(self) -> bool:
        if self._state == "active":
            raise RuntimeError("delta graph step already active")
        self._steps += 1
        self._index = 0
        self._pending = 0
        self._step_calls = 0
        self._step_graph_calls = 0
        self._step_fallbacks = Counter()
        self._state = "active"
        return not self._poisoned

    def end_step(self) -> None:
        if self._state != "active":
            raise RuntimeError("no active delta graph step")
        pending = self._pending
        record = {
            "step": self._steps,
            "calls": self._step_calls,
            "graph_calls": self._step_graph_calls,
            "fallback_calls": self._step_calls - self._step_graph_calls,
            "fallback_reasons": dict(sorted(self._step_fallbacks.items())),
            "pending_backward": pending,
            "poisoned": self._poisoned,
        }
        self._step_history.append(record)
        if len(self._step_history) > MAX_STEP_HISTORY:
            self._step_history.pop(0)
        self._state = "idle"
        if pending:
            self._poisoned = True
            raise RuntimeError(
                f"delta graph backward still pending for {pending} call(s)")

    def abort_step(self) -> None:
        """Fail closed after an exception: no graph is reused in this run."""
        if self._state == "active":
            self._step_history.append({
                "step": self._steps,
                "aborted": True,
                "calls": self._step_calls,
                "graph_calls": self._step_graph_calls,
                "fallback_calls": self._step_calls - self._step_graph_calls,
                "fallback_reasons": dict(sorted(self._step_fallbacks.items())),
                "pending_backward": self._pending,
                "poisoned": True,
            })
            if len(self._step_history) > MAX_STEP_HISTORY:
                self._step_history.pop(0)
            self._poisoned = True
            self._state = "idle"

    # ------------------------------------------------------------------ execution
    def _backward_hook(self, grad):
        self._pending -= 1
        if self._pending < 0:
            self._poisoned = True
            raise RuntimeError("delta graph backward invoked more than once")
        return grad

    def _guard(self, q, k, v, g, beta, state, training: bool) -> str | None:
        try:
            stream_ok = (
                self.capture_stream is not None
                and torch.cuda.current_stream(self.device).cuda_stream
                == self.capture_stream
                and not torch.cuda.is_current_stream_capturing())
        except Exception:
            stream_ok = False
        inputs = GuardInputs(
            active=self._state == "active",
            poisoned=self._poisoned,
            training=bool(training),
            grad_enabled=torch.is_grad_enabled(),
            inference_mode=torch.is_inference_mode_enabled(),
            autocast=_autocast_active(self.device.type),
            device_type=q.device.type,
            device_index=q.device.index,
            pool_device_index=self.device_index,
            stream_ok=stream_ok,
            q_shape=tuple(q.shape), q_dtype=q.dtype,
            q_stride=tuple(q.stride()),
            k_shape=tuple(k.shape), k_stride=tuple(k.stride()),
            v_shape=tuple(v.shape), v_stride=tuple(v.stride()),
            g_shape=tuple(g.shape), g_stride=tuple(g.stride()),
            beta_shape=tuple(beta.shape), beta_stride=tuple(beta.stride()),
            state_shape=tuple(state.shape), state_dtype=state.dtype,
            state_stride=tuple(state.stride()),
            inputs_require_grad=all(value.requires_grad
                                    for value in (q, k, v, g, beta)),
            length=self.length, heads=self.heads, dim=self.dim,
            index=self._index, pool_size=len(self.graphs),
            k_dtype=k.dtype, v_dtype=v.dtype, g_dtype=g.dtype,
            beta_dtype=beta.dtype,
            all_device_indices=tuple(value.device.index for value in
                                     (q, k, v, g, beta, state)),
            state_requires_grad=bool(state.requires_grad),
            expected_state_requires_grad=self.state_requires_grad,
        )
        return guard_reason(inputs)

    def __call__(self, q, k, v, g, beta, state, *, training: bool):
        if self._state != "active":
            reason = "step_not_active"
            self._inactive_calls += 1
            self._inactive_reasons[reason] += 1
            return self.eager(q, k, v, g, beta, state)
        self._calls += 1
        self._step_calls += 1
        reason = self._guard(q, k, v, g, beta, state, training)
        if reason is not None:
            self._fallback_calls += 1
            self._step_fallbacks[reason] += 1
            self._fallback_reasons[reason] += 1
            return self.eager(q, k, v, g, beta, state)
        graph = self.graphs[self._index]
        self._index += 1
        self._graph_calls += 1
        self._step_graph_calls += 1
        try:
            out, final = graph(q, k, v, g, beta, state)
        except Exception as exc:
            # CUDA graph replay failure is not retried eagerly: the context may
            # be corrupt.  Fail closed and disable graph use for this run.
            self._poisoned = True
            reason = f"replay_error:{type(exc).__name__}"
            self._replay_errors.append(reason)
            raise RuntimeError(
                "delta graph replay failed; refusing eager retry") from exc
        out = out.clone()
        final = final.clone()
        out.register_hook(self._backward_hook)
        self._pending += 1
        return out, final

    # ------------------------------------------------------------------ reporting
    @property
    def active(self) -> bool:
        return self._state == "active"

    @property
    def pending(self) -> int:
        return self._pending

    def stats(self) -> dict:
        coverage = (self._graph_calls / self._calls) if self._calls else 0.0
        return {
            "schema": "splot-t0066-delta-graph-v1",
            "state_requires_grad": self.state_requires_grad,
            "first_slot_estimate_bytes": self.first_slot_estimate_bytes,
            "discarded_slots": self.discarded_slots,
            "inactive_calls": self._inactive_calls,
            "inactive_reasons": dict(sorted(self._inactive_reasons.items())),
            "replay_errors": list(self._replay_errors),
            "length": self.length,
            "heads": self.heads,
            "dim": self.dim,
            "requested_slots": self.requested_slots,
            "captured_slots": len(self.graphs),
            "capture_seconds": self.capture_seconds,
            "capture_stream": self.capture_stream,
            "budget_bytes": self.budget_bytes,
            "capture_limit_bytes": self.capture_limit_bytes,
            "capture_used_bytes": self.capture_used_bytes,
            "cap_bytes": self.cap_bytes,
            "reserve_bytes": self.reserve_bytes,
            "safety_bytes": self.safety_bytes,
            "reserved_before_bytes": self.reserved_before_bytes,
            "reserved_after_bytes": self.reserved_after_bytes,
            "allocated_before_bytes": self.allocated_before_bytes,
            "allocated_after_bytes": self.allocated_after_bytes,
            "free_before_bytes": self.free_before_bytes,
            "free_after_bytes": self.free_after_bytes,
            "peak_allocated_bytes": self.peak_allocated_bytes,
            "peak_reserved_bytes": self.peak_reserved_bytes,
            "slot_bytes": list(self.slot_bytes),
            "stopped_reason": self.stopped_reason,
            "capture_errors": list(self.capture_errors),
            "rng_preserved": self.rng_preserved,
            "steps": self._steps,
            "calls": self._calls,
            "graph_calls": self._graph_calls,
            "fallback_calls": self._fallback_calls,
            "graph_coverage": coverage,
            "poisoned": self._poisoned,
            "fallback_reasons": dict(sorted(self._fallback_reasons.items())),
            "step_history": list(self._step_history),
        }

    def close(self) -> None:
        if self._state == "active" or self._pending:
            raise RuntimeError(
                "cannot close an active delta graph pool or one with pending backward")
        self.graphs.clear()
        self.slot_bytes.clear()
        self._state = "idle"
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
