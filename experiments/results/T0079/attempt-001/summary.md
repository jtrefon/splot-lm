# T0079 attempt-001 — actual SPLOTLM R1 writer/R2 reader reference

- **Task:** T0079 IMP+VAL, issue #242, D0045/#85/#87.
- **Instruction/main commit:** `2c5b52a` (zero open PRs at start).
- **Tested/source commit:** `1c4eedd0ef9e631fa582a7c6f090ac32746e51b8`.
- **Outcome:** actual `SPLOTLM` core-gated-GQA R1 writer/R2 reader reference,
  baseline-control parity, A2/balance forward and writer/reader gradient checks
  delivered; **5/5 hosted CPU tests passed**. The work is **partial**: replay
  cache continuation/rollback, FP64 hand oracle, actual matched learning and MPS
  remain missing.

## 1. Policy conflict and local compute

The current `AGENTS.md` has been reverted to the **D0034 shared-host interlock**,
which suspends local model loading, training/inference and MPS calls. T0079's
D0043 authorization cannot override that repository interlock. Therefore **no
local torch, test, model, allocator, probe or MPS worker was launched**. MPS is
recorded as `blocked` by policy, not by swap usage and not as a hardware result.

## 2. Actual SPLOTLM replay reference

`src/splot/replay_lm.py` subclasses the actual `SPLOTLM`, not dense `MTPLM` or a
`HybridLM` surrogate:

- R1 computes the core gated-GQA K/V bank for each document/run.
- R2 computes fresh Q and output gate from its own hidden state and queries that
  same R1 bank; no R2 K/V projections and no R2 bank allocation.
- GDN states, coda histories, MoE routing, `balance_loss` and native A2 offset2
  readouts remain separate/reference-path.
- `replay=False` is exact baseline control.
- Replay is restricted to R1/R2 (`loops=2`), readouts 1/2 and offset2 1/2.
- Cache continuation is explicitly rejected in this prototype; no alias or
  mutation is silently accepted.

Measured tiny actual-model inventory: **179,952 parameters**, one removed R2 KV
stream, **1,024 removed R2 K/V MACs** and **128 FP32 cache bytes/token** for the
tested geometry. These are analytical/reference counts, not speed or real-Nano
measurements.

## 3. Causality and gradients

Tests cover document-separated actual SPLOTLM blocks, baseline-control exact
parity, finite A2/balance objective, finite nonzero q/k/v/o gradients through
both writer and reader, GDN gradient participation and unsupported depth/cache
rejection.

Missing: forced future-token perturbation at the writer/reader boundary, pad/EOS
and mixed-row rollback, independent FP64 QKV hand oracle, all selected-route
gradient equality.

## 4. Allocation and future learning design

Core-only replay removes one R2 target KV stream analytically (the D0045 6→5
stream target); both-readout accounting and GDN/MoE costs remain separate. No
actual Nano inventory or timing claim is made.

A prospective Linux matched experiment design is prepared: T0073 I0 corpus/
tokenizer/held panel, seeds 42/43/44, I0 vs R1-writer/R2-replay arms, same
initial tensors/order/optimizer, independent cache lifecycle, held content BPB
and long-range/state tracking, noninferiority ≤2% and no supported cell >5%
regression, with preregistered context/cost gates. **No real-data run was
launched.**

## 5. Validation and limits

- Hosted CPU CI `46871779123`: **5/5 T0079 tests passed** in 0.579 s; full
  regression 6m30s.
- No default SPLOTLM/GQA edits, no existing memory/Linux files changed.
- T0073 source `9dfbf39` untouched.
- Cache transaction/rollback and MPS are blocked; no checkpoint-resume or
  learned-replay equivalence claim.
- No merge or next task.
