# T0090 attempt-001 — actual SPLOT conditional memory (M0)

- **Task / issue:** T0090 / #275, reviewed `experiments/tasks/T0090-actual-splot-memory.md` (D0054).
- **Class:** IMP+VAL.
- **Instruction commit:** `352f73350ff92aea60a2a86c6197dc2b0d5cc70c`.
- **Source/tested commit:** `013109c5cc39684307afb4e2112f5cb8286f447d`.
- **Branch:** `research/T0090-actual-splot-memory`.
- **UTC window:** 2026-12-03T13:42:44Z – 2026-12-03T15:30:00Z.
- **Outcome:** passed for actual hybrid SPLOT M0 implementation, causal addressing,
  compact optimizer, native R2/A2 training, gradients, cache transactions,
  exact CPU resume and feasible CPU/MPS measurement.  No real-corpus,
  default-adoption or quality claim.

## What was built

`SPLOTMemoryLM` is a real wrapper around `SPLOTLM`, not the existing dense
`MemoryMTPLM`.  It inserts one gated early memory residual after the prelude and
then keeps the actual 3-GDN/1-GQA core, sparse top-2+shared MoE, R1/R2 loops,
native A2 objective and recurrent cache.

The opt-in M0 design is:

- causal orders `(2, 3)`, 4 heads, 4096 rows/head, row dimension 32;
- BOS id 1, EOS id 2, pad id 0; missing is `-1`/mask false, distinct from a
  valid row 0;
- document reset, no future/cross-document leakage; BOS only as document-start
  sentinel; EOS terminates; pad/control breaks history;
- 1,048,576 frozen table parameters (4,194,304 B) plus 99,073 learned
  projection/gate parameters;
- gate bias initialized to 0.5, projection std 0.02; separate table AdamW and
  native Muon/AdamW base partition; the table is excluded from the base
  optimizer.

Physical parameters: **36,763,620 I0** vs **37,911,269 M0** (+1,147,649,
+3.12%).  Trainable M0 parameters: **36,862,693**.  All **198** common state
tensors are exactly equal under the same seed.  Base partition: 159 Muon,
42 AdamW, 1 frozen table entry.

## Addressing and optimizer evidence

Independent `NgramAddresser` parity over BOS/content/EOS, two-document reset,
chunk partition and trailing padding: **0 mismatches**.  At T128/B1 the actual
M0 forward performed 984 address lookups over 971 distinct rows with 13
within-forward collisions; missing positions remained explicit.

Compact optimizer evidence:

| Check | Result |
|---|---|
| Durable handle through a later no-grad forward | passed |
| Duplicate selected addresses reduce to one row | passed |
| Reapplied/consumed handle rejected | passed |
| Missing handle rejected in strict mode | passed |
| FP64 per-row AdamW oracle | max `0.0` |
| Atomic failure before mutation | passed |
| Negative variance / duplicate serialized row keys rejected | passed |

The selected-row math is vectorized; Python handles only key metadata.  The
table optimizer state is independent and explicitly checkpointed.

## Actual model training

Actual native R2/A2 step at V16k, T128/B1:

- loss `9.843143`, balance `1.189533`, selected table rows `971`;
- sparse table state `248,576 B` finite;
- native base optimizer state `172,805,072 B` finite;
- all intended base/projection/gate/table gradients are present and finite;
- table gradient remains `None` on the base parameter and is applied only by
  the sparse optimizer.

The BPB oracle on the authored fixture (one synthetic byte per scored token)
is `NLL/(bytes*ln2) = 14.105534`; this is a formula/gradient check, not a
quality result.

## Cache and resume

Actual cache checks passed: continuation, document reset, owner/config/
malformed rejection, no mutation, future perturbation, speculative rejection
rollback and EOS.  The wrapper derives addresses from input IDs and model-owned
history; there is no caller-supplied arbitrary row path.

Fresh-process CPU T128/B1 2+2 vs 4 native steps: **18/18 checks exact** for
model, table, base optimizer, sparse optimizer, RNG, cursor, data order,
memory stats, partition and finite state.

MPS exact table/model resume was **not qualified**: two identical MPS training
processes produced different model/table hashes, including with deterministic
algorithms requested.  MPS is therefore reported for descriptive phase/peak
measurement only; CPU is the exact supported resume mode.

## Measured phases

Separate processes, authored packed batches, one CPU thread; medians of three
repeats after one warmup.  Baseline is default `SPLOTLM`; M0 is opt-in.

| Device | Shape | Arm | Forward | Backward | Native step | Total | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|
| CPU | B1/T128 | I0 | 0.228 s | 0.151 s | 37.52 s | 37.90 s | 0.80 GiB |
| CPU | B1/T128 | M0 | 0.148 s | 0.143 s | 36.29 s | 36.58 s | 0.80 GiB |
| CPU | B1/T512 | I0 | 0.429 s | 0.483 s | 41.04 s | 41.77 s | 1.06 GiB |
| CPU | B1/T512 | M0 | 0.526 s | 0.510 s | 40.55 s | 41.99 s | 1.11 GiB |
| MPS | B1/T128 | I0 | 0.381 s | 0.439 s | 0.192 s | 0.99 s | 0.75 GiB |
| MPS | B1/T128 | M0 | 0.410 s | 0.481 s | 1.124 s | 2.01 s | 1.00 GiB |
| MPS | B1/T512 | I0 | 0.878 s | 0.792 s | 0.220 s | 2.12 s | 0.87 GiB |
| MPS | B1/T512 | M0 | 0.837 s | 0.967 s | 3.835 s | 5.64 s | 0.96 GiB |

CPU cost is dominated by the native Muon step; the M0 table adds about
`0.2 s` total at T512 in this measurement.  MPS native M0 is slower because
the sparse selected-row state path is not hardware-optimized.  No speed,
CUDA or architecture-superiority claim follows.

MPS driver phase peak was `2.286 GiB`; CPU peak RSS `1.108 GiB`.  Table storage
is `4.19 MiB`; sparse table state was `248,576 B` at T128 and `978,176 B` at
T512.  Envelope estimates were 0.765/1.342 GiB for M0 at B1/T128/T512 and were
within the 4 GiB cap, 50% available-memory fraction and 1.5 GiB reserve.

## Verification

- T0090 targeted: 6 address + 7 optimizer + 8 model = **21/21**.
- Old memory/optimizer regressions: 14 + 9 + 3 + 5 = **31/31**.
- Diagnostics CLI: passed (address, compact, actual, cache, native step).
- Full local clean CPU regression: **110 scripts / 100 REP reports**, exit 0.
- Hosted source CPU CI `47137665951`: **success**, 5m24s, 110 scripts / 100
  REP reports.  Final evidence-head CI is rerun after the evidence commit.
- Structural validator is run after the evidence commit.

## Acceptance criteria

- [x] Actual opt-in SPLOTLM hybrid integration, not dense MTPLM.
- [x] Causal bounded n-gram addresses with document reset/BOS/EOS/pad,
  independent oracle, learned projection/gate and trainable table.
- [x] Frozen table design, parameter/active compute overhead, collisions,
  selected rows and sparse state.
- [x] Default-off exact baseline control and common tensor identity.
- [x] Compact gradient handles, no-grad durability, duplicate reduction,
  stale/reapply/missing rejection and atomic sparse AdamW.
- [x] Actual native R2/A2 balance, Muon/AdamW base partition and separate table
  optimizer without double update.
- [x] Actual packed labels/masks, gradients and BPB formula oracle.
- [x] Cache owner/config/doc/position/prefix/dtype/device/malformed checks and
  transaction/rollback/EOS/continuation.
- [x] Exact CPU fresh-process 2+2 vs 4 checkpoint/resume.
- [x] Actual B1/T128 and B1/T512 CPU/MPS phase, peak and storage measurement.
- [x] Frozen paired I0/M0/allocation-control design with quality, capability
  and cost gates.

## Limitations and non-claims

- No real-corpus training, convergence, quality or capability result.
- No default adoption, baseline change or dense surrogate substitution.
- MPS exact bitwise resume was not qualified; CPU is exact.
- MPS sparse optimizer performance is descriptive and slower in this shape.
- No CUDA measurement or extrapolation.

## Next action

Maintainer review of the evidence PR.  No merge, default adoption or automatic
next task was performed.
