# T0090 attempt-004 — Engram capacity control and trainer closure

Task: #275 / T0090, IMP+VAL, D0059/D0048. Attempt: 004.
Instruction/task commit: `8f6030225908016e9884a5140035c62208001096`.
Source and tested commit: `6785281c6b9d8c3583e8e3eabf2771c49cc9041b`.
Branch: `research/T0090-engram-allocation-control`.
UTC window: 2026-12-04 17:05–18:20 (measured work; completion-driven).
Evidence directory: `experiments/results/T0090/attempt-004/`.

## Outcome

All 14 task checks pass. The repository now has a meaningful memory-free
allocation-matched control C0 at exactly +1,147,649 parameters over I0, plus the
production accumulated M0 trainer closure: explicit partial windows,
count-weighted reporting, finite/poison commit semantics, checkpoint v4 with
device RNG and atomic trusted recovery, native I0/M0/C0 measurements, and a
frozen prospective study. No real-corpus learning, quality, CUDA, MLX or default
adoption claim is made.

## C0 design

`SPLOTCapacityLM` adds a dense post-prelude residual adapter with the same
placement as M0. It has no lookup, table, frozen filler or inert padding.

| Component | Shape | Parameters |
|---|---:|---:|
| W1 | 384 x 543 | 208,512 |
| W2 | 543 x 1011 | 548,973 |
| W3 | 1011 x 384 | 388,224 |
| bias1 | 543 | 543 |
| bias2 | 1011 | 1,011 |
| RMSNorm weight | 384 | 384 |
| scalar gate | 2 | 2 |
| **Total** | | **1,147,649** |

I0 `36,763,620`; C0 `37,911,269`; C0+R2 `37,923,557`. All C0 parameters are
trainable and optimizer-updated. `W1/W2/W3` are Muon `capacity_projection`;
biases/gate are AdamW; RMSNorm is AdamW. The residual is
`h + valid * sigmoid(gate_weight * mean(norm(W3(.))) + gate_bias) * norm(W3(.))`.
Active linear work is `1,145,709` multiply-adds/token versus M0's `99,073`
linear MACs plus lookups; C0 is capacity-matched, not compute-matched
(`11.56x` M0 active linear MACs). This is reported, not hidden.

## Trainer production contract

- Full window uses exactly `accumulation` microbatches; a shorter final window
  requires `final_window=True` and uses the actual count with `1/window`
  scaling. No fake padding samples or silent denominator.
- The optimizer objective is the equal mean of actual nonempty microbatches.
  All-masked/zero-label microbatches are rejected explicitly.
- Count-weighted NTP and offset-2 values, per-microbatch counts, actual loss
  terms and table update norms are reported separately.
- Compact `(order, head, row)` gradients use deterministic sorted unique
  `index_add_` on CPU. CUDA ordering remains unqualified.
- Base global norm is clipped at `1.0` with `error_if_nonfinite=True`; finite
  model/gradient/state checks occur before and after commit.
- No table gradient clip and no universal `|update| <= lr` claim. The historical
  counterexample `[-0.2690078, -0.3062479, -0.3424402]` gives ratio `1.003525`
  and implied update `0.0030106 > lr=0.003`; measured M0 table max absolute
  update is `0.003011` at all reported shapes.
- A fatal partial commit poisons the trainer; further steps/checkpoints are
  refused until explicit trusted `recover_from_checkpoint`.
- M0 checkpoint is `splot-m0-checkpoint-v4` with atomic write, config/
  accumulation/cursor/policy/topology/memory-generation and device-RNG
  validation before mutation. Device RNG covers CPU/Python, CUDA device list
  when available and MPS when supported. v3 needs explicit
  `allow_legacy_v3=True` migration and reports missing device RNG.
- I0/C0 use `splot-native-checkpoint-v1` through the same trainer API.

## Check results

### allocation_identity — passed

I0/C0/C0+R2 counts and +1,147,649 delta exact; C0 all trainable; common state
exact; default I0 has no control keys; optimizer partition `muon=31,570,797`,
`adamw=6,340,472`, `frozen=0`; control roles present. C0+R2 exact
`37,923,557`.
Evidence: `diagnostics.json`, `metrics.jsonl`, `test-output.txt`.

### control_oracle — passed

Independent FP64 explicit control formula matches forward and all parameter/x
gradients within `1e-12`; gate and all control projections receive nonzero
gradients. Cache continuation, padding identity, document/future causality and
C0+R2 clone parity pass. No lookup/table exists.
Evidence: `diagnostics.json`, `test-output.txt`.

### default_parity — passed

I0 and C0 share exact common initialized tensors by seed; C0 adds only
`control.*`; default I0/M0/R1/R2 behavior and state keys are unchanged. Old
default checkpoint paths and T0091 behavior remain tested.
Evidence: `diagnostics.json`, `test-output.txt`, `source-refs.json`.

### partial_accumulation — passed

Unit oracle covers uneven label counts and count-weighted NTP. Actual partial
windows: A2/window1 and A4/window2 at T128/T512 CPU/MPS all report the actual
window/count and one optimizer transaction. Example: CPU T128 A2W1 M0
`40.471 s`, 975 rows, 126 NTP targets; A4W2 M0 `40.889 s`, 1,920 rows, 252 NTP
targets. No fake padding is counted.
Evidence: `partial-*.json`, `diagnostics.json`, `test-output.txt`.

### finite_commit — passed

`error_if_nonfinite=True` global norm, pre/post gradient/model/state finite
checks, and explicit all-zero/empty label policy pass. A simulated failure
after base mutation poisons the trainer; further step/checkpoint is rejected
until recovery from the committed checkpoint restores exact state.
Evidence: `test-output.txt`, `diagnostics.json`, `metrics.jsonl`.

### checkpoint_identity — passed

M0 v4 checkpoint saves atomically at the committed boundary with step,
accumulation, cursor, model/base/sparse state, counters, policy, topology and
device RNG. v3 migration is fail-closed unless explicitly trusted; config,
accumulation, cursor and device-RNG mismatch fail before mutation. C0 uses the
native checkpoint path. Exact fresh-process recovery is in `fresh_resume`.
Evidence: `diagnostics.json`, `test-output.txt`, `m0-resume-comparison.json`,
`c0-resume-comparison.json`.

### device_rng — passed

CPU/Python RNG and MPS RNG states are captured/restored on this host. CUDA is
unavailable and no CUDA state is claimed. Missing device RNG in a v4 checkpoint
fails closed; explicit v3 migration reports `device_rng_migrated=True`.
Evidence: `diagnostics.json`, `test-output.txt`, `environment.json`.

### actual_native_arms — passed

Actual V16k T128 A2: I0 loss `9.802233`; M0/M0+R2 `9.800527`; C0 `9.801340`.
C0 balance `1.182213`; M0 `1.094124`; no quality interpretation. M0 and M0+R2
cloned routing/table gradients/loss are exact; both router gradients and all
C0 control gradients are present; no dense table gradient; one sparse
transaction per update.
Evidence: `diagnostics.json`, `metrics.jsonl`, `test-output.txt`.

### fresh_resume — passed

M0+R2 CPU T128 A2 2+2 vs 4: **23/23 exact** (model/routers/table/base/sparse,
RNG, cursor/order, config, partition, counters, generation/transactions,
finite). C0 CPU T128 A2 2+2 vs 4: **17/17 exact** (model/control/base optimizer,
RNG, cursor, config, partition, finite, native checkpoint).
Evidence: `m0-first.json`, `m0-second.json`, `m0-direct.json`,
`m0-resume-comparison.json`, `c0-*.json`.

### actual_device_cost — passed

B1, 1 warmup + 2 paired repeats, actual V16k. Total optimizer-update medians
(seconds):

| Device | T | A | I0 | M0 | C0 | paired M0/I0 | paired C0/I0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 128 | 2 | 42.403 | 40.907 | 37.548 | 0.964 | 0.885 |
| CPU | 128 | 4 | 43.070 | 44.989 | 41.369 | 1.045 | 0.960 |
| CPU | 512 | 2 | 43.179 | 43.785 | 39.438 | 1.014 | 0.913 |
| CPU | 512 | 4 | 44.515 | 44.168 | 43.447 | 0.992 | 0.976 |
| MPS | 128 | 2 | 1.559 | 1.870 | 1.510 | 1.196 | 0.966 |
| MPS | 128 | 4 | 2.092 | 2.451 | 2.102 | 1.171 | 1.003 |
| MPS | 512 | 2 | 2.808 | 3.024 | 2.498 | 1.074 | 0.887 |
| MPS | 512 | 4 | 4.424 | 4.626 | 4.234 | 1.046 | 0.957 |

All M0 and C0 paired ratios are below the 1.5x M0 practical gate. M0/A2 versus
preserved attempt-002 single-step is 1.160/1.275x CPU T128/T512 and
2.069/2.713x MPS T128/T512; per-microbatch ratios are `0.580/0.319` CPU and
`1.035/0.678` MPS because accumulation adds microbatches to one update. MPS
driver peak `2.143 GB`; process RSS peak `2.073 GB`. MPS T128 A2 M0 replay
exact; T512 A2 and T512 A2W1 differ for M0, while CPU is exact; backend
nondeterminism is recorded separately.
Evidence: 24 `benchmark-*.json`, 12 `partial-*.json`, 3 `replay-*.json`,
`comparison.json`, `resource-gate.json`.

### prospective_study — passed

`research/evaluation/t0090-engram-allocation-control.md` freezes I0/M0/C0 with
common config/initialization/seed, clip `1.0`, actual-microbatch mean, original
25M/50M/100M and late supplement gates, corrected BPB, PL/EN x domain,
distant-context probes, uncertainty and at least three independent confirmation
seeds. C0 is a control, not an assumed winner. Original preregistration
`6d6fdb60…` and late supplement `cfdd91f2…` remain byte-identical.
Evidence: `prospective-plan.md`, `future-training-residual.md`,
`source-refs.json`.

### resource_safety — passed

All 39 benchmark/partial/replay processes allowed under the 4 GiB cap, 50%
available fraction and 1.5 GiB reserve. Minimum host availability `0.37`;
maximum estimate `1.342 GiB`; max RSS `2.073 GB`; max MPS driver `2.143 GB`.
Across the partial CPU workload pageouts increased by only 728 pages, swapouts
were unchanged (`0` delta), and host pressure remained normal; no owner stop or
silent fallback. Host start/end 41%/46% available, swap 5.91/8.08 GiB.
Evidence: `resource-gate.json`, `environment.json`, `metrics.jsonl`.

### privacy — passed

No raw text, corpus, checkpoint tensor, private path/hostname, secret, binary or
file over 1 MiB in evidence. Authored synthetic token IDs and aggregate metrics
only; temporary checkpoints were not committed.
Evidence: `privacy-check.json`.

### regression — passed

New C0 tests 7/7, trainer 11/11, transactions 8/8; old T0090 optimizer 8/8,
address 6/6, model 16/16; T0091 model 8/8, router 8/8; MoE 6/6, hybrid 6/6,
recurrent 7/7. Full clean local CPU CI: **123 scripts / 109 REP reports**, exit 0,
including `T0090/attempt-004: passed (structural)`. Hosted exact-head CI `47396770257`: success, 6m50s,
123 scripts / 109 REP reports, `T0090/attempt-004: passed (structural)`. It is
also recorded in `environment.json` and the issue handover.
Evidence: `test-output.txt`, `environment.json`, `handover.json`.

## First failure / reproduction

During C0 resume development, `_run` called `model.memory_stats()` on the
memory-free C0 model and failed with `AttributeError`; the reporting path was
made conditional and the C0 2+2 vs 4 resume rerun passed 17/17. No measurement
or acceptance gate was relaxed.

## Limitations

- Synthetic authored bilingual token IDs and synthetic one-byte-per-target BPB
  fixtures are not corpus or quality evidence.
- No new real-corpus learning, convergence, bilingual benefit, semantic
  specialization, sealed-test result or adoption.
- No CUDA device or CUDA extrapolation; CUDA RNG/device reduction and learning
  readiness remain residual.
- MLX is not installed and no new package was authorized.
- MPS T512 exact replay is unresolved for the M0 sparse path; CPU is exact and
  MPS T128 M0 replay matched.
- C0 is capacity-matched, not compute-matched; its measured cost is reported
  separately and is not an equal-FLOP comparison claim.
- M0 remains opt-in/default-off; no default adoption, merge or automatic next
  task.

## Proposed next action

Maintainer review of the evidence PR. No merge, default adoption or new task
was performed.
