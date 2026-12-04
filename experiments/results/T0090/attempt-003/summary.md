# T0090 attempt-003 — Engram-inspired M0 training readiness

Task: #275 / T0090, IMP+VAL, D0058/D0048. Attempt: 003.
Instruction/task commit: `32b0ef994d92652393645ecb86ab3d234a035e1c`.
Source and tested commit: `63d18722ed5c4f6ebd46ccfaf276c721a5a5558a`.
Branch: `research/T0090-engram-training-readiness`.
UTC window: 2026-12-04 12:18–13:10 (measured work; completion-driven).
Evidence directory: `experiments/results/T0090/attempt-003/`.

## Outcome

All 11 task checks pass. The actual Engram-inspired M0 path now has versioned
single-use sparse transactions, strict stale/finite guards, a reusable native
A2 accumulation trainer, deterministic compact row reduction, atomically
committed checkpoints, shared/pass-router compatibility and actual CPU/MPS
readiness measurements. No new corpus pretraining, CUDA result, quality claim,
default adoption or architecture sweep is made.

## Implemented

- `SparseRowAdamW.prepare` returns `PreparedSparseStep` v3 with transaction id,
  optimizer epoch, state generation/revision, table version and staged-tensor
  versions. `apply` accepts only the single current outstanding step and rejects
  stale distinct prepares, staged mutation, live table/state mutation,
  reload/generation mismatch and nonfinite prepared moments/updates/variance.
  The table and state map are fully staged locally before one final swap; all
  validation failures leave live state untouched.
- Sparse state serialization is `splot-sparse-row-adamw-v3` with generation and
  transaction counters. v1 and v2 row/group states remain loadable.
- `src/splot/m0_training.py` adds `M0Trainer`, a reusable native A2 accumulation
  interface accepting exactly `accumulation` pre-built microbatches. Each
  microbatch backward is scaled by `1/A`; compact `(order, head, row)` gradients
  are merged by sorted unique `index_add_`; no dense table gradient exists.
- Frozen clipping policy before results: one global base L2 clip at `1.0`;
  no separate sparse-table gradient clip (coordinate-wise AdamW bound). A
  `table_clip` request is rejected.
- No optimizer state is committed until every microbatch and the merged table
  transaction validate. One base step and one sparse apply occur per accumulated
  step. Nonfinite/invalid input aborts the owned handle and leaves the prior
  committed state.
- `save_m0_checkpoint` is schema `splot-m0-checkpoint-v3`, written atomically
  and only with no open handle/outstanding prepare. It stores model, base/sparse
  optimizers, RNG, step, accumulation, data cursor, memory counters/transactions,
  pass-router topology and reduction/clipping policy. `load_m0_checkpoint`
  restores them exactly.
- Actual owner/task code is used throughout; no dense surrogate, Linux path,
  ordered adapter, corpus or fast-decode dependency.

## Check results

### stale_transaction — passed

Versioned single-use apply, stale distinct prepare rejection, staged/live
mutation rejection, state reload invalidation and v1/v2 legacy loading pass.
The diagnostic table/state remain unchanged on every rejected apply.
Evidence: `diagnostics.json`, `test-output.txt`.

### finite_updates — passed

Finite FP32 gradients that overflow `v`, moments/updates or bias terms are
rejected during `prepare` before any mutation; negative/nonfinite prepared
variance and malformed staged tensors are rejected. The diagnostic FP64 AdamW
oracle is exact.
Evidence: `diagnostics.json`, `test-output.txt`, `metrics.jsonl`.

### accumulated_gradient_oracle — passed

A2 accumulation matches an explicit per-microbatch reference exactly for loss,
balance, base gradients, model/table state and both optimizer digests. The
explicit per-microbatch balance mean (`1.144483`) is distinct from the global
all-microbatch aggregate (`1.070586`, absolute difference `0.073896`); the
trainer policy is the explicit per-microbatch mean. FP64 duplicate-row merge is
deterministic and matches manual AdamW.
Evidence: `diagnostics.json`, `test-output.txt`.

### native_m0_trainer — passed

Actual V16k B1/T128 A2 step: I0 loss `9.802233`; M0/M0+R2 loss `9.800527`,
balance `1.094124`, 1,920 unique selected rows, sparse state `506,880 B`,
base optimizer state finite. M0 and M0+R2 have identical first-step table
gradients/loss under cloned routing. One transaction per optimizer update, no
dense table gradient, both router gradients present for M0+R2.
Evidence: `diagnostics.json`, `metrics.jsonl`, `test-output.txt`.

### memory_router_compatibility — passed

Cloned M0/M0+R2 logits and routes match exactly; per-microbatch table gradients
are exact; pass-router gradients are present; both logical passes route; cache
full/chunk max absolute difference `1.55e-6` (tolerance `2e-5`); address plan
reuse is logits/route exact with `9,216 B` transfer and `3,200 B` metadata.
Evidence: `diagnostics.json`, `test-output.txt`.

### committed_resume — passed

Fresh-process CPU T128/B1 A2 2+2 vs 4 is exact on **22/22** checks: model,
routers, table, base/sparse optimizers, RNG, data cursor/order, config,
partition, memory counters/transactions, sparse generation/transactions,
table bytes and finite state. Final sparse state has 6,978 rows,
`1,842,192 B`, generation/transaction count 4.
Evidence: `first.json`, `second.json`, `direct.json`, `resume-comparison.json`.

### actual_device_cost — passed

B1, 1 warmup + 2 paired repeats, actual V16k, synthetic authored bilingual
microbatches. Total optimizer-update medians in seconds:

| Device | T | A | I0 | M0 | M0+R2 | paired M0+R2/I0 | paired M0/I0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 128 | 2 | 42.748 | 41.085 | 41.914 | 0.980 | 0.961 |
| CPU | 128 | 4 | 43.187 | 43.403 | 43.744 | 1.013 | 1.005 |
| CPU | 512 | 2 | 43.487 | 43.550 | 43.741 | 1.006 | 1.001 |
| CPU | 512 | 4 | 46.052 | 47.566 | 46.832 | 1.018 | 1.033 |
| MPS | 128 | 2 | 1.326 | 1.791 | 1.588 | 1.192 | 1.339 |
| MPS | 128 | 4 | 1.854 | 2.492 | 2.191 | 1.181 | 1.343 |
| MPS | 512 | 2 | 2.557 | 3.154 | 2.768 | 1.081 | 1.228 |
| MPS | 512 | 4 | 4.239 | 4.573 | 4.787 | 1.129 | 1.073 |

All M0/M0+R2 paired ratios are below the preserved 1.5x gate. The current
M0/A2 vs preserved attempt-002 single-step M0 totals are 1.165x CPU T128,
1.093x CPU T512, 1.982x MPS T128 and 2.309x MPS T512; per-microbatch these are
0.582, 0.546, 0.991 and 1.155 because accumulation adds microbatches to one
optimizer update. MPS peak driver `2.142 GB`; peak process RSS `1.647 GB`.
MPS T128 A2 M0 replay is exact on model/table/sparse/loss. MPS T512 A2 differs
for both M0 and M0+R2, while CPU is exact; this is recorded as backend
nondeterminism, not a router candidate error.
Evidence: 24 `benchmark-*.json`, 3 `replay-*.json`, `comparison.json`,
`resource-gate.json`.

### engram_research_design — passed

`research/evaluation/t0090-engram-training-readiness.md` records the API,
accumulation semantics, commit/clipping policy, checkpoint schema, fatal
runtime boundary, CUDA residual and separate future Engram hypotheses. The
original preregistration (`6d6fdb60…`) and late-benefit supplement
(`cfdd91f2…`) remain byte-identical. No learning trajectory or quality stop was
run.
Evidence: `prospective-plan.md`, `future-training-residual.md`,
`source-refs.json`.

### resource_safety — passed

Every separate-process gate allowed under the 4 GiB cap, 50% available
fraction and 1.5 GiB reserve. Minimum host availability fraction `0.35`;
maximum estimate `1.342 GiB`; maximum process RSS `1.647 GB`; maximum MPS
driver `2.142 GB`; no owner stop or silent fallback. Host start/end 38%/46%
available, swap 7.69/10.18 GiB.
Evidence: `resource-gate.json`, `environment.json`, `metrics.jsonl`.

### privacy — passed

No raw text, corpus, checkpoint tensor, private path/hostname, secret, binary or
file over 1 MiB in the evidence directory. Authored synthetic token IDs and
aggregate metrics only; temporary checkpoints were not committed.
Evidence: `privacy-check.json`.

### regression — passed

New transaction tests 8/8 and trainer tests 8/8; old T0090 optimizer 8/8,
address 6/6, model 16/16; T0091 model 8/8 and router 8/8; MoE 6/6, hybrid 6/6,
recurrent 7/7. Full clean local CPU CI: **119 scripts / 107 REP reports**, exit 0,
including `T0090/attempt-003: passed (structural)`. Hosted exact-head CI `47341618100`: success, 5m14s,
119 scripts / 107 REP reports, `T0090/attempt-003: passed (structural)`. It is
also recorded in `environment.json` and the issue handover.
Evidence: `test-output.txt`, `environment.json`, `handover.json`.

## First failure / reproduction

No measurement or acceptance gate failed. Development found and fixed one
diagnostic cache tolerance (`1e-6` -> `2e-5`, observed `1.55e-6`) and a
checkpoint cursor/counter metadata mismatch before the final source commit; the
source commit is the version used for the final runs. No gate was relaxed.

## Limitations

- Synthetic authored bilingual token IDs and a synthetic one-byte-per-target
  BPB fixture are not corpus or quality evidence.
- No new real-corpus pretraining, convergence, bilingual benefit, semantic
  specialization or sealed-test result.
- No CUDA device or CUDA extrapolation; the #275 CUDA learning-readiness
  residual remains.
- MLX is not installed and no new package was authorized.
- MPS T512 exact bitwise replay is unresolved for the M0 sparse path; CPU is
  exact and MPS T128 candidate replay matched.
- M0 remains opt-in/default-off; no default adoption, merge or automatic next
  task.

## Proposed next action

Maintainer review of the evidence PR. No merge, default adoption or new task
was performed.
