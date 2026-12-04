# T0091 attempt-001 — pass-specific routing with shared experts

Task: #87 / T0091, IMP+VAL, D0057/D0048. Attempt: 001.
Instruction/task commit: `c35e3caa1dc357d0e8dce625ed05895adb843b5f`.
Source and tested commit: `c04cba8534059fb2a3f72381b03dcb50d0bc83fa`.
Branch: `research/T0091-pass-specific-routing`.
UTC window: 2026-12-04 07:05–08:10 (measured work; completion-driven).
Evidence directory: `experiments/results/T0091/attempt-001/`.

## Outcome

All 13 task checks pass. The candidate is an opt-in logical-pass router split
inside the actual V16k SPLOT Nano hybrid: four bias-free 8x384 pass-2 routers
are exact clones of the pass-1 routers, add exactly 12,288 physical parameters,
and leave every routed/shared expert tensor and the selected-expert work
unchanged. Default-off behavior, old checkpoints, actual native A2/Muon/AdamW,
M0 transactions, caches and fresh-process resume are qualified. No real-corpus
training, quality, CUDA, MLX or adoption claim is made.

## Implemented scope

- `SparseFFN` can enable one bias-free second-pass `8x384` router per physical
  core block. It is created after the complete baseline module tree on a meta
  device and materialized without consuming RNG, so common tensors keep the
  exact shared initialization.
- `SPLOTLM` uses the logical core key `(C,r,i)` and the actual requested pass
  `r`, not `max_loops`. Logical pass 1 is explicit; the candidate rejects
  requested passes 3/4 instead of silently falling back.
- `SPLOTMemoryLM` forwards the option and reuses the same block path; there is
  no duplicated model implementation. M0 table transactions remain separate.
- The semantic optimizer partition assigns the four pass routers to AdamW as
  `moe_pass_router`; routed/shared experts stay in their existing Muon groups.
- Physical-pool balance aggregation is unchanged. Per-pass balance, load,
  entropy and overlap are diagnostics only.
- The frozen prospective learning design is in
  `research/evaluation/t0091-pass-specific-routing-preregistration.md`
  (sha256 `91888f1d…`, unchanged after hashing).

## Check results

### parameter_identity — passed

Actual V16k counts: I0 `36,763,620`; I0+R2 `36,775,908` (+12,288); M0
`37,911,269`; M0+R2 `37,923,557` (+12,288). Four `(8,384)` bias-free routers;
routed expert parameters `18,874,368` and shared expert parameters `2,359,296`
are identical in all four arms; 198 default state keys plus exactly four
pass-router keys. I0+R2 autograd/trainable `36,775,908`; M0+R2
autograd-trainable `36,874,981` and optimizer-updated `37,923,557` because the
1,048,576-value table is updated but `requires_grad=False`. The optimizer
partition is disjoint and the router role is AdamW.
Evidence: `diagnostics.json`, `metrics.jsonl`, `test-output.txt`,
`source-refs.json`.

### independent_router_oracle — passed

The independent FP64 reference uses untied copies of all physical weights and
explicit routing/aggregation loops. Route probabilities and normalized top-2
weights agree within `2.8e-17`; pass-1/pass-2 outputs and all parameter
gradients agree within `1e-12`; selected routes are exact. An all-zero router
gives stable `[0,1]` ties; no valid token is dropped.
Evidence: `diagnostics.json`, `test-output.txt`.

### shared_expert_gradients — passed

Joint shared-expert gradients equal the sum of separate pass-1 and pass-2
gradients within `1e-12`. Both router gradients are present; absent experts
keep `grad is None`; the shared expert receives both passes. A deliberate
actual-shape R2 perturbation changes all four pass-2 route sets while R1
routes and pass-1 logits remain exact.
Evidence: `diagnostics.json`, `test-output.txt`.

### default_parity — passed

The pre-T0091 cross-version probe started from `c35e3caa…`: default parameter
counts, state-dict digest, default/M0 output digests all match; old default and
M0 checkpoints load strict into the new default. With cloned routers, I0+R2 and
M0+R2 logits/routes equal the shared baseline exactly on the same partition.
A second padded partition is also exact, finite, zero at padding, with 16
assignments per valid token. R3/R4 are rejected.
Evidence: `crosscheck-old.json`, `crosscheck-new.json`, `diagnostics.json`,
`test-output.txt`.

### cache_transactions — passed

Full vs three-chunk vs token-by-token forward: logits max absolute difference
`5.96e-08`, routes exact, cache type/owner/depth/readout/algorithm/config and
malformed-state rejection pass, EOS/document reset and future perturbation
pass, and a rejected R3 forward preserves a prior pending M0 handle.
Evidence: `diagnostics.json`, `test-output.txt`.

### native_a2_optimizer — passed

Actual native A2/Muon/AdamW: both router gradients are finite and nonzero;
the measured single AdamW step matches the independent first-step update to
`2.8e-09`, and is clearly distinct from a double update. Muon/AdamW partitions
are disjoint, optimizer moments are present and finite, and the M0 sparse
moments are present. No router parameter is in the Muon group.
Evidence: `diagnostics.json`, `metrics.jsonl`, `test-output.txt`.

### memory_compatibility — passed

With cloned routers, M0 and M0+R2 first-transaction loss, table, sparse groups,
selected rows, lookups and common non-router state are exact. Pending handle,
`prepare`, single-use `apply`, commit, checkpoint restore and rejection of a
second apply pass. Router gradients are present during the M0 transaction; no
extra table update is introduced.
Evidence: `diagnostics.json`, `test-output.txt`.

### fresh_resume — passed

Fresh-process CPU T128/B1 2+2 vs 4: **21/21** exact checks: losses/data order,
model, routers, base optimizer, sparse optimizer, RNG, cursor, config,
partition, pass-router count, memory counters/rows and finite state.
Evidence: `first.json`, `second.json`, `direct.json`,
`resume-comparison.json`.

### actual_device_cost — passed

Separate processes, 1 warmup + 3 paired repeats, B1, actual V16k shape,
synthetic authored bilingual packed IDs. Medians in seconds:

| Device | T | I0 | I0+R2 | M0 | M0+R2 | paired M0+R2/I0 |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 128 | 35.241 | 41.480 | 32.763 | 35.575 | 1.030 |
| CPU | 512 | 40.068 | 40.878 | 37.386 | 40.746 | 0.986 |
| MPS | 128 | 0.743 | 0.691 | 0.899 | 0.829 | 1.110 |
| MPS | 512 | 1.280 | 1.241 | 1.199 | 1.261 | 1.009 |

Paired I0+R2/I0 ratios are 1.083 (CPU T128), 1.012 (CPU T512), 0.913
(MPS T128) and 0.970 (MPS T512). All are below the frozen 1.5x prospective
gate. CPU is native-Muon dominated; forward/backward are sub-second while the
native step is 31–41 s. MPS peak driver `2.061 GB`; peak process RSS `1.418 GB`.
MPS T128 M0+R2 replay matched model/table/sparse/loss exactly. MPS T512 replay
matched for I0 and I0+R2 but differed for M0 and M0+R2, identifying T512 M0
sparse-path backend nondeterminism rather than a router-specific error. CPU is
the exact resume mode; no MPS exactness claim is made.
Evidence: 16 `benchmark-*.json`, 4 `replay-*.json`, `comparison.json`,
`resource-gate.json`.

### prospective_learning_design — passed

Frozen in `research/evaluation/t0091-pass-specific-routing-preregistration.md`
and copied as `prospective-plan.md`: I0 vs I0+R2 first, shared/split x M0 later
with the preserved T0090 allocation-matched control and original gates;
25/50/100M full trajectories, common initialization, bilingual/domain BPB,
distant-context paired probes, route diagnostics with uncertainty, ≥3
confirmation seeds and no early quality stop. `future-training-residual.md`
lists the remaining corpus/CUDA/match/seed work. No training was run.
Evidence: `prospective-plan.md`, `future-training-residual.md`,
`source-refs.json`.

### resource_safety — passed

Every separate-process prospective gate allowed under the 4 GiB cap, 50%
available fraction and 1.5 GiB reserve. Minimum observed host availability
fraction `0.34`; maximum estimate `1.342 GiB`; maximum process RSS
`1.418 GB`; maximum MPS driver `2.061 GB`; no owner stop or silent fallback.
Host start/end 43%/49% available, swap 6.96/8.42 GiB.
Evidence: `resource-gate.json`, `environment.json`, `metrics.jsonl`.

### privacy — passed

No raw text, corpus, checkpoint tensor, private path/hostname, secret, binary
or file over 1 MiB in the evidence directory. Authored synthetic token IDs and
aggregate route statistics only; temporary checkpoints were not committed.
Evidence: `privacy-check.json`.

### regression — passed

Final targeted tests 16/16 (router 8, model 8); old T0090 memory/optimizer/
model regressions 30/30; MoE 6/6, hybrid 6/6, recurrent 7/7. Full clean local
CPU CI in a detached source worktree: exit 0, **115 scripts / 105 REP
reports**. Hosted exact-head CI `47300009743`: success, 7m12s, 115 scripts /
105 REP reports at `40e4e4a…`, containing source `c04cba8…`; it is also
recorded in `environment.json` and the issue handover. Structural validator status is
recorded after hashing.
Evidence: `test-output.txt`, `environment.json`, `handover.json`.

## First failure / reproduction

No measurement or acceptance gate failed. During development one diagnostics
key (`depth_overlap_sum`) and one no-drop arithmetic check were wrong; both
were corrected before the source commit and the full diagnostics rerun. A
hosted CI run then exposed a too-tight `1e-7` FP32 future-perturbation test
envelope (`1.19e-7` observed); the test envelope was set to `2e-5` without any
model, measurement or acceptance change. No failed gate was relaxed.

## Limitations

- Synthetic authored packed token IDs and a synthetic one-byte-per-target BPB
  fixture are not corpus or quality evidence.
- No real-corpus training, convergence, bilingual benefit, semantic
  specialization or sealed-test result.
- No CUDA device or CUDA extrapolation; the T0090 #275 CUDA M0 residual remains.
- MLX is not installed and no new package was authorized, so no MLX result.
- MPS T512 exact bitwise replay is unresolved for the M0 sparse path in both
  shared and split-router arms; CPU is exact and MPS T128 candidate replay
  matched.
- M0 remains opt-in/default-off; no default adoption, merge or automatic next
  task.

## Proposed next action

Maintainer review of the evidence PR. No merge, default adoption or new task
was performed.
