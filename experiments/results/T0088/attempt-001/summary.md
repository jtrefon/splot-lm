# T0088 attempt-001 — corrected KDA+ and actual Nano qualification

- **Task / issue:** T0088 / #265
- **Class:** IMP+VAL
- **Instruction commit:** `ebf441b9d9688a90f2d1d00dbe779eb3f01b2a0e`
- **Source/tested commit:** `abe57c31dd0f245fad997a7308a2f7a3fa643fca`
- **Branch:** `research/T0088-stable-delta-qualification`
- **UTC window:** 2026-12-02T19:10:34Z – 2026-12-02T19:40:56Z
- **Outcome:** passed for corrected implementation and bounded actual-Nano
  qualification. No corpus training, learned quality or speed claim.

## Corrections delivered

### Decay mapping

T0080 used `-log_A`; the paper requires
`g = -exp(log_A) * softplus(f(x) + dt_bias)`. The corrected
`StableDeltaMixer.decay_log()` is checked against an independent FP64
calculation at `log_A = -2, 0, 2`, with finite gradients through `f`, `log_A`
and `dt_bias`.

### Stable chunk recurrence

The T0080 chunk path divided by cumulative decay and clamped with
`clamp_min(tiny)`. T0088 removes gamma division entirely and computes pairwise
causal ratios in the log domain:

`exp(G_i - G_j)` for `i >= j`, with only the unused future-positive side
clamped before exponentiation. Strong decay, multiple chunks/tails, nonzero
initial state, `d=1` and residual on/off are covered by FP64 scan/chunk
output/state and gradient oracles. Maximum observed discrepancy in the
diagnostic suite was `4.27e-15` output and `2.44e-15` state.

### Endpoint gradients

`safe_sqrt` preserves `sqrt(x)` for `x>=0` and prospectively defines derivative
zero at exactly `x=0`; gate gradients are finite at `b=0`, `b=1` and `d=1`.
No recurrence-changing clamp is introduced.

### Actual Nano and native optimizer

The actual V16k config has:

- baseline I0: **36,763,620** parameters;
- stable candidate: **38,078,034** parameters;
- candidate difference: **+1,314,414** parameters;
- recurrent state 294,912 B and convolution history 41,472 B across the three
  mixers.

The semantic native Muon/AdamW partition now covers the stable mixer:
q/k/v/o/z and f/b_gate/w_gate use Muon; log_A/dt_bias/conv and norms use AdamW.
A real native A2 step, finite optimizer state and fresh-process 2+2 vs4 resume
are exact for model, optimizer, RNG, cursor and losses. Optimizer state is
175,256,348 B and finite.

## Verification

| Check | Result |
|---|---|
| Hosted CPU CI `46952119225` | success, 5m12s |
| T0088 reference tests | 5/5 |
| T0088 model/optimizer tests | 4/4 |
| T0088 diagnostics test | 1/1 |
| Full CPU regression | 102 scripts / 96 REP reports |
| Local clean-head full regression | 102 scripts / 96 REP reports |
| Structural validator | run after the evidence commit in the PR |

### Bounded actual-shape measurement

Actual Nano shape, synthetic seq8/B1, native optimizer:

- CPU: training `31.92 s` baseline / `34.06 s` stable; native step
  `31.86 s` / `33.96 s`; prefill `0.009 s` / `0.015 s`; continuation
  `0.005 s` / `0.009 s`; process peak RSS 878,559,232 B.
- MPS: training `0.661 s` / `0.466 s`; native step `0.192 s` / `0.155 s`;
  prefill `0.076 s` / `0.138 s`; continuation `0.066 s` / `0.121 s`;
  driver allocation 1,680,392,192 B. MPS was actually available and used with
  no silent fallback.

These are descriptive small-batch measurements, not speed or scalability
claims.

## Acceptance criteria

- [x] Correct `exp(log_A)` mapping and independent FP64 projection.
- [x] Stable log-domain chunk ratios, no gamma division/clamp approximation.
- [x] Endpoint-defined sqrt derivatives and finite-state/gate checks.
- [x] Strong-decay scan/chunk output/state/gradient oracles.
- [x] Actual V16k Nano shape and parameter/state inventory.
- [x] Native Muon/AdamW A2 partition, full step, finite state and exact 2+2 resume.
- [x] Safe CPU/MPS phase and memory measurement with backend attestation.
- [x] Corrected implementation, docs, REP and full hosted CI; no merge/next.

## Limitations and non-claims

- No full-corpus training, 6M-24M exposure, test split or checkpoint transfer.
- No learned quality, convergence, speedup or architecture-superiority claim.
- No global stability with writes.
- MPS/CPU measurements use synthetic seq8/B1 on the actual model shape; no CUDA
  extrapolation.
- T0080 evidence remains immutable; this is a scoped correction/qualification,
  not a new learning result.

## Next action

Maintainer review of the evidence PR. No merge, default adoption or follow-on
task was performed.
