# T0088 attempt-002 — representative actual Nano stable-delta qualification

- **Task / issue:** T0088 / #265, reviewed amendment
  `experiments/tasks/T0088-representative-qualification.md` (D0053).
- **Class:** IMP+VAL.
- **Instruction commit:** `c3e7661b41f14cb4eec5fb49cff7489d6e8dd7fc`.
- **Source/tested commit:** `18f28bf0dee90073084405f3069099020aba57ce`.
- **Branch:** `research/T0088-representative-attempt-002`.
- **UTC window:** 2026-12-03T10:54:12Z – 2026-12-03T12:20:00Z.
- **Outcome:** passed for the corrected implementation and the feasible
  actual-Nano numerical, gradient, optimizer, cache, resume and CPU/MPS
  performance scope.  No corpus training, learned quality or CUDA claim.

## Corrections delivered

### Cancellation-safe residual

The token and chunk paths now use `sqrt(-expm1(2g))` instead of
`sqrt(1-exp(g)^2)`.  At `g=-1e-12` the naive FP32 value is `0`; the corrected
value is `1.414e-6`, matching the FP64 analytic value to `5.45e-15` absolute.
Positive log-decay is rejected.  `safe_sqrt` preserves `sqrt(x)` and defines
the endpoint derivative at exactly zero as zero.

### Prefix-free chunk factors

Pairwise factors are direct causal segment sums
`exp(sum_{t=j+1..i} g_t)`, and the chunk tail uses an exclusive suffix sum.
This removes the large-prefix subtraction.  In an adversarial FP32 case with a
`-1e6` prefix and local `-0.01` decay:

| Form | Chunk output vs independent token oracle |
|---|---:|
| prior prefix subtraction | `2.254` max absolute |
| corrected segment sums | `1.07e-6` max absolute |

The prior pair factor error was `0.622`; the corrected FP64 discrepancy was
`4.0e-15` output and `1.3e-15` state.

### Cache identity and validation

State/history device and finiteness are checked before computation; cache
algorithm identity follows the installed mixer even under an `algorithm=`
override; full-sequence validation is performed once rather than per
chunk/token.

## Independent numerical evidence

`numerics.json` contains the fixed prospective tolerances and all cases:

| Check | Result |
|---|---|
| FP64 scan/chunk values (`T=130`, weak/endpoint/strong) | max `8.0e-15` output, `1.6e-15` state |
| FP64 scan/chunk gradients | max `3.6e-15` |
| FP32 actual-width scan/chunk values (`H=6`, `Dk=Dv=64`) | max `5.34e-5` output, `7.0e-6` state |
| FP32 actual-width scan/chunk gradients | max `1.91e-6` |
| FP32 vs FP64 chunk values | max `1.10e-5` |
| FP32 vs FP64 chunk gradients | max `2.93e-7` |
| Finite difference vs independent matrix oracle | max relative `2.0e-7` |
| Learned decay projection value | max error `0` in FP64 |
| Learned projection finite difference | max relative `1.9e-10` |

The finite-difference oracle perturbs q/k/v/decay/erase/write and the initial
state; the independent matrix oracle uses explicit `Dk x Dk` transition
matrices rather than the production `einsum` recurrence.

## Actual V16k Nano

- Baseline I0: **36,763,620** parameters.
- Stable candidate: **38,078,034** parameters (**+1,314,414**, +3.58%).
- Shared initialization: **165** compared tensors / **34,523,904** elements
  exactly equal; zero value or shape mismatches outside the three replaced
  mixer namespaces.
- Candidate extra parameters decompose into **1,313,280** new gate-projection
  weights and **1,134** channel-wise `dt_bias` weights.
- Stable active parameters with top-2 routing: **23,922,258**; inactive
  physical expert parameters: **14,155,776**.
- Recurrent state: **294,912 B**; convolution history: **41,472 B**;
  C×C×D pair intermediate: **6,291,456 B** per layer/batch/chunk at C=64.

Packed mixed-document/padding fixture (`T=128`, `B=1`): A2 objective total
`14.691590`, balance `1.143149`; packed rows match isolated rows; every stable
mixer gradient is present, finite and nonzero.

### Scan/chunk and native optimizer parity

At actual width, `T=130`, `B=1`, packed documents:

| Quantity | Chunk vs scan |
|---|---:|
| logits max absolute | `2.15e-6` |
| offset-2 max absolute | `2.32e-6` |
| cached state max absolute | `1.13e-6` |
| stable gradient max absolute | `1.10e-7` |
| stable native update max absolute | `1.87e-4` |
| optimizer partition | identical |

One actual native R2 A2 step (`T=128`, `B=1`) gave loss `14.707329`, balance
`1.033200`; all **36** stable-mixer parameter tensors changed; native
Muon/AdamW state was finite (`177,615,644 B`, 166 Muon / 35 AdamW entries).

### Cache transactions

All 17 checks passed at actual Nano shape: continuation, document reset,
future perturbation, owner/algorithm/layout/dtype/device/NaN/stale rejection,
no partial mutation, greedy speculative rejection with rollback to a fresh
committed-prefix cache, and EOS commit/cache.  The forced rejection result
proposed 5 tokens, accepted 0, rejected 3, and the committed cache matched a
fresh forward.

### Fresh-process resume

- CPU, actual Nano, `T=128`, `B=1`, 2+2 vs 4 native steps: all 12 checks
  exact (losses, model, optimizer, RNG, cursor, device, config, shape,
  partition, finite state).
- MPS, actual Nano, `T=512`, `B=1`, 2+2 vs 4 native steps: all 12 checks exact.
- The optimizer state was explicitly moved to the training device after
  checkpoint load.

## Measured CPU/MPS phases

Each benchmark is a separate process; synthetic packed batches; one CPU thread.
Times are medians of three repeats except the marked single MPS observation.

| Device | Shape | Arm | Forward | Backward | Native step | Total | Peak host RSS |
|---|---|---|---:|---:|---:|---:|---:|
| CPU | B1/T128 | I0 | 0.102 s | 0.151 s | 42.66 s | 42.91 s | 0.95 GiB |
| CPU | B1/T128 | stable | 0.216 s | 0.312 s | 43.98 s | 44.51 s | 1.08 GiB |
| CPU | B1/T512 | I0 | 0.360 s | 0.592 s | 42.48 s | 43.42 s | 1.34 GiB |
| CPU | B1/T512 | stable | 0.885 s | 1.278 s | 43.88 s | 46.04 s | 1.95 GiB |
| CPU | B2/T512 | I0 | 0.861 s | 1.518 s | 42.93 s | 45.30 s | 2.11 GiB |
| CPU | B2/T512 | stable | 2.014 s | 3.340 s | 44.24 s | 49.86 s | 2.29 GiB |
| CPU | B1/T1024 | I0 | 0.744 s | 1.377 s | 42.15 s | 44.19 s | 2.32 GiB |
| CPU | B1/T1024 | stable | 1.950 s | 3.291 s | 43.50 s | 48.85 s | 3.18 GiB |
| MPS | B1/T128 | I0 | 0.427 s | 0.472 s | 0.184 s | 1.08 s | 1.16 GiB |
| MPS | B1/T128 | stable | 1.137 s | 1.248 s | 0.193 s | 2.58 s | 1.35 GiB |
| MPS | B1/T512 | I0 | 1.435 s | 1.851 s | 0.197 s | 3.44 s | 1.30 GiB |
| MPS | B1/T512 | stable | 5.250 s | 5.727 s | 0.210 s | 11.08 s | 1.74 GiB |
| MPS | B2/T512 | I0 | 3.405 s | 4.091 s | 0.195 s | 7.69 s | 1.59 GiB |
| MPS | B2/T512 | stable* | 9.065 s | 12.089 s | 0.311 s | 21.47 s | 1.47 GiB |

`*` single measured repeat without warmup; repeated MPS B2/T512 processes were
terminated by SIGTERM under host memory/swap pressure.  This is not a confirmed
median.  MPS driver phase peaks reached 2.40 GiB at B1/T512 and 3.50 GiB at
B2/T512.  MPS B8/T512 was blocked prospectively (6.70/6.72 GiB estimate against
the 4 GiB cap and available-memory fraction) and was not allocated.  MPS
B1/T1024 was also terminated under host pressure; CPU B1/T1024 completed both
arms.  CPU cost is dominated by the native Muon step, roughly flat across these
shapes; MPS wall cost is worse for the stable chunk path.  No speed, CUDA or
portability claim follows.

## Verification

- Targeted T0088 tests: 5 reference + 1 stability + 4 model + 5 numerics +
  4 representative = **19/19**.
- Diagnostics CLI: passed (chunk/scan parity, decay projection, safe sqrt).
- Full local CPU regression on the clean source commit: **104 scripts / 98 REP
  reports**, exit 0.
- Hosted source CI `47103286001` at `18f28bf0`: **success**, 5m51s, 104
  scripts / 98 REP reports.  Final evidence-head CI is rerun after the evidence
  commit.
- Structural validator is run after the evidence commit.

## Acceptance criteria

- [x] `-expm1(2g)` residual and defined endpoint derivative.
- [x] FP64/FP32 value and gradient fidelity for weak/strong decay, prefix
  cancellation, learned projection and initial state.
- [x] Independent finite-difference and token/matrix recurrence oracles.
- [x] Common I0/KDA+ initialization by explicit key/value checks.
- [x] Actual native R2 A2 including balance and Muon/AdamW.
- [x] Packed mixed documents/padding and gradients through all intended
  parameters and state.
- [x] Scan/chunk output/state/gradient and optimizer-update parity.
- [x] Cache owner/device/dtype/layout/algorithm checks and
  future/doc-reset/reject/EOS/rollback/continuation transactions.
- [x] Exact fresh 2+2 vs 4 resume on CPU T128 and MPS T512.
- [x] B1/T128, B1/T512, B2/T512 and longer-context CPU B1/T1024 measurements
  with prospective envelope, peak host/driver telemetry and no fallback.
- [x] B8/T512 reported unexecuted and blocked by the prospective envelope.
- [x] Frozen follow-up I0/stable learning design and cost/quality gates.

## Limitations and non-claims

- No full-corpus training, 6M–24M exposure, sealed test, checkpoint transfer or
  default adoption.
- No learned quality, convergence, speedup, architecture-superiority or global
  stability-with-writes claim.
- MPS B2/T512 stable is a single observation, not a confirmed median; MPS B8
  and MPS B1/T1024 were not executed under the host resource condition.
- CPU/MPS evidence is synthetic packed data on the actual model shape; no CUDA
  extrapolation.
- T0080/T0088-001 evidence remains immutable; this is a scoped correction and
  representative qualification.

## Next action

Maintainer review of the evidence PR.  No merge, default adoption or automatic
next task was performed.
