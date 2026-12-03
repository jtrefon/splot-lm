# T0088 attempt-002 — frozen follow-up learning design

Status: design only. No corpus training, sealed-test evaluation, checkpoint
transfer or default adoption is authorized. This document was frozen before any
future learning run; the measured qualification numbers below are synthetic
actual-shape engineering evidence, not a quality result.

## Qualified candidate

The candidate is the corrected KDA+ stable delta-rule mixer:

- `g = -exp(log_A) * softplus(f(x) + dt_bias)`, with `g <= 0` enforced;
- residual factor `sqrt(-expm1(2g))`, mathematically equal to
  `sqrt(1-exp(g)^2)` but cancellation-safe near zero, with a defined zero
  derivative at `g=0`;
- pairwise causal chunk factors built from direct segment sums
  `exp(sum_{t=j+1..i} g_t)` rather than subtraction of large cumulative
  prefixes; no reciprocal division or structural clamp;
- symmetric erase, channel-wise erase/write gates, and the actual V16k Nano
  shape (width 384, 8 layers, 6 Q / 2 KV heads, head dim 64, expert
  intermediate 512).

Actual physical counts measured in attempt-002:

| Arm | Parameters | Difference |
|---|---:|---:|
| I0 baseline | 36,763,620 | — |
| Stable KDA+ | 38,078,034 | +1,314,414 (+3.58%) |

The candidate replaces exactly the three core GDN mixers. Every other shared
tensor matches I0 bitwise under the same seed; the matched pair must reuse the
same common tensors explicitly, not rely on seed equality alone.

## Future matched control

- Compare I0 versus the qualified stable candidate at 25M/50M/100M designed
  scale bands using actual parameter counts, not names.
- Same qualified corpus, production tokenizer, manifest, document order,
  packed sequence format, token exposure and evaluation inventory.
- One exploratory seed first; at least three independent confirmation seeds
  before any adoption decision.
- Sample physical parameters, active parameters/MACs, recurrent state,
  optimizer state and C×C×D chunk intermediates separately.
- Record per-step forward/backward/native-optimizer wall, host peak RSS and
  device driver/allocator peak on the same device, precision and shape.
- No sealed-test access until the final confirmation inventory and analysis
  plan are frozen; no post-outcome arm selection or gate relaxation.

## Cost gates (prospective)

These gates are engineering admission criteria for a future learning run, not
a speed claim. The current attempt measured actual Nano CPU/MPS phase costs
with synthetic packed batches:

- CPU B1/T512 median training total: 43.42 s I0 / 46.04 s stable (1.06×);
- CPU B2/T512 median training total: 45.30 s / 49.86 s (1.10×);
- MPS B1/T512 median training total: 3.44 s / 11.08 s (3.22×);
- MPS B2/T512 single-process observation: 7.69 s / 21.47 s (2.79×).

CPU cost is dominated by the native Muon step and is nearly flat across these
shapes. MPS shows a portability wall-cost penalty from the chunk/head kernels;
it is not a CUDA prediction. A future training launch must therefore:

1. measure the same phase and memory boundary on the actual training device
   (CUDA) before allocating training tokens;
2. require stable median native-step + forward/backward wall ≤ 1.5× I0 at the
   matched B/T/device, or obtain a reviewed amendment with the measured
   penalty;
3. require stable peak host/device storage ≤ 1.5× I0 at the matched shape,
   with the C×C×D intermediate and backward live bytes included;
4. preserve the +3.58% physical parameter and measured gate-MAC overhead
   explicitly in the cost disclosure;
5. stop on nonfinite state/gradient/optimizer, a cap breach, loss of
   telemetry or genuinely stalled progress.

The MPS B8/T512 case was not run: the prospective envelope (6.70 GiB baseline,
6.72 GiB stable) exceeded the 4 GiB process cap and the available-memory
fraction. It remains an unexecuted target shape, not a pass.

## Quality gates (prospective, unfilled)

All thresholds are relative to a matched I0 control at equal tokens, corpus,
tokenizer, order and evaluation inventory. A positive result requires both a
point estimate and its confirmation-seed interval to clear the gate.

- **Primary language-modelling:** stable full-validation content BPB must be
  lower than I0 by at least 0.01 BPB at 25M and 50M, and must not be worse at
  100M (non-inferiority margin 0.005 BPB).
- **Capability:** the frozen development capability inventory must not lose
  more than one matched case relative to I0, and must not introduce a new
  failure class. Sealed test remains untouched until final confirmation.
- **Long-range retrieval:** stable long-document probe BPB must not exceed I0
  by more than 0.02 BPB at the longest qualified context; any claim beyond the
  measured context is prohibited.
- **Stability:** no nonfinite recurrent state, gradient, optimizer moment or
  loss; gate/log-decay distributions must remain in their declared domain;
  no global stability claim with arbitrary writes.
- **Reproducibility:** exact resume of model, optimizer, RNG, cursor and data
  order at the training shape; one exploratory seed is never reported as
  confirmation.

## Current non-claims

Attempt-002 establishes corrected numerical behaviour, independent
FP64/FP32/token/matrix/finite-difference oracles, actual-shape packed
forward/backward, native Muon/AdamW partition and one-step update, exact
fresh-process resume, cache transaction checks and descriptive CPU/MPS cost.
It does not establish learned quality, convergence, speedup, architecture
superiority, CUDA behaviour or global stability with writes.
