# T0088 corrections to the T0080 stable mixer

T0088 is a correction/qualification of the useful T0080 prototype. T0080
evidence remains immutable; this file records the exact changes and why they
were needed.

## 1. Decay rate mapping

T0080 computed:

`g = -log_A * softplus(f(x) + dt_bias)`

The paper (KDA+ Eq. 12, after GDN-2 Eq. 12) requires:

`g = -exp(log_A) * softplus(f(x) + dt_bias)`

with a positive rate `exp(log_A)`. T0088 uses `StableDeltaMixer.decay_log()`
and the corrected paper mapping. Independent FP64 projection checks cover
negative, zero and positive `log_A`, and gradients through `f`, `log_A` and
`dt_bias`.

## 2. Chunk decay ratios

T0080's chunk path formed `u/gamma` with `gamma.clamp_min(tiny)`. That changes
the recurrence when decay underflows and can overflow intermediate
reciprocals. T0088 removes gamma division entirely:

- `log_decay = cumsum(g)`;
- pairwise causal ratios are `exp(log_decay_i - log_decay_j)` for `i >= j`;
- future positive ratios are clamped only in the unused branch before `exp`;
- L/J/P matrices and tail factors are formed directly from these nonpositive
  ratios;
- the triangular solve uses the stable L and RHS, without `gamma` division.

This is algebraically the paper's WY form, but numerically stable under strong
decay. FP64 scan/chunk tests cover `g` at zero, `-1e-9`, `-50`, `-100`, multiple
chunks/tails, nonzero state and residual on/off.

## 3. Boundary gradients

T0080 used `b.sqrt()` and `sqrt(1-d^2)` directly. At exact endpoints the
mathematical derivative is infinite. T0088 uses `safe_sqrt`:

- forward value is `sqrt(max(x,0))`, so the recurrence is unchanged;
- derivative is the usual `1/(2 sqrt(x))` for `x>0`;
- derivative is prospectively defined as zero at `x=0`;
- gates remain in `[0,1]` and nonnegative inputs are enforced.

This avoids hidden nonfinite gradients without silently clamping to a
different recurrence.

## 4. Actual Nano and optimizer qualification

T0088 instantiates the actual V16k Nano config:
36,763,620-parameter I0 baseline and 38,078,034-parameter stable candidate.
It extends the semantic Muon/AdamW partition for the new `f`, `b_gate`,
`w_gate`, `log_A`, `dt_bias` and convolution parameters, then runs actual
native A2 steps and fresh-process 2+2 vs4 resume. No baseline defaults are
changed.

## Limits

- No corpus training, held-test evaluation or learned quality claim.
- No speedup or global-stability-with-writes claim.
- MPS/CPU measurements are descriptive and shape-specific.
