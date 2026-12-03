# T0088 attempt-002 — correction map

This attempt corrects the remaining numerical and cache gaps identified in the
C0032 disposition while preserving the T0080/T0088-001 evidence.

## 1. Near-zero residual cancellation

- **Prior form:** `sqrt(1 - exp(g)^2)` in both the token and chunk paths.
- **Failure:** in FP32 the subtraction rounds to zero for `|g|` around
  `1e-8..1e-9`.  The attempted diagnostic shows the naive FP32 residual is
  exactly `0` at `g=-1e-12` and `g=-1e-9`, while the analytic value is
  `1.414e-6` and `4.472e-5`.
- **Correction:** `sqrt(-expm1(2g))`, algebraically identical for `g<=0`.
  FP32 absolute error against the FP64 analytic value is at most `5.45e-15`
  in the published residual sweep.  Positive `g` is rejected, not clamped.
- **Endpoint:** `safe_sqrt` keeps `sqrt(0)=0` and defines the derivative at
  exactly zero as zero; the composite residual endpoint is finite with zero
  derivative.

## 2. Prefix cancellation in the chunk factors

- **Prior form:** `exp(G_i - G_j)` where `G` is a long cumulative prefix.
- **Failure:** a large common prefix erases a small local log-decay difference
  before exponentiation.  In the adversarial FP32 case the prior pair factor
  has max absolute error `0.622`; the reconstructed prior chunk output differs
  from the independent token oracle by `2.254` max absolute.
- **Correction:** direct causal segment sums
  `segment[i,j] = sum_{t=j+1..i} g_t` built by cumulating only eligible terms,
  and an exclusive suffix sum for the chunk tail.  The corrected FP32 chunk
  output differs from the token oracle by `1.07e-6` max absolute; FP64 differs
  by `4.0e-15`.

## 3. Chunk/tail and reciprocal stability

- The reciprocal division and `clamp_min(tiny)` form is gone.
- Strong decay underflows the causal ratio to zero, which is its true
  contribution; it does not overflow a reciprocal or alter a valid ratio.
- The tail uses `sum_{t=j+1..C-1} g_t` from a shifted exclusive suffix rather
  than subtracting two large prefixes.

## 4. Cache validation and algorithm identity

- `StableDeltaMixer.run` now rejects state/history on the wrong device, and
  nonfinite state/history, before any computation.
- `StableDeltaLM` records the mixer algorithm actually installed in
  `self.config.gdn_algorithm`, so an `algorithm=` override cannot create a
  cache whose identity disagrees with the mixer.
- Repeated chunk validation was removed from the inner loop; the full sequence
  is validated once.  This retains entry validation without per-chunk/token
  device synchronization in the measured chunk path.

## 5. Scope preserved

No baseline default, T0080 evidence, T0089 path, corpus, checkpoint or test
split was modified.  The stable candidate remains opt-in.
