# T0080 attempt-001 — stable delta-rule mixer and recurrent-state stability

- **Task / issue:** T0080 / #246
- **Class:** IMP+VAL
- **Instruction commit:** `75a1b561854488223232b30a8a02246c4c49820f`
- **Source/tested commit:** `4c13f3b802d3058e89d0e8a0d0c94af3553dac6b`
- **Branch:** `research/T0080-stable-delta-mixer`
- **UTC window:** 2026-12-02T18:14:22Z – 2026-12-02T18:23:10Z
- **Outcome:** passed for the implemented, tiny actual-model qualification scope.
  No trained quality, speed or 30M–100M+ result is claimed.

## Delivered

### A. Independent recurrence and stability references

`src/splot/stable_delta.py` implements the paper-equation GDN-2 and KDA+
recurrences in the repository's existing state orientation
`[head, key, value]`:

- GDN-2 asymmetric erase/write, Eq. 10;
- KDA+ symmetric erase, channel decay and decay-regulated residual write,
  Eqs. 11–14;
- KDA+ chunkwise WY equations 19–24;
- KDA collapse (`b=β1`, `w=sqrt(β)1`, no residual) and the GDN-2 operator
  special case (`b=1`, no residual);
- exact asymmetric erase spectral norm, symmetric erase norm, non-normal
  commutator and deterministic paper adversarial sequence.

Tests cover hand oracles, shape/dtype/gate failures, FP64 chunk/token parity,
multiple chunks, autograd/finite-difference gradients for q/k/v/decay/erase/
write/state, and a prospectively declared 1e-4 FP32 collapse tolerance.

### B. Actual opt-in SPLOT candidate

`src/splot/stable_delta_lm.py` adds `StableDeltaLM`, a real `SPLOTLM` subclass
that replaces only the three core GDN token mixers. It preserves:

- the 2/4/2 hybrid topology, R1/R2 loops and native MTP/A2 outputs;
- packed document/position/padding semantics and convolution reset;
- sparse MoE routing and balance loss;
- independent recurrent state and convolution history per run;
- cache ownership/staleness checks and no mutation/aliasing of prior cache.

`tools/test_t0080_model.py` tests packed B=2 rows against isolated rows,
cache continuation, multi-chunk scan/chunk parity, A2 backward/route gradients,
speculative continuation/EOS, stale cache rejection and fresh-process resume.

### C. Measurements and future design

- Fresh-process 2+2 vs 4-step tiny A2 resume is exact for both scan and
  chunk64: model, optimizer, RNG, cursor and losses match.
- Tiny CPU/MPS characterization records forward/backward/optimizer,
  prefill/continuation, parameter counts, recurrent/convolutions state bytes
  and analytical MAC inventory. MPS was actually available and used, with no
  silent fallback.
- `research/evaluation/t0080-preregistration.md` prepares a future matched
  I0 vs stable comparison at 30M/60M/100M+ with 6M/12M/24M exposure and three
  seeds. Margins are intentionally unfilled and no run is authorized.

## Verification

| Check | Result |
|---|---|
| Hosted CPU CI `46940063243` | success, 4m52s |
| T0080 reference tests | 12/12 |
| T0080 model tests | 10/10 |
| T0080 stability tests | 2/2 |
| Full CPU regression | 99 scripts / 93 REP reports |
| Local clean-head full regression | 99 scripts / 93 REP reports |
| Structural validator | run after the evidence commit in the PR |

### Stability result

Paper adversarial sequence (128 no-write steps, FP64):

- lambda `1.077532970995649`;
- GDN-2 norm ratio `114.64128824678386`;
- KDA+ norm ratio `0.2783400769576947`;
- theoretical GDN-2 ratio `114.64128824678421`.

Random no-write seeds 0–2 show GDN-2 erase norms `1.0027–1.0400` versus KDA+
`1.0`, nonzero non-normal commutators and non-expansive KDA+ trajectories.
This is a no-write diagnostic, not a global stability claim with writes.

### Tiny phase characterization

CPU (median, 3 repeats; tiny 44,612-parameter baseline / 46,766-parameter
candidate): training `0.0396 s` vs `0.0579 s`, prefill `0.0057 s` vs
`0.0100 s`, continuation `0.0021 s` vs `0.0025 s`.
MPS (3 repeats): training `0.334 s` vs `0.951 s`, prefill `0.102 s` vs
`0.379 s`, continuation `0.060 s` vs `0.078 s`; driver allocation about
30.3 MB. These are descriptive tiny-shape measurements, not speed claims.

## Acceptance criteria

- [x] Full versioned GDN-2/KDA+ papers read and mapped; equations, assumptions
  and deviations recorded.
- [x] Independent FP64 matrix/token references, chunk reference, hand oracles,
  gradients, dtype/gate failures and collapse checks.
- [x] Non-normal asymmetric no-write amplification vs symmetric stable bound,
  deterministic adversarial sequence, random seeds and FP32/FP64 notes.
- [x] Actual opt-in SPLOT candidate with packed docs, convolution reset, R1/R2,
  sparse routes/balance, A2 backward/update and cache/error tests.
- [x] Fresh-process 2+2 vs4 resume exact for scan and chunk64.
- [x] Hosted CPU regression green; tiny CPU/MPS characterization recorded.
- [x] Preregistration design and REP evidence supplied; no merge/next.

## Limitations and non-claims

- No trained model, real corpus, test split, 30M–100M+ training or quality
  result.
- No speedup, parameter-efficiency or architecture-superiority claim.
- KDA+ no-write non-expansiveness is not global stability with arbitrary writes.
- Negative-eigenvalue erase variant `b∈[0,2]` is not implemented; gates are
  constrained to `[0,1]`.
- Full-model bitwise GDN-2 collapse is not claimed; the tested reduction is the
  mathematical operator-level special case.
- The candidate shares SPLOT's equal key/value width and does not implement
  grouped value heads or convolution on gate/decay projections.
- MPS measurements are tiny-shape descriptive only; no CUDA extrapolation.

## Next action

Maintainer review of the evidence PR. No merge, default adoption or follow-on
task was performed.
