# T0075 attempt-001 — trainable causal conditional memory and sparse rows

- **Task:** T0075 IMP+VAL, issue #231, D0042 independent lane.
- **Instruction/main commit:** `f3532b7` (zero open PRs at start).
- **Tested/source commit:** `45c72d64053564e8fb8ecebfc86ff0fd2c9bd652`.
- **Window:** 120-minute bounded engineering; T0073 Linux source
  `9dfbf39ddbc0408c5a428e6c1d643321f0ca9fb5` was not touched or waited on.
- **Outcome:** corrected causal state semantics, isolated trainable module,
  sparse-row AdamW and tiny synthetic learning delivered; **14/14 hosted CPU
  tests passed**. Live gate blocked local execution, so the optional MPS
  accelerator qualification is `not_run` and the overall REP status is
  `blocked`; all primary CPU checks pass.

## 1. Address and state corrections

`tools/t0074_ngram.py` now:

- enforces strict integer/boolean types, uint64 seed, unique sorted special IDs
  and distinct BOS/EOS;
- validates embedded config/tokenizer/history digest and actual document,
  position and <=2-token history on resume; history tokens must be in-vocabulary,
  contiguous, non-control except BOS at position 0;
- is transactional: state and collision diagnostics are restored on any chunk
  exception;
- treats BOS as sentinel only at document position 0; EOS ends the document;
  padding/invalid slots reset state; content after EOS or a continued document
  after an internal pad fails closed;
- preserves the historical BLAKE2 digest algorithm (no silent rehash).

Adversarial tests cover tampered state/digest/config, gap, pad inside a document,
content after EOS, BOS at nonzero position, chunk partition/resume and future
perturbation.

## 2. Trainable module and sparse optimizer

`src/splot/conditional_memory.py` implements the isolated module:

- `e = concat(order/head rows)`, `K=2*H*row_dim`;
- missing addresses are masked zero; valid row 0 is distinct;
- `u = W_mem e` (`d×K`, no bias), scalar gate `sigmoid(W_gate[h;u]+b)` with
  `2d` input, output `h + gate*u`;
- all-missing lookup is an exact identity path; gate is live at initialization.

`SparseRowAdamW` has per-row moments/step, no state/update/decay for absent rows,
deterministic duplicate touched-row reduction, explicit zero-grad-selected policy
and configuration-bound serialized state. It is not claimed equivalent to a
built-in sparse AdamW.

Tests include a hand-checked AdamW oracle, selected-row gradients, missing/row0,
duplicate rows, future invariance, exact model/optimizer 2+2 vs 4 resume, and
state/config mismatch rejection.

## 3. Measured tiny synthetic learning

A repetitive synthetic content-key → fixed-vector residual task, 32 updates per
seed, tiny table (<100k params), no-memory fixed baseline:

| Seed | Initial MSE | No-memory MSE | Final MSE | Touched rows |
|---:|---:|---:|---:|---:|
| 0 | 0.1808718592 | 0.1808718592 | **0.0051126396** | 14 |
| 1 | 0.2949490845 | 0.2949490845 | **0.0216992442** | 14 |

This demonstrates optimization on a controlled fixture only; no language
quality, generalization, collision-cost or throughput claim.

## 4. Corrected allocation accounting

The versioned append to `research/implementation/conditional-ngram-reference.md`
preserves the historical design and corrects:

- one `d×K` projection and a `2d+1` gate, not a second `W_down`;
- Nano M0 total **1,147,649**, Mini **1,246,721**; M1 4,293,377 / 4,392,449;
  M2 16,876,289 / 16,975,361 parameters;
- R2 has **16** selected routed expert calls/token, not 8;
- current `SparseFFN` ties shared width to routed width, so P1 assumes a future
  independent shared width;
- P1 near-parameter (Nano +4,865 params/−471,040 MACs; Mini −6,655/−426,496);
  A1 near-active with extra storage; exact simultaneous matching impossible;
- projection, repeated gate/readout, row optimizer bytes and row coverage are
  reported separately.

## 5. Accelerator gate and limits

Live sample: **3.84 GiB available**, pressure **not normal**, swap **5.21 GiB**;
preflight blocked. Therefore **no MPS launch, probe, torch import, local test or
model** occurred, and the optional supervisor qualification is `blocked` rather
than relaxed. Hosted CPU CI `46844278306` ran **14/14** T0075 tests in 0.103 s
and full regression in 4m7s.

No full SPLOT integration, real corpus, training, external data, MPS speed claim,
merge or next task.
