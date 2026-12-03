# T0090 M0 — frozen follow-up learning design

Status: design only. No real-corpus pretraining, sealed-test evaluation,
checkpoint transfer or default adoption is authorized. This document is frozen
before any future learning run; the current evidence is synthetic
actual-shape numerical and systems qualification.

## M0 design

Opt-in causal conditional memory in the actual V16k SPLOT hybrid
3-GDN/1-GQA, sparse top-2+shared MoE, R1/R2 and native A2 architecture:

- orders `(2, 3)`, 4 heads, 4096 rows/head, row dimension 32;
- 1,048,576 frozen table parameters (4,194,304 B FP32);
- learned `W_mem` (256 -> 384) and `W_gate` (768 -> 1), 99,073 trainable
  parameters;
- BOS id 1, EOS id 2, pad id 0; missing is explicit `-1`/mask false, distinct
  from a valid row 0; BOS is only a document-start sentinel; EOS terminates the
  document; pad/control breaks history; no future or cross-document leakage;
- initialized gate bias 0.5 and projection std 0.02; table row initialization
  uses the configured table std;
- dense prototype `MemoryMTPLM` remains separate; baseline `SPLOTLM` remains
  unchanged and memory is default-off.

Physical parameters: I0 36,763,620; M0 37,911,269 (+1,147,649, +3.12%).
Trainable: 36,862,693 (table frozen). Active memory cost per valid token:
8 address lookups, 256 table values, 98,304 `W_mem` MACs and 769 gate MACs.
The table is not a dense matmul.

## Future matched comparison

- Arms: I0, M0, and an allocation-matched control with the same +1,147,649
  physical parameter budget but no conditional-memory lookup (for example an
  extra dense projection/FFN or expert allocation frozen before launch).
- Same qualified corpus, production tokenizer, manifest, document order,
  packed sequence format, token exposure, evaluation inventory and native
  optimizer settings.
- Shared initialization for common tensors by explicit key/value checks.
- One exploratory seed, then at least three independent confirmation seeds.
- Fixed target tokens and quality gates before outcomes; no post-outcome arm
  selection or gate relaxation.
- Report physical/active parameters, table bytes, selected rows, unique
  addresses, collisions, sparse optimizer state and per-step CPU/MPS/CUDA cost
  separately from model quality.

## Quality and capability gates (prospective, unfilled)

- General language modelling: M0 must improve full-validation content BPB over
  I0 by at least 0.01 at 25M and 50M, and must not be worse at 100M
  (non-inferiority margin 0.005). The allocation-matched control must not
  explain the entire gain.
- Capability: M0 must not lose more than one frozen development case versus
  I0 and must not introduce a new failure class; sealed test remains untouched
  until final confirmation.
- Long-range/copy/retrieval: M0 must improve or match the qualified long-document
  probe, with a pre-specified maximum regression of 0.02 BPB; any claim beyond
  the measured context is prohibited.
- Stability: no nonfinite state, gradient, table sparse moment or loss; EOS,
  document reset and cache transactions must remain exact; no global stability
  claim with arbitrary writes.
- Reproducibility: exact fresh-process 2+2 vs 4 resume of model, table, base
  optimizer, sparse table optimizer, RNG, cursor, address identity and data
  order.

## Cost gates

- A future training launch must first measure the actual training device; MPS
  and CPU measurements here are engineering evidence, not a CUDA prediction.
- Stable M0 median forward/backward/native-step wall must remain within 1.5x
  the matched I0 shape, or a reviewed amendment must document the measured
  penalty.
- Peak host/device storage including table, sparse moments and C x C x D chunk
  live bytes must remain within the owned envelope.
- Stop on a cap breach, nonfinite state, loss of telemetry or genuinely stalled
  progress.

## Current non-claims

No learned quality, convergence, speed, superiority, long-range benefit,
CUDA behaviour or global stability claim follows from the synthetic T0090
qualification.
