# T0091 pass-specific routing — frozen prospective learning design

Status: design only. No real-corpus pretraining, sealed-test evaluation,
checkpoint transfer or default adoption is authorized. This document is frozen
before any future learning run. The delivered T0091 evidence is synthetic
actual-shape numerical, transaction and systems qualification only.

## Candidate design

Opt-in logical-pass routing in the actual V16k SPLOT Nano hybrid 3-GDN/1-GQA,
sparse top-2+shared MoE, R2 recurrence and native A2 objective:

- physical pass 1 uses the existing bias-free `384 x 8` router in each of the
  four core blocks;
- logical pass 2 uses a separate bias-free `384 x 8` router cloned exactly from
  the pass-1 router at initialization;
- eight routed experts and one shared expert per physical block keep their
  original physical tensors; no routed or shared expert is duplicated;
- selected-expert width, top-2 weights, physical-pool balance aggregation and
  selected-expert work are unchanged;
- four extra routers add exactly 12,288 physical parameters;
- baseline `SPLOTLM`/`SPLOTMemoryLM` remain default-off and unchanged when the
  option is inactive; logical passes 3 and 4 are rejected for this candidate
  rather than silently falling back to the shared router.

Physical parameters: I0 36,763,620; I0+R2 36,775,908 (+12,288). M0 37,911,269;
M0+R2 37,923,557 (+12,288). M0+R2 autograd-trainable parameters are 36,874,981
because the 1,048,576-value table is optimized but `requires_grad=False`.

The per-pass router is selected by logical depth `(C, r, i)` from the actual
requested recurrence, not by the configured maximum. LOOM is prior art for
pass-conditioned routing; this candidate is an engineering ablation, not a
novelty or capability claim.

## First matched comparison

- Arms: I0 and I0+R2. The R2 router split is evaluated before adding M0 so the
  routing question is not confounded by conditional memory.
- Same admitted corpus, tokenizer, manifest, document order, packed sequence
  format, token exposure, evaluation inventory and native optimizer settings.
- Shared initialization for all common tensors by explicit key/value checks;
  the pass-2 routers start as exact clones.
- One exploratory seed, then at least three independent confirmation seeds.
- Fixed target tokens and quality gates before outcomes; no post-outcome arm
  selection, gate relaxation or early quality stop.
- Full trajectories at 25M, 50M and 100M target tokens. No checkpoint transfer
  from another machine or corpus revision.
- Report physical and autograd-trainable parameters, optimizer-updated
  parameters, active routed/shared MACs, moments and per-step CPU/MPS/CUDA cost
  separately from quality.

## Later factorial extension

After the I0 vs I0+R2 comparison is complete, the prospective extension is a
shared/split router x M0 off/on factorial with an allocation-matched M0 control
under the frozen T0090 design. The original M0 criterion and late prospective
supplement are preserved; adding R2 does not relax them. The matched control
must receive the same additional physical parameter budget without a
conditional-memory lookup.

## Quality and capability gates (prospective, unfilled)

- General language modelling: full-validation content BPB, computed as
  corrected nats / (bytes x ln 2), must not be worse for R2 than I0 at 25M by
  more than 0.005, and must improve by at least 0.01 at 50M or 100M. A flat or
  negative result is a valid outcome and is preserved.
- Bilingual evaluation: Polish and English content BPB reported separately and
  jointly, with domain/source groups independent of training documents.
- Distant-context capability: paired contrast probes whose correct answer
  depends on earlier context, with the same suffix and matched distractors,
  lengths inside the trained regime. R2 must not lose more than one frozen
  development case versus I0 and must not introduce a new failure class.
- Routing diagnostics: per-pass load, entropy, same-document temporal overlap,
  depth overlap and conditional associations with uncertainty. Diversity is a
  diagnostic, not an objective to maximize, and no semantic specialization is
  claimed from synthetic tokens.
- Stability: no nonfinite loss, gradient, router, expert, table or optimizer
  moment; EOS, document reset, cache continuation and M0 transaction semantics
  remain exact.
- Reproducibility: exact fresh-process 2+2 vs 4 resume on the qualified device
  for model, routers, table, base optimizer, sparse optimizer, RNG, cursor,
  data order and memory counters.

## Cost gates

- A future launch must first measure the actual training device; CPU and MPS
  measurements here are engineering evidence, not a CUDA prediction.
- Median forward/backward/native-step wall for R2 must remain within 1.5x the
  matched I0 shape, or a reviewed amendment must document the measured penalty.
- Peak host/device storage, optimizer moments, sparse table state and live
  chunk bytes must remain inside the owned envelope.
- Stop on a cap breach, nonfinite state, loss of telemetry or genuinely stalled
  progress. No arbitrary wall-clock cutoff and no unlimited allocation.

## Current non-claims

No learned quality, convergence, speed, bilingual benefit, semantic
specialization, long-range benefit, CUDA behaviour or global stability claim
follows from the synthetic T0091 qualification. The forecast-prefetch question
remains separate, and TALA/Floodgates remain independent future candidates.
