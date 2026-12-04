# T0090 attempt-003 — Engram-inspired M0 training readiness

Status: implementation and synthetic actual-shape readiness only. No new
real-corpus pretraining, quality result, sealed test, CUDA qualification,
checkpoint acquisition or default adoption is authorized. This document does
not replace the frozen original M0 preregistration or its prospective late
supplement.

## Reusable trainer contract

`src/splot/m0_training.py` exposes `M0Trainer`. It consumes exactly
`accumulation` pre-built `(inputs, labels)` microbatches per committed update:

```python
trainer = M0Trainer(model, base_optimizer, sparse_optimizer,
                    mode="A2", loops=2,
                    accumulation=2, base_clip=1.0)
result = trainer.step(microbatches)
```

- Each microbatch uses the actual native A2 objective with final/early NTP,
  offset-2 and physical-pool balance terms.
- The optimized objective is the equal-weight mean of the per-microbatch native
  objectives. Each microbatch backward is scaled by `1/accumulation`.
- Compact table gradients are merged by `(order, head, row)` with a single
  sorted unique reduction. Repeated addresses across microbatches are summed
  deterministically and no dense table gradient is materialized.
- The base gradient clipping policy is frozen before results: one global L2
  clip at `1.0` over autograd-trainable base parameters. The sparse table has
  no separate gradient clip; its coordinate update is bounded by AdamW
  normalization (`|update| <= lr` for zero weight decay). Supplying
  `table_clip` is rejected rather than silently changing the policy.
- No base or table optimizer state is committed until every microbatch
  gradient and the merged table transaction have been validated. A step makes
  exactly one base optimizer update and one sparse table transaction.
- A nonfinite objective, base gradient or table result aborts the owned handle
  and leaves the previous committed state unchanged. A fatal runtime/device
  exception during the final base/table commit is the documented in-memory
  crash boundary; recovery uses the last fully committed checkpoint, never a
  partially written checkpoint.

## Versioned sparse transactions

`SparseRowAdamW.prepare` returns `PreparedSparseStep` schema version 3 with a
unique transaction id, optimizer epoch, state generation/revision, table
version and staged-tensor versions. `apply` accepts only the single current
outstanding step and rejects:

- an older/distinct outstanding prepare;
- an already applied step;
- staged tensors mutated after prepare;
- live table or state mutated after prepare;
- nonfinite resulting moments, updates or variance from finite-gradient
  overflow;
- state reload/generation mismatch.

`apply` stages the complete table and state map before one final swap. All
validation failures leave live table and moments untouched. Sparse state
serialization is format `splot-sparse-row-adamw-v3`; v1/v2 checkpoints remain
loadable.

## Committed checkpoint schema

`save_m0_checkpoint` writes schema `splot-m0-checkpoint-v3` atomically
(temp-file + replace) only when no gradient handle and no outstanding prepared
step exist. It includes model, base optimizer, sparse optimizer, RNG states,
step, accumulation, data cursor, memory counters/transaction counters,
pass-router topology and the frozen reduction/clipping policy. `load_m0_checkpoint`
restores all of these for exact fresh-process continuation.

## Actual arms and fixtures

- I0: default SPLOTLM, no memory or pass-router split.
- M0: shared first-pass router only.
- M0+R2: separate cloned pass-2 routers, shared physical experts (T0091).
- Authored bilingual packed token IDs, B1/T128 and safely qualified T512,
  A2 and A4 accumulation, native Muon/AdamW and sparse table AdamW.
- No Linux ordered-adapter, corpus, fast-decode or checkpoint path is used.

## CUDA qualification residual

Before any future CUDA learning launch:

1. measure actual device headroom and peak memory under the same A2/A4 trainer;
2. qualify base/table optimizer state, table transaction, resume and
   deterministic data order on that device;
3. isolate any backend nondeterminism from candidate error, as with MPS T512;
4. run the admitted corpus/tokenizer and matched I0/M0/allocation-control
   trajectories under the original M0 and late-benefit criteria;
5. keep the original and late criteria unfilled until a reviewed launch.

## Future Engram-specific incremental hypotheses

These are separate reviewed experiments, not implemented features or copied
paper ratios:

- canonical tokenizer address compression without losing Polish inflections,
  diacritics or case distinctions;
- separate key/value or dot-product gating versus the current concatenated
  contextual gate;
- layer placement and short causal depthwise convolution around the memory
  gather;
- table size, collision scaling and matched memory-vs-expert allocation at fixed
  active compute;
- quantized table formats and deterministic host-memory prefetch/residency.

Each hypothesis needs independent correctness, matched quality-cost evidence
and its own task. No broader architecture sweep or default adoption follows
from this readiness attempt.

## Preserved frozen documents

- `research/evaluation/t0090-m0-preregistration.md`
  sha256 `6d6fdb606747cd32197e4ed90e90bb9ef9b20e24c43135a26b23e29896e2601d`
- `research/evaluation/t0090-m0-late-benefit-supplement.md`
  sha256 `cfdd91f257afeb1dcc0f1530d45af5f229925a8bbafbd7fdbd9dddfe5f253dca`

Both remain byte-identical. No learning trajectory, early quality stop or
adoption is claimed.
