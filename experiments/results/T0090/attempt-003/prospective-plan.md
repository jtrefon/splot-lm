# T0090 attempt-003 prospective Engram/M0 plan (frozen, not executed)

Canonical design: `research/evaluation/t0090-engram-training-readiness.md` at
the tested commit. Original `t0090-m0-preregistration.md` and
`t0090-m0-late-benefit-supplement.md` remain byte-identical.

## Ordered next steps

1. Integrate this `M0Trainer`/checkpoint API with the Linux ordered adapter
   without changing accumulation, clipping, transaction or checkpoint
   semantics.
2. Qualify the actual CUDA device under workload-sized caps, live telemetry and
   the same A2/A4 paths: base/table state, table transaction, fresh-process
   resume, data cursor and backend replay/nondeterminism.
3. Run the admitted production corpus/tokenizer schedule and the matched
   I0 / M0 / allocation-control trajectories at 25M / 50M / 100M under the
   original and late criteria, all full trajectories, no early quality stop.
4. Only after that, test separate Engram hypotheses one at a time: canonical
   tokenizer address compression without Polish loss, key/value or dot-product
   gating, layer placement/causal convolution, table-size/collision and
   matched memory-vs-expert allocation, quantized/prefetch residency.

No corpus training, CUDA result, quality result or adoption is claimed here.
