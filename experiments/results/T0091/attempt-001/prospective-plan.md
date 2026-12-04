# T0091 prospective learning plan (frozen, not executed)

The canonical frozen design is
`research/evaluation/t0091-pass-specific-routing-preregistration.md` at the
tested commit. This evidence copy records the scope used for the engineering
attempt.

## Arm order

1. I0 vs I0+R2 first: four bias-free pass-2 routers initialized as exact clones
   of the pass-1 routers; all routed and shared expert tensors stay shared.
2. Only after that comparison, the shared/split router x M0 off/on factorial
   with the preserved T0090 allocation-matched M0 control and original M0
   gates.

## Fixed exposure and evaluation

- Same admitted corpus, production tokenizer, manifest, document order, packed
  sequence format and evaluation inventory.
- Full 25M / 50M / 100M target-token trajectories; no checkpoint transfer.
- Corrected content BPB = nats / (bytes x ln 2), PL/EN x domain, with
  source/group-independent validation.
- Distant-context paired contrast probes with matched suffix and distractors,
  lengths inside the trained regime.
- Route load, entropy, temporal/depth overlap and conditional associations with
  uncertainty; diversity is diagnostic, not an optimization target.
- One exploratory seed, then at least three independent confirmation seeds;
  no early quality stop.

## Cost and safety

- Matched I0 shape median forward/backward/native step within 1.5x, or a
  reviewed amendment documents the penalty.
- Workload-sized host/device memory cap, reserve, live telemetry, owner stop and
  bounded termination for heavy jobs.
- Any cap breach, nonfinite state, lost telemetry or genuinely stalled progress
  stops the dependent stage.

No corpus, CUDA, sealed-test or default-adoption result is claimed here.
