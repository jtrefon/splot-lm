# T0090 attempt-004 prospective I0/M0/C0 plan (frozen, not executed)

Canonical design: `research/evaluation/t0090-engram-allocation-control.md` at
the tested commit. Original `t0090-m0-preregistration.md` and
`t0090-m0-late-benefit-supplement.md` remain byte-identical.

## Matched study

- Arms: I0, actual M0 and exact +1,147,649-parameter memory-free C0; M0+R2 is a
  compatibility/router check, not a fourth quality arm.
- Common config/initialization/seed schedule and frozen `base_clip=1.0` plus
  equal mean of actual nonempty microbatches.
- Full 25M / 50M / 100M trajectories; no early quality stop; original and late
  Engram criteria preserved.
- Corrected content BPB = nats / (bytes x ln 2), PL/EN x domain, independent
  evaluation inventory and distant-context paired contrast probes.
- At least three independent confirmation seeds for any claimed difference,
  uncertainty reported, no C0 "win" interpretation from capacity alone.
- Physical, autograd-trainable and optimizer-updated counts, active MACs, route
  diagnostics and actual CPU/MPS/CUDA measured cost reported separately.

## Later device/data work

The qualified ordered corpus and actual CUDA M0 study require separate reviewed
tasks/device availability. No Linux result is a dependency here. C0 becomes a
reusable control after merge.
