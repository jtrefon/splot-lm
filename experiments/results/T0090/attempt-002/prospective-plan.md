# T0090 attempt-002 prospective measurement plan (frozen before outcomes)

Task: `experiments/tasks/T0090-transaction-cost-closure.md` on main
`509c3f50d48cc8d45daffdd903c708bc37c61572`. Fixed scope: actual V16k SPLOT
Nano I0 and opt-in M0, authored synthetic packed tokens, no corpus, no default
adoption.

## Numeric equivalence gates

- CPU old M0 (`013109c5cc39684307afb4e2112f5cb8286f447d`) and new M0 with the
  same seed/input/shape must agree exactly on loss, logits, model digest and
  table digest after one native A2 step; address rows/mask must be identical.
- New regular forward and verified address-plan forward must be exactly equal
  on CPU; a mutated plan or mismatched input fingerprint must be rejected before
  any memory transaction is created.
- Strict missing-gradient and failed-forward ownership checks must pass on the
  actual wrapper; FP64 row-AdamW oracle tolerance is `1e-10` absolute.
- CPU fresh-process 2+2 vs 4 resume must match all model/table/base/sparse/RNG/
  cursor/data-order/memory-stats checks exactly. No MPS exact claim is made.

## Cost measurement

Arms: I0 baseline, attempt-001 M0, attempt-002 M0. Shapes: B1/T128 and B1/T512,
CPU and MPS. MPS arm order: old M0 replay baseline first, then candidate; no
relaxation if replay hashes differ. Repeats: 3 measured after 1 warmup, plus
5 address-plan builds per shape/device. Report median, all repeat rows, peak
RSS, MPS current/driver peaks, address metadata/transfer bytes, gradient
extraction, sparse prepare/apply, base step and total-with-address.

Prospective expectations (not gates): old M0 MPS native sparse overhead should
fall because per-row Python/device traffic is removed; CPU remains Muon-step
dominated. A failure to improve is a valid result, not a gate to relax.

## Resource safety

Per-process prospective envelope must remain under 4 GiB, at most 50% of
measured available host memory and leave a 1.5 GiB owner reserve. Separate
processes, one CPU thread, no silent MPS fallback. Stop on genuine pressure,
cap breach, loss of telemetry or stalled progress; record actual time/memory.

## Explicit non-goals

No real-corpus learning, quality, capability, sealed test, CUDA extrapolation,
cross-machine transfer, default architecture change or paid resource.
