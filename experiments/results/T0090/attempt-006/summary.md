# T0090 attempt-006 — bounded checkpoint correctness and completion-driven supervision

Task: #275 / T0090, IMP+VAL, C0041/D0048. Attempt: 006.
Instruction/task commit: `a70098f283856963e4460fe1edab1e7f2d3bb550`.
Source and tested commit: `45b9766da75f8075012efafb958211f9f86bcffa`.
Branch: `research/T0090-engram-lightweight-correctness`.
Evidence directory: `experiments/results/T0090/attempt-006/`.

## Outcome

**Passed** for the reviewed lightweight scope. The strict checkpoint contract,
adversarial rejection/recovery tests, tiny fresh-process resume and
completion-driven supervisor correction are implemented and tested. No actual
heavy V16k/MPS workload was run: live `kern.memorystatus_vm_pressure_level`
remained at warning during the final tests, so the independent interlock was
left closed. No training, cost matrix, corpus, CUDA/MLX, default or adoption
claim is made.

## Preservation

The immutable `/004` tree is `6fe78eeff92c0434dc29a97eebaadfdc4bb080dc`;
`/005` remains the blocked evidence tree `243abf3ade28c38cc34fe68ae4d712c47f8d7f2b`.
The original M0 preregistration (`6d6fdb60…`) and late supplement
(`cfdd91f2…`) are byte-identical, and the frozen T0092 plan is unchanged.
See `preservation.json` and `source-refs.json`.

## Strict checkpoint identity

- M0 v5 and native v2 now require explicit step, cursor, schedule, policy,
  optimizer identity, topology and config for an exact claim. Omitted
  expectations fail; an explicit `None` is compared against the saved value
  rather than treated as “unknown”.
- Top-level accumulation must equal the persisted policy. Schema/version pairs
  are exact; legacy M0 v3/v4 and native v1 require explicit opt-in and remain
  unqualified.
- Expected policy/optimizer/topology are checked against the real live
  optimizer/model and the serialized nested state, not merely against
  checkpoint metadata. The public `prevalidated` bypass was removed.
- Serialized validation now covers model tensor keys/shapes/dtypes/finiteness,
  optimizer adapter/partition/settings, nested parameter groups and parameter
  identities, state tensor shapes/dtypes/finiteness, sparse config, group keys,
  sorted unique in-range rows, moments/variance/steps, counters, memory
  counters/transactions, Python RNG via an independent `random.Random`, CPU RNG
  and the active device RNG. MPS validation snapshots/restores live state;
  CUDA is not claimed.
- Preflight rejection is mutation-free. A mutation-time failure poisons the
  trainer. Fresh resume rejects live-ahead sparse state; recovery from a known
  committed prior checkpoint after a partial commit requires explicit
  `recovery_kind="trusted_prior"` and restores the committed step/state.
  Device-fault rollback is not claimed atomic.

## Adversarial tests

`tools/test_t0090_strict_recovery.py` now has 15 tests (MPS test conditional on
MPS availability; it ran here). It covers omitted vs explicit `None`, duplicate
inconsistent identity, Python RNG corruption, model/optimizer/sparse NaN,
altered nested optimizer settings/state with unchanged identity, malformed
sparse groups/rows/settings/counters, invalid policy/cursor, schema pairing,
memory counters, tampered bypass, and trusted prior recovery after sparse
generation advances. Every preflight rejection is bracketed by a hash of model,
base/sparse optimizer, memory counters/transactions, CPU RNG, Python RNG and
active MPS RNG.

## Tiny fresh-process resume

Fresh-process 2+2 vs direct 4-step CPU runs pass for the tiny I0, M0 and C0
fixtures (seed 7, sequence length 24, accumulation 2). I0/C0 use native v2; M0
uses v5 and exercises 25/25 comparison checks. This is a synthetic fixture
only; it is not an actual V16k training or quality claim.

## Completion-driven supervisor

The shared T0063 supervisor keeps its historical bounded default and gains a
narrow opt-in completion mode. T0090 no longer has an elapsed deadline or task
window. It requires explicit progress and uses a prospective stall threshold;
heartbeat liveness alone is not progress. Live host pressure/availability,
swap, pageouts, owned RSS, disk/scratch, owner stop and cleanup guards remain.
MPS samples fail closed on exception, invalid values or staleness. Worker RSS
HWM and supervisor interval maxima are labeled distinctly; host-wide pageout
events are interval observations, not worker attribution. Stale progress/result
files are removed and progress owner PID is checked.

## Checks

- preservation — passed.
- strict_expectations — passed (15 strict tests, ignored/None/duplicate cases).
- serialized_state_validation — passed.
- rejection_atomicity — passed by before/after hashes.
- trusted_poison_recovery — passed.
- tiny_fresh_resume — passed for I0, M0 and C0.
- completion_driven_supervision — passed with mock/very light children.
- live_telemetry_faults — passed (pressure, swap, pageout, telemetry loss,
  MPS error/staleness).
- default_parity — passed: I0 36,763,620; C0 37,911,269 (+1,147,649);
  C0+R2 37,923,557; C0 control 1,147,649; 1,145,709 active linear MACs/token;
  common state exact; default no control; M0 still opt-in.
- privacy — passed; no corpus, private path, secret, binary or >1 MiB file.
- regression — passed locally: 125 scripts / 110 REP reports, exit 0.

## Residuals

- No actual heavy supervised V16k CPU/MPS workload or cost matrix in this task;
  live pressure warning left the interlock closed. `/005` actual qualifications
  remain blocked and are not promoted.
- The T0090 worker currently exposes stage-level progress, not per-step
  benchmark progress. Completion-driven heavy use would require task-specific
  step progress instrumentation; only mock/very light children are claimed.
- Legacy migration is explicitly unqualified. MPS is not an exactness claim;
  CPU remains the exact reference. CUDA/MLX and real-corpus learning were not
  used.
- No default, architecture adoption, merge or automatic next task.

## Next action

Maintainer review of the tested evidence PR. Any later actual heavy
qualification requires changed host conditions, separate owner authorization
and a reviewed workload spec.
