# T0090 attempt-005 — strict checkpoint recovery and supervised Mac qualification

Task: #275 / T0090, IMP+VAL, C0040/D0048. Attempt: 005.
Instruction/task commit: `b496c6e7c24201bcfa521e3ed54d637854419f97`.
Source and tested commit: `c0dbe19718655c62215d14f3fb2bcd2b50d03cb3`.
Preserved /004 head: `a7afaed4fae4647be1c17271ace325b918409316`
(tested `6785281c…`).
Branch: `research/T0090-engram-strict-recovery`.
UTC window: 2026-12-05 12:20–13:10.
Evidence directory: `experiments/results/T0090/attempt-005/`.

## Outcome

**Blocked**, not passed. The strict checkpoint/supervisor implementation and
lightweight CPU/MPS/tiny validation completed. The supervised heavy matrix
could not be completed because live `kern.memorystatus_vm_pressure_level`
changed from normal to warning during each attempted workload; the independent
supervisor terminated the owned process group exactly as designed. No full
A2/A4 CPU/MPS matrix, partial matrix, M0/C0 native step comparison or actual
2+2 vs4 resume is claimed. The `/004` evidence was imported byte-identically
and is not rewritten.

## Preservation

`/004` directory tree `6fe78eeff92c0434dc29a97eebaadfdc4bb080dc` and its index
entry match preserved head `a7afaed…` exactly (`preservation.json`).

## Strict checkpoint identity

- M0 schema `splot-m0-checkpoint-v5`; native I0/C0 schema
  `splot-native-checkpoint-v2`.
- Checkpoints persist and preflight-compare full trainer policy (mode, loops,
  depth/offset/balance weights, numeric base clip, table policy, accumulation),
  optimizer settings/partition identity, topology/config, committed step and
  exact cursor, optional schedule identity, sparse generation/transaction/
  row/byte identity, memory counters/transactions and active-device RNG.
- CPU/Python RNG is always checked with a temporary generator. CUDA RNG is
  required only for a CUDA model, MPS RNG only for an MPS model; unused device
  states, null/empty active states and malformed byte shapes fail closed.
  MPS validation uses documented snapshot/restore and leaves live RNG unchanged.
- Preflight rejection is mutation-free and does not poison. Mutation-time
  recovery failure poisons the trainer; further steps/checkpoints are refused
  until explicit successful recovery. Legacy M0 v3/v4 and native v1 require
  `allow_legacy=True` and are returned as `identity_exact=False` with an
  explicit unqualified migration warning.
- Actual V16k no-step M0 v5 and C0 native v2 identity round-trips are exact;
  policy mismatch is rejected without mutation (`strict-actual.json`).

Evidence: `test-output.txt`, `strict-actual.json`, `tiny-resume-comparison.json`,
`source-refs.json`.

## Independent adversarial tests

Tiny CPU and MPS tests cover identical checkpoint, A2 vs A4, objective/weight/
clip, optimizer/partition, cursor/order/schedule, topology, missing/null/
malformed device RNG, sparse identity and model-state corruption. Hashes of
model/base/sparse/counters/RNG are unchanged after every preflight rejection.
A simulated mutation-time failure poisons until trusted recovery. MPS active
device RNG round-trips; CPU remains the exact reference.

Evidence: `test-output.txt`, `strict-actual.json`, `tiny-resume-*.json`.

## Supervisor and resource interlock

`tools/t0090_supervisor.py` launches one hash-pinned worker in a new process
group and samples host pressure/availability, swap, owned RSS HWM, heartbeat,
owner stop, output/log/scratch and (on MPS) the declared allocator cap. The
worker sets `torch.mps.set_per_process_memory_fraction(cap/recommended)` when
MPS is used and writes continuous heartbeats. Fault-injection tests cover RSS
cap, missing heartbeat, owner stop, descendant cleanup and MPS progress-cap
rejection; all pass.

Resource policy: prospective `1.5 GiB` + `1.0 GiB` reserve, `1.0 GiB` minimum
available, `2.0 GiB` owned RSS cap, `3.0 GiB` MPS cap; normal live pressure and
stable swap/pageouts required.

Observed outcome:

- One isolated safe supervised I0 T128 A2 smoke completed: median update
  `42.838 s`, loss `9.791088`, 252 NTP targets, owned RSS HWM `0.909 GB`,
  pageouts `+2`, swapouts `0`.
- Three subsequent supervised attempts passed preflight (normal pressure,
  ~3.6–4.0 GiB available) but live pressure changed to warning during the
  workload. The supervisor terminated the owned group at `host_pressure_not_normal`
  after owned RSS `~0.90 GB`; cleanup reported zero remaining members. These
  attempts produced no benchmark result and no retry was used to force a pass.
- The full matrix was stopped at its first case. Host-wide pageouts/swap are
  reported only for the supervised interval, not as causal attribution.

Evidence: `resource-interlock.json`, `blocked-supervised-*.json`,
`isolated-supervised-i0-t128-a2*.json`, `worker-smoke-*.json`,
`test-output.txt`.

## Checks

- preservation — passed: `/004` tree and index exact.
- allocation_identity — passed: I0/C0/C0+R2 exact counts, C0 +1,147,649,
  control MACs, common state, partition.
- default_parity — passed: tiny/actual common initialization and default
  behavior; no control keys in default.
- strict_checkpoint_identity — passed on tiny and actual no-step v5/native v2.
- rejection_atomicity — passed by hash-before/after adversarial tests.
- device_rng — passed including active MPS tiny round-trip.
- poison_recovery — passed.
- partial_accumulation — passed by unit/independent oracle; actual partial
  matrix not run.
- actual_native_arms — **blocked**: no supervised M0/C0 training step; only
  isolated I0 smoke.
- fresh_resume — **blocked**: tiny 25/25 exact, actual 2+2 vs4 not run.
- resource_interlock — passed: supervisor fault tests and live pressure stops.
- actual_device_cost — **blocked**: heavy matrix stopped by pressure warning.
- prospective_study — passed: preserved frozen I0/M0/C0 design and criteria.
- privacy — passed.
- regression — passed pending final CI line below.

## First failure / reproduction

First supervised matrix case `cpu-t128-a2-i0` passed preflight then terminated:

```text
reason=host_pressure_not_normal
max_owned_rss_bytes=898514944
cleanup.remaining=0
```

Rerun commands and raw records are in `blocked-supervised-*.json` and
`blocked-supervised-*-log.jsonl`. No safety gate was lowered.

## Limitations

- No completed /005 cost matrix, M0/C0 native training step, actual partial
  matrix, MPS matrix, or actual fresh-process 2+2 vs4; `/004` values remain
  historical descriptions, not /005 repeats.
- No real-corpus learning, quality, sealed-test, CUDA or MLX result.
- C0 remains capacity-matched, not compute-matched.
- M0 remains opt-in/default-off; no architecture adoption, merge or automatic
  next task.

## Next action

Maintainer review. Re-run the supervised matrix only under a stable normal
pressure window or a separately reviewed safety amendment; no retry was forced
here.
