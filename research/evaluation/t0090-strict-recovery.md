# T0090 attempt-005 — strict trainer identity and supervised Mac qualification

Status: corrective implementation and evidence. Attempt-004 evidence remains
byte-identical at PR #290 head `a7afaed…`; this attempt does not rewrite it.

## Preserved /004

- `/004` directory tree: `6fe78eeff92c0434dc29a97eebaadfdc4bb080dc`
- index entry preserved exactly; see `preservation.json`.
- C0 exact +1,147,649 trainable parameters, I0 common initialization and
  capacity-not-compute-matched distinction are retained.

## Strict checkpoint identity

M0 schema is now `splot-m0-checkpoint-v5`; native I0/C0 is
`splot-native-checkpoint-v2`.

Each checkpoint persists and recovery compares before mutation:

- full effective trainer policy: mode, loops, depth/offset/balance weights,
  numeric base clip, table-clip policy, accumulation, objective reduction;
- optimizer implementation/settings and partition identity digest;
- model topology (class, dense config, recurrence, router count, memory config,
  control parameter count);
- committed step and exact data cursor; optional schedule identity;
- memory counters/transaction stats and sparse generation/transaction/row/byte
  identity;
- CPU/Python RNG plus only the active device's RNG inventory: CUDA device list
  when the model is CUDA, MPS state when the model is MPS, otherwise none;
- independent policy/optimizer/topology digests.

Validation uses temporary CPU generators for byte-state checks and a documented
snapshot/restore for MPS; no live RNG is left changed by preflight. Active
backend RNG must be present, correctly sized and device-matched. Missing/null or
unused device states fail closed.

A preflight rejection is mutation-free and does not poison the trainer. A
mutation-time recovery failure poisons it; further steps/checkpoints are refused
until `recover_from_checkpoint` succeeds. No device-crash rollback is claimed.
Legacy M0 v3/v4 and native v1 require explicit `allow_legacy=True`; they load
only as `identity_exact=False` with a migration warning, never as exact.

## Supervised workload gate

`tools/t0090_supervisor.py` launches one hash-pinned worker in a new process
group and samples host pressure, available memory, swap, owned RSS, heartbeat,
owner stop and output/scratch limits. The worker sets an MPS per-process
allocator fraction from the declared cap when MPS is used and writes a
continuous heartbeat. Process RSS is `getrusage` HWM; MPS values are heartbeat
or post-update samples, not true peaks. Host-wide swap and pageouts are reported
for the workload interval without causal attribution.

The gate requires normal live pressure, measured prospective estimate + reserve
and stable swap/pageouts. Fault injection tests cover RSS cap, missing
heartbeat, owner stop, descendant cleanup and MPS progress-cap rejection before
resource-intensive work.

## Actual measurement status

The host was under normal pressure at one isolated I0 T128 A2 supervised smoke,
which completed. Subsequent supervised matrix runs were terminated when live
pressure changed to warning (`host_pressure_not_normal`) after safe preflight;
the gate stopped the workload rather than lowering the requirement. No full
A2/A4 T128/T512 matrix, partial-window matrix, MPS matrix or actual 2+2 vs4
resume is claimed from attempt-005. Lightweight CPU/MPS/tiny strict tests and
actual no-step checkpoint identity completed. Attempt-004 numbers remain
historical descriptions, not attempt-005 repeats.

## Prospective study

The I0/M0/C0 25M/50M/100M matched study, original M0 preregistration and late
supplement remain preserved and unchanged. No architecture adoption, real
corpus learning, sealed scoring, default change or CUDA claim follows.
