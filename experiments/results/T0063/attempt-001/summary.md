# T0063 attempt-001 — hardened supervisor, blocked MPS wrapper, CPU-only MTP preparation

- **Task:** T0063 IMP+VAL, issue #201, D0034/C0015.
- **Instruction/main commit:** `a3a4a7c` (C0015 integration), zero open PRs.
- **Tested/source commit:** `4fd9be309da7067fe6afd5cfa802041c9d540687`.
- **Window:** 60-minute CPU-only; started 2026-12-01T13:01Z.
- **Outcome:** **41/41 tiny CPU tests passed** in 16.75 s. The hardened
  supervisor lifecycle and mocked MPS contract are qualified as CPU development
  gates. **No real worker was launched; no MPS/torch/model/corpus operation was
  performed.** Actual conservative host availability was **4.73 GiB**, below the
  mandatory 6 GiB start gate, so the real preflight correctly blocked.

## 1. Supervisor lifecycle and telemetry

`tools/t0063_supervisor.py` is isolated from the preserved T0061 source.

- **Independent host telemetry:** macOS available bytes come from `vm_stat`
  free+inactive+speculative pages and total from `hw.memsize`; pressure comes
  separately from `kern.memorystatus_vm_pressure_level` (1 = normal) and swap
  from `vm.swapusage`. `memorystatus_level` is reported only as a percentage and
  is **never multiplied by RAM to claim available bytes**. Linux uses
  `/proc/meminfo` `MemAvailable`. Unsupported or invalid telemetry fails closed.
- **Bounded sampling:** each `sysctl`/`vm_stat`/`ps` subprocess has a 0.4 s
  timeout; aggregate host and process sampling is rejected above 0.75 s/1.0 s
  respectively. Samples reject NaN, negative, stale, future and inconsistent
  values. Observed real latency was 0.007 s.
- **External deadline/stop:** a watchdog thread sets a stop event at the finite
  deadline or when the owner-stop file appears, independent of worker progress.
  Owner stop is also checked **before** `Popen`.
- **Mandatory heartbeat:** the progress JSON must contain a nonempty `stage` and
  finite `updated_monotonic`; future or stale stamps terminate. There is only a
  short startup grace.
- **Caps and growth:** aggregate owned-group RSS ≤2 GiB; rapid RSS growth,
  swap above baseline/limit, output, log and scratch caps are enforced.
- **Group lifecycle:** child is a new session/group leader. PIDs are tracked with
  their `ps` start time; cleanup kills only identity-matching owned members,
  uses bounded SIGTERM then SIGKILL, runs on normal leader exit with live
  descendants, telemetry loss, exceptions and interrupts, and verifies no known
  descendants remain. `killpg` is skipped on identity or permission ambiguity in
  favour of known-PID signals.
- **Worker contract:** rejects strings/shell metacharacters, `allow_subprocess`
  and `allow_session_change`; no unrestricted raw-command CLI.

Tests cover deadline independent of heartbeat, stale/future/missing heartbeat,
TERM-resistant child, orphaned grandchild after normal leader exit, telemetry
loss, KeyboardInterrupt cleanup, RSS cap with a 64 MiB synthetic allocation,
swap growth, output/scratch caps, shell rejection and worker-hash denial.

**Limitation:** this is polling plus best-effort group termination, not OS-wide
containment. A deliberately malicious worker can still escape the reviewed
contract; the real MPS allocator is not tested here.

## 2. MPS wrapper — default blocked

`tools/t0063_mps_launcher.py` contains no torch import at module load and was
never executed against real MPS.

- Contract requires named task/issue/owner authorization, exact checkpoint,
  tokenizer and manifest hashes, ≥8-domain held panel, B1/T128 or T256, 4–16
  steps, finite seed, ≤4 GiB MPS cap, ≤2 GiB CPU RSS, ≥6/4 GiB host gates,
  fresh child per arm, no CPU fallback, no unlimited allocator and no worker
  subprocess/session escape.
- The high watermark is **computed** as `cap / recommended_max_working_set` and
  must be strictly in (0,1); a mismatched or arbitrary ratio is denied.
- Ordering is enforced: static/host decision → allocator env set → torch import
  → child attestation → worker. Tests record the env at import time.
- Attestation requires MPS built/available, the measured recommended working
  set, `set_per_process_memory_fraction` support (otherwise fail closed),
  driver/current allocation ≤ cap and fallback disabled.
- A blocked contract or mismatched allocator never imports torch or calls the
  worker. Two-arm orchestration creates a fresh fake torch per arm.
- `mps_plan.json` is a **proposed, not authorized** B1/T128, 8-step synthetic
  smoke with a 4 GiB cap, 2 GiB CPU RSS, 60 s arm + 30 s validation + 20 s
  checkpoint + 10 s cleanup in a 300 s window. No OOM test is included.

**Required before any real MPS launch:** a separate reviewed qualification task
and explicit owner launch, a measured `recommended_max_memory` from a fresh
probe, and observed host availability above the gates. This attempt grants none.

## 3. CPU-only MTP preparation

`tools/t0063_mtp.py` statically follows the T0018 benchmark contract and the
reviewed `src/splot/speculative.py` D0/D1/D2 interfaces.

- Validates checkpoint/tokenizer/manifest hashes, ≥8-domain held panel, contexts
  128/512, three paired repetitions plus warmup, prompt hashes without text, and
  no test-split access.
- Validates accepted/verified/rejected/unexamined/correction/bonus/committed
  accounting, separate prompt/output bytes, finite prefill/decode and positive
  decode time for positive output.
- Deterministic 4-token table oracle verifies greedy D1/D2 tokens equal D0,
  cache identity, rejection correction and rollback accounting. It is a
  correctness fixture, not language quality, acceptance or speed evidence.
- `mtp_plan.json` pins the T0059 BPE16k checkpoint hash, tokenizer artifact hash,
  9-domain panel/window hash and a shell-free command template. The checkpoint
  remains **local-only** and prompt text is unpublished, so the template is
  prepared but not runnable here. No checkpoint, tokenizer or model was loaded.

## 4. Host and incident

Real host sample: 16 GiB Apple M4, pressure level 1 (normal), swap 1.67 GiB,
conservative available **4.73 GiB**, telemetry latency 0.007 s. The supervisor
preflight returned `allowed=false`, blocker `start_available_below_6GiB`.
Therefore the real worker count is **0**; all launch tests used fake telemetry
and tiny children only.

T0059 remains preserved and was not reproduced: PID 81877, 5,488,662 pages =
83.75 GiB resident, 84.48 GiB lifetime max, Jetsam at 2026-12-01T03:18:04Z.
Root cause remains unknown. The incident review lists the gaps closed here and
the remaining limits.

## 5. Checks and limits

- **41/41** CPU-only tests passed: 23 supervisor, 11 mocked MPS, 7 MTP.
- Maximum deliberate synthetic worker allocation: **64 MiB**; no artificial
  memory pressure, OOM test, crash reproduction, model, tokenizer, MPS/Metal,
  corpus/acquisition or install.
- CPU tests and mocked allocator checks do **not** prove GPU/MPS or whole-machine
  safety. No quality, throughput, acceptance or training claim is made.
- No merge and no automatic next task. A later MPS qualification requires its
  own reviewed task and explicit owner authorization.
