# T0065 attempt-001 — supervised MPS path and CPU-only MTP tooling

- **Task:** T0065 IMP+VAL, issue #206, D0034/C0016.
- **Instruction/main commit:** `df4a3c3` (zero open PRs at start).
- **Tested/source commit:** `5e7f27e20840de074b250fed2f2e3ca3c5e13b1b`.
- **Window:** 60 minutes; conditional MPS smoke was **blocked by live host gate**.
- **Outcome:** CPU/MPS wiring and MTP tooling implemented and tested; **13/13 CPU-only tests passed**. **No torch import, MPS/Metal call, probe, model allocation or training occurred.**

## Live host gate — blocked

Measured conservative available memory was **3.62 GiB**, below the required
6 GiB start gate. Pressure level was normal (1), swap **1.71 GiB**, telemetry
latency 0.007 s. The real parent preflight returned `allowed=false` with
`start_available_below_6GiB`, so `run_supervised` did **not** call `Popen` and
launched no worker. The conditional MPS smoke was skipped; no retry was made.

## What was implemented

### Supervised fresh-process MPS path

- `tools/t0065_mps_worker.py` is the hash-pinned child. It has two modes:
  - `probe`: imports torch only in the child, checks MPS built/available and the
    actual `recommended_max_memory`, `driver_allocated_memory`,
    `current_allocated_memory` and `set_per_process_memory_fraction` APIs, and
    writes an attestation **without allocating a model**.
  - `smoke`: requires the allocator environment before import, attests the
    effective cap, builds a **B1/T128, R1, width 32, vocab 256, ≤1M parameter**
    MTP model, runs exactly **4 FP32 synthetic steps**, checks finite
    loss/gradients, validates, and writes one atomic tiny checkpoint.
- `tools/t0065_mps_supervisor.py` is the parent. It never imports torch. It
  validates the T0065 caps (MPS ≤1 GiB, CPU RSS ≤2 GiB, combined declared
  ≤3 GiB, 180 s window), runs live host preflight, writes a hash-pinned child
  contract, launches one fresh child through the T0063 supervisor, and validates
  the child attestation/result.
- `MPSProgressGuard` extends heartbeat validation with child `mps_driver`,
  `mps_current` and `rss_bytes` caps. The external supervisor deadline, host
  pressure, swap/growth, owner stop, output/scratch and owned-group cleanup
  remain active. Probe and smoke are separate stages; no arbitrary module or
  unrestricted CLI is accepted.
- Tests use a **fake worker subprocess** and fake host telemetry. They prove:
  blocked preflight does not spawn; a real fresh subprocess completes and cleans
  up; probe reads recommended working set; `execute=false` blocks; cap/window/
  worker-hash violations fail; MPS telemetry above cap terminates.

### CPU-only MTP benchmark tooling

`tools/t0065_mtp_cli.py` validates a pinned stream/prompt plan without text or
torch:

- exact checkpoint/tokenizer/manifest hashes, ≥8-domain eligible panel,
  128/512 contexts, ≥3 repetitions, D0/D1/D2;
- prompt bytes, prompt SHA-256 and expected output-token SHA-256 only;
- exact output-token digest equality, accounting and finite timing;
- separate `untrained_A0` (`synthetic_untrained`) and `trained_A2`
  (`trained_checkpoint`) claim scopes;
- T0063 table oracle mock backend, no raw model or inference.

The reviewed `src/splot/speculative.py` D0/D1/D2 `advance`/`generate` interface
is the real backend contract; it was not loaded here.

## Tests and limits

- **13/13** CPU tests: 8 supervisor/subprocess + 5 MTP CLI, 0.658 s.
- No torch/MPS/model/tokenizer, no probe allocation, no synthetic MPS smoke, no
  crash reproduction, corpus or install.
- The fresh-process tests use a fake worker and fake host telemetry; they do not
  prove real MPS allocator enforcement or whole-machine isolation.
- A successful future smoke is not permission for larger training. A new
  authorized window with measured ≥6 GiB available is required.

## Proposed next action

Review PR. If accepted, re-run the conditional probe/smoke only in a new named
window when the live host gate passes; do not retry automatically. MTP tooling
can proceed independently to a reviewed trained-checkpoint backend.
