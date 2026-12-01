# T0061 attempt-001 — shared-host safety interlock and bounded CPU-only recovery

- **Task:** T0061 IMP+VAL, issue #196, D0034.
- **Instruction/main commit:** `098329c` (C0014/D0034), zero open PRs.
- **Tested/source commit:** `322b00b9f8f3cca45a944beca28b0e61a67bfc05`.
- **Window:** 2026-12-01T09:01:44Z, bounded 45-minute CPU-only.
- **Outcome:** **CPU supervisor and static launch interlock qualified; no GPU safety
  claim.** 12/12 tiny CPU tests passed in 1.734 s. No model/MPS/Metal, training,
  inference, crash reproduction, acquisition or large corpus operation.

## Incident review

The T0059 Jetsam event is preserved, not reproduced. Reported facts: Python
PID 81877, coalition 33892, **5,488,662 pages = 83.75 GiB resident**, 84.48 GiB
lifetime max, killed at 2026-12-01T03:18:04Z. The T0059 BPE32K post-training
stage is an inference from the coalition/checkpoint/tee evidence; argv is absent.
No root cause is claimed.

Failed controls identified statically: the 7-domain panel (<8), infeasible
three-arm budget, no independent supervisor or fail-closed preflight before arms,
same-process model/optimizer/autograd retention, duplicate post-training
preflight/large validation path, and no allocator/RSS/host-pressure/group
termination guard.

## CPU supervisor

`tools/t0061_supervisor.py` launches an owned child in a new process group and
samples at ≤1 s with monotonic timestamps:

- aggregate owned-group RSS against a 2 GiB ceiling;
- host available memory ≥4 GiB during run and ≥6 GiB at start;
- pressure and swap limits;
- deadline, progress heartbeat, owner-stop file and output caps;
- bounded `SIGTERM` grace then `SIGKILL` to the owned process group only;
- no retry; sanitized JSONL start/sample/stop log; partial outputs preserved.

Tests cover timeout, synthetic RSS growth, missing telemetry, stale heartbeat,
owner stop, grandchild cleanup, normal completion and read-only host telemetry.
macOS RSS polling is defense in depth, not hard whole-machine isolation; this is
**not** proof that MPS can safely resume.

## Static launch interlock

`evaluate_contract` / `launch_if_allowed` block before worker launch on:

- fewer than 8 shared panel domains;
- unverified rights or telemetry;
- unapproved device, missing per-arm isolation or external supervisor;
- non-finite/zero/over-4 GiB MPS allocator cap, invalid watermark, CPU fallback
  or unlimited allocator;
- budget missing validation/checkpoint/cleanup or exceeding the window.

A valid future MPS contract is allowed **statically only**. Defaults are
4 GiB MPS allocator, 2 GiB CPU owned RSS, ≥6 GiB start / ≥4 GiB during-run
availability. Required future design: fresh worker per arm, finite nonzero
watermark before importing torch, `set_per_process_memory_fraction` where
supported, driver/current MPS monitoring, bounded separate validation/checkpoint
subprocess, no fallback/watermark increase, and separate owner approval.

## Host and corpus plan

Host sample during this attempt: memory level was read-only sampled; supervisor
preflight recorded in `host_safety.json`. No stress was induced. T0059 artifacts,
raw Jetsam report, BPE16K checkpoint and BPE32K prefix remain preserved.

`corpus_plan.json` is static: it uses committed T0059 summary/coverage/rights
only, identifies unresolved NASA/WL/OpenStax/DGT/USGS item evidence and missing
engineering/systems/code sources, and proposes a future **20M provisional-token**
cap with social ≤50%, PPC ≤25%, PL 35–65%, code ≥10%, engineering/systems ≥5%,
education/history ≥2%. No acquisition or corpus build is authorized.

## Limits

- CPU tests do not prove GPU/MPS or whole-machine memory safety.
- Polling and allocator caps cannot guarantee OS-wide containment.
- No artificial memory pressure, crash reproduction or real training was run.
- Raw Jetsam report is retained locally only; sanitized fields are published.
- No model/tokenizer/corpus quality claim, no 100M training, no merge or next task.

Tests: **12/12 passed** (`test-output.txt`).
