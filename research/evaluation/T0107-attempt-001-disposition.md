# T0107/001 — coordinator review rejection and preservation disposition

Date: 2026-12-14. Status: **rejected by coordinator review; PR #355 closed unmerged; not an accepted delivery.**

The original T0107/001 evidence remains immutable at [attempt-001](../../experiments/results/T0107/attempt-001/summary.md) on branch `research/T0107-attempt-002`, recovered from original head `408a096bd3b19cf6998f9f196f4e4d6b52dd8328` (tested source `8c7ead0667c333333eb84729c18c1ddf3359e914`). All 18 file hashes are compared in [attempt-001-preservation.json](../../experiments/results/T0107/attempt-002/attempt-001-preservation.json) from the new attempt. The rejected PR head is not merged blindly or overwritten.

Coordinator review at exact head `408a096` (hosted CPU run 49357507353 green) identified fail-open defects in `tools/t0107_supervisor.py`:

1. `terminate_owned.send` caught an independent identity re-verification snapshot failure, left `current={}`, and still signalled stale PIDs because the empty map bypassed identity checking.
2. After a first valid heartbeat, a missing heartbeat was not handled by a runtime watchdog or timeout and a live worker could run until deadline; unchanged rewrite, sequence/timestamp regression, stale/missing and resumed advancement needed explicit coverage.
3. A final process snapshot exception fell back to `last_tree` and could permit `complete`; final host telemetry was not validated for finite/fresh/pressure/reserve/swap/disk; unknown cleanup/telemetry must never report complete, and startup identity failure needed bounded owned-only cleanup or explicit unresolved status.
4. Session-membership scan rejected previously unseen reparented children when the parent was present but unowned; leader PID/session reuse and unseen members needed explicit unknown state rather than claiming safe cleanup. Polling cannot establish absolute prevention of transient spikes.
5. Deadline expired before spawn needed to block without spawning; exceptions during sampling/logging must not bypass cleanup.

The retained causal evaluator and A2/MTP oracle were promising scoped evidence only, not architecture qualification. T0107/002 repairs the documented supervisor paths, adds pre-fix failing/post-fix passing adversarial regressions, retains unchanged B/C gates with a tiny synthetic-weight SPLOT adapter (no checkpoint), and records new evidence at [attempt-002](../../experiments/results/T0107/attempt-002/summary.md). T0106 historical evidence remains untouched; native MTP retained; Linux T0095 unchanged; no architecture adoption or rejection.
