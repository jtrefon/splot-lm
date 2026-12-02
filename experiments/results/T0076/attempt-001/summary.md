# T0076 attempt-001 — integrated conditional memory, compact sparse updates and workload qualification

- **Task:** T0076 IMP+VAL, issue #234, D0042/D0043.
- **Instruction/main commit:** `6ec6198` (zero open PRs at start).
- **Tested/source commit:** `a76f4a31073c573f96a2ee857efcb0d102ddf6dc`.
- **Window:** 150-minute bounded engineering; T0073 Linux source `9dfbf39` was not touched or waited on.
- **Outcome:** compact selected-row gradients/updates, isolated `MemoryMTPLM`, transactional address state, tiny integrated NTP/MTP learning and allocation correction delivered; **8/8 hosted CPU tests passed**. Local CPU/MPS was skipped because D0043 host pressure samples were ambiguous.

## 1. Fresh D0043 qualification

Three read-only samples over **10.04 s**:

| Sample | Available | Pressure | Swap |
|---|---:|---|---:|
| 1 | 3.99 GiB | normal | 4.75 GB |
| 2 | 4.06 GiB | normal | 4.75 GB |
| 3 | 4.18 GiB | **abnormal** | 4.75 GB |

Swap was stable and the available-memory trend was not the blocker; pressure
flipped within the required window. D0043 requires stable normal pressure and
fail-closed telemetry, so **no local CPU/MPS worker, torch import, probe or model
was launched**. MPS is recorded as `blocked`, not relaxed or inferred.

## 2. Address and compact sparse corrections

- Address state now JSON-roundtrips its embedded config, validates history
  digest/limits/contiguity/BOS rules and rolls back state and diagnostics on any
  chunk failure.
- `ConditionalMemory` no longer indexes a dense table Parameter directly.
  It gathers unique selected rows per order/head into a detached leaf, uses an
  inverse mapping and leaves `table.grad = None`; only selected rows receive
  compact gradients.
- `SparseRowAdamW.step_grads` validates every key/shape/device/finiteness before
  mutation, updates only touched rows with exact AdamW moments, skips absent
  rows and preserves zero-grad policy. Invalid/NaN/out-of-range inputs leave the
  table and state unchanged.
- The compact path matches an independent per-row AdamW oracle in hosted tests.

## 3. Isolated SPLOT integration

`src/splot/memory_lm.py` adds `MemoryMTPLM` as an experimental subclass:

- one optional early memory injection after the prelude;
- base SPLOT forward, native MTP A2 readouts, recurrent cache ownership and
  document segmentation preserved;
- memory disabled when rows are absent; default-disabled logits/offset2 parity
  with `MTPLM` tested;
- memory gradients flow through `W_mem`, gate and only selected physical rows;
- no-cache/cache parity and cross-model cache-owner rejection tested;
- memory rows stay an explicit causal input, not hidden global mutable state.

No default SPLOT forward or shared optimizer was changed.

## 4. Tiny integrated NTP/MTP learning

Tiny `MemoryMTPLM` (**85,377 parameters**), synthetic train/held documents,
native A2 NTP+offset2 objective, **32 updates**, B1/T32:

| Metric | Value |
|---|---:|
| Train NLL initial | 6.111856 |
| Train NLL final | **5.621252** |
| Held NLL document 1 | 5.673558 |
| Held NLL document 2 | 5.624623 |

This is a controlled synthetic learning diagnostic only. It does not establish
real-corpus generalization, quality or a memory-vs-expert advantage.

## 5. Allocation correction

The versioned append corrects early-injection accounting:

- one `d·K + 2d` matrix MAC once, not A2 re-gating;
- Nano 99,072 / Mini 198,144 memory active MACs;
- R2 remains **16** selected expert calls/token;
- P1 near-parameter: Nano +4,865 params/−472,320 MACs; Mini −6,655/−428,544;
- A1 near-active: Nano +4,072,193/−11,520; Mini +3,950,081/−23,040;
- shared width remains tied in the current `SparseFFN`; P1 assumes a future
  independent-width change. Exact simultaneous iso-parameter/iso-active remains
  impossible.

## 6. Validation and limits

- Hosted CPU CI `46852303150`: **8/8** T0076 tests in 1.605 s; full regression
  6m23s.
- No local torch/tests/MPS/model/corpus; no speed or MPS containment claim.
- Checkpoint/resume validation is exact in-process state/optimizer/address and
  cache parity; no fresh-process saved checkpoint artifact was executed.
- No real corpus, full Nano model, default adoption, merge or next task.
