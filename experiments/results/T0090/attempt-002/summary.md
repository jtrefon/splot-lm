# T0090 attempt-002 — actual SPLOT M0 transaction and cost closure

- **Task / issue:** T0090 / #275, reviewed
  `experiments/tasks/T0090-transaction-cost-closure.md` (D0055, D0048).
- **Class:** IMP+VAL.
- **Instruction/task commit:** `509c3f50d48cc8d45daffdd903c708bc37c61572`.
- **Source/tested commit:** `1399accd26fe9229be054a13c9a06cb4abe682c1`.
- **Branch:** `research/T0090-transaction-cost-closure`.
- **UTC window:** 2026-12-03T18:03Z – 2026-12-03T20:30Z.
- **Outcome:** passed for the feasible transaction/correctness/cost scope.
  Actual `SPLOTMemoryLM` remains opt-in; no corpus, quality, CUDA or default
  adoption claim.

## What changed

`SPLOTMemoryLM` still wraps the actual sparse V16k SPLOT hybrid (3-GDN/1-GQA,
top-2+shared MoE, R1/R2, native A2, recurrent cache), not dense `MemoryMTPLM`.
This attempt repairs strict transaction semantics and replaces the hot
per-selected-row Python/device path.

- `compact_row_grads` now rejects a missing expected selected-row gradient in
  strict mode, rejects nonfinite gradients, and consumes the handle only after
  every group validates. A valid all-zero gradient is present and distinct from
  an absent address/group.
- `SPLOTMemoryLM.forward` snapshots any prior handle. A failed forward aborts
  only the handle created by that call; a prior outstanding transaction survives
  no-grad success/failure, second training rejection and malformed input.
- The sparse optimizer stores compact batched groups (`ids`, `m`, `v`, `step`).
  `prepare` validates every gradient and existing group before mutation,
  `apply` performs batched `index_copy_` and state replacement, and
  `step_grads` is the atomic wrapper. Legacy row-dict state remains loadable and
  a live legacy view preserves old callers.
- `build_memory_address_plan` creates a model-owned plan from the same causal
  addresser. Forward revalidates owner, input fingerprint and row/mask payload
  digest. No caller-supplied row IDs are accepted, and a mutated/foreign plan is
  rejected before a transaction is created.
- Checkpoints store internal memory counters and transaction counters, not the
  presentation `memory_stats` object.
- Diagnostics now report autograd-trainable and optimizer-updated parameters
  separately, active table rows and address metadata/transfer bytes.

## Transaction evidence

| Check | Result |
|---|---|
| Strict missing gradient rejected, handle unconsumed | passed |
| Nonfinite gradient rejected, handle unconsumed | passed |
| Valid zero gradient accepted distinctly | passed |
| Duplicate addresses reduce to one row/group | passed |
| Prepare is non-mutating; apply is single-use | passed |
| Stale/reapplied/closed handle rejected | passed |
| Prior handle survives no-grad success/failure, second training rejection, malformed input | passed |
| Failed training forward aborts only its own handle | passed |
| Sparse validation failure leaves table/moments unchanged and handle pending | passed |
| FP64 row-AdamW multistep oracle (touched/absent/zero rows and moments) | max `5.55e-17` |
| v2 serialization roundtrip; legacy v1 load | passed |
| Negative variance/nonfinite/duplicate/out-of-order state rejected | passed |

The base Muon/AdamW and sparse table optimizers are separate atomic boundaries:
the training helper validates/prepares sparse work first, then steps the base
optimizer, then applies sparse work. Malformed/nonfinite input cannot mutate
either table or moments; an unexpected exception during the final sparse apply
could still leave the already-applied base optimizer changed, which is recorded
as the explicit boundary rather than claimed as a cross-optimizer rollback.

## Address and optimizer batching

The frozen blake2b address semantics are unchanged. CPU old/new address rows and
mask are identical at T128/T512. Address generation medians were 4.77 ms /
18.80 ms (candidate) versus 4.99 ms / 18.64 ms (attempt-001); the measured win is
the precomputed plan, not a speculative hash rewrite. T128 plan transfer is
9,216 B plus 3,200 B metadata; T512 is 36,864 B plus 12,800 B.

Actual native T128/B1 step: loss `9.843143`, balance `1.189533`, address lookups
984, rows 971, collisions 13, selected table rows 971. Sparse v2 state is
`256,344 B` (moments plus 8-byte step counters); native base state is
`172,805,072 B`; both finite. CPU old/new one-step loss, logits, model, table and
address digests are exact at T128/T512.

## Actual Nano performance

Separate processes, one CPU thread, 1 warmup + 3 paired repeats, medians. I0 is
default `SPLOTLM`; new M0 uses the verified precomputed plan; legacy M0 is
`013109c5cc39684307afb4e2112f5cb8286f447d`.

| Device | Shape | Arm | Forward | Backward | Sparse step | Total | Total + address | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|
| CPU | B1/T128 | I0 | 0.136 s | 0.109 s | 39.60 s | 39.83 s | 39.83 s | 0.77 GiB |
| CPU | B1/T128 | old M0 | 0.150 s | 0.118 s | 35.86 s | 36.08 s | — | 0.81 GiB |
| CPU | B1/T128 | new M0 | 0.092 s | 0.088 s | 35.10 s | 35.28 s | 35.28 s | 0.71 GiB |
| CPU | B1/T512 | I0 | 0.333 s | 0.343 s | 39.24 s | 39.92 s | 39.92 s | 1.16 GiB |
| CPU | B1/T512 | old M0 | 0.325 s | 0.354 s | 39.25 s | 40.03 s | — | 1.15 GiB |
| CPU | B1/T512 | new M0 | 0.305 s | 0.341 s | 39.27 s | 39.85 s | 39.87 s | 1.18 GiB |
| MPS | B1/T128 | I0 | 0.229 s | 0.294 s | 0.170 s | 0.693 s | 0.693 s | 0.80 GiB |
| MPS | B1/T128 | old M0 | 0.274 s | 0.311 s | 0.726 s | 1.311 s | — | 1.05 GiB |
| MPS | B1/T128 | new M0 | 0.284 s | 0.344 s | 0.276 s | 0.904 s | 0.910 s | 0.91 GiB |
| MPS | B1/T512 | I0 | 0.516 s | 0.588 s | 0.193 s | 1.300 s | 1.300 s | 1.19 GiB |
| MPS | B1/T512 | old M0 | 0.586 s | 0.654 s | 2.475 s | 3.715 s | — | 1.09 GiB |
| MPS | B1/T512 | new M0 | 0.460 s | 0.599 s | 0.307 s | 1.366 s | 1.387 s | 1.16 GiB |

CPU is native-Muon dominated (35-40 s native step), so M0/I0 ratios are
effectively 1.0. On MPS, new M0 total over I0 is **1.30x at T128** and **1.05x
at T512** (paired median 1.28x / 1.17x), within the frozen 1.5x cost gate. Old
M0 over I0 was 1.89x at T128 and 2.86x at T512 in this session. The T512 sparse
native step fell from `2.475 s` to `0.307 s` (8.06x lower); M0-specific native
overhead over I0 fell from about `2.28 s` to `0.11 s`. MPS driver phase peak was
`2.052 GiB` for the candidate versus `2.454 GiB` for legacy M0. These are
descriptive same-host measurements, not a CUDA prediction or quality result.

## Parameters and resources

- I0 **36,763,620** physical; M0 **37,911,269** physical (+1,147,649, +3.12%).
- M0 autograd-trainable **36,862,693** (97.23%); total optimizer-updated
  **37,911,269** (100% of physical) because the 1,048,576-value table is
  `requires_grad=False` but updated by the separate sparse AdamW.
- Table **4,194,304 B**; active T128 rows 971 / T512 rows 3,821 in the measured
  fixtures; 198 shared state tensors exact between I0 and M0.
- Sparse state including step counters: 256,080 B at T128 and 1,008,744 B at
  T512 after one native step; four-step resume T512 state 978,384 B.
- Prospective envelopes 0.765/1.342 GiB for M0 at B1/T128/T512, under the 4 GiB
  cap, 50% available-memory fraction and 1.5 GiB reserve. All gates allowed at
  37-45% available; host ended at 58% available, no owner stop.
- MLX was not run because it is not installed and no new package was authorized.

## Cache, resume and replay

Cache continuation, document reset, prefix/forward perturbation, owner/config/
malformed rejection, no-mutation, speculative rollback and EOS pass on the
actual wrapper; plan-based cache continuation matches the full forward.

CPU fresh-process T128/B1 2+2 vs 4 native steps: **18/18 exact** for model,
table, base optimizer, sparse v2 optimizer, RNG, cursor, data order, memory
counters/transactions, partition and finite state. Direct/resumed model digest
`f99f4fc0…` and sparse digest `1e897200…` match.

MPS replay: warmed T128 benchmark replay matched model/table/sparse hashes.
T512 identical-process replay did **not** match for old M0 or the candidate;
the candidate's regular address path matched twice while its plan path differed.
CPU is the exact supported resume mode; no MPS bitwise claim is made.

## Verification

- T0090 targeted: 6 address + 8 optimizer + 16 model = **30/30**.
- Old memory/optimizer regressions: 14 + 9 + 3 = **26/26**.
- Full clean local CPU regression: **112 scripts / 102 REP reports**, exit 0.
- Diagnostics `--with-step`: address, compact, transaction, actual, cache and
  native step passed.
- Hosted source CI `47186171633`: success, 5m12s, 112 scripts / 102 REP
  reports, exact head `1399accd…`.
- Evidence structural validator run after hashes are generated; final
  evidence-head CI is rerun after the evidence commit.

## Acceptance criteria

- [x] Strict missing-gradient rejection, valid-zero/absent distinction and no
  consumption on validation failure.
- [x] Failed-forward transaction ownership; prior data/grad/state preserved.
- [x] Atomic sparse prepare, single-use apply, batched row/state/step updates,
  serialization and legacy compatibility.
- [x] Verified model-owned precomputed address path, exact causal identity,
  cache/replay checks and measured address time/transfer.
- [x] Actual V16k Nano R2/A2 CPU/MPS B1/T128/T512 measurements against old M0
  and I0 with peak, phase, sparse overhead and replay status.
- [x] Exact CPU fresh-process resume.
- [x] Autograd-trainable versus optimizer-updated parameter reporting.
- [x] Frozen real-data design preserved; exact Linux CUDA residual stated.
- [x] One tested PR, REP attempt-002, full local/hosted CPU CI; no self-merge or
  automatic next task.

## Limitations and non-claims

- No real-corpus training, convergence, quality, capability or sealed-test
  result.
- No CUDA measurement or extrapolation; no MLX execution.
- MPS T512 exact bitwise replay remains unresolved; CPU is exact.
- Synthetic authored tokens and an authored one-byte-per-target BPB fixture are
  numerical/oracle checks, not quality.
- M0 remains opt-in/default-off; dense `MemoryMTPLM` remains a preserved
  prototype.

## Next action

Maintainer review of the evidence PR. No merge, default adoption or automatic
next task was performed.
