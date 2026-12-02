# T0071 attempt-001 — physical expert-residency trace and bounded cache replay

- **Task:** T0071 IMP+VAL, issue #221, #6/#85/D0039.
- **Instruction/main commit:** `dd2534d` (zero open PRs at start).
- **Tested/source commit:** `2f806e7df1087ac627f6be16538b59250fb42df5`.
- **Window:** 60-minute bounded CPU engineering.
- **Outcome:** trace reader, byte-budget replay and bounded exhaustive oracle
  implemented; **15/15 hosted CPU tests passed**. Live gate was blocked
  (**3.18 GiB available, abnormal pressure, 5.96 GiB swap**), so no local tests,
  torch, model, GPU/MPS, trace benchmark or large corpus operation occurred.

## 1. Trace contract

`tools/t0071_residency.py` implements the D0039 experimental schema:

- header identity: schema, checkpoint/config/manifest hashes, synthetic flag,
  unique `(pool, expert)` byte inventory, shared/non-expert baseline, workload ID,
  expected event count;
- events: contiguous `seq`, monotonic request boundary, phase, pool, logical
  depth, logical token count and unique top-k assignments in inventory;
- strict bounded streaming reader: 32 MiB file, 32,768 events, 512 rows/event,
  256 inventory entries, 16 top-k, 1 MiB line;
- duplicate JSON keys, unknown fields, malformed JSON, wrong count/sequence,
  duplicate/out-of-range experts and identity mismatch fail closed;
- no raw token, prompt, logit, hidden-state, text or path field is accepted.

## 2. Physical residency replay

- Atomic request set per call: every distinct physical expert is charged once;
  shared/router/non-expert weights remain a separate always-resident baseline.
- Exact deterministic LRU with stable `(last_used, pool, expert)` tie break;
  requested experts are pinned for the call and never evicted.
- Capacity is actual expert weight bytes. A request set larger than capacity is
  explicit infeasible/blocked or a separately declared streaming fallback.
- Reset-per-request and persistent policies are both supported and kept separate.
- Reports cold/warm, unique and assignment-weighted hits/misses, evictions,
  transferred bytes, peak resident bytes, per-pool/depth/phase aggregates.
- All-resident comparator reports zero transfers and the full expert + shared +
  non-expert weight requirement.
- Transfer time is only computed from explicitly calibrated latency/BW inputs;
  no guessed hardware rate, no measured end-to-end claim.

## 3. Oracle and controls

- Bounded exhaustive state search over resident expert sets handles heterogeneous
  bytes and reports an exact optimum for tiny traces; it is not a general Belady
  proof and fails closed at the state cap.
- Tiny fixture: oracle 3 transferred bytes and replay 3; state bound enforced.
- Shuffled/repeated controls are deterministic and are not presented as learned
  semantics.

## 4. Qualification

- Hosted CPU CI `46745926319` at the tested SHA: **15/15 T0071 tests passed** in
  0.006 s; full regression passed in 4m4s.
- Tests cover hand-calculated LRU, reset/persistent, heterogeneous weights,
  duplicate assignments, exact capacity boundary, infeasible calls, malformed
  traces, identity/count caps, all-resident baseline, per-dimension aggregates,
  oracle bound and shuffled controls.
- No actual D0039 trace was available; only synthetic fixtures were used.

## 5. Limits and handover

- No real routing trace, GPU residency, transfer measurement or inference speed
  is claimed.
- `example_aggregate.json` is a hand-calculated synthetic example, not a measured
  result. `linux_replay.json` gives the future replay command and calibrated
  input requirements.
- The simulator is a cache/locality instrument, not a hardware model. T0072 may
  consume a sanitized actual trace and calibrated transfer inputs in a separate
  authorized cycle.
- No merge or next task.
