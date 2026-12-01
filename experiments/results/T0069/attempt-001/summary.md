# T0069 attempt-001 — exact byte metrics and transactional v4 input

- **Task:** T0069 IMP+VAL, issue #216, #211/#10/#8/D0038.
- **Instruction/main commit:** `33d143a` (zero open PRs at start).
- **Tested/source commit:** `bd36445487d5985f88f3698072fdee8a88570d20`.
- **Window:** 60-minute bounded CPU engineering.
- **Outcome:** implementation and **9/9 hosted CPU tests passed**. Live gate
  was blocked (**4.02 GiB available, swap 4.18 GiB, pressure abnormal**), so no
  local tests, torch, model, MPS, large corpus or acquisition were run.

## 1. Strict byte accounting

`tools/t0069_byte_accounting.py` corrects the T0067 prototype defects:

- validates source `p` and every intermediate `p+1..p+offset` for validity,
  same document and consecutive position;
- validates target `p+offset` for range, validity, document, position and exact
  token ID;
- checks ignored labels: only truncation, padding, cross-document or invalid
  source omissions are expected; any valid contiguous target left `IGNORE`
  fails closed;
- cross-checks `control_mask` with declared special IDs; control/non-control
  inconsistency is invalid;
- excludes invalid labels from ordinary labels and fails strict metrics on them;
- rejects negative or nonfinite NLL;
- returns `None` accuracy when no correctness row is supplied, never fabricated
  zero;
- aggregates ordinary/content/control/EOS/invalid counts, accuracy and
  content-only BPB independently per offset and optional depth.

`tools/t0069_panel_adapter.py` is the isolated Linux A0/A2 adapter. It imports no
torch; the existing evaluator exports blocks plus `nll_1`/`nll_2` and optional
correctness rows, then the adapter recomputes corrected panel/offset metrics.
No checkpoint or panel was evaluated on Mac.

## 2. Transactional v4 reader

`tools/t0069_stream.py` replaces delivery-count semantics:

- `reserve_next()` reads and validates a batch but does not advance;
- `commit(batch, update_success=True)` advances only after a successful optimizer
  update; `update_success=False` and `rollback()` preserve the cursor;
- failed delivery/update cannot skip or repeat the batch;
- cursor includes actual manifest/tokenizer/source/shard identity, schedule
  seed/epoch/batch shape, order SHA-256, consumed count and committed-prefix
  hashes; stale/reused/tampered cursors fail closed;
- actual requested block ID, train split and source identity are verified;
- no per-block JSON sizing and no duplicate block LRU; the real V4 page/shard
  cache is reused;
- order is capped at 200,000 blocks and a reserved batch at 16 MiB; no background
  daemon.

## 3. Actual tiny v4 fixture

The test builds a real tiny v4 stream with the existing bridge/token-table test
tools, then verifies:

- exact six arrays and label identities from actual V4 blocks;
- content/offset byte totals and strict accounting against actual labels;
- reserve/commit and failed-update rollback;
- 2-batch resume with consumed count and hash identity;
- identity/order/count/block tampering denial;
- actual `V4Dataset.schedule/epoch_order/read_block` adapter.

Sealed test data remains unexposed. No production default or model training was
changed.

## 4. Hosted CI and limits

- Live gate: **4.02 GiB** available, pressure abnormal, swap **4.18 GiB**;
  local tests were not executed.
- Hosted CPU CI `46730750068` at the tested SHA: **9/9 T0069 tests passed** in
  0.105 s; full regression passed in 4m27s.
- Three CI corrections are preserved in commit history: unique fixture
  documents, explicit fixture tokenizer identity, and nested-row batch hashing.
- No throughput claim; the reader is synchronous and does not overlap compute.
- No actual Linux checkpoint/panel evaluation, I/O benchmark, MPS/model, merge
  or next task.
