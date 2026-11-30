# T0055 attempt-001 — same-byte tokenizer learning qualification

- **Task:** T0055 / issue #181, Mac M4, IMP+VAL
- **Status:** complete; descriptive learning and cost evidence published, no tokenizer selected
- **Main at start:** `9e052348252e074fc02a754ef4ba49b88ad1f37a` (C0011 integration)
- **Tested source:** `26fc978cd16751516ce048318c92782d18c565b0`
- **Attempt window:** 2026-11-30T12:53:36Z start; all five arms and `learning.json` complete before the 240-minute cap
- **Artifacts:** sanitized evidence in this directory; private checkpoints and tokenizer artifacts retained outside the repository

## Scope

Five train-only tokenizer candidates were compared on **identical raw bytes**, with the same
SPLOT Nano reference backbone, optimizer, seed, order and update budget:

| Candidate | Vocab | Specials | Artifact SHA-256 (prefix) |
|---|---:|---|---|
| BPE 8K | 8,192 | stable IDs 0–7 | `cbb98330…` |
| BPE 16K | 16,384 | stable IDs 0–7 | `ce803648…` |
| BPE 32K | 32,768 | stable IDs 0–7 | `c2178179…` |
| Unigram 16K | 16,384 | stable IDs 0–7 | `baec2ad6…` |
| Unigram 32K | 32,768 | stable IDs 0–7 | `f4e47f1f…` |

The candidates are the T0053 train-only artifacts. No tokenizer was refit because the
eligibility audit excluded zero documents. No production tokenizer was frozen.

## Data and eligibility

- T0053 manifest, content and rights pins were re-verified independently: **11,245 eligible
  documents, 0 excluded**, closure passed, and zero exact/normalized/component cross-split
  collisions. The sealed test split was used for **metadata audit only**.
- Common windows: **256 train / 512 validation**, fixed 512-byte UTF-8 windows with exact
  boundaries, BOS/EOS and padding masks, no cross-document carry.
- Raw bytes: **126,406 train / 246,782 validation**. Validation is PL 109,928 B and
  EN 136,854 B, above the 100 kB-per-language target.
- Window identity SHA-256: `a182429218a07821c1405dd619a08393b87a09bc664ce557198e62d3113e46a8`;
  it matches the preregistration exactly.
- **15 sampled cells, 14 with validation windows.** `pl|physical_science` has train windows
  but zero validation windows in the preregistered stratified allocation; it is therefore
  absent from the per-cell validation table. Education is validation-only with one window
  (512 B) and is reported separately, not as a domain estimate.
- All five candidates fit the 512-token sequence; the maximum content-label count was 482
  (`unigram16k`). Windows are unique, so unique and exposed raw bytes are equal.

## Matched protocol

- Model: SPLOT Nano, width 384, 8 layers, 2/4/2 topology, R2, chunk64, FP32, tied
  embedding/head. GDN exact and grouped-dense opt-ins were off.
- Shared backbone initialized identically per arm; only the vocabulary embedding/head
  differs by design. `shared_identical_initial` is true for all five arms.
- **256 updates, batch 1, sequence 512, seed 42, MPS**, one arm at a time, no fallback.
- Full validation before and after training; per-cell content BPB and EOS bits are separate.
- Checkpoint/resume preflight per arm: **exact**, maximum absolute objective delta **0.0**.
- Commands are recorded in `execution.log`; the implementation diff is `source-diff.patch`.

## Aggregate learning result

BPB is content NLL in bits per **exact raw UTF-8 content byte**; EOS is excluded and reported
separately in `matched_learning.json`. Lower is better.

| Candidate | Before BPB | After BPB | Delta | PL after | EN after |
|---|---:|---:|---:|---:|---:|
| Unigram 32K | 4.7963 | **3.2167** | +1.5796 | 3.0879 | 3.3200 |
| BPE 32K | 4.1176 | **3.2503** | +0.8673 | 3.1514 | 3.3298 |
| Unigram 16K | 4.7827 | **3.2741** | +1.5086 | 3.1343 | 3.3864 |
| BPE 16K | 4.2119 | **3.3787** | +0.8332 | 3.2526 | 3.4801 |
| BPE 8K | 4.3621 | **3.5380** | +0.8241 | 3.3877 | 3.6587 |

The table is ordered by after-BPB and is **descriptive, not a selection**. All arms improved
on the aggregate. Before-BPB differs across tokenizers because the same shared weights assign
probability over different vocabularies; the deltas are learning gains from that shared start,
not a common zero-shot baseline.

### Per-cell caveats

- `en|math` (2 validation windows, 1,024 B) **regressed in every arm**: before 11.6–13.3 BPB,
  after 13.8–15.1 BPB. It is a tiny, high-error cell and is not representative of the
  aggregate; it is a real negative per-cell result, not smoothed away.
- `pl|physical_science` has no validation window, and education has one 512-B window. Neither
  supports a domain-level claim.
- Training exposure is only 126,406 raw bytes and 256 updates. This qualifies learning
  behaviour under a matched budget; it does not establish convergence, scale behaviour or a
  production ranking.

## Cost and capacity

| Candidate | Params | Embedding / head | MACs base | Decode MACs | s/update | Peak MPS alloc | Peak MPS driver | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BPE 8K | 33,617,892 | 3,145,728 / 3,145,728 | 33,470,052 | 31,979,520 | 2.155 | 508 MiB | 3,187 MiB | 268 MiB |
| BPE 16K | 36,763,620 | 6,291,456 / 6,291,456 | 36,615,780 | 35,125,248 | 1.540 | 569 MiB | 4,143 MiB | 304 MiB |
| BPE 32K | 43,055,076 | 12,582,912 / 12,582,912 | 42,907,236 | 41,416,704 | 1.436 | 628 MiB | 4,644 MiB | 376 MiB |
| Unigram 16K | 36,763,620 | 6,291,456 / 6,291,456 | 36,615,780 | 35,125,248 | 1.843 | 661 MiB | 5,117 MiB | 304 MiB |
| Unigram 32K | 43,055,076 | 12,582,912 / 12,582,912 | 42,907,236 | 41,416,704 | 1.628 | 632 MiB | 5,518 MiB | 376 MiB |

- Total measured update time per arm: 367.5–551.8 s; full arm wall including before/after
  validation and preflight: 373.6–556.1 s.
- Training throughput: 227.3–338.3 raw bytes/s on MPS.
- Peak MPS driver memory is allocator/driver-reported and includes caching; it is not a
  model-only resident-set measurement.
- MACs are analytical indices from the pinned accounting helper, not hardware counters.

## Stability and checkpointing

- All objectives and BPB values are finite; no arm diverged or produced NaN/Inf.
- Within-arm checkpoint/resume reproduced the second step exactly (abs delta 0.0) for all
  five arms.
- Per-step gradient norms and expert-routing histograms were **not instrumented**. The
  stability claim is therefore limited to finite, non-diverging objective/BPB trajectories
  and exact resume, plus the disclosed `en|math` regression.
- The background wrapper reached its 9000 s shell timeout after `learning.json` was written.
  All five per-arm `result.json` files and checkpoints were already complete. No arm was
  retried, rerun or patched after measurement.

## Handover

- `matched_learning.json` contains per-arm and per-cell before/after BPB, content labels,
  EOS bits, raw bytes, unique/exposed bytes, PL/EN aggregates and the descriptive ranking.
- `cost.json` contains parameters, embedding/head parameters, MACs, step/wall time, peak
  memory, throughput and checkpoint hashes/bytes.
- `handover.json` pins the window SHA, candidate artifacts, arm-result hashes and private
  checkpoint hashes. `privacy-check.json` records that no raw text or test text is published.
- Private checkpoints remain in the isolated scratch workspace; only hashes and sizes are in
  the evidence.
- No test quality metric, no production tokenizer freeze, no architecture change, no 10M
  launch, no merge and no automatic next task.

## Reproduction

```sh
PYTHONPATH=src:tools <isolated-venv>/bin/python tools/t0055_runner.py \
  --private <t0053-private> \
  --tokenizers <t0053-private>/tokenizer-study \
  --out <t0055-private>/run1 \
  --device mps --updates 256
```

Contract and regression tests: `test-output.txt` (6 T0055 + 5 + 22 + 13 = 46/46 passed).
