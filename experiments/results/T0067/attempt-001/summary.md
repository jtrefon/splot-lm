# T0067 attempt-001 — bounded data pipeline and offset byte accounting

- **Task:** T0067 IMP+VAL, issue #211, #10/#8/#206/D0034.
- **Instruction/main commit:** `1767865` (zero open PRs at start).
- **Tested/source commit:** `5b10e870e8f68df62c431c5e18a144e46d898b17`.
- **Window:** 60-minute bounded CPU engineering.
- **Outcome:** byte accounting and bounded stream reader implemented and tested;
  **16/16 in-process synthetic tests passed**. Live gate was blocked
  (**4.17 GiB available** < 6 GiB), so no local subprocess, torch import, model,
  GPU/MPS or large corpus read occurred. Hosted CPU CI covers the same tests.

## 1. Correct offset-specific byte accounting

`tools/t0067_byte_accounting.py` is standard-library only and classifies every
stored label `p` against its actual target:

- offset 1 target = `p + 1`; offset 2 target = `p + 2`;
- target must exist, be valid, have the same document, consecutive position and
  matching token ID;
- content bytes come from `token_byte_lengths[target]`, never the source
  position;
- each label is exactly one of content, EOS, other special/control, or invalid;
  invalid reasons are separated (truncated, padding, cross-document,
  nonconsecutive, token mismatch, zero-byte content);
- ordinary NLL/accuracy includes all valid labels; content NLL/BPB excludes
  EOS/special; EOS NLL/accuracy is separate; per offset and per depth;
- zero content labels/bytes returns `null`, not zero or fabricated BPB.

The T0066 panel defect is identified: its offset-2 byte denominator used
`token_byte_lengths[p+1]` while the actual offset-2 target is `p+2`, and it did
not apply the same document/position/validity checks. T0066 evidence is
preserved. `panel_adapter_plan.json` gives the exact Linux adapter fields and
template for re-evaluating saved A0/A2 checkpoints without raw text transfer.

Tests: 9, including unequal byte lengths, UTF-8 byte-split lengths, pad,
multiple documents, truncated final label, empty offsets, cross-document and
token mismatch, hand-calculated NLL/BPB, depth aggregation and an independent
brute-force oracle.

## 2. Bounded deterministic training reader

`tools/t0067_stream.py` provides a single-owner, standard-library reader:

- train-only, pinned manifest/tokenizer/source/shard identity;
- deterministic block order with order SHA-256;
- byte-aware LRU capped at **16 MiB**; one prefetched batch at most;
- exactly six arrays: `input_ids`, `document_ids`, `position_ids`, `valid`,
  `labels_1`, `labels_2`;
- resume from **consumed batch index**, never prefetched count; wrong order,
  batch size or out-of-range index fails closed;
- duplicate/missing/corrupt blocks and oversized cache entries fail closed;
- no background daemon; `close()` clears cache; no test split access.

`open_v4_reader(...)` is the integration adapter over the actual
`corpus_bridge_v4.V4Dataset.read_block` and deterministic `epoch_order`, with
pinned identity. A Linux command/API template is in `stream_implementation.json`.

Tests: 7, including exact arrays/order, 2+2 resume against a single pass,
prefetch not advancing state, byte-bounded cache, each block read once,
wrong-order/size rejection and corrupt/missing block denial.

## 3. Resource and live-gate status

Host sample: **4.17 GiB** conservative available, pressure normal, swap
1.77 GiB, telemetry latency 0.010 s. The 6 GiB start gate failed, so this attempt
used **in-process synthetic tests only**; no local subprocess, torch, model, GPU,
MPS, acquisition, tokenizer fit or large corpus read. Synthetic fixtures remained
small and in-memory. No I/O latency or CUDA throughput is claimed.

## 4. Limits and handover

- The stream prototype is synthetic-fixture tested; real V4 page/shard I/O and
  Linux integration remain to be measured under a separate authorized run.
- The reader is not wired into `src/splot/speculative.py`, the Linux decoder or
  training defaults; no source outside the isolated T0067 tools was changed.
- The panel adapter is a plan, not an executed A0/A2 re-evaluation.
- No merge or next task. Hosted CI must pass on the exact head before review.

## 5. Post-run process audit (2026-12-01T18:07Z)

After the delivery, the process table was audited read-only because a large Python
process had been reported. No Python/pytest/torch/T006x process other than the
audit interpreter was present; there were no Docker containers or zombies. **No
unrelated process was killed and no process was available to terminate.** The
reported 80 GB process may already have been reaped by Jetsam; it is not visible
in the current table. The audit also measured **3.37 GiB available**, pressure
**not normal**, and **3.29 GiB swap**, so the host gate remains blocked.


PID **81877**, the T0059 Jetsam victim, was checked explicitly: it is absent
from the current process table, has no children and no remaining process group.
No process was available to terminate. The sanitized PID-specific audit is in
`process-audit.json`.
