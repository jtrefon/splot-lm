# T0048 attempt-001 — real MPS performance pathology and bounded optimization

Task T0048 (IMP+VAL), issue #161, C0007. Main `7e7987a` with clean checkout and
zero open PRs at start. Tested implementation
**a27d8fb9b8ccc71413d6548f7f0e5b6011c34874**. Overall: **passed**.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| mac_accounting | passed | `mac-accounting.json` |
| diagnosis | passed | `diagnosis.json` |
| candidate | passed | `candidate.json`, `test-output.txt` |
| matched_learning | passed | `matched-learning.json`, `metrics.jsonl` |
| handover | passed | `summary.md`, `source-diff.patch`, `privacy-check.json` |

## MAC reconciliation

Using the actual 768 paired batch indices: 776 contiguous segments, mean 436.87
tokens (max 512), 338,237 labels. SPLOT **11,463,059,937,792** vs dense
**11,448,774,318,080** forward MACs, ratio **0.99875**.

The previously published 39.64e15 / 40.48e15 values are wrong: they used
document IDs as sequence lengths and summed the full 2,051-block corpus. A tiny
dense hand oracle (600 = 600) and the SPLOT attention identity both match.

## Diagnosis

Fresh-process profiling on the exact fixed batch order shows SPLOT forward
0.491 s, backward 0.399 s, optimizer 0.148 s, post-update check 0.151 s vs dense
0.041/0.059/0.123/0.061 s. CPU dispatch events are **51,794 vs 8,365**, dominated
by `index_add` (24.7 %), `index_select` (19.0 %) and `nonzero` (16.6 %) from
dynamic per-expert routing. MPS kernel counters are unavailable on this build.

## Candidate

Opt-in `SPLOT_MOE_DENSE_DISPATCH=1` (default off): experts run on all routed rows
with zero weight for unselected rows — identical routes, top-k and equations, no
dynamic gather/scatter. Qualification on the real block:

| Gate | CPU | MPS |
|---|---|---|
| routes identical | yes | yes |
| logit max abs diff | 2.03e-6 | 2.09e-6 |
| gradient worst rel L2 | 2.34e-6 | 3.56e-6 |
| optimizer step rel L2 | 0.0 | 3.6e-10 |

Full MPS validation NLL difference 2.67e-10; oracle 1.23e-6. No default change.

## Paired real learning (128 updates each)

| Arm | Mean s/update | Quarters | Validation s | Wall s | NLL | BPB |
|---|---|---|---|---|---|---|
| Reference | 2.246 | 1.242 / 2.028 / 2.504 / 3.212 | 236.1 | 523.7 | 7.515335 | 2.163944 |
| Candidate | 0.787 | 0.801 / 0.786 / 0.779 / 0.781 | 17.4 | 118.1 | 7.508340 | 2.161930 |

- Update-time ratio 0.350; wall ratio 0.226; peak driver 3.44 → 3.21 GB (0.932).
- Reference degrades progressively while candidate stays flat: the dynamic-shape
  dispatch is the measured pathology, not the MAC count.
- Descriptive only: one seed, one corpus, one device; no superiority,
  generalization or adoption claim.

## Limitations

- One seed and one Polish parliamentary corpus; no statistical conclusion.
- MPS kernel-level counters are unavailable; attribution uses synchronized phase
  timings and CPU dispatch counts.
- The profiled 32-step baseline (1.19 s) differs from the 128-update reference
  (2.25 s) because the pathology grows with allocator history; both are reported.
- The candidate computes each expert on all routed rows, so it may regress at
  larger batch or on CUDA; it remains opt-in and unadopted.
- Raw data, checkpoints and tokenizer remain local-only private scratch.

## Handover

Flat, hashed evidence; no raw text, weights or test metric. PR and issue #161
carry the handover. No merge or next task.
