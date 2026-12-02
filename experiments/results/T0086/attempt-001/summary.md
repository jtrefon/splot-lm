# T0086 attempt-001 — stage-partial production adapter

- **Issue:** #260; source `2514300` (production bridge); reviewed main `e31d8a3`.
- **Status:** **partial/blocked**; no 25/50/100M training.

## Completed stage B (dev only)

`tools/t0086_production_adapter.py` loads the actual BPE16k tokenizer (`4a79f541…`) and actual T0082 I0 checkpoint layouts, validates canonical config/checkpoint identity, generates frozen dev/held probes with production token IDs, and scores full-context candidates with boundary/EOS. Held probes are frozen and unscored.

| Checkpoint | Dev correct / 24 | Accuracy |
|---|---:|---:|
| 6M | 2 | 8.3% |
| 12M | 5 | 20.8% |
| 24M | 1 | 4.2% |

These are dev diagnostics near chance, not learned capability or held evidence.

## Not completed

- **A corpus:** T0082 has 40,783,809 train targets (not 110M), one 508-doc CPython cross-split component and 3/3 empty DGT rights digests. No qualified replacement was built.
- **C memory:** no actual conditional-memory candidate.
- **D diagnostics:** no MTP/PTQ/graph run.
- **E/F:** blocked on A/B/C and frozen design.

No sealed test text/model metrics, private transfer, default adoption, merge or next task.
