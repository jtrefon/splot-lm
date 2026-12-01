# T0059 attempt-001 — reservoir admission closure, balanced sampling and conditional tokenizer learning

- **Task:** T0059 IMP+VAL, issue #191; merged C0013.
- **Instruction/main commit:** `8cc4539b0edd8ae92a979bf7b34641d099b48fca`.
- **Tested/source commit:** `2ea61cff3ad35418789aeeaa8eaa5fb0237b65b9`.
- **Outcome:** **corpus closure and balanced selection passed; conditional three-arm
  learning blocked** by a sub-8-domain validation panel and the remaining 240-minute
  budget. BPE16K is preserved as a diagnostic arm; BPE32K is a 64/309-step prefix;
  Unigram32K was not started. No quality-cost comparison, tokenizer freeze, test
  metric or 100M training.

## Rights admission

T0057 source pins were reconciled against archived or current public evidence,
not syntactic hash presence alone:

| Source | Admission decision |
|---|---|
| PPC | Current PPC page SHA `f8ba3beb…2e00` matches the T0057 pin; admitted. |
| DGT-TM | T0057 pin was the SHA-256 of an **empty file**; admitted using the archived T0053 DGT reuse notice `13592c71…1d7c` and recorded as a changed-evidence link. |
| OpenStax US | Current CMS listing `3ed5c390…07db`; each retained book checked for CC BY 4.0 at book level. PDF content pins were not re-downloaded; third-party assets are a disclosed limitation. |
| Wolne Lektury | Base authors/books admitted only when present in the archived T0053 author/book closure. 23 records by four authors outside that closure were excluded. |
| USGS | Archived/current policy SHA `e43f19fc…dad66` matches; admitted. |
| IES/WWC, NCES | Current public US-Government-PD evidence `a0cceb93…5b5` / `9bd11117…b52e`; admitted. |
| NumPy, Go | Pinned repository license SHA `01fb0168…0760` / `2d36597f…c067`; admitted. |
| CPython, TLDR, PLOS, OpenStax PL | Archived/current evidence matched; admitted. |
| arXiv | Six validation/test records admitted only after current abs-page CC BY 4.0 checks. |
| NASA NTRS | **Excluded (31 records).** NTRS metadata reported `belongsToUsGov:false` and no positive public-use determination; contractor/third-party rights unresolved. |
| WL extra | **Excluded (23 records).** Authors outside the archived T0053 closure. |

The full item-level audit is in `rights_audit.json`; source locators and evidence
hashes are in `source_registry.json` and `recipe.json`.

## Corpus integrity

- Disk-backed SQLite closure: **2.00 GB** database, **1.92 GB** peak RSS,
  20 MiB cache, no complete text materialisation in Python.
- Admitted: **47,251 train / 630 validation / 1,582 test** documents;
  **424,610,365 / 3,908,335 / 5,916,132 B**.
- Exact/normalized dedup plus MinHash-LSH near dedup: 4,385,600 candidate pairs,
  **576 near edges** at exact Jaccard ≥0.80, 6,636 records blocked from
  cross-split components, and **zero remaining cross-split components**.
- Test text was read only by the dedicated integrity/dedup path; it is absent
  from all learning files. The original T0057 test seal is preserved.
- Oracle: seeded 20-pair near-duplicate recall 1.0 at Jaccard 0.80; transitive
  component chain oracle passed.

## Balanced selection

- **8,883 train documents / 134,581,925 B** selected.
- Social science **50.00%** (cap 50%), PPC **24.85%** (cap 25%), PL **52.17%**
  of natural-language train bytes (band 35–65%).
- 10 train domains; validation PL **2,567,645 B** / EN **1,340,690 B**;
  **9 shared train/validation domains** in the corpus.
- Missing train domains: engineering and systems (NASA excluded; repo-wide code
  components blocked by split isolation).

## Tokenizer requalification

Train-only fit on the 134.58 MB selected sample; validation 3.91 MB; peak RSS
3.20 GB.

| Candidate | Vocab | Bytes/token | Gate |
|---|---:|---:|---|
| BPE16K | 16,384 | 3.6800 | pass |
| BPE32K | 32,768 | 4.1034 | pass |
| Unigram32K | 32,768 | 3.4166 | pass |

All three pass lossless roundtrip, complete 256-byte alphabet and zero UNK.
No production tokenizer was frozen.

## Conditional learning — blocked

Common windows: **2,472 train windows / 1,264,420 B** (target ≥1,264,060),
392 validation windows / 100,344 PL + 100,352 EN, B8, 309 whole updates, seed 42.
Pre-arm B8 checkpoint/resume was exact for BPE16K and BPE32K.

**Gate failure:** the preregistered validation panel had only **7 shared
domains**, below the required 8. The corpus has 9 shared domains. A post-block, no-retraining re-evaluation
of the same BPE16K checkpoint on the complete 1,890-window/9-domain panel
completed after the initial block: BPB 3.480039 -> 1.996132. It is reported as
a single-arm diagnostic; the three-arm comparison remains blocked.

| Arm | Status | Result |
|---|---|---|
| BPE16K | complete | Original 7-domain panel BPB **3.524057 → 1.923978**; post-block 9-domain panel **3.480039 → 1.996132**; 309 updates; wall 3,853.9 s; 10.11 s/update; finite gradients/routes (309 steps) |
| BPE32K | partial | 64/309 updates; 1,018.8 s; 15.92 s/update; then hung and was jetsam-killed at 83.8 GiB; checkpoint preserved; no final BPB |
| Unigram32K | not run | budget exhausted |

BPE16K’s result is a single-arm diagnostic on the 7-domain panel, not a
three-tokenizer comparison. The measured wall and BPE32K prefix show the
preregistered three-arm B8 run was not budget-feasible in the remaining window;
changing B or the panel after observing cost was not allowed.

## Limits

- Original learning panel had seven domains (<8); the corrected nine-domain BPE16K evaluation completed only after the block and is single-arm.
- Only one arm completed; no tokenizer ranking, quality-cost or production claim.
- NASA excluded; engineering and systems absent from train.
- OpenStax book-level CC BY verified from CMS metadata; PDF content hashes and
  third-party asset exceptions were not re-audited.
- DGT T0057 evidence pin was empty; archived T0053 reuse notice was linked
  explicitly, not substituted silently.
- MinHash-LSH is approximate candidate generation with exact Jaccard verification,
  not an all-pairs exhaustive oracle.
- Single seed; no test metric; no 100M training; no merge or next task.
- Host incident: the BPE32K Python process grew to 83.8 GiB and was killed by macOS Jetsam at 2026-12-01T03:18:04Z. The host recovered; no Python process remains. See `host-incident.json`.

Tests: 5 T0059 + 5 + 22 + 13 = **45/45 passed** (`test-output.txt`).
