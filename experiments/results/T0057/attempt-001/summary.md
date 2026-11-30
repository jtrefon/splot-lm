# T0057 attempt-001 — targeted corpus expansion toward 100M and tokenizer confirmation

- **Task:** T0057 IMP+VAL, issue #186; merged C0012.
- **Instruction/main commit:** `d0ea03d` (zero open PRs at start).
- **Tested/source commit:** `325bf31dbe96710573269e3185b7a61cf8391754`.
- **Window:** 2026-11-30T17:02:13Z start; Mac M4, existing isolated dependencies.
- **Outcome:** **passed on the 100M-token and tokenizer gates, with a major
  domain-balance limitation.** No model training, tokenizer freeze, test metric,
  merge or next task.

## Corpus result

The build reuses the verified T0053 train/validation/test base, adds only
prospective permissive public items, rejects transitive family collisions with
held splits, and physically seals test text.

| Split | Documents | Raw bytes | BPE16k tokens |
|---|---:|---:|---:|
| Train | 52,422 | 443,818,912 | **105,435,173** |
| Validation | 2,148 | 5,944,193 | 1,730,336 |
| Test (sealed) | 1,583 | 6,074,770 | not evaluated |

- **Target met:** 105,435,173 provisional BPE16k train tokens, 5.4% above 100M.
- **PL share:** 63.72% of natural-language train bytes, 58.66% of train tokens;
  within the 35–65% byte band.
- **All 12 train domains present** and all 12 present in validation.
- Validation PL 2,569,750 B / EN 3,374,443 B, both above 100 kB.
- Zero cross-split components; 975 exact and 156 normalized duplicates rejected;
  19 new records matched existing base IDs.
- Test text is in `test-sealed.jsonl` only; train/validation contain no test
  document. The dedicated audit verified 1,583/1,583 test content hashes and
  emitted counts/hashes only.

### Domain composition — not blueprint-balanced

| Domain | Actual token share | Blueprint target | Deviation |
|---|---:|---:|---:|
| Social science | **74.97%** | 8% | +66.97 pp |
| Physical science | 5.51% | 8% | −2.49 pp |
| Mathematics | 5.33% | 10% | −4.67 pp |
| Literature | 4.02% | 10% | −5.98 pp |
| Programming | 3.39% | 12% | −8.61 pp |
| Life science | 2.54% | 7% | −4.46 pp |
| Engineering | 1.85% | 8% | −6.15 pp |
| Systems | 1.27% | 5% | −3.73 pp |
| Geography | 0.55% | 5% | −4.45 pp |
| General | 0.49% | 15% | −14.51 pp |
| Education | 0.08% | 4% | −3.92 pp |
| History | 0.01% | 8% | −7.99 pp |

The reservoir is deliberately overcomplete for later weighted sampling, but it
is **not** a blueprint-weighted training mixture. Social science is dominated by
PPC and DGT; education and history remain token-poor. This is a real shortfall,
not a claim of balanced coverage.

### Sources

| Source | Train bytes | Tokens (BPE16k) | Domains |
|---|---:|---:|---|
| PPC (PL parliamentary) | 167,309,002 | 34,399,844 | social science |
| DGT-TM (PL/EN legal, 2014–2019) | 135,736,880 | 40,994,234 | social science |
| OpenStax US CC BY editions | 53,612,209 | 15,703,264 | math, physical/life/social science |
| Wolne Lektury (base + extra) | 15,709,807 | 4,769,532 | literature, general, history |
| CPython docs | 7,980,659 | 2,542,920 | programming |
| OpenStax PL (base) | 6,032,457 | 1,564,155 | physical science |
| NASA NTRS | 5,810,114 | 1,955,507 | engineering |
| TLDR | 3,617,168 | 1,338,504 | systems |
| NumPy docs | 2,412,670 | 786,905 | programming |
| USGS | 1,889,329 | 577,003 | geography |
| PLOS (base) | 1,670,566 | 479,246 | life science |
| Go docs | 612,364 | 239,555 | programming |
| NCES | 295,259 | 84,504 | education |

PPC is the largest single source at 37.7% of train bytes; DGT is 30.6%. No raw
text is published.

## Acquisition and integrity

- Five bounded passes; total network 4,241,339,055 bytes (3.95 GiB, under the 8 GiB cap).
  Pass 1 exposed four cap errors (one 279 MB OpenStax biology PDF, three USGS
  PDFs over 48 MiB); pass 3 exposed a missing `urllib` import in the USGS
  wrapper, fixed before the final pass; one 346 MB USGS PDF remained over the
  per-record cap and was excluded, not truncated.
- T0053 archive pins: manifest gzip SHA `759d200f…4ab4a` matches; reservoir SHA
  `39dfaef7…c7c94`; five directly resolvable closure files matched. T0056’s 268
  current-page evidence differences were **not** silently substituted.
- T0055 metadata-only deviation corrected: test text is physically separated;
  only the dedicated sealed audit reads it, and it emits counts/hashes only.
- Exact/normalized dedup and transitive family grouping were applied; near
  duplicate detection was **not** run in this bounded build.

## Tokenizer requalification

Balanced train-only sample: **101,987,760 bytes**, 7,356 documents, all 12
domains (social science capped at 15.6 MB). Validation 5,944,193 bytes. Peak RSS
2,960,080,896 B.

| Candidate | Vocab | Bytes/token | Train s | Vocab used | Tied embedding | Gate |
|---|---:|---:|---:|---:|---:|---|
| BPE 8K | 8,192 | 3.1041 | 3.75 | 7,794 | 3,145,728 | pass |
| BPE 16K | 16,384 | 3.4856 | 3.86 | 14,960 | 6,291,456 | pass |
| BPE 32K | 32,768 | 3.8494 | 4.14 | 27,258 | 12,582,912 | pass |
| Unigram 16K | 16,384 | 3.0919 | 16.91 | 14,175 | 6,291,456 | pass |
| Unigram 32K | 32,768 | 3.3222 | 16.03 | 24,822 | 12,582,912 | pass |

All five pass lossless roundtrip, complete 256-byte alphabet and zero UNK.
BPE32K has the highest bytes/token; Unigram32K is lower and slower to fit.
No production tokenizer was frozen.

## Prepared larger matched protocol — not executed

- **Stage A:** 2,000,000 unique content tokens per run, batch 8, T512, 488
  updates/run; BPE16K, BPE32K and Unigram32K; seeds 42/43/44; 9 runs and 4,392
  updates total. This is ~54× T0055’s 126,406 train bytes.
- Sampling unit `component_id`, stratified by language/domain/source, with
  social-science ≤50% and PPC ≤25%; deterministic `sha256(component|seed|arm)`
  order; no repeats or padding counted.
- Pre-training 2-step checkpoint/resume must be bitwise exact; actual indexed
  MACs from observed window lengths; wall includes initial/final validation;
  checkpoints at 0.5M/1M/2M; content BPB with EOS separate.
- Estimated update time 1.75–2.63 h from T0055 measured step times, excluding
  validation/checkpoint overhead. No model training was run in T0057.

## Limits

- Social science 75% and PPC 38% of train bytes; blueprint weights are not met.
  Education (0.08%) and history (0.01%) are token-poor.
- Near-duplicate detection was not performed; exact/normalized dedup and
  transitive family grouping were.
- New items are all assigned to train; validation/test remain the original
  T0053 lineage. This preserves test isolation but does not add new held cells.
- Tokenizer sample is balanced across domains but still bounded to ~102 MB.
- T0053’s 268 current-page evidence differences remain unresolved; archived pins
  were retained, not replaced.
- No legal guarantee, no raw/tokenizer transfer, no test metric, no model
  training, no production freeze, no merge and no automatic next task.

## Reproduction

```sh
PYTHONPATH=src:tools <isolated-venv>/bin/python tools/t0057_corpus.py acquire ...
PYTHONPATH=src:tools <isolated-venv>/bin/python tools/t0057_corpus.py build --out <private>
PYTHONPATH=src:tools <isolated-venv>/bin/python tools/pretraining_corpus/tokenizer_study.py \
  --reservoir <private>/tokenizer-reservoir.jsonl --out <private>/tokenizer-study-balanced \
  --sample-bytes 268435456 --validation-bytes 16777216
```

Tests: 5 T0057 + 5 + 22 + 13 = **45/45 passed** (`test-output.txt`).
