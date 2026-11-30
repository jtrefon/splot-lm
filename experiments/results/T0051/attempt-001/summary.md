# T0051 attempt-001 — Polish corpus recovery, fail-closed provenance and tokenizer qualification

Task T0051 (IMP+VAL), issue #171, C0009. Instructions read from main
**22dbfe5b47d72a9f8ef46559c935236fc8aba3ab** with a clean checkout and zero
open PRs. Tested implementation
**7f7dc5e4e6a906a651015cef1e5a01eed8cb75f2**. Overall: **passed** on the
reviewed coverage and tokenizer gates. No model training, test quality metric,
merge or next task.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| source_registry | passed | `source-registry.json` |
| acquisition | passed | `acquisition.json`, `execution.log` |
| corpus_integrity | passed | `corpus-integrity.json` |
| coverage | passed | `coverage.json` |
| tokenizer_study | passed | `tokenizer-study.json`, `test-output.txt` |
| handover | passed | `summary.md`, `source-diff.patch`, `privacy-check.json` |

## Reservoir

11,039 documents / **58,429,157 B** private UTF-8 `splot-doc-v1` JSONL.

| Language | Documents | Bytes |
|---|---:|---:|
| Polish | 1,926 | 28,911,861 |
| English | 9,113 | 29,517,296 |
| code / mixed | 0 | 0 |

PL is **49.48 %** of natural-language bytes (gate 35–65 %). Split by group
hash before tokenizer fitting: 10,864 train / 77 validation / 98 test
documents; held bytes PL **127,288** and EN **200,994** (gate ≥100,000 each).
No group appears in more than one split.

### Sources used (12 families)

| Source | Docs | Bytes | Licence | Pin |
|---|---:|---:|---|---|
| Wolne Lektury | 400 | 37,394,712 | PD, author death + life+70 | per-item EPUB SHA-256 |
| DGT-TM | 3,192 | 12,579,249 | EU reuse 2011/833/EU | per-volume ZIP SHA-256 |
| CPython docs | 508 | 10,910,258 | PSF-2.0 | `git:` commit for v3.13.7 |
| PPC 2005–2007 | 24 | 6,052,538 | PD provider statement | exact T0046 archive SHA-256 |
| OpenStax Poland Physics I–III | 10 | 6,032,457 | CC BY 4.0 | per-book PDF SHA-256 |
| TLDR | 7,195 | 4,521,697 | CC BY 4.0 | `git:` commit |
| OpenStax US Physics + Statistics | 6 | 3,811,018 | CC BY 4.0 | per-book PDF SHA-256 |
| PLOS ONE | 58 | 2,138,974 | CC BY 4.0 | per-article page SHA-256 |
| USGS | 11 | 1,337,449 | US Government PD | per-report PDF SHA-256 |
| NASA NTRS | 5 | 862,324 | NASA/US Government PD | per-report PDF SHA-256 |
| arXiv CC BY | 6 | 195,493 | CC BY 4.0 | `arxiv:` version + PDF SHA-256 |
| IES/WWC | 3 | 8,904 | US Government PD | per-guide PDF SHA-256 |

12 domains: general, literature, history, geography, math, physical_science,
life_science, engineering, programming, systems, social_science, education.
Top source concentration is DGT-TM at 21.4 %; no single source dominates.

### Deliberate exclusions and blocked sources

- **Wolne Lektury**: only original Polish works with translators empty and all
  authors dead long enough for life+70; editorial annotations/footnotes
  excluded. No modern translation or FAL-editorial layer admitted.
- **OpenStax Poland**: only the three Physics volumes state CC BY 4.0.
  Psychologia, Mikroekonomia, Makroekonomia, Marketing and Żywienie state
  CC BY-NC-SA 4.0 and were rejected; no substitution.
- **Europe PMC**: full-text XML returned HTTP 503/500 for all 59 sampled
  records; recorded blocked, no retry. Life science is covered by PLOS.
- **T0049**: reservoir and derived tokenizers remain quarantined and were not
  read for training or reused. PPC was the only T0049-adjacent source retained,
  and only through exact T0046 archive and per-document SHA-256 reconstruction.
- No Wikipedia/CC BY-SA, NC/ND, GFDL, "Various open data/science", unversioned
  CC, metadata-only or unresolved-rights item was admitted.

## Deduplication and integrity

- Exact content duplicates: **2**; normalised duplicates: **3**; near
  duplicates: **24** (Jaccard ≥0.80, exact verification).
- Near-dup method: deterministic 1/128 sampled shingles for candidate recall,
  exact 13-gram Jaccard re-check, SQLite-backed. Bounded shingle cap 20,000;
  low-overlap pairs can escape and short documents use exact/normalised dedup
  only. No zero-near-duplicate claim.
- Cross-split group violations: **0**. Test not used for tokenizer fitting or
  quality metrics.
- 1,260 sub-200-byte records (mostly short DGT/TLDR segments) rejected by the
  record contract.

## Tokenizer study

Train-only stratified sample **58,100,875 B** (all eligible train bytes, under
the 64 MiB cap); held validation **158,560 B**. Artifacts are private with
recorded SHA-256 and sizes; no production tokenizer is frozen.

| Candidate | Vocab | Bytes/token | Fertility p50/p95 | Lossless | 256 bytes | UNK | Gate |
|---|---:|---:|---|---|---|---:|---|
| BPE 8K | 8,192 | 3.453 | 2.59 / 3.68 | yes | yes | 0 | pass |
| BPE 16K | 16,384 | 3.927 | 2.42 / 3.30 | yes | yes | 0 | pass |
| BPE 32K | 32,768 | 4.287 | 2.30 / 3.01 | yes | yes | 0 | pass |
| Unigram 16K | 16,384 | 3.511 | 2.62 / 3.46 | yes | yes | 0 | pass |
| Unigram 32K | 32,768 | 3.740 | 2.55 / 3.30 | yes | yes | 0 | pass |

The Unigram byte-table mismatch is fixed **before fitting** with
`UnigramTrainer(initial_alphabet=ByteLevel.alphabet())`; all 256 single-byte
tokens are present and roundtrip is lossless. BPE 16K actual provisional train
tokens: **15,348,562** (the 16.69M in `coverage-gate.json` is the 3.5 B/token
estimate, not a tokenizer count). Peak study RSS **1.97 GB**.

Held validation cells cover `pl:social_science`, `pl:systems`,
`en:social_science`, `en:systems`; other domains have held reservoir bytes but
no validation document in this split draw, so no per-cell tokenizer claim is
made for them.

## Limitations

- One bounded acquisition window on one Mac M4; source availability can change.
- Europe PMC was unavailable; PLOS is the only life-science family.
- arXiv contributes only 6 admitted CC BY papers; math/physics are carried
  mainly by OpenStax and not by a broad article sample.
- The code-language cell is empty: CPython documentation is English prose, not
  source code. Programming is still represented as a domain.
- Near-duplicate recall is bounded and not exhaustive; no MinHash/LSH claim.
- Raw text, reservoir and tokenizer artifacts remain private and are not in
  the PR. No legal guarantee, model-quality claim or redistribution.

## Reproduction sketch

Set `T0051_PRIVATE` to a private scratch directory and run the acquisition in
bounded groups, then `--stage build` and `tokenizer_study.py` with the source
commit. The exact tested source is `7f7dc5e`; commands and timings are in
`execution.log`. The PPC input is the preserved T0046 private copy and is not
transferred.

## Handover

Sanitized manifests, coverage, integrity, tokenizer metrics, tests and the
exact source diff are in this attempt. The evidence PR and issue #171 carry the
handover. No merge or next task.
