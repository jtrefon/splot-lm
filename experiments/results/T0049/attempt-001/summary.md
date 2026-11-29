# T0049 attempt-001 — bilingual 12-domain reservoir and tokenizer study

Task T0049 (IMP+VAL), issue #166, C0008. Main `364e902` with clean checkout and
zero open PRs at start. Tested implementation
**4ad09bad864509b193bebda04a962021d65dec5d**. Overall: **blocked** on the
coverage gate (actual shortfalls reported, not padded).

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| source_registry | passed | `source-registry.json` |
| acquisition | passed | `acquisition.json` |
| corpus_integrity | passed | `corpus-integrity.json` |
| coverage | **blocked** | `coverage.json` |
| tokenizer_study | passed | `tokenizer-study.json`, `test-output.txt` |
| handover | passed | `summary.md`, `source-diff.patch`, `privacy-check.json` |

## Reservoir

21,843 documents / **219,758,285 B** private UTF-8 `splot-doc-v1` JSONL.

| Split | Docs | Bytes |
|---|---:|---:|
| train | 21,425 | 216,203,208 |
| validation | 216 | 2,252,082 |
| test | 202 | 1,302,995 |

Exact content and normalized dedup applied; bounded 13-gram sample (200 train
docs) shows 0.093 % overlap with held splits. MinHash/LSH was not completed, so
no zero-near-duplicate claim is made.

### Sources used (5 families)

| Source | Docs | Bytes | Licence |
|---|---:|---:|---|
| Common Corpus (row-filtered) | 12,769 | 188,753,592 | CC0/CC BY/PD/MIT/Apache/BSD |
| PPC term (exact T0046 copy) | 24 | 6,052,538 | public domain |
| TLDR | 8,442 | 4,679,594 | CC BY 4.0 |
| CPython docs v3.13.7 | 508 | 11,595,197 | PSF |
| Europe PMC | 100 | 8,677,364 | CC BY/CC0 |

### Coverage matrix

8 of 12 domains: general, literature, history, social_science, programming,
systems, engineering, life_science. Missing: **math, physical_science,
geography, education**.

Language bytes: EN 178.40 MB, code 33.86 MB, PL **7.50 MB (3.4 % of natural
language bytes)** — below the required 35–65 % PL band.

Blocked without substitution: Gutenberg (HTTP 503), Standard Ebooks (HTML
interstitial), OpenStax Poland (no direct text export), arXiv (no CC BY tag in
sampled metadata), Wolne Lektury (RDF metadata/fragments).

## Tokenizer study

32 MiB frozen stratified train-only sample; 2.25 MB held validation; stable
specials 0–7.

| Candidate | Vocab | Bytes/token | Fertility p50/p95 | Roundtrip | Byte alphabet | Gate |
|---|---:|---:|---|---:|---|---|
| BPE 8K | 8,192 | 3.196 | 2.75 / 5.47 | lossless | complete | pass |
| BPE 16K | 16,384 | 3.488 | 2.54 / 5.02 | lossless | complete | pass |
| BPE 32K | 32,768 | 3.759 | 2.38 / 4.66 | lossless | complete | pass |
| Unigram 16K | 16,384 | 3.301 | 2.71 / 5.15 | lossless | **incomplete** | blocked |
| Unigram 32K | 32,768 | 3.500 | 2.61 / 4.63 | lossless | **incomplete** | blocked |

Unigram byte fallback could not produce the complete 256-byte table required by
the stream contract; BPE remains the only qualified family. Provisional
reservoir train tokens (BPE 16K): **62,467,861**. Artifacts are private with
recorded hashes; no production tokenizer is frozen.

## Limitations

- PL coverage is 3.4 %, far below the 35–65 % band; EN/code dominate.
- Four domains have no admissible text in this window.
- Five intended sources were blocked; no substitute or synthetic padding used.
- Near-duplicate detection is exact-only plus a bounded n-gram sample.
- One acquisition window and one machine; no model training or test metric.
- Raw text, tokenizer artifacts and the reservoir remain private.

## Handover

Sanitized manifests, coverage, integrity, tokenizer metrics and tests. PR and
issue #166 carry the handover. No merge or next task.
