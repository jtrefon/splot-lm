# T0053 attempt-001 — independent domain holdouts, provenance closure and reproducible handover

Task T0053 (IMP+VAL), issue #176, C0010. Instructions read from main
**4a7a7ac** with a clean checkout and zero open PRs. Tested implementation
**0bb6dee7d704fd9be95adad88d9a0646f2e732e7**. Overall: **passed** on the
reviewed holdout, provenance and handover gates. No model training, test
quality metric, tokenizer freeze, merge or next task.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| source_registry | passed | `source-registry.json`, `closure.json` |
| acquisition | passed | `acquisition.json`, `execution.log` |
| corpus_integrity | passed | `corpus-integrity.json`, `oracle.json` |
| coverage | passed | `coverage.json` |
| tokenizer_study | passed | `tokenizer-study.json`, `test-output.txt` |
| handover | passed | `handover.json`, `manifest.jsonl.gz`, `recipe.json` |

## Corrected reservoir

11,245 documents / **65,459,674 B** private UTF-8 `splot-doc-v1` JSONL.

| Split | Documents | Bytes | PL bytes | EN bytes |
|---|---:|---:|---:|---:|
| train | 7,514 | 53,440,711 | 30,777,723 | 22,662,988 |
| validation | 2,148 | 5,944,193 | 2,569,750 | 3,374,443 |
| test (sealed) | 1,583 | 6,074,770 | 2,594,905 | 3,479,865 |

Train PL share **57.59 %** (35–65 % band). Validation and test each exceed
100,000 B in PL and EN separately. The split is 81.6 / 9.1 / 9.3 % by bytes.
Twelve domains have independent validation groups; nine have at least two
validation groups. Ten domains appear in both validation and test; the test
draw lacks `general` and `history` groups, reported as a limitation rather
than fabricated.

## Transitive components and leakage control

- 7,167 selected components from a union-find over all family keys: WL
  author and author-qualified work, DGT document and parallel chunk, repository
  subtitle, TLDR command translation family, OpenStax PL/US physics translation
  alias, and cross-source author aliases.
- **Zero** components and **zero** content hashes cross a split.
- Dedup before assignment: 11,392 admitted; 1,289 rejected (1,260 sub-200-B
  records, 2 exact, 3 normalised, 24 near). Component-level selection retained
  11,245 documents and skipped 147 admitted documents (20.3 MB WL) to keep the
  PL train band; no padding or truncation.
- Seeded adversarial oracle: exact, whitespace/case, append-sentence,
  delete-one-sentence and 0.5 % replacement variants all detected at recall
  1.0. Deliberate 5–10 % edits fall below Jaccard 0.80 and are documented
  escapes, not a zero-near-duplicate claim. Independent full-Jaccard sample:
  zero missed pairs; known-pair oracle passed.

## Provenance closure

- Wolne Lektury: 4 author records and **243 book/edition records** fetched
  individually; zero author-death mismatches and zero translators. Underlying
  works PD under life+70; editorial annotations/footnotes excluded.
- OpenStax US: per-book CMS licence fields for Physics and Statistics both
  `CC BY 4.0`, not only the listing hash.
- DGT-TM: JRC reuse notice citing Commission Decision 2011/833/EU (the dynamic
  EUR-Lex page returned no body; the JRC notice is the archived evidence).
- PLOS policy, PPC provider rights, pinned CPython/TLDR licences and
  USGS/NASA/IES policy pages archived with SHA-256. Closure status passed with
  zero errors.
- T0051 evidence is preserved. The T0051 coverage JSON reported
  10,824/91/124 split documents while the PR summary reported 10,864/77/98;
  T0053 recomputes from the immutable T0051 reservoir and records the
  discrepancy rather than overwriting it.

## Tokenizer requalification

Train-only sample **53,440,711 B**; held validation **5,944,193 B**. Artifacts
are private with hashes; no production tokenizer is frozen.

| Candidate | Vocab | Bytes/token | Fertility p50/p95 | Lossless | 256 bytes | UNK | Gate |
|---|---:|---:|---|---|---|---:|---|
| BPE 8K | 8,192 | 3.121 | — | yes | yes | 0 | pass |
| BPE 16K | 16,384 | 3.489 | — | yes | yes | 0 | pass |
| BPE 32K | 32,768 | 3.839 | — | yes | yes | 0 | pass |
| Unigram 16K | 16,384 | 3.084 | — | yes | yes | 0 | pass |
| Unigram 32K | 32,768 | 3.297 | — | yes | yes | 0 | pass |

BPE-16K actual provisional train tokens **14,032,626** (gate ≥10M). Held
validation covers 14 language-domain cells. Peak study RSS **2.04 GB**.
Output-head and embedding costs are in `tokenizer-study.json`; no test metric
or freeze.

## Reproducible handover

- Canonical manifest: 11,245 records sorted by `doc_id`, 9,307,216 B plain,
  **1,397,530 B gzip**, SHA-256 `38e67a2e…46bbaa1`; `verify_manifest` passed
  against the reservoir. No document text is present.
- `recipe.json` records pinned source/evidence hashes, selection, split,
  dedup parameters, tokenizer configuration and expected counts.
- Adapter contract `validate_doc_v1` checks required `splot-doc-v1` fields,
  content hash, size and split. No private raw text or tokenizer transfer.

## Limitations

- The sealed test has 10 domains; `general` and `history` lack a test component
  in this draw. Validation covers all 12 domains.
- Nine of twelve domains have two validation groups; `history`, `literature`
  and `math` have one each because their independent components are large.
- The code-language cell is empty: CPython documentation is English prose.
- 147 admitted documents were skipped at component level to hold the PL band;
  this is selection, not deduplication or padding.
- Europe PMC remains unavailable from T0051; no retry or circumvention.
- One bounded acquisition/reconstruction window on one Mac M4; no model
  training or test quality metric.
- Near-duplicate recall is bounded sampled-shingle recall with exact
  verification; 5–10 % edits can escape the 0.80 threshold.

## Handover

Sanitized manifests, closure metadata, coverage, integrity, oracle, tokenizer
metrics, recipe and the exact source diff are in this attempt. The evidence PR
and issue #176 carry the handover. No merge or next task.
