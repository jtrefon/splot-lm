# T0087 attempt-003 — actual 161M reservoir admission closure

Task/attempt: T0087 / attempt-003. Issue: #264. Task commit
`f3696d8bffcf294472e78112d3f628058a6cc0e0`. Tested/code commit `c2794192beab032062144ab780021160d39b85a5`. PR: https://github.com/jtrefon/splot-lm/pull/280.
No merge, new model training or default adoption.

## Outcome

Independently admitted the existing attempt-002 reservoir after correcting the
vacuous lineage oracle, per-item rights evidence, global family isolation and
split-specific gates. The new immutable BPE16k v4 candidate has
**141,370,867** train content targets /
**472,080,753** bytes, **294,265**
packed segments mapped to **18,528**
original documents. No new corpus text was acquired and no training was run.

## Admission results

| Quantity | Actual | Gate |
|---|---:|---:|
| Unique train content targets | **141,370,867** | ≥110,000,000 |
| Mapped original documents | 18,528 | positive |
| Packed segments | 294,265 | positive |
| Full original documents | 18,357 | positive |
| Partial original documents | 171 | reported |
| PL natural-language train bytes | 0.3762 | 0.35–0.65 |
| PPC train token share | 0.0668 | ≤0.25 |
| Social train token share | 0.1227 | ≤0.50 |
| Social train byte share | 0.1583 | ≤0.50 |
| Held PL natural bytes | 2,677,259 | ≥100,000 |
| Held EN natural bytes | 10,568,728 | ≥100,000 |
| Shared train/validation domains | 8 | ≥8 |

Manifest `7f7631073d65cc07cedf287e3d3c318de867c96ab237010aea3626f40c5bfa02`; registry `cee757c9950a4cd06cefa168f61c7b1a781e5907f4606713f4e2e146f14c392a`; token table
`c1b51bd422d6c85f3fb3434f0aba8e9747731a45dad438d11737cde654318047`; production BPE16k `4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc`.

## Rights and family closure

| Source | Verified items | Quarantined items |
|---|---:|---:|
| arxiv-cc | 4 | 0 |
| dgt-tm | 6,874 | 0 |
| ies-wwc | 2 | 0 |
| openstax-pl | 0 | 20 |
| openstax-us | 0 | 80 |
| plos | 772 | 50 |
| pmc-oa-cc-by | 3,556 | 0 |
| ppc | 580 | 0 |
| tldr | 6,118 | 74 |
| usgs | 7 | 2 |
| wolne-lektury | 646 | 219 |

Per-item rights verified: PMC OA metadata/license/DOI, PLOS JATS+Crossref
license, Wolne Lektury edition/author/public-domain metadata, tldr pinned
archive pages, DGT/PPC provider terms, arXiv item pages. Unverified items are
excluded; no placeholder hash is admitted.

| Archive | Bytes | SHA-256 | Matches recorded hash |
|---|---:|---|---|
| dgt-tm | 11,920,738 | `d3cf9c192d290a47…` | yes |
| dgt-tm | 101,009,349 | `7e10d3c1d08d61eb…` | yes |
| dgt-tm | 104,920,502 | `ca268d177edee6e7…` | yes |
| ppc | 1,500,327,515 | `578892db577bd6f2…` | yes |

The global union-find uses original family keys, exact content hashes, canonical
DOI/PMCID aliases and repository work/author/edition identities from every
T0082/T0087 record, T0082 excluded candidates and sealed test metadata only.
It found 11 test-bridge
and 12
train/validation-bridge components; 480
records were quarantined. Of the 1,583
sealed test content hashes, 9
matched non-admitted T0082 candidates and none matched an admitted acquisition
document. Normalized/near fingerprinting against sealed text is not possible
without opening it; family-connected components are quarantined whole and that
residual historical seal limitation is recorded. Test text was never opened.

Every packed segment was reconstructed from raw uint16 shards and matched to
its original document, record, segment index and source/split. No orphan,
missing or duplicate mapping was found. Document and segment exact,
normalized and near duplicate removal was independently rechecked.

## Prospective schedule

A fixed, deterministic 100M-token group schedule was frozen at
`aac70ecd5e7d7e59bbdb9ac43abbf4be101684dbe60acd1ac4c23c68c04e4e02` (9415 groups, 100,000,000
targets). It is a plan only; no training or model update was performed.

## Reproducibility and limits

All processing is CPU-only and disk-backed; raw text, token arrays, private
rights bytes and weights remain local-only. The 161M reservoir remains
life-science/PMC heavy and is not a balanced general-purpose web corpus; the
attempt-003 candidate is an admission correction, not a new acquisition.
Historical attempt-002 artifacts are unchanged.

## Evidence files

`result.json`, `corpus-summary.json`, `oracle.json`, `lineage.json`,
`family.json`, `rights.json`, `plan.json`, `acquisition-summary.json`,
`preservation.json`, `external-artifacts.json`, `environment.json`,
`resource.json`, `metrics.jsonl`, `code-manifest.json`, `source-diff.patch`,
`privacy-check.json`, `tests.txt`, `execution.log`.
