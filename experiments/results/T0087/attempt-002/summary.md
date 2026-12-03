# T0087 attempt-002 — actual open corpus acquisition and independent admission

Task/attempt: T0087 / attempt-002. Issue: #264. Task commit `352f73350ff92aea60a2a86c6197dc2b0d5cc70c`. Tested/code commit `f848b148b26251d9f2d714fcfb2fa820f26fba3c`. Branch `research/T0087-acquisition-attempt-002`. PR pending; no merge, new training or default adoption.

## Outcome

Completed the data-construction mission: actual new acquisition and extraction from PMC Open Access (per-item CC BY/CC0), PLOS ONE (CC BY), and Polish public-domain Wolne Lektury, plus independently corrected reuse of the local T0082 train/validation records. The frozen BPE16k v4 corpus has **161,028,345** packed train content targets, **537,289,759** UTF-8 content bytes, PL share **0.3716**, social share **0.1628**, PPC share **0.0792**, 10 shared train/validation domains, and held PL/EN bytes **4,144,738/11,231,480**. All target and share gates passed; no test text was opened.

## Actual acquisition

| Source | Documents | Words | Content bytes |
|---|---:|---:|---:|
| PMC OA CC BY (new) | 3,556 | 35,000,567 | 239,196,583 |
| PLOS ONE CC BY (new) | 773 | 8,006,172 | 52,639,758 |
| Wolne Lektury PD (new) | 647 | 17,413,687 | 122,201,822 |
| Local T0082 reuse (corrected) | 14,028 | 22,653,678 | 154,278,492 |

New-source documents are **4,976**; reuse is **14,028**; the packed stream has **334,029** admitted segments after exact/normalized/near and family quarantine.

## Packed inventory and gates

| Quantity | Actual | Gate |
|---|---:|---:|
| Train content targets | **161,028,345** | ≥110,000,000 |
| Unique train targets (oracle) | **161,028,345** | ≥110,000,000 |
| Train content bytes | 537,289,759 | — |
| Validation content targets / bytes | 4,680,302 / 15,376,218 | — |
| Shared train/validation domains | 10 | ≥8 |
| PL natural-language train bytes | 0.3716 | 0.35–0.65 |
| Social train bytes | 0.1628 | ≤0.50 |
| PPC train tokens | 0.0792 | ≤0.25 |
| Held PL / EN bytes | 4,144,738 / 11,231,480 | ≥100,000 each |

Train languages: PL **57,472,951** / EN **108,235,696** content targets. Domains present: education, engineering, general, geography, history, life_science, literature, math, physical_science, social_science, systems.

### Source shares (train content tokens)

| Source | Tokens | Share |
|---|---:|---:|
| PMC OA | 75,686,996 | 0.4700 |
| Wolne Lektury | 43,321,919 | 0.2690 |
| PLOS | 14,520,211 | 0.0902 |
| OpenStax US | 13,165,490 | 0.0818 |
| PPC | 9,467,854 | 0.0588 |
| DGT-TM | 6,335,951 | 0.0393 |
| Other | remaining | — |

PMC is the largest upstream at 0.4700; it is below half, spans many journals/articles, and is balanced by Polish literature, PLOS, OpenStax, PPC and DGT. No single work dominates.

## Rights, duplicates and family isolation

- PPC archived provider page `f8ba3beb…` / 34,923 B verified; the 276/289 legacy placeholder hashes are replaced in this materialization.
- DGT JRC conditions page `e3f97bf8…` / 175,128 B verified; original TMX source-revision/parallel family keys preserved.
- New PMC items require per-item `license_code` CC BY or CC0; PLOS requires a CC BY 4.0 JATS license element; Wolne Lektury uses only author-death ≤1955 works with no translator and the platform editorial footer removed.
- tldr, PLOS, IES and USGS evidence bytes were reacquired. OpenStax, arXiv and Wolne Lektury item-page re-fetches were unavailable; their prior item-level hashes are retained and explicitly marked not re-verified. This is a documented rights-evidence limitation, not inferred clearance.
- Document exact/normalized/near duplicates dropped: 10 exact + 15 near. Cross-split transitive components quarantined: 22 documents.
- Segment exact/normalized/near duplicates removed: 1133 duplicate + 262 normalized segments.
- Independent oracle: **0** duplicate segments and **0** cross-split family components among admitted documents.

## Independent oracle

The oracle reconstructs every packed block from raw uint16 shards, derives labels/masks/UTF-8 target bytes without the producer, checks manifest counts and segment uniqueness, and recomputes the exact/normalized/near and transitive family graph from source documents. Manifest block/shard/label/byte consistency: **passed**; unique target count **161,028,345**; all share/domain/held gates passed.

## Resource envelope

- Acquisition documents: 19,004 unique; 83,074,104 words; 568,316,655 text bytes.
- Local stream: manifest `83da2a7ec297ac1f8afc464293a8395efae68d6d27988393572d5f8f6c0b80a5`, registry `9a49621e5fc553d75ae83707e95755d93064e60e33e30bf51bbba2bc0a79dd2f`, token table `c1b51bd422d6c85f3fb3434f0aba8e9747731a45dad438d11737cde654318047`.
- Disk-backed staging/packing used a bounded SQLite work set; no full text corpus in RAM; raw text and evidence bytes remain local-only.
- Host memory 32,894,619,648 B; no GPU used; final disk free ≈76 GiB after materialization.
- All raw/packed/held artifacts and prior attempts are immutable; no new model training.

## Tests

Targeted acquisition/extraction tests (5) and packing/family adversarial tests (3) passed; compile passed. Full CPU CI at the exact evidence head is reported in the PR/issue handover.

## Limitations

1. OpenStax, arXiv and Wolne Lektury item-evidence re-fetches failed in this run; prior item-level hashes are retained and marked unverified.
2. PMC is the largest source at 0.4700; life-science is the largest domain. Multiple additional sources and domains are present, but this is not a balanced general-purpose web corpus.
3. The target is exceeded by a large margin; this delivery does not train a model or claim quality.
4. No sealed test text, token arrays, weights or raw corpus were published.
5. The 100M matched frontier and conditional-memory work remain separate reviewed launches.

## Next action

Maintainer/coordinator review of the single clean PR and exact-head CI. No merge, new training, default adoption or automatic next task.
