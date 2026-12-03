# T0089 attempt-002 — clean checkpoint recovery, full validation and qualification

Task/attempt: T0089 / attempt-002. Issue: #268. Task commit `c3e7661b41f14cb4eec5fb49cff7489d6e8dd7fc`. Tested/code commit `9119dfe49ec5fe0b1de08e1d3209933ced36a149`. Branch `research/T0089-clean-recovery-002`. PR pending; no merge, default adoption or next task.

## Outcome

Passed. The preserved P/F/L 12M/24M and T0082 I0 6M/12M/24M checkpoints were recovered by hash, the 3,663-block held validation inventory was reconstructed independently from raw uint16 shards, all six P/F/L checkpoints were evaluated in master FP32 and W4-dequantized reference modes, the attempt-001 nats/byte panel was corrected to bits/byte, the D0038 transaction/envelope and dispatch tests passed, and the T0082 W4 panel was remeasured with corrected units. No new training, sealed test text, raw text, token arrays or weights were published.

## Preservation and sanitization

- 41 attempt-001 evidence files and 33 local artifacts hashed; the original source `f516aa7ba51eedea13e25823965133afc1982ff2` and PR head `4e674409f9e1d1d90645b339ef41075a0986b547` are recorded.
- Attempt-001 `prompts.json` contains reversible held prompt tokens and is **hashed only** (quarantined); it is not present in this branch or evidence.
- The clean branch starts from `c3e7661b41f14cb4eec5fb49cff7489d6e8dd7fc` and does not inherit PR #271 ancestry.
- No checkpoint, corpus page, raw text or token array is committed.

## Corpus and held inventory

| Quantity | Actual | Gate |
|---|---:|---:|
| Validation blocks / segments | 3,663 / 3,665 | — |
| Validation content labels / bytes | 1,159,621 / 3,918,929 | — |
| Train blocks / segments | 64,562 / 64,813 | — |
| Train content labels / bytes | 30,438,172 / 111,510,677 | — |
| Shared domains | 8 | ≥8 |
| PL natural-language train bytes | 0.4764 | 0.35–0.65 |
| Social tokens / bytes | 0.4346 / 0.4993 | ≤0.50 |
| PPC tokens | 0.1510 | ≤0.25 |

- Manifest SHA-256 `985fe0eb913bdbac9fb21bb20cc157c204070d941cc0deb66eb221a313c07268`; tokenizer `4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc`.
- 10,478 family keys, 6,576 components and 9,622 groups; **zero** cross-split family/component/group keys. Three DGT source-revision hashes repeat across splits because parallel segments share the TMX revision; family keys remain disjoint.
- Exact and normalized cross-split duplicates: **0**. 5-word simhash Hamming ≤3: **0**. The boilerplate-sensitive 13-word check flags 521 train documents with ≥10 shared shingles (428 DGT, 40 Wolne Lektury, 38 PLOS, 8 PPC, 5 USGS, 2 tldr); this is reported, not used as a near-duplicate gate.
- Sealed test metadata was read only from the separate non-text `test-metadata.jsonl`; `test-sealed.jsonl` was never opened. Document/family/component overlap with test metadata is zero.
- Rights metadata is item-level complete for 13,644 documents / 68,478 segments across 10 sources. DGT-TM evidence was independently re-fetched from JRC (`e3f97bf8…`, 175,128 B). The archived PPC provider page was verified (`f8ba3beb…`, 34,923 B), but 276/289 PPC documents still carry the legacy 72-byte placeholder evidence hash instead of the archived page hash; this is a provenance limitation, not a missing license assertion. Other source evidence bytes were not retained, so only their recorded item-level hashes are available.

## Unit correction and attempt-001 panel

Attempt-001 `content_bpb` was natural-log cross entropy per byte, not bits per byte. Corrected `bits/byte = nats/(bytes*ln(2))`. The 64-block panel was recomputed from stored sums and the old group bootstrap was reproduced exactly in nats/byte.

| Arm | Panel master nats/byte (old) | Corrected bits/byte | Corrected deployed bits/byte |
|---|---:|---:|---:|
| P 12M | 1.267169 | 1.828138 | 1.828628 |
| F 12M | 1.271506 | 1.834396 | 1.836681 |
| L 12M | 1.267169 | 1.828138 | 1.828628 |
| P 24M | 1.127396 | 1.626489 | 1.627998 |
| F 24M | 1.111547 | 1.603623 | 1.604572 |
| L 24M | 1.127714 | 1.626948 | 1.629790 |

The old panel therefore understated the absolute bits/byte values (old nats/byte = bits/byte × ln(2)); rank and relative differences are unchanged.

## Full held validation (3,663 blocks, 3,918,929 bytes)

| Checkpoint | Master bits/byte | Master nats/byte | W4 deployed bits/byte | W4 deployed nats/byte |
|---|---:|---:|---:|---:|
| P 12M | 1.593303 | 1.104393 | 1.594098 | 1.104945 |
| F 12M | 1.605065 | 1.112546 | 1.606245 | 1.113364 |
| L 12M | 1.593303 | 1.104393 | 1.594098 | 1.104945 |
| P 24M | 1.379924 | 0.956490 | 1.381887 | 0.957851 |
| F 24M | 1.376435 | 0.954072 | 1.377649 | 0.954913 |
| L 24M | 1.379186 | 0.955979 | 1.380999 | 0.957235 |

Panel and full results are separate; the panel is not substituted for full validation. L 12M is bitwise identical to P 12M (same model digest).

Paired fixed-seed group-component bootstrap, pooled bytes, 10,000 draws:

| Contrast | Mode | Mean bits/byte | 95% CI bits/byte | Fraction > 0 |
|---|---|---:|---:|---:|
| F − P 12M | deployed | 0.012279 | [0.008625, 0.018299] | 1.0000 |
| L − P 12M | deployed | 0.000000 | [0.000000, 0.000000] | 0.0000 |
| F − P 24M | deployed | -0.004277 | [-0.011389, 0.001106] | 0.0798 |
| L − P 24M | deployed | -0.000907 | [-0.001955, 0.000311] | 0.0629 |

F has the lowest 24M point estimate, but its interval crosses zero. F is clearly worse at 12M (+0.012279 bits/byte, CI entirely positive). L is essentially flat. Single seed, descriptive only; no adoption.

Deployed−master degradation (24M) is small and positive for all arms: P +0.001896, F +0.001169, L +0.001785 bits/byte. EOS bits/token at 24M deployed: P 3.5615, F 3.9740, L 2.7372. Offset-2 content bits/byte at 24M deployed: P 2.1915/2.1668, F 2.1797/2.1494, L 2.1893/2.1636 (depth 1/depth 2).

## Checkpoint identity and W4 codec

- Six P/F/L 12M/24M file hashes match the original local inventory; three T0082 6M/12M/24M hashes match the published inventory.
- Native A2/config/manifest/plan/order identity and the common initial digest `72289e88481b24f8a82800137f29e0d8bb99dbd3dc16e34aa6f36dbe72afbed2` match.
- Optimizer partition: 157 Muon + 41 AdamW tensors, 36,763,620 parameters, all 198 model tensors covered, state finite.
- W4 codec: 96 selected routed-expert tensors, 18,874,368 selected parameters; packed artifact **10,627,991 B** vs selected FP32 master **75,497,472 B** and whole-model FP32 **147,054,480 B**. This is an artifact/weight payload, not resident VRAM; no native INT4 kernel or VRAM reduction is claimed. Packed/dequantized reference restores the master bitwise on every checkpoint.

## D0038 and dispatch (T0082 I0 6M/12M/24M)

All 48 correctness cases (8 authored synthetic PL/EN families × 2 contexts × 3 checkpoints) passed. Same-partition transaction equivalence at unchanged atol/rtol (1e-4/1e-5) had maximum cache/logit errors ≤9.54e-06. The prospective cross-partition D0038 envelope passed against the independent same-partition separate control. Forced rejection, EOS, budget 0–3, document-boundary and 32-token future tests passed. Top-k `selected` exactly matched `probabilities.topk` order; ordered top-1 and probability top-1 matched; no route dead experts.

| Checkpoint | B1 reduction 128 / 512 | D2 joint 128 / 512 | D2 separate 128 / 512 |
|---|---:|---:|---:|
| 6M | 0.1500 / 0.0900 | -0.0494 / -0.1410 | -0.3639 / -0.4846 |
| 12M | 0.1481 / 0.1489 | -0.0581 / -0.0973 | -0.3679 / -0.3941 |
| 24M | 0.1484 / 0.1503 | -0.0120 / -0.0875 | -0.3333 / -0.3732 |

B1 selected dispatch is useful at scoped decode; D2 remains slower on this synthetic set and is retained as a negative timing result. Timings are descriptive, not a general rejection.

## T0082 W4 panel (160 blocks)

| Checkpoint | Master bits/byte | W4 deployed bits/byte | Packed bytes |
|---|---:|---:|---:|
| 6M | 2.432237 | 2.433740 | 10627991 |
| 12M | 1.915923 | 1.915872 | 10627991 |
| 24M | 1.763116 | 1.765089 | 10627991 |

This is the 160-block T0082 diagnostic panel, not the full T0082 validation split.

## Resource accounting

| Arm | Final segments | Full-arm wall lower bound | run.json last segment | Training peak owned GPU | Training peak RSS |
|---|---:|---:|---:|---:|---:|
| P | 2 (plus 2 discarded initial-P segments) | 4889.1 s | 1281.4 s | 7304380416 B | 3237556224 B |
| F | 2 | 4960.1 s | 1350.4 s | 7501512704 B | 3238830080 B |
| L | 2 | 4717.1 s | 1114.7 s | 7411335168 B | 3226206208 B |

The 3,600 s supervisor deadlines were operational watchdogs, not scientific cutoffs. Full-arm walls are lower bounds because resume overhead was not recorded. The initial P local directory was deleted after a milestone mapping bug; its two supervisor segments are retained as discarded/inferred. Training peaks are separate from the new evaluation peaks. Full validation used 1,413.4 s supervised, peak owned GPU 1,170,210,816 B and peak RSS 3,222,679,552 B.

## Tests and evidence

- Targeted: 6 unit tests, 1 synthetic stream test, 2 analysis/resource tests; all passed.
- Full CPU CI at the exact evidence head is reported in the PR/issue handover.
- Evidence is flat REP in `experiments/results/T0089/attempt-002/`; per-block rows and raw timing runs remain local-only with published hashes.

## Limitations

1. Single seed; all quality comparisons are descriptive, with no frozen adoption threshold and no three-seed confirmation.
2. Full inventory is technically admitted and rights metadata is item-level complete, but byte-level evidence was re-verified only for DGT-TM and the archived PPC provider page; 276/289 PPC documents retain the legacy placeholder evidence hash and other sources' original evidence bytes were not retained.
3. The 13-word boilerplate overlap (521 train docs with ≥10 shared shingles) is reported separately; exact, normalized and 5-word simhash cross-split checks are clean.
4. Three DGT source-revision item hashes repeat across splits because parallel segments share the TMX revision; family/component/group keys are disjoint.
5. T0082 W4 is a 160-block panel diagnostic, not full T0082 validation.
6. W4 is a packed/dequantized reference only; no native INT4 kernel, throughput or resident-VRAM reduction is claimed.
7. Initial P was deleted locally; full-arm wall is a lower bound and resume overhead is missing. Evaluation peak is not training peak.
8. D0038/dispatch timing is descriptive; D2 is slower and remains a negative result.
9. The broader 110M corpus target remains open; no new-source acquisition was required for this checkpoint-evaluation recovery.
10. The attempt-001 public branch contamination cannot be erased from existing Git objects; this branch does not inherit it.

## Next action

Maintainer/coordinator review of the single clean PR and exact-head CI. No merge, default adoption or automatic next task.
