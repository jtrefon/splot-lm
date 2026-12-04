# T0087 attempt-005 — executable schedule and anchored CUDA qualification

## Outcome

The 100M executable schedule, item-level rights audit, targeted Polish STEM
growth and native trainer path are complete and verified.  The unchanged D0057
practical gate is **not met** on the restored RTX 4090: anchored D2 measured
4.94%
median reduction at required contexts 128/512 against the +10% gate, with a
worst cell of -6.92%.
Shallow D2 measured -9.01%.
No adoption claim is made.

## A. CUDA exactness and cost

- Real RTX 4090, driver 580.196.07, torch CUDA available; D0038 controls on
  pinned I0 6M/12M/24M pass with zero correctness, route, B1 or D0038 gate
  failures.
- Benchmark: 8 bilingual prompt families, contexts 128/512/2048/4096, 32
  generated tokens, 3 warmed alternating repeats, 1,728 measured runs, zero
  correctness failures and zero skipped cells.
- Anchored D2 median reductions by context: 128 6.86%,
  512 3.67%,
  2048 4.62%,
  4096 0.60%.
- D0038 joint/separate timing also remains slower than the D0 reference at
  both 128 and 512; the negative cost is reported without substitution.
- Peak CUDA allocated/reserved: 2,025,380,864 /
  3,089,104,896 bytes.

## B. Executable schedule

- Frozen candidate manifest `e6cd87a55c911678743074c5ae7a8a5d39e95da1f3af0e001a5435acd56af18c` with
  207,471,942 qualified train
  targets and 5,828,917
  validation targets; no test block was read.
- New plan `ed1067f10f5bfdc75fe5a141b74ef4ec6e247e5caf96dfb90e4487b0bca35b31` and ordered block hash
  `d2c3da0cf0c46247f85297717cd69b4534457ecef6e284809426d26d4023e169`; the attempt-004 `/004` plan is
  unchanged.
- Plan verifier passes all 26 checks;
  language/domain marginals are exact, both 25M/50M prefixes are within 1pp,
  and the selected OpenAGH share is
  5,469,436 tokens.
- Executable 100M summary: 100,000,000 content
  targets, 100,008,817 NTP labels,
  99,808,664 A2 labels,
  200,043 blocks, 6,252
  updates at batch_blocks=8 / accum_steps=4; cursor hashes are
  `8d73d571c0d7d318a9eccac2dd8b16f95e28a1083dc3b2d74ea47384c16c2c03` (0M),
  `1a99ef4c8c7d01be012b413eb57e1148db19851f6cdb77b9e050f2ad129eb4bc` (25M),
  `1ff68d257dd0dbfdb0c06d744411de891e391c7338d519eaf33bd388cb957474` (50M) and
  `685fb97f43648fe67d705caadecc84b42ee4e5557645f98022e82270a4061560` (100M).
- Independent raw-shard oracle: 200,141
  full segments, 12 partial
  segments, 8,817 EOS segments, masks
  `a99b1390ead790cce8eb95ef4fd7ad38636439fd4c453cbdc7bd5df96599a798`, no failures.

## C. Rights, family and growth

- 29,313 item rights evaluated; Gutenberg
  155 verified /
  51 quarantined,
  NKJP 3889, DGT 11366,
  tech 1639, OpenStax
  80, OpenAGH
  83.
- The official EU reuse decision is nonempty at
  48,730 bytes / `2d5bc877b9a5aad948af21c680aca1d3409f41df5dd0dcc57ef9b1b225f60982` from the Publications
  Office Cellar XHTML manifestation; EUR-Lex had returned an empty 202
  challenge, which is recorded rather than hidden.
- 83 OpenAGH CC BY-SA 4.0 Polish STEM handbooks were acquired
  (21,659,680 acquired tokens); 53 survive near-duplicate
  lineage and contribute 8,753,782
  packed tokens, with 5,469,436 selected.  The
  share-alike and attribution terms are retained in the source metadata.
- 25 extra Gutenberg items were fetched but none survived duplicate lineage;
  no net Gutenberg increment is claimed.  The previously accepted corpus was
  re-audited and 51 Gutenberg items are quarantined for unresolved author
  death, translator or edition applicability.  OpenStax-PL remains excluded
  as NC-SA.
- Family isolation is unchanged from attempt-004: 21,708 components, 480
  historical quarantine documents, 23 sealed/historical cross-split bridges,
  and zero new packed cross-split components.

## D. Native trainer and frozen study

- Native I0 A2 synthetic accumulation on the pinned 6M checkpoint under CUDA
  passes exact fresh-resume equivalence (model, history tail and cursor).
- The prospective matched I0-A2 / dense-A0 100M study is frozen with the same
  ordered schedule, seed, batch and accumulation; `launch_authorized` remains
  false and no real corpus update occurred.
- No model-quality, scaling or adoption claim is made.

## Verification and boundaries

- Targeted tests: 8/8 files pass.  Full CPU CI and REP structure validation are
  recorded in `tests.txt`.
- No system/driver changes, no package installation, no paid resources, no
  sealed test read or scoring.
- The negative CUDA cost result is the primary scientific finding of this
  attempt; the schedule and data work are ready for separate coordinator
  review but not for launch.
