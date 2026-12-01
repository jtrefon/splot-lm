# Research roadmap / Plan badań

Snapshot 2026-11-30. Evidence and live issues, not elapsed time or a percentage, determine progress. [Current state](PROJECT_STATE.md) · [Evidence index](experiments/results/INDEX.md) · [Open research](research/BACKLOG.md).

| Workstream | Status | Next acceptance gate |
|---|---|---|
| Foundation and architecture contract | Established | Maintain literature, exact inventory and decisions |
| Dense/recurrent/hybrid/sparse/MTP reference | Implemented, CPU correctness validated | Matched architecture ablations on trained weights |
| Native FP8 and Muon | Validated on Nano / RTX 4090 in synthetic and contiguous-context tests | Real-data stability, repeated measurements and tuned matched controls |
| Data and reproducible training harness | Real pilot corpus materialized; verified ingestion implemented | Matched pilot accepted; expanded corpus private feasibility; T0042 real read-only adapter qualified; territorial/edition rights pending |
| Recurrent weight reuse | Independent qualification accepted, opt-in | Repeat synthetic phase measurements independently |
| Native MTP inference | Exact D1/D2 reference, accepted D0 and trace v2 (#91) | Trained-checkpoint acceptance and latency |
| Expert locality and execution | Sparse reference and locality design | Trace actual routing, test cache policies; only then grouped execution/offload |
| Kernel and memory efficiency | FP32 chunk64 opt-in, qualified complete synthetic updates | Matched FP32 pilot accepted; T0043 matched exploratory QAT accepted; mechanism/locality next; scan default |
| Scaling | Nano first; Mini inventory validated | Larger token budgets and Mini only after quality/resource gates |
| Publication | Open repository and versioned evidence | Matched ablations, independent replication, prior-art review, licensing and release decisions |

## Scientific objective
[Foundational charter](research/CHARTER.md) · [Evaluation framework](research/evaluation/README.md). First milestone: credible matched comparison demonstrating equivalent/superior held-out language-model quality at lower cost (or superior quality at equivalent cost), with capability guardrails. Nano is a mechanism-discovery instrument, not a production model.

## Immediate sequence — D0037, 2026-12-01

1. Mac: [T0067/#211](experiments/tasks/T0067-bounded-data-pipeline.md), low-resource CPU training data pipeline and correct offset-specific byte accounting. Actual MPS deferred until live safety gates and separate owner authorization.
2. Linux: [T0068/#212](experiments/tasks/T0068-native-fast-decode.md), device-resident greedy and joint recurrent readouts/cache, fair optimized D0 comparison on trained A2 checkpoint. No new training or repeated dense benchmark.
3. Optimize remaining measured architectural bottlenecks, expert execution and residency, precision and corpus scaling when necessary. No default graph/MTP adoption or large training yet.

Vision/audio, adaptive token depth, native FP4 on unsupported hardware, external n-gram tables and large offloaded models remain deferred. No promised dates, production performance or novelty claims.

## Proposed v0.3 decision gate — review requested
[Architecture review EN](research/architecture-review/2026-11-28-en.md) / [PL](research/architecture-review/2026-11-28-pl.md), [#85](https://github.com/jtrefon/splot-lm/issues/85). Preserve accepted v0.2 T0017/T0018 evidence unchanged. Before larger training, review conditional n-gram memory #86, heterogeneous exact residency #6, recurrent topology/granularity #87, MTP and profiling. These are proposals to elevate previously deferred memory/offload research, not implemented or adopted features. No new hardware run or model release authorized.

RCP v1.1 [longitudinal history](research/history/README.md): record decisions, negative evidence and documentation impact each cycle; #134 initial migration/validation.

C0008 owner-approved [bilingual pretraining blueprint](research/data/bilingual-pretraining-blueprint.md) supersedes the 5–10M primary target: reservoir 500M–1B unique tokens (initial 10–50M bounded acquisition); progressive 10M qualification, 100M first substantial paired pretraining, 500M then 1B conditional on measured quality-cost. No change to architecture, tokenizer freeze, training scale or public release until respective reviewed gates. T0049 and T0050 are independent first implementation assignments.

## C0009 review — 2026-11-29
T0049 acquired 62.47M provisional train tokens, but the reservoir and derived tokenizers are quarantined: ambiguous licenses, mutable upstream pins, inadequate grouping/near-dedup, 8/12 domains and ~4.04% Polish natural-language bytes. T0050 independently built a 5.19M-content-token three-domain v2 qualification mixture and ran a single matched CUDA pair (1,996,938 labels each; BPB SPLOT/dense 1.859479/2.049411; 6719/35488 labels/s training-only). Descriptive only; no quality-cost win, production corpus/tokenizer or architecture adoption. Stream boundedness, document contract and checkpoint identity remain partial. T0051/#171 and T0052/#172 next; no 10M launch.

## C0010 review — 2026-11-30
T0051 recovered a provisional 12-domain/12-family reservoir (58.43 MB, 49.48% Polish natural-language bytes overall, 15.35M BPE16k train tokens); five tokenizer technical gates passed. Admission remains partial: validation covers only two domains, held totals conflate validation/test, transitive family grouping and item/edition/territory evidence require closure. T0052 hardened the historical v3 stream, exact resume and 10M synthetic fixture; matched grouped sparse dispatch was numerically exact but only 0.88% lower update time, failing the 20% gate; default off. No production tokenizer, new architecture adoption, real 10M launch or quality-cost claim. T0053/#176 and T0054/#177 next.

## C0011 review — 2026-11-30
T0053 produced 65.46 MB and 14.03M provisional BPE16k training tokens, 57.59% Polish train natural-language bytes, 12 validation domains and separate multilingual validation/test totals. Only 11 train domains (education held-only); within-source component holdout, rights/manifest reproduction and language-domain gaps remain. All five tokenizer technical checks passed. T0054 qualified v4 on synthetic variable vocabulary and corrected historical subset; actual T0053 producer contract requires adapter repair. GDN exact candidate only 1.53% lower update time, below 20% gate; retain reference. T0055/#181 same-byte tokenizer learning; T0056/#182 independent reconstruction, real bridge and conditional provisional paired 10M qualification under explicit named authorization. No production freeze, architecture adoption, 100M or frontier claim.

## C0012 review — 2026-11-30
T0055 completed five matched-byte MPS learning arms (126,406 train bytes, seed42); final BPB Unigram32k 3.2167, BPE32k 3.2503 (fastest), Unigram16k 3.2741, BPE16k 3.3787, BPE8k 3.5380. T0056 reproduced 11,237 exact documents and 13.73M provisional BPE16k train tokens, then completed first 10M matched pretraining: 10,006,190 unique content targets and 10,027,359 labels per arm; SPLOT/dense BPB 1.603152/1.736223, synchronized update times 1419.630/266.448s. One seed, ideal MAC parity but 5.33x update cost; no quality-cost advantage. Math regression, limited routing probes/temporal instrumentation, evidence archive verification and validation-exclusive timing limitations recorded. T0057/#186 targeted expansion toward 100M reservoir; T0058/#187 replication and causal diagnostics. No 100M training, production tokenizer freeze, architecture adoption or test metric.

## C0013 review — 2026-11-30
T0057 reached 105.435M provisional BPE16k training tokens (443.82 MB; 63.72% Polish natural-language bytes; 12 train domains), but 74.97% social-science tokens, incomplete near dedup and rights/reproduction gates mean no training admission. T0058 exact checkpoint replay and expert-ID interventions on 160 held blocks/101 groups/7 domains produced a 10M BPB penalty of +0.172652 vs baseline; physical loads are permuted, so not exact matched-load controls or proof of semantic specialization. Strict replication blocked by 260 unresolved records and 9.777M eligible-reported tokens. T0059/#191 reservoir closure and conditional larger matched-byte tokenizer study; T0060/#192 separate 9M experiment with eligible-only tokenizer refit and corrected controls, not strict T0056 replication. No 100M training, production freeze, architecture adoption or test metric.

## C0014 review — 2026-12-01
T0059 scoped corpus closure selected 33.97M provisional BPE16k tokens (134.58 MB; social/PPC byte caps only), 9 shared train-validation domains, partial item-rights/near-dedup/streaming qualification. Comparative learning blocked; BPE16k diagnostic only, BPE32k partial and serious macOS jetsam incident. No Mac model training until separate reviewed safety authorization. T0060 separate 9M cohort, three fresh matched seeds42/43/44, mean SPLOT/dense BPB 1.526284/1.661346 (8.13% lower), mean update-time ratio5.305x, full wall reconstructed. Positive load-preserving reassignment penalties across seeds, no stable semantic identities or quality-cost superiority. T0061/#196 CPU-only safety/corpus closure; T0062/#197 actual measured quality-cost diagnostic with explicitly counted repeated dense exposure. No 100M training, production freeze, architecture adoption or test metric.

## C0015 review — 2026-12-01
T0062: exact FP32 chunk64 GDN CUDA graph prototype, 128 matched real-data updates, bitwise model/optimizer states and identical panel BPB. Mixed median update time 0.6276→0.4218 s (32.8% reduction; 1.488× throughput); fixed B8/T512 42.3%, B2/T2048 41.0% reduction. Reserved memory increased 5.14→7.10 GB mixed and 6.18→13.18 GB at T2048. One seed, steady per-update metrics not complete training wall; no default adoption. T0061: 12/12 lightweight CPU supervisor tests; remaining actual host pressure/cleanup/allocator enforcement blockers mean no Mac GPU launch yet. T0063/#201 supervisor hardening and CPU-only MTP preparation; T0064/#202 supported opt-in graph integration and sustained SPLOT-only training. Historical attempt issues consolidated, no new dense campaign or 100M.

## C0016 review — 2026-12-01
T0064 integrated the explicit default-off GDN graph pool; 512 matched steps, 1,782,549 unique content targets, bitwise model/optimizer/RNG and equal full validation BPB 2.0192401353. Median update time 0.6241→0.4076 s (34.69% reduction; 1.531×); full wall 489.46→377.19 s (22.94% lower, idle-pool eager comparator); T2048 pool12 vs16 saves 1.84 GB reserved. One seed, no default adoption; remaining graph guard/lifetime/cap corrections and an unapproved retry after stale heartbeat disclosed. T0063: 41 CPU/mock tests; Mac real preflight blocked at 4.73 GiB available; actual supervised MPS linkage pending. T0065/#206 conditional tiny MPS smoke and CPU MTP tooling; T0066/#207 native MTP A2 real learning and exact D0/D1/D2 inference after narrow graph hardening. NTP-only weights do not establish trained MTP capability; no dense campaign or 100M.

## C0017 review — 2026-12-01
T0066 qualified scoped GDN hardening, default off. Native MTP A2 real continuation: 384 matched updates, 1,405,005 unique targets, full validation A0/A2 BPB 1.560333/1.565910 (+0.357% within 2% gate); held offset-2 accuracy from 0.0153% untrained to 14.04%/13.35% at depths 1/2, training loop +9.54%. One seed; panel/offset BPB accounting defect remains. All 48 paired prompt/context/repetition groups have identical D0/D1/D2 output hashes; cache allclose, prompt selection and family independence limitations disclosed. D1 -13.26% and D2 +4.56% median paired decode reduction, below 10% goal; no speed adoption. T0065: 13/13 CPU/mock tests, live Mac blocked at 3.62 GiB available, no MPS. T0067/#211 bounded CPU data pipeline and byte accounting, T0068/#212 device-resident greedy and joint recurrent readouts/cache on trained A2, fair optimized D0. No repeated safety-only task, new training, dense campaign or 100M.
