# Research roadmap / Plan badań

## 15 December 2026 — proposed priority

C0067 proposed strategic realignment: T0095 is a restricted 36.76M FP32 I0 reference, not the integrated intended SPLOT. Owner requests substantially larger integrated architecture for Linux travel-window research. Prioritize a ~0.5–1B physical sparse candidate (prefer near 1B if admitted), Engram-inspired M0, native FP8 training, hybrid GDN/GQA R2 and native A2. Bounded same-scale qualification and matched controls, then one substantive fixed-exposure trajectory; no silent core-only substitute. T0095 finishes unchanged; all prior negative evidence retained. No default adoption or local launch from this proposal. [C0067](research/history/cycles/2026/C0067.md)

## 15 December 2026 — C0066

C0066: #357 T0107/002 accepted and merged at f7e75ca533e93b86b7d86c74f90bf2b39f721b8b for scoped CPU/mock correctness; /001 rejected evidence immutable (18/18 blobs verified). Native MTP retained; heavy workload not qualified. Linux T0095 reports 1.829B/2B targets, 1.5B BPB 1.159173, all 32 experts active; uninterrupted. Mac T0108 prepares the mature-checkpoint native MTP trajectory evaluation workbench; no real weight load or default change. [C0066](research/history/cycles/2026/C0066.md)

## 14 December 2026

C0065: T0107/001 fixture evidence reviewed, #355 closed unmerged despite exact-head green CI due to fail-open termination identity verification, missing runtime heartbeat and final telemetry gaps. Preserve the original head/evidence; T0107/002 narrowly repairs these defects and carries forward evaluator/MTP oracles. Linux T0095 1.601B/2B targets reported, 1.5B BPB 1.159173; uninterrupted. No architecture adoption or rejection. [C0065](research/history/cycles/2026/C0065.md)

## 13 December 2026

Mac T0099 paused at 147,235,600 T512 exposures. T0100 compares identical targets across context and recurrent depth. Linux T0095 continues unchanged toward 2B exposures. No default changes. [C0057](research/history/cycles/2026/C0057.md)

Next decision after T0095 is a measured breakdown of training cost and replication of the separate-router result. [Mac specification](experiments/tasks/T0100-paired-context-depth.md).

## Historical roadmap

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

## Immediate sequence — C0052, 2026-12-10

C0052: #314 /005 merged scoped stored-code FP64 oracle and label fix; 4K supervised mixed INT8 oracle worst 3.495e-7, 16K+ blocked by host headroom; 1M /004 FP8 diagnostic remains actual execution without independent long oracle. T0093 exact frontier open, not replaced. Owner P0 Mac T0094/#315 utility-adaptive retention research; Linux T0090/011 unchanged. 122 REP reports. [C0052](research/history/cycles/2026/C0052.md).

Mac: [T0094](experiments/tasks/T0094-utility-adaptive-context-retention.md) #315, exact-head green merge and zero PRs before launch. T0093 exact baseline remains open; Linux unchanged.

## Historical C0046, 2026-12-08

T0090/009: seed42 I0/M0/C0 fresh 100M each (6252 updates), final BPB 1.452669/1.442639/1.456418, M0-I0 -.010030 [-.013646,-.006900], M0-C0 -.013779 [-.020313,-.008676]. Original BPB and late fixed-seed point/directional gates pass; intermediate 50M capability M0 0/24 vs I0 14/24 (14 lost, nine new failure cells), final 21/24 vs 2/24 (0 lost), held-authored 5/24 vs 2/24; final long probe -.009766. No general capability or all-milestone pass, no adoption. C0 physical capacity matched, not compute matched. Actual full median cost 1.451x, training-only 1.469x reported; table shape 2x4x4096x32 = 1,048,576 elements, 32,768 physical rows, 4 MiB. I0 recovered after power loss; 4200.739s pre-loss elapsed, not downtime, 11573.212s post-resume; summed observed 15773.952s, downtime unknown; published I0 throughput 8640.64 uses full targets/post-resume wall, invalid. Effective 100M/summed observed wall ~6339.56 targets/s; actual elapsed including downtime unknown. T0090/010: exact 72/72 against actual and independent scalar, 12/12 synthetic address-stage cost gates, representative B8T512 cold 59.557→8.403ms repetitive, 132.369→29.934 mixed, 152.586→46.421 unique; 0-cache alone ~74–75% reduction, 4096 cache estimate 1.18MB, 16384 ~4.85MB; no actual-vocab, device or end-to-end claim. Next: [Linux /011](experiments/tasks/T0090-engram-confirmation.md) independent confirmation; [Mac /012](experiments/tasks/T0090-engram-address-integration.md) exact integrated address optimization. No architecture adoption; original and late gates preserved.

D0059 scientific baseline (Linux execution deferred):

1. Linux [T0092](experiments/tasks/T0092-first-100m-learning-frontier.md) #85: actual fresh matched 100M learning, I0 native A2 vs credible T0060 dense A0 then isolated R2 router arm, actual device/data/evaluation preflight, full 25/50/100M trajectories, no early quality stop. Scoped local exploratory development, no sealed metric.
2. Mac [T0090/004](experiments/tasks/T0090-engram-allocation-control.md) #275: meaningful allocation-matched Engram M0 control, final partial accumulation, finite/poisoned-step checkpoint and device RNG semantics, actual CPU/MPS qualification. Independent of Linux.
3. Actual CUDA Engram study I0/M0/capacity control and original/late criteria after control integration; independent confirmation seeds and quality-cost frontier. Continue targeted PL/EN growth #8/#264 for future schedules, TALA/Floodgates, stable mixers, QAT and all recovery candidates. Anchored D2 optional negative gate, retest on mature checkpoints. No default adoption or elapsed-time cutoff. Zero open PRs before named launch.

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

## C0018 review — 2026-12-01
T0068 implemented opt-in device greedy and joint recurrent R2 execution. All five systems emitted identical greedy tokens across 32 frozen prompt/context groups; max next-logit difference 5.72e-6. Original one-shot cache gate failed in 3/32 groups (max 1.58e-4; ordinary D0 also affected); no timing or acceleration claim. D0038 prospectively distinguishes same-partition transactional equivalence from numerical partition drift without relaxing the original gate. T0067 delivered 16 synthetic tests for offset byte accounting and bounded reader; no real-stream integration or measured throughput, Mac resource gate blocked. Next: T0069/#216 exact byte metrics and transactional v4 reader; T0070/#217 bounded shared recurrent transaction qualification, measure decode only if new gates pass. No retraining, dense campaign, 100M or default adoption.

## C0019 review — 2026-12-01
T0070 measured opt-in joint recurrent decoding on trained A2: 288 runs/96 paired groups all exact output hashes, pooled median decode reduction 22.82%; contexts128 −8.39%,512 +26.49%, family median 9.22%. All 512 outputs same digest; original one-shot failures3/32 and three continued-cache failures retained, independent per-round R1/R2 oracle incomplete. No general speed/default claim. T0069 strict offset metrics and transactional v4 reader, actual tiny fixture 9 hosted CPU tests, no real checkpoint eval or measured throughput; Mac gate blocked4.02GiB/abnormal pressure/swap4.18GiB. D0039 moves to physical expert execution/residency: T0071/#221 trace and bounded cache replay; T0072/#222 actual selected B1 decode and residency economics using trained A2 and diverse natural held continuations. No further broad MTP campaign, new training, dense, 100M or default adoption.

## C0020 review — 2026-12-01
T0072 measured opt-in sparse B1/T1 decode on trained A2: 16.13% paired median reduction, natural forced advance 16.26%, all144 repeat-pair output hashes equal. Scope one checkpoint, first-token routing check; stage-stale benchmark and corrective rerun deviation retained. Natural R1/R2 top-k overlap99.62%; selective residency not attractive for current72MiB routed weights (36MiB saved for modeled+0.569ms/token). No general offload claim/default adoption. T0071 15 synthetic hosted CPU tests, no actual replay/GPU. D0040 owner-requested Linux-only overnight T0073/#226 fresh A2 three-seed matched recurrent reinjection study with exact eligible cohort, one parameter-free topology factor, 9M/arm or prospectively common6M if all-arm budget requires; finite7h supervised window, no retries/new data/dense/100M. Mac idle this cycle.

## C0021 review — 2026-12-02
D0041 (2026-12-02): overnight T0073 blocked before any attempt or GPU execution by unmerged #227 and raw/canonical panel hash ambiguity. #227 now merged, both exact hashes must pass locally. Daytime T0073/#226: 240min bounded, common6M targets/arm, three fresh matched A2 recurrent reinjection pairs, no smaller fallback or retry. Mac returns with T0074/#228 causal conditional n-gram reference and matched allocation design, live resource gate or hosted CPU CI. No learning result from overnight, no new data/dense/100M/default adoption.

## C0022 review — 2026-12-02
D0042 (2 December 2026): independent Mac/Linux execution lanes with serialized reviewed integration. T0073/#226 Linux continues its pinned six-arm recurrent learning experiment, preflight passed. T0074/#228 Mac address oracle accepted (11 hosted CPU tests), no local compute under abnormal memory pressure; learned memory and allocation arithmetic remain unqualified. T0075/#231 advances isolated trainable conditional memory, sparse-row optimizer, corrected repeated-compute accounting, tiny synthetic CPU validation and conditional supervised MPS smoke only if live safety gates pass. Research memo #85 comment7338538030 prioritizes fused attention/cache, trained recurrent KV replay, conditional memory, GDN2 and expert granularity; no default adoption or new full-model training. Use scientifically justified resource windows, not hardware conservation as the mission.

## C0023 review — 2026-12-02
D0043 (2 December 2026): workload-sized Mac acceleration, not a categorical MPS restriction. T0075/#231 isolated trainable memory and per-row reference accepted (14 hosted CPU tests, two tiny synthetic seeds); dense gradient storage and actual LM integration remain open. T0076/#234 independent Mac integrates optional memory, compact sparse updates, causal cache/resume, synthetic next-token learning and conditional real MPS qualification with independent live resource monitoring and finite caps. Linux T0073/#226 continues its original pinned six-arm experiment. No full model real-corpus training or default adoption.

## C0024 review — 2026-12-02
D0044 (2 December 2026): T0076/#234 scoped compact selected-row gradient and experimental MemoryMTPLM wrapper accepted; eight hosted CPU tests. Actual optimizer still per-row Python; toy R1 frozen-base composite loss not matched R2/A2; no memory-aware cached rollback, fresh saved resume or MPS. Coordinator corrects missing-head zero shape, combined CI required. T0077/#237 Mac independent one closure cycle for compact optimizer, causal cache, independent saved resume, genuine matched R2/A2 tiny learning and actual MPS if D0043 live gates qualify. Linux T0073/#226 continues original pinned six-arm experiment. Then advance attention/cache and recurrent KV replay; no repeated toy sweep or default adoption.

## C0025 review — 2026-12-02
D0045 (2 December 2026): T0073 six fresh matched A2 arms (36.05M content-target presentations), tested convex reinjection rejected (mean relative BPB reduction −0.556%, 0/3 improve, mean wall ratio1.0015); retain I0. T0077 grouped sparse arithmetic and tiny dense-recurrent diagnostic partial; full hybrid memory/cache/resume and MPS unqualified, defer #86/#10. Next Linux T0078/#241 opt-in exact attention/backend cost on pinned I0, Mac T0079/#242 trained core-only recurrent KV replay reference using actual SPLOTLM, MPS if workload qualifies. 87 unique REP attempts; no default adoption or new real-corpus architecture claim.

## C0026 review — 2026-12-02
D0046 (2 December 2026): T0078 scoped tiled FP32 inference parity (288 runs, zero reported exactness failures); fused/math logits, optimizer (3.62e-5 > 1e-5) and D2 cache (1.45e-3) gates fail. At T4096 allocated −31.4%, reserved unchanged and prefill +31%; no adoption or continuation. T0079 actual SPLOTLM R1 writer/R2 reader reference partial, 5 CPU tests; no transactional cache/independent gradient or MPS. Correct stale D0034 interlock in AGENTS/EXECUTION to existing D0043, retain all safety gates. Linux T0082/#248 corpus qualification and matched 6/12/24M learning ladder, Mac T0081/#247 one replay closure; T0080/#246 stable delta mixer deferred until scale-validity review. 89 REP attempts, no default adoption; conditional fresh matched 24M-per-arm pilot only after corpus and budget gates.

## C0027 review — 2026-12-02
D0047 (2 December 2026): T0081 partial disconnected ReplayBank, seven hosted CPU tests (five inherited); full SPLOTLM cache/causality, independent gradients, A2 optimizer/resume and measured KV savings unqualified. MPS correctly blocked on nonnormal pressure 3/3 and insufficient available memory (3.55–3.56 GB raw ≈3.31–3.32 GiB); no local model/worker. Defer replay, no third broad closure or rejection of architecture. Linux T0082/#248 continues unchanged at original main 61bc3ac; Mac T0083/#251 independent offline scale-aware paired evidence auditor and capability probe design, hosted CPU CI, no model/corpus acquisition. T0080/#246 remains parked. 90 REP attempts; no default adoption.

## C0053 — trained reference first
T0095 Linux #320 2B content exposures with 1B intermediate; T0096 Mac #319 independent trained-checkpoint qualification. Preserve all prior negative evidence and existing architecture candidates; no default adoption. [Cycle](research/history/cycles/2026/C0053.md).

## C0054
Linux T0095 unchanged; Mac T0097 executable context-length curriculum preparation; learned retention deferred until admitted weights. [Cycle](research/history/cycles/2026/C0054.md).

## C0055
Linux T0095 unchanged; Mac T0098 four-stage corpus/evaluation/MTP/intervention workbench. [Cycle](research/history/cycles/2026/C0055.md).

## C0056
Linux T0095 unchanged; Mac T0099 independent trained long-context instrument, target 1B exposures and learned evaluation. [Cycle](research/history/cycles/2026/C0056.md).

C0058: T0100 completed: paired NTP gain from R2, adverse distant context on T512-trained weights; Mac T0101 routing diversity and offline selective depth. Linux T0095 unchanged. No default adoption.

C0059: T0101 offline selective depth passes at 147M only; T0102 investigates exact recurrent state catch-up and measured cost; Linux T0095 unchanged. No adoption.


C0060: T0102 exact catch-up passes, but interior R2 work is not avoided. Router-margin artifact measures vocabulary, not expert routing; claim quarantined. Mac T0103 tests irreversible depth transition and true router margin. Linux T0095 unchanged. No adoption.


C0061: T0103 irreversible depth transition fails joint quality/time gate; expert-axis margin corrected. Park tested adaptive-depth policy, retain recovery candidate. Mac T0104 revisits full-depth anchored A2 using more-trained local checkpoints. Linux T0095 unchanged. No adoption.


C0062: T0104 fails D0038 cache gate; generated second-draft acceptance improves with exposure. Native MTP retained for Linux 1B/2B confirmation. Mac T0105 isolates partition drift and validates transaction/rollback oracle. Linux T0095 unchanged. No adoption.


C0063: T0105 sequential verification passes scoped parity, fails cost gate. Native MTP retained. Owner-authorized seven-hour Mac chained T0106: GDN verification, learned precision-first context retention, optional exact sparse inference. Linux T0095 unchanged. No adoption.


C0064: T0106 blocked by swap growth; Stage B quality invalid (target alignment and post-prefill retention), supervisor gaps. Mac T0107 repairs lightweight safety and causal evaluation before real workload re-admission. Native MTP retained; Linux T0095 unchanged. No adoption.

C0065/T0107/002: T0107/001 review-rejected (#355 closed unmerged, evidence preserved); T0107/002 repairs documented supervisor fail-open paths, adds pre-fix failing/post-fix passing adversarial regressions, retains causal evaluator/A2 oracle checks and adds tiny synthetic-weight SPLOT adapter; lightweight CPU/mock fixtures only, pending review; native MTP retained, Linux T0095 unchanged, no adoption or rejection.

C0066/T0108: T0108/001 delivered the mature-checkpoint native MTP trajectory workbench (explicit checkpoint/panel contracts, exact transaction/A2 oracle integration, deterministic paired reporting, practical gate and prospective Linux cost plan) as executable CPU/mock/tiny-synthetic preparation for review; no real checkpoint/accelerator/benchmark/quality claim; T0095/Linux untouched; native MTP retained; no adoption or rejection.
