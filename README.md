# SPLOT — Sparse Predictive Looped Optimized Transformer

[Polski](README.pl.md) · [Research charter](research/CHARTER.md) · [Architecture contract](research/rfcs/0001-architecture/contract-v0.2.md) · [Research status](PROJECT_STATE.md) · [Evidence](experiments/results/INDEX.md) · [Roadmap](ROADMAP.md)

**Achieve more through better architecture, not greater scale.**

**Research priority · 14 December 2026**

C0064/T0107: T0106 remains blocked by swap growth and invalid Stage B quality. T0107/001 delivered lightweight Mac supervisor, causal-evaluator and A2/MTP-oracle repairs for review (tiny CPU/mock fixtures; no real checkpoint or accelerator run). Fresh admission and named owner authorization are required before real-weight work. Native MTP retained; Linux T0095 unchanged. No adoption. [C0064](research/history/cycles/2026/C0064.md)

An independent, open architecture-first research programme investigating better language-model quality at equivalent or lower computational cost. Commodity hardware is an initial validation constraint, not the research objective. See the [foundational charter](research/CHARTER.md) and [evaluation framework](research/evaluation/README.md).

SPLOT (Polish for an interweaving) combines recurrent depth, hybrid Gated DeltaNet / grouped-query attention (GDN/GQA), sparse mixture-of-experts (MoE), native multi-token prediction (MTP), and native low-precision training. The aim is to understand whether these mechanisms together improve the quality–compute–latency–memory frontier, not to assume that any component guarantees acceleration.

**Historical baseline — 29 November 2026: working research architecture, bounded multi-domain CUDA learning and v2 stream qualification; production corpus and quality–cost gates remain open.** The reference is implemented and trainable, with public, revision-pinned CPU/GPU experiment evidence. No production language model or public pretrained weights are released. This is independent research, not affiliated with PLLuM, NASK or another institution.

## Architecture

```mermaid
flowchart TD
    I[Tokens / tied embedding] --> P[2 dense GQA prelude blocks]
    P --> C[Shared core: 3 GDN + 1 gated GQA / sparse MoE]
    C --> R{Fixed recurrent depth R}
    R -->|Next pass, same physical weights| C
    R -->|Final pass| O[2 dense GQA coda blocks]
    C -. intermediate readouts .-> M[Native offset-2 MTP]
    O --> N[Tied next-token head]
```

- Eight physical blocks; fixed 1–4 recurrent passes, separate causal state per logical execution.
- Eight routed experts per core FFN, top-2 routing plus a shared expert; FP32 router and load balancing.
- Native offset-2 MTP and exact D1/D2 speculative reference with accepted D0 baseline and trace v2 ([T0018](experiments/results/T0018/attempt-002/summary.md)); trained-checkpoint acceptance and latency evaluation remain open.
- Native FP8 E4M3 weights/activations and E5M2 backward operands for selected projections; BF16 residual stream and FP32 masters, sensitive state and optimizer buffers. FP32/BF16 controls retained; not an all-FP8 model.
- Hybrid Muon/AdamW and opt-in per-update FP8 weight quantization reuse across recurrent passes.

| Variant | Physical parameters (32,768 model vocab) | Status |
|---|---:|---|
| Nano | 43,055,076 | Implemented; synthetic training and contiguous CUDA context qualification |
| Mini | 146,987,784 | Configuration and parameter inventory; sustained GPU training not qualified |

See [architecture contract](research/rfcs/0001-architecture/contract-v0.2.md), [implementation map](src/splot/README.md) and [precision work](research/rfcs/0006-numerical-precision/README.md).

## Selected experimental evidence

All hardware measurements below are scoped to the reported reference implementation on a single RTX 4090 (24 GB), PyTorch 2.10.0/CUDA 12.8. They are not production throughput or model-quality benchmarks.

| Result | Observation | Evidence |
|---|---|---|
| Native FP8 GEMMs | 33/33 forward, input-gradient and weight-gradient cases passed | [T0007](experiments/results/T0007/attempt-001/summary.md) |
| Native FP8 autograd | 156 selected Nano projections; depth R1/R2/R4 numerical gates and exact same-mode resume | [T0009](experiments/results/T0009/attempt-002/summary.md) |
| FP8 + Muon | Three matched 35-step synthetic runs; FP8/Muon validation NLL 1.4900 vs FP8/AdamW 3.4992 and BF16/Muon 1.6966 | [T0011](experiments/results/T0011/attempt-001/summary.md) |
| Contiguous training | R2, B1, T4096: FP8/Muon 14.62 GiB peak reserved, 10.136 s complete update; BF16/Muon 14.91 GiB, 9.804 s | [T0012](experiments/results/T0012/attempt-001/summary.md) |
| Recurrent weight reuse | T512: 298 → 156 actual weight quantizations, exact model/optimizer state and loss; 1.949 → 1.633 s in a single paired update | [T0017 attempt-001](experiments/results/T0017/attempt-001/t512-pair.json) |
| Real bilingual corpus | 8 work families, 8.57 MiB extracted text, trained 16,384-token BPE, 56,201 selected content tokens in 128/16/16 blocks | [T0016](experiments/results/T0016/attempt-001/summary.md) |
| Repeated reference cost | T512 BF16/FP8 median 1.292/1.600 s; T2048 4.832/5.167 s, three pairs each; reuse disabled | [T0020](experiments/results/T0020/attempt-001/summary.md) |

The synthetic loss results are single-seed feasibility measurements, not evidence of generalization or optimizer superiority. The weight-reuse timing is descriptive; sustained speedup is not established. The real corpus is materialized and verified on Mac; the [Linux pilot](experiments/results/T0017/attempt-002/summary.md) completed 64 updates, validation NLL 7.744022, 45.1% weight-quantization cache hits. Accepted as bounded feasibility with [documented procedural exceptions](experiments/results/T0017/review-supplement-001/summary.md), not a clean compliance pass or evidence of superiority. The trained checkpoint is retained in private durable local storage. T0017 attempt-001 is correctly recorded as **blocked** for the real pilot, although its independent implementation is accepted. No data or checkpoint tensors are committed. No trained-checkpoint inference benchmark has been executed.

## Reproduce and contribute

With a compatible existing PyTorch environment, from a clean checkout:

```bash
PYTHONPATH=src:tools python tools/ci_cpu.py
```

The hosted CPU workflow checks implementation and evidence integrity; it does not independently rerun GPU experiments. GPU work requires a reviewed specification and explicit local owner authorization. See [tools](tools/README.md), [experiments](experiments/README.md) and [REP](EXECUTION.md). 

- [Current work and open questions](research/BACKLOG.md) · [Live issues](https://github.com/jtrefon/splot-lm/issues)
- [Literature and prior art](research/literature/README.md) · [Hypotheses](research/hypotheses/README.md) · [Founding notes](research/foundation/en.md)
- [Contributing](CONTRIBUTING.md) · [Licensing](LICENSING.md) · [Citation](CITATION.cff)

English is canonical for specifications and experiments; Polish documentation and discussion are welcome. Code is Apache-2.0; licensing of research prose and any future weights remains subject to the separate recorded decisions. All research claims are linked to evidence; independent replication and constructive criticism are welcome.

**Current evaluation status:** [dense NTP comparator integration](research/evaluation/T0021-acceptance.md) and [exactness-qualified backward profiling](research/evaluation/T0022-acceptance.md) are available. [Actual-vocabulary pilot integration](research/evaluation/T0023-acceptance.md) passed hosted CPU CLI checks after two failed test-schema assertions (both failed attempts preserved); first matched CUDA pilot subsequently completed. [Isolated GDN component study](research/evaluation/T0024-acceptance.md): chunk64 reduced median forward+backward from 0.174688 to 0.011728 s at T512 and 0.734590 to 0.046498 s at T2048 (RTX 4090, synthetic FP32 projected inputs, three repeats). [Full-model qualification](research/evaluation/T0025-disposition.md) failed BF16 T512 tensor/routing gates (0.8301% overall route disagreement); no full-model resource measurement or adoption. Scan unchanged.

**First matched reference pilot:** [T0027](research/evaluation/T0027-acceptance.md), RTX 4090, V16384, 3 arms × 3 seeds ×128 updates, 46,076 NTP labels/run. Mean validation NLL SPLOT / parameter-matched dense / forward-MAC-matched dense: 7.4141 / 7.4719 / 7.5136. Mean summed update times 127.094 / 5.315 / 5.359 s; SPLOT is ~24× slower in this reference. No quality-cost superiority, population or scaling claim. [Prospective protocol review](research/evaluation/T0026-acceptance.md).

**Current implementation research:** [v2 byte-coverage prototype](research/evaluation/T0028-acceptance.md) is synthetic-only; [GDN localization](research/evaluation/T0029-acceptance.md) reproduced BF16 route divergence (34/4096), while the same synthetic FP32 full forward had zero route flips. Teacher-forced routes reduced, not eliminated, numerical divergence; no speed, training or adoption claim.

**Latest research:** [T0030](research/evaluation/T0030-acceptance.md) hardened the synthetic byte-audit prototype. [T0031](research/evaluation/T0031-acceptance.md) compared FP32 scan/chunk64 on RTX 4090 Nano R2 A2, synthetic T512/T2048: median forward+loss+backward 1.130492/0.137413 s and 4.631050/0.379827 s (8.23x/12.19x); three numerical cases passed, zero route disagreements. Selective mixed-precision islands rejected. No optimizer-update, learning or adoption claim; scan unchanged.

**Latest research:** [T0032](research/evaluation/T0032-acceptance.md) synthetic stream-v1 scale fixture (1.012M valid positions; independent audit, bounded I/O gaps remain). [T0033](research/evaluation/T0033-acceptance.md) opt-in FP32 chunk64: Nano R2 A2 RTX 4090 synthetic complete-update medians T512 1.253690/0.218430 s and T2048 4.794990/0.452887 s (scan/chunk, 5.74x/10.59x). Scan default and native FP8 scan retained. No matched learning or superiority claim. [QAT pretraining RFC](research/precision/qat-pretraining.md) proposed, not adopted.

**Matched FP32 learning and corpus infrastructure:** [T0035](research/evaluation/T0035-acceptance.md), exact T0016 real literary snapshot, RTX 4090, three paired seeds, 128 updates each: mean validation NLL scan/chunk64/dense 7.3676/7.3751/7.4975; summed update times 125.305/24.571/5.117 s. Chunk64 5.10x faster than scan, still 4.80x slower than dense; no equivalence, generalization or quality–cost win. [T0034](research/evaluation/T0034-disposition.md) partial: same 1.012M synthetic valid positions, 143,998,976 B reported RSS; incremental reader/auditor accepted, producer preallocation subsequently corrected in T0036. Stream-v1 is not training input. Subsequent T0036/T0037 prototype review below; scan default and native FP8 unchanged.

**2026-11-29:** [T0036 partial disposition](research/evaluation/T0036-disposition.md): producer cap preflight corrected; private 16-family EN/PL corpus reported 746,695 training content tokens, no training-input approval; T0038 recovered drivers, rights remain open. [T0037 partial disposition](research/evaluation/T0037-disposition.md): opt-in expert-only W4A32 fake quant prototype, 96 tensors, 10,627,991 B packed; four corrected synthetic updates reported, decoder and procedural gates subsequently qualified in T0039. No QAT learning/deployment or default adoption. [Research history](research/history/README.md) links immutable attempts, decisions, negative findings and coordination cycles.

**C0002:** [T0038](research/evaluation/T0038-disposition.md): construction drivers recovered, all reported private hashes match, 129,662,166 B private files within 128 MiB; standalone adapter synthetic-qualified, rights archive 0/16 blocks real preflight. [T0039](research/evaluation/T0039-acceptance.md): strict W4A32 codec, atomic wrapping, PTQ/from-start/late schedules and exact resume accepted within synthetic scope; four RTX4090 updates passed without retry. No QAT learning, new real training input or default adoption. Next T0040 item rights/real read-only preflight and T0041 synthetic CLI integration.

**C0003:** [T0040](research/evaluation/T0040-disposition.md) hardened stream adapter and archived current rights statements for 8/16 works; Polish edition rights unresolved, real stream preflight blocked. [T0041](research/evaluation/T0041-acceptance.md) synthetic stream CLI, matched 10-update QAT schedules and byte-level validation accounting accepted in synthetic scope. T0042 rights reconciliation; T0043 first bounded real-data QAT comparison on the previously approved T0016 snapshot only. No expanded-corpus training or QAT superiority claim.

**C0004:** [T0043](research/evaluation/T0043-acceptance.md) first matched real expert W4A32 QAT pilot, T0016, 3 paired seeds × 128 updates: deployed mean NLL PTQ/from-start/late 7.374934/7.354321/7.375651; from-start paired Δ−0.020613 (2/3 lower), +15.28% summed update time; no superiority/equivalence/adoption claim. [T0042](research/evaluation/T0042-disposition.md) real read-only adapter preflight reported on private T0036, 758,880 train NTP labels, 94 test blocks audited/0 exposed. Territorial/edition rights clearance not accepted; no expanded training or transfer. T0044 rights/stream readiness and T0045 trained expert locality next.

**C0005 direction:** Poland-led open research, Apache-2.0 code; prioritize explicitly public-domain/permissive corpora and real data on both Apple Silicon and RTX4090. T0044 revised to independent Polish Parliamentary Corpus pilot and MPS readiness/learning; T0045 trained-checkpoint expert locality and actual bounded CUDA transfer/compute measurements. Existing T0036 rights disposition retained; no new measured results yet.

**C0006:** [T0044](research/evaluation/T0044-disposition.md) first real PPC Apple MPS FP32 pilot, 33.24M parameters, 263 updates, V7211, 131,707 train content tokens, held validation NLL 9.202304→2.895596 and BPB 6.212276→1.948826. Evaluation-only recovery after MPS float64 oracle failure, not a clean REP pass. [T0045](research/evaluation/T0045-disposition.md) 96 trained diagnostic forwards, exact checkpoint/packed identities, six private traces, CPU helper failure blocked locality/hardware metrics. Next T0046 reproducible expanded PPC and matched MPS comparison, T0047 recover trace and CUDA measurements. No superiority, generalization or adoption claim.

**C0007:** [T0046](research/evaluation/T0046-disposition.md) exactly reproduces T0044 corpus, expands PPC to 897,910 train content tokens (V16384, 19 sources, reported zero cross-split 13-gram overlap), and reports a single-seed matched-label real MPS pilot: SPLOT/dense 768 updates, 338,237 NTP labels, final BPB 1.856124/1.914680, NLL 6.450416/6.654150, 4.622/0.305 s/update. SPLOT 15.16× slower, driver allocation rises; compute matching provisional, procedural evaluation recovery retained. [T0045 attempt-002](research/evaluation/T0045-attempt-002-disposition.md) exact six route trace hashes reproduced, top2 set agreement 99.16–99.27%, locality simulation completed, hardware helper blocked; saved 12 activation samples. No new model forwards needed for hardware measurement. T0048 MPS diagnosis, revised T0047 hardware recovery and independent PPC CUDA comparison.

**C0008:** [T0047](research/evaluation/T0047-disposition.md) independently reproduces PPC on Linux and records three matched-label CUDA pairs: mean BPB SPLOT/dense 1.871628/1.917007, update sums 168.960/29.560s (5.72× slower SPLOT); packed expert transfer/device decode microbenchmark 0.464ms vs FP32 0.401ms, procedural recovery deviations. [T0048](research/evaluation/T0048-disposition.md) corrects T0046 ideal forward MACs, dense/SPLOT 0.998754; opt-in MPS dense-masked dispatch 2.85× update speedup, not sparse compute or default adoption. Owner-approved [bilingual 12-domain pretraining programme](research/data/bilingual-pretraining-blueprint.md): T0049 corpus/tokenizer, T0050 scalable stream/CUDA qualification; 500M–1B unique reservoir target, progressive 10M/100M/500M training milestones, no scale claim yet.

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
