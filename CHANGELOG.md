# Changelog

## Unreleased — 2026-11-30 research snapshot

### Architecture and implementation
- Dense GQA control; shared 2/4/2 recurrent reference; learned GDN/GQA hybrid; sparse top-2 + shared expert SPLOTLM; native offset-2 MTP and exact D1/D2 verifier. Architecture contract v0.2, Nano/Mini inventories. PRs #15–#26.
- Native FP8 selected projection autograd with BF16/FP32 controls, hybrid Muon/AdamW and finite-state auditing; T0005–T0011.
- Opt-in per-update FP8 weight reuse, pilot loader and separate checkpoint timing. T0014, T0017 attempt-001; independent implementation accepted, real pilot accepted as bounded feasibility with documented procedural deviations (#92).

- T0018 attempt-002 / #91 merged: exact D0 baseline, opt-in D1/D2 trace v2, actual model calls and full decode timing. No trained-checkpoint throughput claim.

### Experiments and data
- RTX 4090 native GEMMs, synthetic training, exact resume and contiguous contexts through 4096 tokens; T0001–T0012.
- Portable corpus, BPE and shard reference; cross-platform synthetic digests; HF Tokenizers 0.23.3 qualification; real EN/PL pilot corpus and 16,384-token tokenizer materialized. T0004, T0008, T0010, T0013–T0016.
- Structured REP evidence, issue dialogue and hosted CPU regression/integrity checks.

### Research direction
- Foundational bilingual research charter and quality–cost evaluation framework; credible matched controls and scale-aware evaluation. Queue T0019/T0020 after active tasks. v0.3 candidates remain proposals, not adopted architecture.

### Pending
- T0019 corrected same-vocab design accepted (A2 deferred); T0020 12 paired CUDA synthetic updates: FP8 slower, modest reserved-memory reduction, backward dominates. T0021 dense NTP harness integrated (V16384 loader blocker transferred to T0023); T0022 exact control/profile BF16 cases, generic operator attribution only. T0023 attempt-003 passed hosted actual-vocab qualification; two failed REP attempts preserved; agent reports owner-authorized test-only correction. T0024 reset/tail prerequisite passed in T0025; full-model BF16 chunk64 failed tensor/routing gates, candidate source excluded. T0026 prospective protocol accepted with planning corrections; T0027 9/9 matched NTP reference pilot, S lower NLL in all paired comparisons but ~24× slower summed step times; no superiority claim. T0028 standalone v2 verifier passed synthetic tests; coverage hardening required. T0029 exact GDN reproduction, FP32 zero route flips, BF16 rounding/route amplification diagnostic; no backward/resource claim. T0030 v2 hardening and synthetic producer passed; streaming prototype required. T0031 P1/P2 rejected, FP32 scan/chunk forward-backward 8.23x/12.19x with three numerical cases qualified; no optimizer/learning claim. T0032 scoped synthetic scale accepted (streaming gaps remain); T0033 FP32-only chunk64 opt-in qualified, complete-update 5.74x/10.59x, scan default and native FP8 retained. T0034 partial streaming acceptance (producer preallocation open); T0035 9/9 FP32 matched real-data pilot accepted, chunk64 5.10x faster than scan and 4.80x slower than dense in summed update time; no equivalence/frontier claim. T0036 producer preallocation corrected, private 16-family corpus feasibility accepted partially (provenance open); T0037 W4A32 expert prototype accepted partially (decoder and procedural gate open). T0038 recovered drivers, private hashes and synthetic adapter; rights gate blocked. T0039 strict codec, wrapping, fixed schedule and synthetic CUDA accepted; T0040 synthetic adapter hardened, 8/16 current rights archives, real preflight blocked; T0041 matched synthetic stream CLI and accounting accepted. T0042 technical real read-only preflight accepted, rights partial; T0043 nine matched real QAT runs accepted descriptively. T0044/T0045 next; QAT pretraining RFC #126 proposed, not adopted. T0017 supplement complete, checkpoint preserved locally; exceptions recorded. No public pretrained weights, production throughput or language-quality claims.

See [evidence index](experiments/results/INDEX.md) and [current state](PROJECT_STATE.md). This changelog summarizes merged milestones; experiment records retain their original timestamps and outcomes.

- Research governance: RCP v1.1 (#134), indexed longitudinal history, all 46 initial REP attempts catalogued, topic/negative-result retrieval, documentation impact and mechanical coverage gate. Historical attempt evidence unchanged.

- C0005 owner authorization: open-compatible data acquisition, both local accelerators, revised T0044/T0045 before any launch. Existing evidence and dispositions unchanged; no new measurements.

- C0006: T0044 real MPS pilot and bounded stream CLI accepted with limitations, evaluation recovery deviation retained; T0045 blocked after 96 forwards, recoverable traces. T0046/T0047 next.

- C0007: T0046 exact sample reproduction, expanded PPC and exploratory matched-label MPS observation; slow and increasing SPLOT update time, provisional analytical MAC ratio, evaluation recovery deviation. T0045/002 routing and serial cache replay accepted within scope, hardware blocked; T0048 and revised T0047 next.

- C0008: T0047 independent exact PPC reproduction and six CUDA matched-label runs accepted, isolated hardware observation with unauthorized corrective recovery deviations; T0048 MAC correction and opt-in MPS masked dense dispatch accepted within tested scope, no sparse compute claim/default adoption. Bilingual 12-domain corpus blueprint, scalable stream and tokenizer research next.

## C0009 review — 2026-11-29
T0049 acquired 62.47M provisional train tokens, but the reservoir and derived tokenizers are quarantined: ambiguous licenses, mutable upstream pins, inadequate grouping/near-dedup, 8/12 domains and ~4.04% Polish natural-language bytes. T0050 independently built a 5.19M-content-token three-domain v2 qualification mixture and ran a single matched CUDA pair (1,996,938 labels each; BPB SPLOT/dense 1.859479/2.049411; 6719/35488 labels/s training-only). Descriptive only; no quality-cost win, production corpus/tokenizer or architecture adoption. Stream boundedness, document contract and checkpoint identity remain partial. T0051/#171 and T0052/#172 next; no 10M launch.

## C0010 review — 2026-11-30
T0051 recovered a provisional 12-domain/12-family reservoir (58.43 MB, 49.48% Polish natural-language bytes overall, 15.35M BPE16k train tokens); five tokenizer technical gates passed. Admission remains partial: validation covers only two domains, held totals conflate validation/test, transitive family grouping and item/edition/territory evidence require closure. T0052 hardened the historical v3 stream, exact resume and 10M synthetic fixture; matched grouped sparse dispatch was numerically exact but only 0.88% lower update time, failing the 20% gate; default off. No production tokenizer, new architecture adoption, real 10M launch or quality-cost claim. T0053/#176 and T0054/#177 next.

## C0011 review — 2026-11-30
T0053 produced 65.46 MB and 14.03M provisional BPE16k training tokens, 57.59% Polish train natural-language bytes, 12 validation domains and separate multilingual validation/test totals. Only 11 train domains (education held-only); within-source component holdout, rights/manifest reproduction and language-domain gaps remain. All five tokenizer technical checks passed. T0054 qualified v4 on synthetic variable vocabulary and corrected historical subset; actual T0053 producer contract requires adapter repair. GDN exact candidate only 1.53% lower update time, below 20% gate; retain reference. T0055/#181 same-byte tokenizer learning; T0056/#182 independent reconstruction, real bridge and conditional provisional paired 10M qualification under explicit named authorization. No production freeze, architecture adoption, 100M or frontier claim.

## C0012 review — 2026-11-30
T0055 completed five matched-byte MPS learning arms (126,406 train bytes, seed42); final BPB Unigram32k 3.2167, BPE32k 3.2503 (fastest), Unigram16k 3.2741, BPE16k 3.3787, BPE8k 3.5380. T0056 reproduced 11,237 exact documents and 13.73M provisional BPE16k train tokens, then completed first 10M matched pretraining: 10,006,190 unique content targets and 10,027,359 labels per arm; SPLOT/dense BPB 1.603152/1.736223, synchronized update times 1419.630/266.448s. One seed, ideal MAC parity but 5.33x update cost; no quality-cost advantage. Math regression, limited routing probes/temporal instrumentation, evidence archive verification and validation-exclusive timing limitations recorded. T0057/#186 targeted expansion toward 100M reservoir; T0058/#187 replication and causal diagnostics. No 100M training, production tokenizer freeze, architecture adoption or test metric.
