# Research backlog / Plan prac

Snapshot 2026-12-01. **Current P0 D0035:** T0063/#201 supervisor hardening, T0064/#202 bounded graph integration. Canonical unresolved corpus #8, locality #6, harness #10. Historical attempt issues retired, evidence intact. Live issue state authoritative.

| Issue | Workstream | Current priority / next gate |
|---|---|---|
| [#85](https://github.com/jtrefon/splot-lm/issues/85) | Architecture decision gate | P0: review v0.3 candidates before heavy training |
| [#86](https://github.com/jtrefon/splot-lm/issues/86) | Conditional memory RFC | P0: proposed causal memory and matched allocation controls |
| [#87](https://github.com/jtrefon/splot-lm/issues/87) | Recurrent topology/granularity | P0: proposed stability/partial untying/expert pool ablations |
| [#2](https://github.com/jtrefon/splot-lm/issues/2) | Native MTP / recurrent self-speculation | P0: trained-checkpoint inference comparisons |
| [#7](https://github.com/jtrefon/splot-lm/issues/7) | Numerical precision | P1: native FP8 scan retained; matched learning and precision optimization |
| [#126](https://github.com/jtrefon/splot-lm/issues/126) | QAT pretraining | P1 proposed: expert-first W4A32, deployment format and matched PTQ/from-start/late QAT after T0035 |
| [#10](https://github.com/jtrefon/splot-lm/issues/10) | Experiment/hardware protocol | P1: profile GDN/attention, matched controls and context scaling |
| [#6](https://github.com/jtrefon/splot-lm/issues/6) | MoE locality | P0 design: actual route traces, tiered expert/row residency and exact cache scheduling, then measured hardware validation |
| [#42](https://github.com/jtrefon/splot-lm/issues/42) | Muon hybrid | P1: matched tuning/precision factorial on real data |
| [#8](https://github.com/jtrefon/splot-lm/issues/8) | Data and tokenizer | P1: pilot usable; scale/quality/provenance as research requires |
| [#43](https://github.com/jtrefon/splot-lm/issues/43) | CUDA 13 | P1: isolated runtime qualification, no disturbance of cu128 |
| [#11](https://github.com/jtrefon/splot-lm/issues/11) | Open science, licensing | P2: explicit research/weights licensing and replication |

Closed foundational work: #3/#4/#5/#9/#13 and T0001–T0016; see [task index](../experiments/tasks/README.md) and [evidence](../experiments/results/INDEX.md). T0017 and T0018 closed; T0017 procedural exceptions preserved. Scope priorities are proposals, not deadlines or local execution authorization.

Charter-aligned next task queue: T0049/#166 Mac corpus reservoir/tokenizer; T0050/#167 Linux scalable stream/CUDA qualification. #163 owner-approved bilingual multi-domain programme. #151/#157 hardware procedural gate; #156/#161 partial historical implementation/control gaps. #134 recovery/enforcement remains. Named launch after exact-head CI and zero PRs.

## C0009 review — 2026-11-29
T0049 acquired 62.47M provisional train tokens, but the reservoir and derived tokenizers are quarantined: ambiguous licenses, mutable upstream pins, inadequate grouping/near-dedup, 8/12 domains and ~4.04% Polish natural-language bytes. T0050 independently built a 5.19M-content-token three-domain v2 qualification mixture and ran a single matched CUDA pair (1,996,938 labels each; BPB SPLOT/dense 1.859479/2.049411; 6719/35488 labels/s training-only). Descriptive only; no quality-cost win, production corpus/tokenizer or architecture adoption. Stream boundedness, document contract and checkpoint identity remain partial. T0051/#171 and T0052/#172 next; no 10M launch.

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
