# Hypothesis register / Rejestr hipotez
Subordinate to the [foundational charter](../CHARTER.md) and [evaluation framework](../evaluation/README.md). Overarching question: how can architectural organization improve capabilities at equivalent or lower computational cost? Confirmatory tests remain outstanding; scoped feasibility and descriptive matched evidence exist. Feasibility is not confirmation. See [topic lineages](../history/topics/README.md). For each choose a primary quality/cost metric, matched comparator, capability guardrails and a preregistered effect/noninferiority margin. Pre-register effect sizes, budget and metrics before execution.

| ID | Hypothesis | Falsification |
|---|---|---|
| H1 | Hybrid recurrence reduces long-context memory at matched quality | No improvement on memory/quality frontier |
| H2 | Sparse MoE increases capacity per executed FLOP | No improvement vs compute-matched dense model |
| H3 | Shared depth improves quality per resident byte | No gain at matched FLOPs/quality |
| H4 | Intermediate MTP improves draft acceptance and end-to-end throughput | No measured net speedup vs optimized baseline |
| H5 | Locality-aware routing reduces transfers without unacceptable quality loss | Transfer reduction absent or quality/load balance degrades |
| H6 | Loop-aware QAT mitigates depth-dependent quantization error | No robustness gain vs PTQ matched precision |
| H7 | Adaptive halting improves quality per compute | Fixed depth dominates at matched budgets |

Candidate papers: hardware-aware expert routing in recurrent-depth models; quantization error propagation; adaptive sparse computation under consumer constraints. Prior-art review is mandatory.

## Additional proposed hypotheses (architecture review #85)
H8: at matched total capacity and comparable active compute, causal conditional n-gram memory improves held-out quality and/or reduces measured bytes per committed token versus additional expert capacity. Falsified by absent Pareto gain or unacceptable collision/quality cost. H9: recurrence-aware tiered scheduling with deterministic row prefetch reduces bytes and decode latency against equal-budget exact LRU without target change. Falsified by RFC0004 joint transfer/latency gate or numerical/causal failure. H10: bounded residual/injection and selective mixer/router untying improve incremental depth quality and stability at disclosed equal-budget controls. Falsified if full sharing dominates or overhead exceeds gain. These are untested; preregister before observing confirmatory results. See [review](../architecture-review/2026-11-28-en.md).

Evidence status 2026-11-29: H1/H2/H3 informed by T0027/T0035 descriptive matched pilots and T0033 component cost; no frontier win or confirmation. H4 exact reference T0018, no trained checkpoint speed result. H6 T0039/T0041 synthetic schedule/codec and matched accounting qualified; T0043 exploratory real PTQ-vs-QAT: from-start mean −0.020613 NLL, mixed seeds/+15.28% update time; no confirmatory H6 support or falsification. H9 trained route locality diagnostic T0045 next. H5/H7–H10 proposed; consult topic maps and exact evidence before revision.

C0006: T0044 real PPC MPS learning feasibility only; no matched architecture control, no H6 superiority. T0045 H9 locality measurement blocked after 96 forwards, no inference from missing results. T0046/T0047 prospective.

C0007 T0046 one-seed PPC MPS matched-label SPLOT BPB lower by 0.058556, update time 15.16× dense; not quality-cost frontier or confirmatory evidence. T0045/002 serial replay shows LRU thrashing below full residency, W4 packed-byte benefit, no measured transfer or actual offload.

C0008: T0047 PPC three seed pairs lower BPB for SPLOT, 5.72× slower, not quality-cost win; packed device decode transfer lower but total latency higher. T0048 dense-masked MPS dispatch speedup despite more executed expert MACs; not sparse efficiency. #163 new bilingual multi-domain specialization hypothesis tested by longitudinal routing, conditional association and causal interventions, not domain-label forcing.

## C0009 review — 2026-11-29
T0049 acquired 62.47M provisional train tokens, but the reservoir and derived tokenizers are quarantined: ambiguous licenses, mutable upstream pins, inadequate grouping/near-dedup, 8/12 domains and ~4.04% Polish natural-language bytes. T0050 independently built a 5.19M-content-token three-domain v2 qualification mixture and ran a single matched CUDA pair (1,996,938 labels each; BPB SPLOT/dense 1.859479/2.049411; 6719/35488 labels/s training-only). Descriptive only; no quality-cost win, production corpus/tokenizer or architecture adoption. Stream boundedness, document contract and checkpoint identity remain partial. T0051/#171 and T0052/#172 next; no 10M launch.

## C0010 review — 2026-11-30
T0051 recovered a provisional 12-domain/12-family reservoir (58.43 MB, 49.48% Polish natural-language bytes overall, 15.35M BPE16k train tokens); five tokenizer technical gates passed. Admission remains partial: validation covers only two domains, held totals conflate validation/test, transitive family grouping and item/edition/territory evidence require closure. T0052 hardened the historical v3 stream, exact resume and 10M synthetic fixture; matched grouped sparse dispatch was numerically exact but only 0.88% lower update time, failing the 20% gate; default off. No production tokenizer, new architecture adoption, real 10M launch or quality-cost claim. T0053/#176 and T0054/#177 next.

## C0011 review — 2026-11-30
T0053 produced 65.46 MB and 14.03M provisional BPE16k training tokens, 57.59% Polish train natural-language bytes, 12 validation domains and separate multilingual validation/test totals. Only 11 train domains (education held-only); within-source component holdout, rights/manifest reproduction and language-domain gaps remain. All five tokenizer technical checks passed. T0054 qualified v4 on synthetic variable vocabulary and corrected historical subset; actual T0053 producer contract requires adapter repair. GDN exact candidate only 1.53% lower update time, below 20% gate; retain reference. T0055/#181 same-byte tokenizer learning; T0056/#182 independent reconstruction, real bridge and conditional provisional paired 10M qualification under explicit named authorization. No production freeze, architecture adoption, 100M or frontier claim.

## C0012 review — 2026-11-30
T0055 completed five matched-byte MPS learning arms (126,406 train bytes, seed42); final BPB Unigram32k 3.2167, BPE32k 3.2503 (fastest), Unigram16k 3.2741, BPE16k 3.3787, BPE8k 3.5380. T0056 reproduced 11,237 exact documents and 13.73M provisional BPE16k train tokens, then completed first 10M matched pretraining: 10,006,190 unique content targets and 10,027,359 labels per arm; SPLOT/dense BPB 1.603152/1.736223, synchronized update times 1419.630/266.448s. One seed, ideal MAC parity but 5.33x update cost; no quality-cost advantage. Math regression, limited routing probes/temporal instrumentation, evidence archive verification and validation-exclusive timing limitations recorded. T0057/#186 targeted expansion toward 100M reservoir; T0058/#187 replication and causal diagnostics. No 100M training, production tokenizer freeze, architecture adoption or test metric.
