# GDN and matched learning

- [T0024](../../evaluation/T0024-acceptance.md) component speed; [T0025](../../evaluation/T0025-disposition.md) BF16 full-model failure 34/4096 routes, worst R2 logit relative L2 3.23%; no adoption. [T0029](../../evaluation/T0029-acceptance.md) exact forward reproduction, FP32 zero route flips; fixed-route diagnostic reduces not eliminates divergence. [T0031](../../evaluation/T0031-acceptance.md) selective FP32 P1/P2 rejected; full FP32 forward/backward passes. Reopen BF16 only with changed numerical method and independently preregistered full-model gates.
- [T0033](../../evaluation/T0033-acceptance.md) FP32-only opt-in chunk64 complete synthetic update speedup 5.74x/10.59x vs scan; scan default retained.
- [T0027](../../evaluation/T0027-acceptance.md) first real matched BF16 descriptive pilot, S lower NLL but ~24x slower than dense. [T0035](../../evaluation/T0035-acceptance.md) real FP32 S/K/C 7.367579/7.375067/7.497519 NLL; K 5.10x faster than S but 4.80x slower than C in summed update time. No equivalence or frontier win; three seeds, same literary snapshot, actual cost not matched. Next meaningful comparison needs qualified expanded corpus and optimized credible dense baseline, preregistered metrics/margins.

- [T0044](../../evaluation/T0044-disposition.md) first real MPS PPC A0 R2 T512 B1 263 updates V7211, 33.24M params, val NLL 9.202304→2.895596, BPB 6.212276→1.948826, 0.883s/update; evaluation-only recovery after unsupported float64, no matched control or generalization. T0046 prospective matched real MPS, not direct comparison to T0035.

- [T0046](../../evaluation/T0046-disposition.md): one seed, 768 matched updates/338237 labels PPC, SPLOT/dense BPB 1.856124/1.914680, NLL 6.450416/6.654150, mean update 4.621726/.304902 s (15.16×); SPLOT quarterly time 2.763/5.125/5.128/5.471s and driver allocation rising. MAC ratio provisional, validation recovery after timeout; T0048 diagnose, revised T0047 CUDA comparison.

- [T0047](../../evaluation/T0047-disposition.md): real PPC three seed pairs CUDA 768 updates each, mean SPLOT/dense BPB 1.871628/1.917007, NLL 6.504204/6.662316, update sum 168.960/29.560s. [T0048](../../evaluation/T0048-disposition.md): corrected seed42 ideal forward MAC totals 11.46306/11.44877 trillion (ratio .998754); MPS dense-masked candidate 2.85× update speedup, 128 updates BPB 2.161930 vs 2.163944, computes all experts; no sparse compute win/default adoption.

- [T0050](../../evaluation/T0050-disposition.md): one seed, 1,996,938 matched labels, BPB 1.859479/2.049411 and S 5.28x cost. Confounded relative to earlier pilots; sparse execution hypothesis next.

- [T0052](../../evaluation/T0052-disposition.md): matched dispatch equivalence at 931,136 labels, BPB2.218361 both, .88% update-time reduction fails 20% threshold. GDN largest inclusive forward attribution; next changed execution premise under FP32 numerical gates.

- [T0054](../../evaluation/T0054-disposition.md): GDN dominates inclusive backward timings; larger blocks rejected due Muon step errors. Identity removal exact but 1.53% lower update time, fails 20% threshold. Reference retained; proceed to actual matched learning after data gates.

- [T0056](../../evaluation/T0056-disposition.md): first matched 10M, BPB1.603152/1.736223, 5.33x update-time cost, math regression, routing confidence rises but specialization unproven. T0058 replication/causal diagnostics; no further marginal GDN work this cycle.

- [T0058](../../evaluation/T0058-disposition.md): strict replication blocked by 9.777M eligible-reported subset and unresolved archival pins. Expert-ID intervention at 10M +.172652 BPB, not exact physical load match or domain causality. New separate 9M scope and correct intervention diagnostics T0060.

- [T0060](../../evaluation/T0060-disposition.md): fresh matched 9M seed42/43/44 delta BPB -.108307/-.203159/-.093718, mean -.135061, update ratio5.305x. Load-controlled per-call interventions positive; semantic identity ambiguous. T0062 measured time-budget frontier; no further marginal GDN work this cycle.

- [T0062](../../evaluation/T0062-disposition.md): T0061 12/12 bounded CPU supervisor/interlock tests, prototype only; lifecycle/host pressure/allocator enforcement gaps prevent GPU approval. T0062 FP32 chunk64 R2 exact CUDA-graph pool: matched 128 updates, 1024 unique blocks, bitwise model/optimizer, panel BPB2.9784715265 both; mixed median .627628/.421773s (32.8% reduction, 1.488x), fixed B8/T512 .522584/.301777s (42.3%), B2/T2048 .478791/.282616s (41.0%); GDN69.9% of ref T512, 53.25% graph coverage mixed. Reserved memory5.144->7.097GB mixed and6.178->13.176GB T2048, full wall unmeasured, one seed, no default adoption. T0063/#201 supervisor lifecycle/actual launch interlock + CPU-only MTP preparation; T0064/#202 supported opt-in graph integration, bounded capture and sustained matched SPLOT-only training. No standalone dense, 100M or default change.

- [T0064](../../evaluation/T0064-disposition.md): T0063 41/41 CPU/mock tests; live Mac available estimate4.73GiB blocked below6GiB, no real worker or MPS. Actual supervised fresh-process allocator/telemetry linkage incomplete. T0064 explicit default-off GDN graph pool, 512 matched steps/1,782,549 unique content targets, bitwise model/optimizer/RNG and full val BPB2.0192401353 both; median .624052/.407563s (34.69% reduction, 1.531x), full wall489.459/377.186s (22.94% lower, idle-pool eager comparator); T2048 pool12 vs16 saves1.84GB reservation, mixed graph coverage66.88%. First reference heartbeat failure then unapproved rerun preserved, no clean protocol claim. Remaining all-input guards/lifetime/cap/error handling; no default adoption. T0065/#206 actual supervised tiny MPS smoke conditional on strict live gates, CPU tooling if blocked; T0066/#207 narrow graph hardening and real native MTP A2 learning/inference, no standalone dense, 100M or default change.


- [C0033/D0053](../../decisions/D0053-clean-recovery.md): Mac T0088/002 representative actual Nano KDA+ gradients, stable near-zero residual, cache and CPU/MPS cost; no learned quality or new corpus work. Prior T0088 scoped short evidence preserved.


- [C0034 T0088/002](../../evaluation/T0088-attempt-002-disposition.md): cancellation and prefix failure corrected, actual representative CPU/MPS native step and exact resume; MPS B1/T512 3.44/11.08s, pressure-limited larger cases. No quality/adoption; actual SPLOT conditional memory next.


- [C0035 T0090](../../evaluation/T0090-disposition.md): actual SPLOT hybrid conditional memory +3.12% parameters, CPU exact native resume, MPS T512 2.66x slower; strict transaction and cost residual, no learned quality. T0090/002 actual closure.


- [C0036](../../architecture-review/2026-12-04-codex-follow-up.md): actual M0 /002 MPS T512 1.366s vs I0 1.300s (paired median1.17), CPU exact, CUDA/resume residual. #87 separate R2 router +12,288 params, shared experts, distinct hypothesis from I1; M0 late criterion prospective, both outcomes and full trajectory. Preserve KDA+/GDN2 and other recovery candidates.


- C0037: #87/T0091 actual separate R2 router with shared experts and M0 compatibility; no learning claim, preserve all recovery candidates.


- C0038: [Engram-inspired M0](../../architecture-review/2026-12-04-engram.md) retained P0, actual separate R2 routers shared experts +12,288, M0 compatibility, CPU resume21/21, no quality claim. /003 actual accumulated-gradient native trainer and atomic checkpoint; no default adoption.


- C0039: [M0 accumulated trainer](../../evaluation/T0090-attempt-003-disposition.md) actual native CPU/MPS, 22/22 CPU fresh resume, CUDA and partial-window residual. Engram retained P0, next meaningful allocation control; Linux T0092 real fresh I0/dense/R2 through100M independently.

- C0044: [T0092/001](../../../experiments/results/T0092/attempt-001/summary.md) first matched 100M frontier; S 1.452669, D 1.479379, R 1.447377 BPB; R-S -0.005292 [-0.006234,-0.004405], frozen T0091 gate passes via 25M/50M, 100M gain 0.005292; D-S +0.026710; single seed descriptive, no adoption.

- [C0057](../cycles/2026/C0057.md) — T0092 first readout sampled 512/12,991 blocks. T0100 isolates depth on matched targets. Keep separate routers for independent confirmation.

C0058: T0100 completed: paired NTP gain from R2, adverse distant context on T512-trained weights; Mac T0101 routing diversity and offline selective depth. Linux T0095 unchanged. No default adoption.

- T0095/001 2B mature reference (fresh seed42 Nano R2 A2 I0, 36,763,620 params): exact 2,000,000,000 content targets / 139,076 updates; pooled content BPB 4.226769 → 1.400666 (100M) → 1.302535 (250M) → 1.243608 (500M) → 1.190468 (1B) → 1.159173 (1.5B) → 1.145231 (2B). All 32 routed experts active and updated every milestone, zero dead experts; authored panels 9/24 dev and 10/24 held at 2B (100M 0/24 preserved). Wall 419,700s, training 309,033s, 6,471.8 targets/s, peak reserved 7.15GB; all 13 checks passed; no adoption/merge.
