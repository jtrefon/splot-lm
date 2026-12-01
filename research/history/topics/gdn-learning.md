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
