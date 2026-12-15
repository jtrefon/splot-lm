# Native MTP and expert locality

[T0018](../../../experiments/results/T0018/attempt-002/summary.md) D0 baseline and D1/D2 exact trace accepted after rejected first attempt; trained-checkpoint acceptance and latency unexecuted. See [implementation](../../implementation/mtp-benchmark-contract.md), #2 and #6. Expert locality and tier residency are proposals; do not claim measured streaming/offload. Need actual route traces, exact cache controls and measured end-to-end latency before adoption. No production throughput claim.

- [T0043](../../evaluation/T0043-acceptance.md) trained A0 R2 checkpoints available locally, no trained MTP heads inferred. T0045 fixed seed42 P/F/L master/decoded routing and equal-budget cache simulation; no measured PCIe latency/throughput. MTP benchmark separate.

- C0005: T0045 amended to include measured host→device transfer and actual expert compute from reviewed trained checkpoints, not only cache simulation. No production model offload or speed claim; exact numerical gate and synchronized repeated measurements.

- [T0045](../../evaluation/T0045-disposition.md): exact P/F/L seed42 checkpoint/packed identities, 96 forwards, six traces (128 invocation groups each, 5–8 experts/group, 32 unique globally); parser tuple/mapping crash, no locality/hardware metrics. FP32 item size calculation factor two also incorrect. T0047 recover CPU traces and staged corrected GPU measurement, separate group trace vs token routing.

- [T0045/002](../../evaluation/T0045-attempt-002-disposition.md): 96 forwards reproduced six identical private group-trace hashes. P/F/L set agreement .991645/.992736/.991811; 954–971 expert requests per trace, global LRU 0 hits at <=16 units, full 32-unit cache 922–939 hits; serial ordering model only. Hardware helper tuple defect, 12 private activation samples saved. Revised T0047 uses those, zero additional model forwards.

- [T0047](../../evaluation/T0047-disposition.md): zero diagnostic model forwards, 12 saved activation samples, 180 completed measured iterations; mean total FP32 .401ms, CPU-decode FP32 144.241ms, packed-device .464ms. 7.11× smaller transfer bytes, ~3.10× shorter transfer events, not faster total wall. Two corrective recoveries without separate recorded authorization, timing phase caveats; no end-to-end offload.

- [T0066](../../evaluation/T0066-disposition.md): T0065 13/13 CPU/mock tests; live Mac available3.62GiB blocked below6GiB, no real worker/probe/torch/MPS. Fresh child linkage implemented, actual allocator/progress/identity gaps remain; defer GPU qualification until headroom and separate authorization. T0066 graph hardening passed scoped CPU/CUDA checks, default off and not used for A2. Native A2 continuation from exact T0060 5M checkpoint, 384 matched updates/1,405,005 unique content targets; full val A0/A2 BPB1.560333/1.565910 (+0.357%), offset2 accuracy .0153% untrained→14.04%/13.35% at depths1/2, loop+9.54%, one seed. Panel/offset BPB accounting defect identified; accuracy/NLL retained. All 48 paired D0/D1/D2 groups output hashes equal; cache allclose not bitwise. D1 -13.26% and D2 +4.56% median paired decode reduction, below10% target, no adoption. Prompt selection changed after preliminary timing, family independence unverified. T0067/#211 Mac bounded data pipeline/byte accounting; T0068/#212 Linux device-resident greedy and joint recurrent readout/cache optimization on trained A2, fair optimized D0, no retraining/dense/100M. No repeated Mac safety-only task.

- [T0068](../../evaluation/T0068-disposition.md): T0067 16 synthetic tests, offset target accounting and bounded reader prototypes; Mac live gate blocked4.17GiB, no model/GPU, no measured throughput. Reader identity/commit/cap/serialization and metric masks still need actual v4 fixture parity. T0068 device greedy and joint R2 path implemented, 9 CPU tests, frozen16 prompts x2 contexts all five systems exact generated tokens, logits max5.722e-6; 29/32 one-shot cache gate passed, max1.5831e-4 > fixed tolerance and ordinary D0 also fails. No timing; original failure retained. D0038 prospectively separates matched-partition transaction equivalence (unchanged tolerance) from cross-partition FP32 drift with independent same-partition control envelope; no retroactive pass, no default adoption. T0069/#216 Mac transactional input and exact byte metrics; T0070/#217 Linux one bounded transaction qualification and timing only if gates pass. No retraining/dense/100M; future real Mac MPS deferred.

- [T0070](../../evaluation/T0070-disposition.md): T0069 strict offset metrics and reserve/commit v4 reader, actual tiny fixture 9 hosted CPU tests, Mac live gate blocked4.02GiB/abnormal pressure/swap4.18GiB; no real checkpoint eval, throughput or production adoption. T0070 measured joint recurrent D2 on trained A2, 288 runs/96 paired groups all output SHA equal, pooled median decode reduction22.82%, contexts128 -8.39% and512 +26.49%, family median9.22%; all512 outputs same digest. Same-joint replay max2.38e-5, final independent control envelope passed, original one-shot failures3/32 and 3 additional continued-cache failures retained; independent per-round R1/R2 comparison incomplete, no production qualification. D0039 move to sparse execution/residency; T0071/#221 physical expert trace and byte-budget replay, T0072/#222 actual selected B1 decode and residency economics on frozen A2 with natural held continuations. No further broad MTP campaign, new training, dense, 100M or default adoption.

- [T0072](../../evaluation/T0072-disposition.md): T0071 15 hosted CPU synthetic trace/residency tests; Mac blocked3.18GiB/abnormal pressure/swap5.96GiB, no actual replay/GPU. T0072 selected B1/T1 dispatch opt-in measured16.13% paired median decode reduction, 16.26% natural forced; 144/144 repeat-pair output hashes independently verified, 48/48 reported correctness, first-step routing check only. Natural R1/R2 same-position top-k overlap99.62%; cap4 saves36MiB but modeled+0.569ms/token, current72MiB pool all-resident preferred; no integrated offload or general claim. First stage-stale benchmark termination and unapproved corrective rerun plus residency tooling reruns preserved, no protocol-clean claim. D0040 owner requests Linux-only overnight, Mac idle. T0073/#226 fresh A2 three-seed matched I0 none vs I1 convex .20 reinjection, unchanged parameter count, exact eligible9M/arm or prospectively common6M if all-arm budget requires; 7h hard supervised window, no retries, no new data/dense/100M/default change. No local execution without named owner launch.


- [C0033 T0089 disposition](../../evaluation/T0089-review-disposition.md): #271 closed unmerged, no adoption. Sparse ~16% at 6/12/24M, D2 slower on dev; omitted D0038 independent envelope, no default adoption. Correctness gate and sanitized independent prompts before renewed timing.


- [C0034 T0089/002](../../evaluation/T0089-attempt-002-disposition.md): D0038 scoped 48 synthetic cases pass; B1 9–15.03% reduction, D2 slower, no global speed claim; W4 dequantized reference only.


- [C0036](../../architecture-review/2026-12-04-codex-follow-up.md): proposed full-depth anchored greedy D2 (Medusa prior art), no shallow coda/aux, retain core passes; compare existing A2 checkpoints exact D0/shallow/candidate on 4090; estimated operation saving not speedup. Floodgates/TALA/route forecast remain distinct proposals.


- C0037: #264/T0087/004 actual full-depth anchored D2 checkpoint retest; exact D0038 and paired 4090 measurements, no novelty or adoption.


- C0038: [T0087/004](../../evaluation/T0087-attempt-004-disposition.md) full-depth anchored D2 actual implementation and 3 CPU checkpoint smoke tests, CUDA NVML mismatch. Benchmark shallow prefill double counted, full independent controls/timing needed; no measured speedup.
- C0038: [T0087/005](../../../experiments/results/T0087/attempt-005/summary.md) real RTX4090 exactness on pinned I0 6/12/24M; the unchanged D0057 gate is not met: anchored D2 median +4.94% at contexts128/512, worst cell -6.92%, shallow -9.01%, D0038 joint/separate slower. No adoption or speedup claim.


- C0039: anchored D2 actual RTX4090 median reduction4.94% required contexts, worst−6.92%, practical gate fails. Optional retained, retest mature trained checkpoints rather than repeat same suite; native MTP/Floodgates still candidates.

- C0047: T0093/#304 actual Nano R2 contiguous 1M target, two-axis online softmax and packed cache change premise from T0078 query-only tiling; prior failed numerical/cache gates retained. [Spec](../../../experiments/tasks/T0093-ultralong-kv.md), no verified ultra-long capacity or adoption.

- C0048: T0093/001 actual 262144+16 FP8 MPS, 512K interrupted, no actual 1M rung; no learned quality. Prior supervisor not launchable pending corrections. [Review](../cycles/2026/C0048.md), [Mac continuation](../../../experiments/tasks/T0093-attempt-002-ultralong-kv.md), qualified and diagnostic engineering lanes distinct.

- C0049: /002 FP8 diagnostic/BF16 complete 256K+16, actual 493568/524288 guard stop, 1M operator-stopped partials; per-process footprint cap 6144MB, FP8 5415MB at256K. [Review](../cycles/2026/C0049.md), [T0093/003](../../../experiments/tasks/T0093-attempt-003-footprint-precision.md) lower runtime footprint, same full causal attention, independent oracle and safe frontier, no learned claim.
- C0050: /003 stable MoE and bounded MPS allocation layout reduce 128K footprint 4971→1762 MB; 256K dense 2465 MB vs prior 5415; final low 64K+16 at 1253MB. 512K partial 301056; 1M admission blocked by shared-host pressure. [Review](../cycles/2026/C0050.md), [T0093/004](../../../experiments/tasks/T0093-attempt-004-million-token-frontier.md) capacity first with unchanged safety and exactness.
- C0051: /004 actual FP8 diagnostic 1M+16 at 5045 MB; mixed INT8 g64 P/0/0 and P/0/1 V BF16 36/36 runs at 4K/16K, .59635 BF16 bytes; qualified long capacity unmeasured. [Review](../cycles/2026/C0051.md); [next](../../../experiments/tasks/T0093-attempt-005-qualified-long-context.md).
- C0052: /005 stored-code FP64 oracle verified 4K; 16K+ host blocked, label fixed. New opt-in T0094 utility-adaptive retention compares recency, attention history, query-aware page selection and recoverable demotion, without replacing exact T0093. [Review](../cycles/2026/C0052.md).

- [C0057](../cycles/2026/C0057.md) — T0099/001 blocked, MTP EOS count mismatch and shallow error, one-window retention only. T0100 pairs context, unrelated prefixes and standalone depth costs.

C0058: T0100 completed: paired NTP gain from R2, adverse distant context on T512-trained weights; Mac T0101 routing diversity and offline selective depth. Linux T0095 unchanged. No default adoption.

C0059: T0101 offline selective depth passes at 147M only; T0102 investigates exact recurrent state catch-up and measured cost; Linux T0095 unchanged. No adoption.


C0060: T0102 exact catch-up passes, but interior R2 work is not avoided. Router-margin artifact measures vocabulary, not expert routing; claim quarantined. Mac T0103 tests irreversible depth transition and true router margin. Linux T0095 unchanged. No adoption.


C0061: T0103 irreversible depth transition fails joint quality/time gate; expert-axis margin corrected. Park tested adaptive-depth policy, retain recovery candidate. Mac T0104 revisits full-depth anchored A2 using more-trained local checkpoints. Linux T0095 unchanged. No adoption.


C0062: T0104 fails D0038 cache gate; generated second-draft acceptance improves with exposure. Native MTP retained for Linux 1B/2B confirmation. Mac T0105 isolates partition drift and validates transaction/rollback oracle. Linux T0095 unchanged. No adoption.


C0063: T0105 sequential verification passes scoped parity, fails cost gate. Native MTP retained. Owner-authorized seven-hour Mac chained T0106: GDN verification, learned precision-first context retention, optional exact sparse inference. Linux T0095 unchanged. No adoption.


C0064: T0106 blocked by swap growth; Stage B quality invalid (target alignment and post-prefill retention), supervisor gaps. Mac T0107 repairs lightweight safety and causal evaluation before real workload re-admission. Native MTP retained; Linux T0095 unchanged. No adoption.
