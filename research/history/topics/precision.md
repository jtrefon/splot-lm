# Precision, optimizer and QAT

- [T0007](../../../experiments/results/T0007/attempt-001/summary.md) native Ada FP8 GEMMs qualified; T0009 selected projection autograd and T0011/T0012 synthetic Muon/context evidence. Not entire FP8 model or native FP4. [T0017](../../../experiments/results/T0017/attempt-002/summary.md) real pilot feasibility with [procedural exceptions](../../../experiments/results/T0017/review-supplement-001/summary.md).
- [T0020 review](../../evaluation/T0020-acceptance.md): reuse-disabled FP8 slower than BF16 synthetic updates; modest reserved-memory reduction. Reopen after controlled optimized kernel/reuse change, matched quality and cost. Do not conflate QAT and native low-precision computation.
- [T0037 disposition](../../evaluation/T0037-disposition.md): opt-in expert W4A32 fake quant prototype, 96 tensors, 18,874,368 selected weights; 10,627,991 B packed. Synthetic four corrected runs reported finite; decoder strictness and unauthorized corrective retry prevent complete qualification. T0039 first; compare PTQ/from-start/late only after qualification. No learning or deployment memory advantage established.

- [T0039](../../evaluation/T0039-acceptance.md): strict codec, atomic wrapping, exact scheduled resume, fresh four-case CUDA requalification. Same route differences and losses as T0037, mean ref/QAT 0.53667/0.57834 s; no generalizable speed/learning claim. Compare fixed token budget and deployed byte-normalized loss after stream CLI qualification (T0041).

- [T0041](../../evaluation/T0041-acceptance.md): identical synthetic 10-update arms, deployed NLL PTQ/from-start/late 4.753048/4.748992/4.752782; 12 validation labels, one seed; no learning conclusion. T0043 uses T0016 exact approved pilot, matched 128-update budgets and three seeds; T0036 expanded corpus remains blocked.

- [T0043](../../evaluation/T0043-acceptance.md): real T0016 3 paired seeds/128 updates, deployed PTQ/F/L NLL 7.374934/7.354321/7.375651; F−P mean −0.020613, SD .034239, two lower/one higher; L−P +.000717; F +15.28% update time. PTQ master reproduces T0035 K exactly. Same 82,184,999 B mixed theoretical weights; no superiority/native INT4/adoption. T0045 route diagnostic, no repeat learning until changed corpus/budget and preregistered design.


- [C0033 T0089 disposition](../../evaluation/T0089-review-disposition.md): #271 closed unmerged, no adoption. 24M P/F/L seed42, F lower by ~1.44% on 64-block panel, group interval crosses zero; nats/byte mislabeled BPB; full qualified held evaluation required, not another pretraining run. W4 storage only; no native INT4.


- [C0034 T0089/002](../../evaluation/T0089-attempt-002-disposition.md): Full 3663-block corrected BPB P/F/L24M1.381887/1.377649/1.380999, group interval crosses zero, single seed. W4 storage only. No adoption; confirm after independently qualified corpus.


- C0035: 161M technical corpus does not yet authorize 100M or QAT learning; admission closure required. Existing QAT and packed-weight conclusions unchanged.


- C0036: QAT/FP8/packed weights remain recovery candidates; 141M technical reservoir and failed quota plan do not authorize new training. No new precision result or adoption.

- C0047: T0093/#304 Mac explicit scaled FP8 E4M3 KV storage vs BF16, INT8 and conditional INT4; training FP8 and GDN FP32 unchanged. No measured KV precision/quality conclusion; new spec [T0093](../../../experiments/tasks/T0093-ultralong-kv.md).

- C0048: actual FP8 KV 256K MPS scoped engineering, /001 BF16-control mismatch and attention proxy invalidate fidelity qualification (original negatives preserved). [Review](../cycles/2026/C0048.md); [T0093/002](../../../experiments/tasks/T0093-attempt-002-ultralong-kv.md) direct matched BF16 and grouped FP8/INT8, unchanged precision gates.

- C0049: /002 direct BF16 paired screening negative (FP8 g64/g32 2/12, INT8 g64/g32 7/12), all sampled attention gates and 54.55% KV bytes but logits fail. [Review](../cycles/2026/C0049.md); [T0093/003](../../../experiments/tasks/T0093-attempt-003-footprint-precision.md) localizes route/state/precision error, group16 and selective mixed precision, unchanged gates, no adoption.
- C0050: /003 P/0/0 V dominant, P/0/1 secondary; forced routes recover ~81% FP8/~92% INT8 mixed error, ~2% FP8 outlier, GDN drift; selective V BF16 passes seed42 but not held-out complete gate. [Review](../cycles/2026/C0050.md), [T0093/004](../../../experiments/tasks/T0093-attempt-004-million-token-frontier.md) separate capacity and prospective precision confirmation.
- C0051: /004 actual FP8 diagnostic 1M+16 at 5045 MB; mixed INT8 g64 P/0/0 and P/0/1 V BF16 36/36 runs at 4K/16K, .59635 BF16 bytes; qualified long capacity unmeasured. [Review](../cycles/2026/C0051.md); [next](../../../experiments/tasks/T0093-attempt-005-qualified-long-context.md).
- C0052: /005 stored-code FP64 oracle verified 4K; 16K+ host blocked, label fixed. New opt-in T0094 utility-adaptive retention compares recency, attention history, query-aware page selection and recoverable demotion, without replacing exact T0093. [Review](../cycles/2026/C0052.md).
