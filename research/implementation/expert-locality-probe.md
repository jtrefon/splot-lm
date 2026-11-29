# Trained-checkpoint expert routing and locality probe

2026-11-29 | T0045 / issue #151 | VAL+IMP | Local private checkpoints only

## Scope

`tools/expert_locality_probe.py` operates on the exact seed42 P/F/L T0043
checkpoints and the T0043 T0016 validation blocks. It performs:

1. checkpoint byte/SHA verification and GPU-derived packed-artifact verification;
2. exactly 96 validation block forwards (3 checkpoints x master/deployed x 16
   blocks), with master restore after deployed evaluation;
3. aggregate routing diagnostics, including master/deployed natural top2
   agreement and per-physical-block/logical-pass reuse;
4. deterministic CPU cache replay at routed-block invocation granularity;
5. after those gates pass, bounded isolated CUDA transfer/decode/expert-compute
   measurements on the first 12 canonical physical experts only.

No training, optimizer update, full-model offload, test evaluation, source-model
change, installation, download or raw-data publication is performed.

## Checkpoint and representation identity

- Checkpoint bytes and SHA-256 must match
  `experiments/results/T0043/attempt-001/checkpoint-inventory.json`.
- Packed artifacts are re-derived from the loaded checkpoint on CUDA. The GPU
  derivation must match the recorded packed SHA-256 exactly; CPU quantization
  can differ at FP32 rounding boundaries and is not used as the hardware
  artifact.
- The model is the FP32 chunk64 Nano A0 config, eval/no-grad, deterministic
  algorithms, TF32 disabled. The master parameter digest is checked before and
  after temporary installed deployed weights. No optimizer is constructed.
- Master and deployed validation NLLs must match the stored T0043 seed42 values
  within absolute mean `1e-5`; 5,250 validation labels must be present.

## Routing

Routing keys from `RecurrentOutput.routing` are mapped as:

```
('C', logical_pass, physical_block) -> physical expert key physical_block*8+expert
```

Only aggregate data are retained:

- natural ordered and set top2 agreement between master and deployed;
- top2-top3 margins, expert loads, dead counts and entropy;
- per-validation-block, per-physical-block and per-logical-pass loads/sets;
- logical-pass overlap/reuse for each physical block.

No raw token IDs, text, logits, tensors or per-token routes are published. The
private trace contains only invocation groups and unique physical expert IDs,
with hash/bytes reported.

## CPU replay

The replay sequence is the actual 16-block validation order, with routed-block
invocation groups in model order and ascending global physical expert IDs within
each group. It compares:

- cold no-cache;
- exact LRU with no future prefetch;
- offline Belady lower bound;

at capacities 1/2/4/8/16/32 whole experts. FP32 expert weights and actual W4
code+scale payload are accounted separately; equal-expert-unit and
equal-byte-budget comparisons are distinct, and artifact header overhead is
reported separately. Replay is not measured transfer latency or deployment
performance.

## Hardware measurement

After routing and replay gates pass, the first 12 canonical physical experts
(not chosen by result) are measured using activation rows captured during the
already authorized P validation forwards (max 16 rows/expert; raw activations
private). For each expert and each of three formats:

1. FP32 master weights: pageable host-to-device transfer + FP32 GEMM;
2. packed CPU decode: strict decoder to FP32, host-to-device transfer + FP32 GEMM;
3. packed device decode: exact code+scale host-to-device transfer, independent
   tensor decode on CUDA + FP32 GEMM.

One warmup and five measured repetitions per expert/format (180 measured, 216
including warmup). The device decoder must match the strict CPU decoder before
measurement. Outputs are compared to the same correct reference (master for
FP32; strict dequantized for packed) with `max_abs <= 1e-5 + 1e-5*max_abs(ref)`.
CUDA events and synchronized wall timings are recorded separately. Extra GPU
staging is bounded at 2 GiB. No native INT4 kernel, transfer-latency deployment
claim, throughput extrapolation or raw-weight publication is made.

## Evidence

The probe writes aggregate `routing.json`, `locality.json`, `hardware.json`,
`probe.json`, and private trace/artifact/activation hashes/bytes. The REP
package includes configs, dataset/checkpoint pins, tests, hosted CPU CI and the
exact tested source SHA.

**Coordinator C0006:** [T0045 disposition](../evaluation/T0045-disposition.md). Blocked; no locality or hardware measurements accepted. `_parse_packed` returns (metadata, records), caller passes tuple; FP32 item size has factor-two error, actual 589824 parameters/expert ×4=2359296 B, packed code+scale 331776 B/expert. T0047 corrects and qualifies phase orchestration, recovers old group traces and runs renewed bounded diagnostic. No real offload/latency claim.

**C0007:** [T0045/002](../evaluation/T0045-attempt-002-disposition.md) fixes size/parser and persists six exact matching group trace hashes, routing and replay. Hardware remains blocked on three-pair vs six-scalar unpack; saved activation SHA permits zero-model-forward recovery. Serial LRU thrashing at <=16 units and offline bound are not actual simultaneous residency or measured traffic. Revised T0047.
