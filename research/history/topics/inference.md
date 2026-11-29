# Native MTP and expert locality

[T0018](../../../experiments/results/T0018/attempt-002/summary.md) D0 baseline and D1/D2 exact trace accepted after rejected first attempt; trained-checkpoint acceptance and latency unexecuted. See [implementation](../../implementation/mtp-benchmark-contract.md), #2 and #6. Expert locality and tier residency are proposals; do not claim measured streaming/offload. Need actual route traces, exact cache controls and measured end-to-end latency before adoption. No production throughput claim.

- [T0043](../../evaluation/T0043-acceptance.md) trained A0 R2 checkpoints available locally, no trained MTP heads inferred. T0045 fixed seed42 P/F/L master/decoded routing and equal-budget cache simulation; no measured PCIe latency/throughput. MTP benchmark separate.

- C0005: T0045 amended to include measured host→device transfer and actual expert compute from reviewed trained checkpoints, not only cache simulation. No production model offload or speed claim; exact numerical gate and synchronized repeated measurements.

- [T0045](../../evaluation/T0045-disposition.md): exact P/F/L seed42 checkpoint/packed identities, 96 forwards, six traces (128 invocation groups each, 5–8 experts/group, 32 unique globally); parser tuple/mapping crash, no locality/hardware metrics. FP32 item size calculation factor two also incorrect. T0047 recover CPU traces and staged corrected GPU measurement, separate group trace vs token routing.

- [T0045/002](../../evaluation/T0045-attempt-002-disposition.md): 96 forwards reproduced six identical private group-trace hashes. P/F/L set agreement .991645/.992736/.991811; 954–971 expert requests per trace, global LRU 0 hits at <=16 units, full 32-unit cache 922–939 hits; serial ordering model only. Hardware helper tuple defect, 12 private activation samples saved. Revised T0047 uses those, zero additional model forwards.

- [T0047](../../evaluation/T0047-disposition.md): zero diagnostic model forwards, 12 saved activation samples, 180 completed measured iterations; mean total FP32 .401ms, CPU-decode FP32 144.241ms, packed-device .464ms. 7.11× smaller transfer bytes, ~3.10× shorter transfer events, not faster total wall. Two corrective recoveries without separate recorded authorization, timing phase caveats; no end-to-end offload.
