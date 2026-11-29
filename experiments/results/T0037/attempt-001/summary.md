# T0037 attempt-001 — expert-first W4A32 QAT correctness and packed format

Task T0037 (IMP), issue #130, parents #126/#7/#85/#125. Base `e3bbf4188813e3acf65ddffd8da31f00b15038c2`; tested `3b6b9a5fd31a4d0eea285d886f8610c2665a0b33`; branch `feat/T0037-expert-qat-attempt-001`. Overall: **passed** — opt-in FP32 chunk64 expert-only W4A32 QAT implementation, packed decoder, CPU gates, four bounded CUDA processes and comparison passed. No real data, native INT4, FP8 combination, installation, default adoption or sustained training.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `preflight.json`, `source-files.json`, `execution.log` |
| quantizer | passed | `quantizer.json`, `unit-tests.txt`, `correctness.json` |
| packed | passed | `packed-format.json`, `quantizer.json`, `correctness.json` |
| correctness | passed | `correctness.json`, `unit-tests.txt`, `execution.log` |
| cuda | passed | four `run-*.json`, `cuda-comparison.json`, `execution.log` |
| handover | passed | `summary.md`, `execution.log`, `probe-failure.json` |

## Implementation

- Optional `training.qat` policy selects all physical routed-expert `gate`, `up`, `down` linears in the FP32 chunk64 SPLOT path. No shared experts, router, attention, norms, embeddings/head, recurrence state or MTP are selected.
- Symmetric group64 along input, FP32 detached `max(abs)/7` scales, zero-group scale 1, nearest-even round/clamp to `[-7,7]`, tail zero padding, FP32 master weights and identity STE.
- NaN/Inf, active autocast, non-FP32 weights and nonzero scale underflow fail closed. QAT requires FP32 chunk64 SPLOT; BF16/FP8/dense/scan configs are rejected.
- No new parameters/state_dict entries. Explicit QAT policy is in config/checkpoint identity; absent QAT preserves legacy config/report/state behavior. Cross-mode/policy resume is rejected before mutation.
- Packed format: deterministic low-nibble-first signed two's-complement codes and little-endian FP32 scales with canonical metadata; independent stdlib decoder rejects malformed/truncated/noncanonical/invalid code/scale/tail artifacts. Private artifact only, metadata/SHA-256 published.

## CPU correctness

- Full CPU CI: **37 scripts, 44 REP reports**, exit 0.
- QAT component/packed/model suite: **11/11** — hand codes/ties/tail/zero/multirow, NaN/Inf/underflow, STE exactness, detached scales, deterministic repeats, exact independent decode/dequant, 96 selected modules, unselected shared path unchanged, optimizer partition exhaustive/disjoint, finite update, no stale cache, fake-quant vs unpack/dequant logits max abs ≤1e-5 and relative L2 ≤1e-6 with exact top2 sets.
- QAT CLI suite: **2/2** — same-mode 4 vs2+2 resume exact for model/optimizer/RNG/non-timing history/validation; cross-mode QAT-off resume rejected with unchanged checkpoint; BF16/FP8/scan configs rejected before output.
- Negative malformed packed cases and zero/constant/tail boundaries are recorded in `correctness.json`/`unit-tests.txt`.

## Quantized footprint

| Item | Value |
|---|---:|
| Selected tensors | 96 routed-expert linears |
| Selected parameters | 18,874,368 / 36,763,620 (51.3398%) |
| Ideal selected bytes at 4+32/64 bits/weight | 10,616,832 |
| Actual selected packed bytes | 10,627,991 |
| Whole-model ideal bytes if all weights W4A32 | 20,679,537 |
| Packed SHA-256 seed42 / seed43 | `bed3b5a0d129edf52d7222eb9a8530b8f7367f59a85e7338b733a5c4fed58aca` / `5458e4706470110e9892eac18a4d5371c30e0b260c9dd18b6a42b29b1c2a0221` |

## CUDA (four fresh processes, one complete update each)

| Seed | Arm | Loss total | End-to-end s | Peak allocated B | Peak reserved B | QAT tensors |
|---:|---|---:|---:|---:|---:|---:|
| 42 | ref | 9.808840 | 0.521849 | 754,585,600 | 853,540,864 | — |
| 42 | QAT | 9.802151 | 0.631087 | 905,583,616 | 1,002,438,656 | 96 |
| 43 | ref | 9.772181 | 0.529060 | 754,588,160 | 853,540,864 | — |
| 43 | QAT | 9.771316 | 0.586336 | 905,583,104 | 1,004,535,808 | 96 |

All four exit 0; parameter inventory same `36,763,620`; QAT selected fraction `0.513398`. Natural route top2 agreement is `85.742%/87.109%` by seed (no route-equality gate); router loads/margins are recorded in `cuda-comparison.json`. QAT forward/update overhead is observed but no speed, memory-saving, native-kernel or learning claim is made.

## Process notes and limitations

- The first seed42 reference CUDA invocation failed **before any update** because the probe generated V32768-range token IDs for a V16384 model; it produced no run JSON. The probe was corrected to a V16384 case builder, committed as `3b6b9a5fd31a4d0eea285d886f8610c2665a0b33`, and all four recorded CUDA processes ran from that exact SHA. The failure is preserved in `probe-failure.json`; no model/policy/gate changed and no numerical gate was rerun after a failure.
- One synthetic update per fresh process, two seeds; no convergence, held-test, generalization, energy, native INT4, deployed-memory or default-adoption claim.
- QAT artifact and routes remain private; no raw corpus, tensors, routes, checkpoints or private paths are published.
- Scan default, native FP8 and BF16 paths remain unchanged.

## Handover

Validator command:

```bash
python3 tools/rep/validate_result.py experiments/results/T0037/attempt-001 \
  --task T0037 \
  --source 3b6b9a5fd31a4d0eea285d886f8610c2665a0b33 \
  --checks environment,quantizer,packed,correctness,cuda,handover
```

Validator output is reported in the PR body after exact-head packaging. T0037 remains open; no merge, closure or next task.
