# T0101/001 — recurrent expert diversity and conditional depth

**Task:** T0101/001 · issue #335 · **Class:** IMP+VAL
**Instruction commit:** `4e2373637fc2f1825cec15473230c0bd795ff4f3`
**Tested/source commit:** `7ab0572211cac7b143c1a0adaa9baf7533bd7d8c`
**Host:** Apple M4, 16 GiB, macOS arm64 · **Device:** CPU
**Attempt:** 001 · **Status:** **blocked**
**UTC start/deadline:** 2026-12-13T18:59:39Z / 2026-12-13T21:22:55Z

## Outcome

This screen measures whether the second recurrent pass changes expert routing in a way associated with its NLL gain, and whether R1 confidence can selectively skip R2 at matched quality. It is offline and hypothetical; no adaptive decoder is implemented and no latency or default claim follows.

## Routing diversity

Per-layer 0/1/2 overlap, Jaccard, entropy/load/utilization, selected weight and margin changes, and the 100-permutation shuffled reference are in `routing.json` and `shuffled.json`.

## Selective-depth candidates

| checkpoint | candidate | EN exit | PL exit | pooled Δ BPB | upper 95% | gate |
|---|---|---:|---:|---:|---:|---:|
| 147m | always_r1 | 1.000 | 1.000 | +0.015048 | +0.019287 | no |
| 147m | always_r2 | 0.000 | 0.000 | +0.000000 | +0.000000 | no |
| 147m | entropy_0.10_147m | 0.105 | 0.070 | -0.000025 | -0.000001 | no |
| 147m | entropy_0.25_147m | 0.269 | 0.216 | +0.000496 | +0.001353 | no |
| 147m | entropy_0.50_147m | 0.509 | 0.479 | +0.002010 | +0.004277 | yes |
| 147m | entropy_0.75_147m | 0.748 | 0.731 | +0.009142 | +0.013503 | no |
| 147m | margin_0.10_147m | 0.096 | 0.076 | -0.000322 | -0.000045 | no |
| 147m | margin_0.25_147m | 0.278 | 0.220 | +0.000741 | +0.001853 | no |
| 147m | margin_0.50_147m | 0.504 | 0.490 | +0.002613 | +0.005102 | no |
| 147m | margin_0.75_147m | 0.768 | 0.753 | +0.007528 | +0.011741 | no |
| 147m | entropy_0.10_own | 0.105 | 0.070 | -0.000025 | -0.000001 | no |
| 147m | entropy_0.25_own | 0.269 | 0.216 | +0.000496 | +0.001353 | no |
| 147m | entropy_0.50_own | 0.509 | 0.479 | +0.002010 | +0.004277 | yes |
| 147m | entropy_0.75_own | 0.748 | 0.731 | +0.009142 | +0.013503 | no |
| 147m | margin_0.10_own | 0.096 | 0.076 | -0.000322 | -0.000045 | no |
| 147m | margin_0.25_own | 0.278 | 0.220 | +0.000741 | +0.001853 | no |
| 147m | margin_0.50_own | 0.504 | 0.490 | +0.002613 | +0.005102 | no |
| 147m | margin_0.75_own | 0.768 | 0.753 | +0.007528 | +0.011741 | no |
| 147m | random_0.10 | 0.102 | 0.102 | +0.001275 | +0.002626 | no |
| 147m | random_0.10 | 0.102 | 0.102 | +0.001275 | +0.002626 | no |
| 147m | random_0.25 | 0.250 | 0.250 | +0.004543 | +0.006844 | no |
| 147m | random_0.25 | 0.250 | 0.250 | +0.004543 | +0.006844 | no |
| 147m | random_0.50 | 0.500 | 0.500 | +0.008680 | +0.012421 | no |
| 147m | random_0.50 | 0.500 | 0.500 | +0.008680 | +0.012421 | no |
| 147m | random_0.75 | 0.750 | 0.750 | +0.010757 | +0.014589 | no |
| 147m | random_0.75 | 0.750 | 0.750 | +0.010757 | +0.014589 | no |
| 100m | always_r1 | 1.000 | 1.000 | +0.015919 | +0.021610 | no |
| 100m | always_r2 | 0.000 | 0.000 | +0.000000 | +0.000000 | no |
| 100m | entropy_0.10_147m | 0.089 | 0.061 | +0.000022 | +0.000030 | no |
| 100m | entropy_0.25_147m | 0.244 | 0.181 | +0.000632 | +0.001091 | no |
| 100m | entropy_0.50_147m | 0.477 | 0.462 | +0.003487 | +0.005659 | no |
| 100m | entropy_0.75_147m | 0.745 | 0.682 | +0.010001 | +0.014702 | no |
| 100m | margin_0.10_147m | 0.098 | 0.101 | -0.000118 | +0.000146 | no |
| 100m | margin_0.25_147m | 0.264 | 0.198 | +0.000227 | +0.001031 | no |
| 100m | margin_0.50_147m | 0.473 | 0.484 | +0.004403 | +0.006971 | no |
| 100m | margin_0.75_147m | 0.755 | 0.774 | +0.009996 | +0.013467 | no |
| 100m | entropy_0.10_own | 0.091 | 0.084 | +0.000239 | +0.000616 | no |
| 100m | entropy_0.25_own | 0.254 | 0.210 | +0.000549 | +0.001178 | no |
| 100m | entropy_0.50_own | 0.498 | 0.472 | +0.003551 | +0.005811 | no |
| 100m | entropy_0.75_own | 0.739 | 0.740 | +0.009723 | +0.014500 | no |
| 100m | margin_0.10_own | 0.093 | 0.085 | -0.000161 | +0.000050 | no |
| 100m | margin_0.25_own | 0.259 | 0.216 | +0.000450 | +0.001308 | no |
| 100m | margin_0.50_own | 0.485 | 0.503 | +0.004951 | +0.007434 | no |
| 100m | margin_0.75_own | 0.744 | 0.759 | +0.009540 | +0.013013 | no |
| 100m | random_0.10 | 0.102 | 0.102 | +0.001510 | +0.002657 | no |
| 100m | random_0.10 | 0.102 | 0.102 | +0.001510 | +0.002657 | no |
| 100m | random_0.25 | 0.250 | 0.250 | +0.004196 | +0.007190 | no |
| 100m | random_0.25 | 0.250 | 0.250 | +0.004196 | +0.007190 | no |
| 100m | random_0.50 | 0.500 | 0.500 | +0.007958 | +0.011031 | no |
| 100m | random_0.50 | 0.500 | 0.500 | +0.007958 | +0.011031 | no |
| 100m | random_0.75 | 0.750 | 0.750 | +0.012128 | +0.016595 | no |
| 100m | random_0.75 | 0.750 | 0.750 | +0.012128 | +0.016595 | no |

Exploratory gate any_pass: **True**. The gate requires a one-sided 95% upper bound <=0.005 pooled and <=0.01 per language, with at least 25% assessment exits per language. All candidates are reported; this is not a multiple-testing confirmation.

## Verification

- Checks: `{"cost_model": "passed", "diversity": "passed", "identity": "passed", "panel": "passed", "parity": "passed", "preservation": "passed", "privacy": "passed", "regression": "blocked", "resource_safety": "passed", "routing_oracle": "passed", "selective_quality": "passed", "split_integrity": "passed", "uncertainty": "passed"}`
- Worker stop: `{"finished_utc": "2026-12-13T19:00:37Z", "reason": null, "status": "complete"}`

## Limitations

- One seed, one T512-trained partial trajectory, prose dev only.
- Token-wise selection ignores recurrent state/cache dependence and actual implementation cost.
- Routing associations are not causal routing benefit.
- No 1B, long-context, production, latency or general claim.

## Next action

No merge, adoption, default change, adaptive decoder or automatic next task. A follow-up requires a reviewed specification and owner authorization.
