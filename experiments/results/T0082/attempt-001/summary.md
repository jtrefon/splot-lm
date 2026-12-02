# T0082 attempt-001 — scale-validity corpus and matched 6/12/24M trajectory

- **Task:** T0082 DATA+EXP+VAL, issue #248, D0046/#8/#85/#87/#10.
- **Tested source:** `3f3ab232fee38839778a550ff6ddf155bf004eb6`.
- **Task commit:** `61bc3ac3ba18babce702687530cf8e0e8b64db29`.
- **Branch:** `research/T0082-scale-validity-attempt-001`.
- **Window:** launch `2026-12-02T13:08:00Z`; completed `2026-12-02T16:55:14Z`; **13,634 s** of the 21,600 s hard window, 7,966 s before deadline.
- **Outcome:** corpus gate **passed** at 33.90M admitted targets; both matched arms completed the 6/12/24M trajectory. I1 is descriptively worse at every threshold; no architecture adoption.

## Corpus qualification

The build reused the local T0053 reservoir and added bounded DGT, PPC, OpenStax and PLOS text under the reviewed source/rights caps. All test text stayed sealed and was not read for training or panel selection.

| Quantity | Actual |
|---|---:|
| Admitted BPE16k train content targets | **33,904,688** |
| Admitted train content bytes | 124,035,917 |
| Train documents | 11,398 |
| Validation documents / blocks | 2,146 / 4,755 |
| Shared train/validation domains | **11** |
| PL share of train content bytes | **50.80%** |
| Social-science share | **48.81%** |
| PPC share | **20.86%** |
| Held PL / EN validation bytes | 2,569,750 / 3,153,867 |
| Held panel | 160 blocks / 11 domains |
| Candidate reservoir shortfall vs 100M target | **66,095,312 targets** |

The 100M candidate-reservoir target was not met; the reviewed spec explicitly allows the ≥30M admitted pilot with the shortfall reported. No new corpus was substituted after measurement. The T0060 BPE16k tokenizer `4a79f541…` was verified and not refit. Frozen stream manifest `55c97122…`; raw/canonical panel hashes are in `corpus.json`. Corrected T0069 panel accounting has zero invalid/unexpected labels.

## Matched trajectory

Fresh I0 (none) and I1 (convex 0.20) A2 arms, seed 42, identical 6,141-update/24,002,598-target order and initialization; checkpoints at first-batch 6,001,659 / 12,003,845 / 24,002,598 targets. Independent 2+2 resume is exact for both arms. No schedule restart.

Full-validation content-only NTP BPB:

| Targets | I0 | I1 | I1 relative |
|---:|---:|---:|---:|
| 6M | 1.876802 | 1.897725 | **−1.115%** |
| 12M | 1.583784 | 1.590825 | **−0.444%** |
| 24M | **1.398537** | **1.406818** | **−0.592%** |

Both arms improve strongly with scale. The descriptive log-scale slopes are −0.2122 (I0) and −0.2159 (I1). I1 is worse at all three thresholds. The final group bootstrap over 27 held groups is mean −0.523% with 95% interval [−1.071%, +0.118%]; the domain/language bootstrap over 11 cells is mean −0.135% [−1.147%, +1.230%]. This is one seed; no significance, architecture rejection or adoption claim.

## Secondary measurements

- Corrected panel NTP BPB at 24M: I0 1.763116, I1 1.751994; offset2 depth-2 BPB 2.548704 / 2.578806.
- R1/R2 exact-set overlap falls with training (I0 66.61→61.71%; I1 69.59→64.46%) but is not a quality claim.
- Panel accounting: 72,083 offset-1 content labels / 198,086 bytes; 71,923 offset-2 / 197,671 bytes; zero invalid/unexpected.
- Cost: I0 5,111 s total (training+eval), I1 5,041 s; peak owned GPU 7.33 GB, RSS 2.78 GB; acquisition network 2.01 GB; scratch 7.18 GB; no OOM/pressure.
- A long-range retrieval probe was **not run** because no probe was predeclared before training; no post-hoc probe was fabricated. This is an explicit limitation.

## Limits

- One seed, one corpus mixture, one 24M horizon; descriptive engineering trajectory only.
- The 100M candidate-reservoir target is short by 66.1M; the pilot is qualified only by the ≥30M admitted gate.
- New DGT/PPC/OpenStax/PLOS text is local-only; only sanitized metadata, source registry, counts and hashes are published.
- No test split evaluation, 100M-per-arm training, standalone dense control, default adoption, merge or automatic next task. The original T0073 negative result is preserved.
