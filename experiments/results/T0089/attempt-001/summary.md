# T0089 attempt-001 — checkpoint-first retests, W4 PTQ, qualified pilot corpus and 24M QAT

- **Issue:** [#268](https://github.com/jtrefon/splot-lm/issues/268); task `3a62db23bd21cce90ef88998ea813e76d3b1dbc3`; tested source `f516aa7ba51eedea13e25823965133afc1982ff2`.
- **Status:** passed for the named T0089 scope; single seed and descriptive only.
- **No training on sealed test text, no public weights/raw text, no default adoption.**

## A. Existing-checkpoint MTP and sparse dispatch

| Checkpoint | Sparse decode reduction | Sparse exact failures | D2-joint median | D2-separate median |
|---|---:|---:|---:|---:|
| 6M | 0.1600 | 0 | -0.1423 | -0.3544 |
| 12M | 0.1605 | 0 | -0.1779 | -0.4366 |
| 24M | 0.1598 | 0 | -0.0473 | -0.3541 |

Sparse dispatch clears the 10% target at all three checkpoints with exact greedy
identity. D2 joint and separate are slower on this dev set; that negative timing
result is retained. MTP offset-2 diagnostics improve with training:

| Checkpoint | Final NTP NLL | Offset2 depth-1 NLL / acc | Offset2 depth-2 NLL / acc |
|---|---:|---:|---:|
| 6M | 3.8460 | 6.1132 / 0.1654 | 6.0430 / 0.1706 |
| 12M | 2.6359 | 5.5115 / 0.1732 | 5.3883 / 0.1849 |
| 24M | 2.1123 | 4.6980 / 0.2865 | 4.4214 / 0.3216 |

## B. Expert W4A32 PTQ

| Checkpoint | Master BPB | Deployed BPB | Delta | Route top-1 | Decode identity | Packed bytes |
|---|---:|---:|---:|---:|---:|---:|
| 6M | 1.569806 | 1.570586 | 0.000780 | 0.9703 | 12/16 | 10627991 |
| 12M | 1.230032 | 1.230263 | 0.000231 | 0.9607 | 8/16 | 10627991 |
| 24M | 1.117462 | 1.119071 | 0.001609 | 0.9524 | 9/16 | 10627991 |

The payload is a dequantized FP32 reference; there is no native INT4 kernel and
no resident-VRAM reduction. Deployed peak memory was higher than master.

## C. Qualified pilot corpus

| Quantity | Actual | Gate |
|---|---:|---:|
| Unique packed train targets | **30438172** | ≥27,000,000 |
| Train content bytes | 111510677 | — |
| Train / validation documents | 11620 / 2024 | — |
| Shared domains | 8 | ≥8 |
| PL natural-language bytes | 0.4764 | 0.35–0.65 |
| Social tokens / bytes | 0.4346 / 0.4993 | ≤0.50 |
| PPC tokens | 0.1510 | ≤0.25 |
| Held PL / EN bytes | 2128003 / 1790926 | ≥100,000 |

The independent oracle passed every packed label, mask, byte-offset, count,
family-isolation and uniqueness check. DGT-TM was re-admitted only after a
nonempty, relevant JRC rights evidence digest; CPython and NASA remain excluded.
The broader 110M corpus target remains open; it was not a prerequisite for this
distinct 24M mechanism study.

## D. Fresh 24M P/F/L QAT

All arms started from the same 36,763,620-parameter digest, used the same plan
and optimizer partition, and completed 6,178 steps / 24,002,852 targets.

| Arm | 12M master / deployed BPB | 24M master / deployed BPB | 24M packed bytes |
|---|---:|---:|---:|
| P (FP32 then PTQ) | 1.267169 / 1.267509 | 1.127396 / 1.128442 | 10627991 |
| F (QAT from 0) | 1.271506 / 1.273090 | 1.111547 / 1.112205 | 10627991 |
| L (switch 5,560) | 1.267169 / 1.267509 | 1.127714 / 1.129684 | 10627991 |

Paired fixed-seed **group-component** bootstrap (10,000 draws, pooled bytes),
24M deployed:

| Contrast | Mean ΔBPB | 95% interval | Fraction > 0 |
|---|---:|---:|---:|
| F − P | -0.017187 | [-0.059116, 0.002154] | 0.0948 |
| L − P | 0.001312 | [-0.004551, 0.008469] | 0.6316 |

F has the lowest point-estimate held BPB, but its group-bootstrap interval
crosses zero; L is inconclusive/slightly worse. The experiment is single-seed
and descriptive only; no threshold was frozen and no adoption is claimed.
The block-level bootstrap, per-domain/language diagnostics and deployed-minus-
master intervals are in `analysis.json`.

## E. Cost and limits

Training wall (two supervisor segments per arm): P ≈ 4,881 s; F ≈ 4,950 s;
L ≈ 4,715 s. Peak allocated device memory ≤ 870558720 bytes.
Corpus construction ≈ 244 s plus 33 s oracle; common data work is reported
separately from arm training. No OOM, pressure or telemetry loss occurred.

Limitations: one seed; no 110M corpus; no native INT4 kernel or VRAM reduction;
no capability probe; cross-partition D0038 envelope not separately run. The
same-partition logit/cache/route/forced exactness tests passed. No default
adoption, merge or automatic next task.
