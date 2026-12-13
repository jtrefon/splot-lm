# T0103/001 — irreversible depth transition and expert margin

Status: **passed** (structural REP status; not scientific acceptance).

## Answer

Irreversible R2→R1 switching is exact at the chosen depth and does avoid suffix R2 work, but the always-R1 maintenance overhead and the drop in quality determine whether it clears the promotion screen. See the per-policy table below.

## Held-family BPB (147M primary)

| Policy | EN BPB | PL BPB | Pooled BPB | Mean switch |
|---|---:|---:|---:|---:|
| always_r2_single | 1.582298 | 1.890343 | 1.737418 | 128.0 / 128.0 |
| always_r2_dual | 1.582298 | 1.890343 | 1.737418 | 128.0 / 128.0 |
| always_r1 | 1.598516 | 1.904238 | 1.752466 | 0.0 / 0.0 |
| switch25 | 1.594635 | 1.900956 | 1.748888 | 32.0 / 32.0 |
| switch50 | 1.593054 | 1.896956 | 1.746088 | 64.0 / 64.0 |
| switch75 | 1.586943 | 1.892109 | 1.740614 | 96.0 / 96.0 |
| entropy | 1.599017 | 1.904404 | 1.752799 | 1.1 / 0.8 |

## Promotion screen (147M)

| Policy | Pooled Δ | 95% upper | EN Δ | PL Δ | End-to-end speedup | Pass |
|---|---:|---:|---:|---:|---:|---|
| switch25 | +0.011429 | +0.015423 | +0.012363 | +0.010495 | 4.0% | False |
| switch50 | +0.008382 | +0.011975 | +0.010610 | +0.006155 | -8.3% | False |
| switch75 | +0.002923 | +0.004951 | +0.004455 | +0.001392 | -20.4% | False |
| entropy | +0.015286 | +0.019498 | +0.016775 | +0.013797 | 15.9% | False |

## 100M sensitivity (quality only)

| Policy | Pooled Δ | 95% upper | EN Δ | PL Δ |
|---|---:|---:|---:|---:|
| switch25 | +0.010500 | +0.015767 | +0.009976 | +0.011024 |
| switch50 | +0.005692 | +0.008635 | +0.003185 | +0.008200 |
| switch75 | +0.001591 | +0.003357 | -0.000189 | +0.003370 |
| entropy | +0.014740 | +0.020568 | +0.011973 | +0.017508 |

## Expert margin

Corrected expert margins are nonnegative at all reported positions; the fixed-column diagnostic is negative at 63646 positions across layer/pass/language buckets. Vocabulary confidence is reported separately.

100M quality-only passes: switch75; no speed claim is made on 100M.

## Verification

- Supervisor: complete, 269 samples, min memory 68, max RSS 1299513344, disk 107635937280.
- CPU only; no training, default change, checkpoint publication or Linux dependency.

## Limitations

- Teacher-forced only; no generation-trajectory claim.
- One partial 147M checkpoint, one seed and 32 held prose families; descriptive promotion screen only.
- No automatic adoption or follow-up.

