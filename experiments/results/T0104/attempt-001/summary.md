# T0104/001 — native A2 full-depth anchored decode retest

Status: **failed** (structural REP status; not scientific acceptance).

## Answer

This is an exposure-weight Mac screen, not a mature-model qualification. The native MTP architecture is retained regardless of this result; a negative screen is scoped to the checkpoint/device/implementation and must not be read as grounds for removing native MTP.

## Exactness

- Token/count/route exactness: 147M 32/32; 100M 32/32.
- D0038 envelope: 147M 24/32; 100M 29/32.
- Forced real-weight accept/reject/EOS/budget=1/document-reset fixtures: pass.

## Actual generated acceptance (D2 anchored)

| Checkpoint | Context | Cells | Proposed | Accepted | Second verified | Second accepted | Conditional | Rejected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 147M | 128 | 16 | 397 | 318 | 196 | 117 | 0.5969 | 79 |
| 147M | 512 | 16 | 403 | 314 | 200 | 111 | 0.5550 | 89 |
| 100M | 128 | 16 | 423 | 309 | 209 | 95 | 0.4545 | 114 |
| 100M | 512 | 16 | 421 | 309 | 207 | 95 | 0.4589 | 112 |

## Timing (paired, warmed, 5 repeats)

| Checkpoint | Context | Decode median reduction | Worst cell | End-to-end median reduction | Worst cell |
|---|---:|---:|---:|---:|---:|
| 147M | 128 | -7.05% | -30.47% | -7.00% | -27.77% |
| 147M | 512 | -12.16% | -29.39% | -10.22% | -22.25% |
| 100M | 128 | -20.29% | -55.39% | -18.94% | -49.82% |
| 100M | 512 | -17.14% | -54.20% | -13.57% | -39.12% |

## Promotion gate (147M primary)

- 128 median decode reduction: -7.05%
- 512 median decode reduction: -12.16%
- Worst decode cell: -30.47%
- Worst end-to-end cell: -27.77%
- Gate: **False** (not interpreted as a promotion because D0038 failed).

## Correctness gate

- D0038 envelope failures: 11 cells at unchanged tolerance; timing claims are blocked.
- Same-partition transactional replay is exact; the failure is cross-partition cache drift beyond the independent D0 envelope, not a generated-token mismatch.

## Verification

- Supervisor: complete, 74 samples, min memory 61, max RSS 1440481280, disk 108128743424.
- CPU FP32, one thread; no training, default change, transfer or Linux dependency.

## Limitations

- T0099 100M/147M are owner-stopped partial exposure weights, not mature weights.
- Negative results are scoped to this checkpoint/device/implementation; native MTP is retained.
- Teacher-forced A2 accuracy is distinct from generated acceptance; no generation-equivalence or adoption claim.
- No cross-device extrapolation; no automatic continuation.

