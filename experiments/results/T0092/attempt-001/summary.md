# T0092 attempt-001 — first substantial matched 100M frontier

Task: #85 / T0092, IMP+EXP+VAL. Source `b2e0a07aae271fedc1221aea4a58487e58dfb4a0`; task `480765955bd7cb368e787c7c9dc8c4f4e37eca05`.

## Outcome

Overall REP status: **passed**. The S, D and R arms each ran the frozen 100M PL40/EN60 schedule to 100M unique content targets.

- **S**: 36763620 parameters, 6252 updates, 100000000 content targets, final content BPB 1.4526692234868233, wall 15833.025979012018 s, peak reserved 7077888000 bytes.
- **D**: 32381440 parameters, 6252 updates, 100000000 content targets, final content BPB 1.4793793669533795, wall 3485.4935229310067 s, peak reserved 3416260608 bytes.
- **R**: 36775908 parameters, 6252 updates, 100000000 content targets, final content BPB 1.4473774941411155, wall 15816.496834702906 s, peak reserved 7075790848 bytes.

## Frozen inputs

- Manifest `e6cd87a55c911678743074c5ae7a8a5d39e95da1f3af0e001a5435acd56af18c`, plan `ed1067f10f5bfdc75fe5a141b74ef4ec6e247e5caf96dfb90e4487b0bca35b31`, ordered `d2c3da0cf0c46247f85297717cd69b4534457ecef6e284809426d26d4023e169`, tokenizer `4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc`.
- Schedule: 200,043 blocks, 6,252 updates, 100,000,000 content targets, 100,008,817 NTP labels, 99,808,664 A2 labels.
- Test seal has zero blocks; no sealed test was read or scored.

## Preflight

- Passed: True; checks {'actual_device': True, 'config_identity': True, 'cuda': '12.8', 'cuda_available': True, 'data_identity': True, 'device': 'cuda', 'disk_free_bytes': 135644868608, 'eval_path': True, 'gpu': 'NVIDIA GeForce RTX 4090', 'host': '<redacted-local>', 'python': '3.12.7', 'rss_kb': 7280252, 'synthetic_resume': True, 'torch': '2.10.0+cu128', 'total_memory_bytes': 25250627584}.

## Checks

| Check | Status |
|---|---|
| data_identity | passed |
| actual_trainer_preflight | passed |
| eval_oracle | passed |
| matched_configuration | passed |
| actual_s_100m | passed |
| actual_d_100m | passed |
| actual_r_100m | passed |
| trajectory_evaluation | passed |
| cost_accounting | passed |
| committed_resume | passed |
| resource_safety | passed |
| privacy | passed |
| regression | passed |

## Cost

| Arm | Wall s | Training-only s | Full tokens/s | Training tokens/s | Peak reserved bytes |
|---|---:|---:|---:|---:|---:|
| S | 15833.025979012018 | 13960.613126396318 | 6315.912077233894 | 7163.009181231656 | 7077888000 |
| D | 3485.4935229310067 | 2270.4111799200764 | 28690.34165236618 | 44044.885298494795 | 3416260608 |
| R | 15816.496834702906 | 13964.005614530062 | 6322.512566789786 | 7161.2689625350995 | 7075790848 |

## Paired final-checkpoint comparison

- R - S pooled content BPB difference: -0.005291729345707747 [-0.006233851768248606, -0.004405345882649061] over 2057 validation groups; negative is R better.
- D - S pooled content BPB difference: 0.026710143466556282 [0.019878069623835867, 0.036055103084416305] over 2057 validation groups; positive is D worse.
- Frozen R gate: 25M noninferiority True (-0.015187781643082543), 50M gain True (-0.01502295831235334), 100M gain False (-0.005291729345707763); overall True.

## Limitations and launch condition

- Single seed42 exploratory study; no architecture superiority, population inference or default adoption.
- D is a fixed-token systems comparator with different physical parameters and MACs; matched exposure is not equal actual FLOPs.
- Validation is scoped prospective development; the historical seal was not exposed and is not claimed clean.
- Launch occurred while PR #299 was open in the independent Mac lane under explicit owner direction; recorded in launch-gate.json.
- Training arms were launched at 95eeb19f8d14f61958f44c008fd4710b518456b5; the final tested commit b2e0a07aae271fedc1221aea4a58487e58dfb4a0 adds optional group-return and evidence/accounting tooling without changing the training loop, objective or reported totals.

## Evidence

The flat evidence directory contains only hashes, counts, aggregate metrics and sanitized source metadata. Checkpoint tensors and raw corpus remain local-only. No merge, default adoption or automatic next task.
