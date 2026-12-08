# T0090 attempt-009 — actual CUDA M0 allocation-controlled frontier

Task: #85 / T0090/009, IMP+EXP+VAL. Tested source `297bd267664d0fcd896cfc52b360064f86501abd`; training source `271bf9877eff648544978f29f6c77052c845c450`; task `2e751cef7b8f8ea62a10a5d33d252e210194cb26`.

## Outcome

Overall REP status: **passed**.

Fresh seed42 matched arms on the frozen T0092 PL40/EN60 100M schedule: I0, M0 (+1,147,649 conditional memory) and C0 (+1,147,649 non-memory control). Each completed 6,252 updates / 100,000,000 content targets / 100,008,817 NTP / 99,808,664 A2.

| Arm | Params | Final content BPB | Wall s | Training-only s | Peak reserved B |
|---|---:|---:|---:|---:|---:|
| I0 | 36,763,620 | 1.452669 | 15774 | 13763 | 6,926,893,056 |
| M0 | 37,911,269 | 1.442639 | 23177 | 20214 | 7,031,750,656 |
| C0 | 37,911,269 | 1.456418 | 15985 | 14080 | 7,006,584,832 |

## Frozen gates

- Original: `{"allocation_control_not_entire_gain": true, "gain_25m": true, "gain_25m_minimum": 0.01, "gain_50m": true, "gain_50m_minimum": 0.01, "gate_passed": true, "m0_minus_c0_100m": -0.013778523106449558, "m0_minus_i0_100m": -0.010030009059187384, "m0_minus_i0_25m": -0.011042577205990334, "m0_minus_i0_50m": -0.021224316918860175, "no_early_quality_stop": true, "noninferiority_100m": true, "noninferiority_100m_margin": 0.005}`
- Late: `{"fixed_seed_exploratory": true, "gate_passed": true, "m0_minus_c0_100m": -0.013778523106449558, "m0_minus_i0_100m": -0.010030009059187384, "m0_vs_c0_gain": true, "m0_vs_c0_interval_upper_below_zero": true, "m0_vs_i0_gain": true, "m0_vs_i0_interval_upper_below_zero": true, "minimum_improvement_bpb": 0.01, "population_inference": false}`
- Paired M0-I0: -0.010030 [-0.013646, -0.006900]
- Paired M0-C0: -0.013779 [-0.020313, -0.008676]

## Capability

- Final dev case lost vs I0: 0; new failure cells: []; new task failure: [].
- Long-document probe BPB: {'I0': 1.446175453180111, 'M0': 1.43640949579697, 'C0': 1.4497305336649866}; M0-I0 -0.00976595738314101 (margin 0.02).
- Milestone dev-case counts (I0/M0/C0): 25M 0/7/1; 50M 14/0/7 (M0 lost 14 and had 9 new failure cells at this intermediate point); 100M 2/21/3.
- Frozen T0092 50M/100M audit readout: S dev/held 14/17 and 2/2; content-only scoring changed 2 held winners, EOS-only changed 21, so the 100M decline is not an EOS-normalisation artefact.

## Qualification and cost

- Actual preflight checks: `{"actual_cuda_resume": true, "actual_device_cost": true, "allocation_identity": true, "cache_and_document_reset": true, "data_identity": true, "evaluation_path": true, "poison_recovery": true, "resource_safety": true, "stale_rejection": true}`.
- M0/I0 full-step median ratio 1.451x (gate 1.5x); partial 1.358x.
- Supervisor max RSS: {'I0': 5665384, 'M0': 5609712, 'C0': 5383648}; max GPU MiB: {'I0': 7092, 'M0': 7192, 'C0': 7168}.

## Limitations and launch condition

- Single seed42 exploratory; no seed confirmation, population inference, default adoption or automatic next task.
- C0 is capacity-matched, not compute-matched; M0 active MACs and table/lookup counts are reported separately.
- The schedule-oracle result was reused from T0092/001 on identical frozen pins and revalidated; no new oracle run is claimed.
- No sealed test was read or scored; no M0 default change.
- PR #301 appeared on the independent lane at 10:35Z after the zero-open-PR launch check; D0057 applies at launch and did not stop the already-authorized task.
