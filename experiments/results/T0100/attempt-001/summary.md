# T0100/001 — paired context and recurrent-depth screen

**Task:** T0100/001 · issue #332 · **Class:** IMP+VAL+EXP
**Instruction commit:** `598ed5801450178207a9803da4d348e00e7ae33b`
**Tested/source commit:** `f2e9467a0793b53a33ccac1a42fc11879ae725be`
**Host:** Apple M4, 16 GiB, macOS arm64
**Attempt:** 001 · **Status:** **blocked**
**UTC start/deadline:** 2026-12-13T16:45:20Z / 2026-12-13T19:03:02Z

## Outcome

This is a development diagnostic on the frozen 100M and 147.2M T0099 checkpoints. It asks whether distant history and a second recurrent pass improve prediction of the same 128 held-out bytes, using matched short, long and unrelated-donor histories. It does not train, transfer or publish weights, and it does not promote a mechanism.

## Pooled NTP BPB on the frozen suffix

| checkpoint | language | shape | R1 BPB | R2 BPB | bytes |
|---|---|---:|---:|---:|---:|
| 100m | en | A | 1.611506 | 1.595262 | 9,996 |
| 100m | en | B | 1.613364 | 1.596188 | 9,996 |
| 100m | en | C | 1.628860 | 1.607311 | 9,996 |
| 100m | en | D | 1.640027 | 1.617294 | 9,996 |
| 100m | pl | A | 1.935625 | 1.920790 | 10,324 |
| 100m | pl | B | 1.939121 | 1.923956 | 10,324 |
| 100m | pl | C | 1.963721 | 1.943842 | 10,324 |
| 100m | pl | D | 1.973248 | 1.954686 | 10,324 |
| 147m | en | A | 1.611309 | 1.595905 | 9,996 |
| 147m | en | B | 1.613842 | 1.597120 | 9,996 |
| 147m | en | C | 1.631656 | 1.612314 | 9,996 |
| 147m | en | D | 1.642592 | 1.620943 | 9,996 |
| 147m | pl | A | 1.819620 | 1.808355 | 10,324 |
| 147m | pl | B | 1.822644 | 1.811894 | 10,324 |
| 147m | pl | C | 1.844203 | 1.824596 | 10,324 |
| 147m | pl | D | 1.849550 | 1.831594 | 10,324 |

## Final-checkpoint paired contrasts

| contrast | language | BPB delta | 95% interval |
|---|---:|---:|---:|
| R2 − R1 on A | pooled | -0.013301 | [-0.017067, -0.009602] |
| R2 − R1 on A | en | -0.015404 | [-0.021207, -0.009732] |
| R2 − R1 on A | pl | -0.011264 | [-0.016121, -0.006305] |
| C − B at R2 | pooled | +0.013928 | [+0.010256, +0.017754] |
| C − B at R2 | en | +0.015194 | [+0.010229, +0.020322] |
| C − B at R2 | pl | +0.012702 | [+0.007269, +0.018285] |
| C − D at R2 | pooled | -0.007801 | [-0.014080, -0.002496] |
| C − D at R2 | en | -0.008630 | [-0.016026, -0.002137] |
| C − D at R2 | pl | -0.006998 | [-0.017589, +0.000973] |
| D − B at R2 | pooled | +0.021729 | [+0.016240, +0.027928] |
| D − B at R2 | en | +0.023824 | [+0.014870, +0.033842] |
| D − B at R2 | pl | +0.019700 | [+0.013932, +0.027975] |

Negative values mean the first arm predicts the same bytes with fewer bits. Intervals are conditional on the frozen donor mapping and approximate because donor families recur as recipients.

## Earlier checkpoint paired contrasts

| contrast | language | BPB delta | 95% interval |
|---|---:|---:|---:|
| R2 − R1 on A | pooled | -0.015528 | [-0.020539, -0.010682] |
| R2 − R1 on A | en | -0.016245 | [-0.024011, -0.008752] |
| R2 − R1 on A | pl | -0.014835 | [-0.020964, -0.008874] |
| C − B at R2 | pooled | +0.015576 | [+0.011069, +0.020781] |
| C − B at R2 | en | +0.011123 | [+0.006309, +0.016205] |
| C − B at R2 | pl | +0.019886 | [+0.012564, +0.028925] |
| C − D at R2 | pooled | -0.010420 | [-0.016809, -0.004940] |
| C − D at R2 | en | -0.009984 | [-0.015064, -0.005061] |
| C − D at R2 | pl | -0.010843 | [-0.023062, -0.001654] |
| D − B at R2 | pooled | +0.025996 | [+0.019125, +0.034218] |
| D − B at R2 | en | +0.021107 | [+0.016134, +0.026466] |
| D − B at R2 | pl | +0.030730 | [+0.018391, +0.047007] |

## Recommendations

{
 "classification": "positive",
 "context_follow_up": false,
 "depth_follow_up": true,
 "rule": "depth requires upper bound below zero and both language estimates improving; context requires both C-B and C-D upper bounds below zero and both language signs for each"
}

## Cost

Standalone one- and two-pass timings are reported in `cost.json`; joint logits are never used to infer standalone latency.

## Verification

- REP checks: `{"causality": "passed", "depth_parity": "passed", "exposure": "passed", "identity": "passed", "labels": "passed", "nll_oracle": "passed", "paired_cost": "passed", "paired_quality": "passed", "panel": "passed", "preservation": "passed", "privacy": "passed", "regression": "blocked", "resource_safety": "passed", "uncertainty": "passed"}`
- Worker stop: `{"finished_utc": "2026-12-13T16:50:06Z", "reason": null, "rows": 512, "status": "complete"}`
- Supervision: `{"deadline": 1797188582.0, "deadline_utc": "2026-12-13T19:03:02Z", "finished_utc": "2026-12-13T16:50:11Z", "max_child_rss_bytes": 2231992320, "max_mps_driver_bytes": 17268736, "max_swap_used_bytes": 1423840378, "min_disk_free_bytes": 107292495872, "min_memory_level": 61, "samples": 58, "schema": "splot-T0100-supervisor-v1", "status": "complete", "stop_reason": null, "termination": null, "worker_stop": {"finished_utc": "2026-12-13T16:50:06Z", "reason": null, "rows": 512, "status": "complete"}}`

## Limitations

- One seed, development diagnostic, T512-trained partial instrument.
- The 100M checkpoint is an earlier exposure of the same trajectory, not an independent seed.
- Donor arms are synthetic controls and the mapping is cyclic.
- No 1B, long-context, production or mechanism claim follows.

## Next action

No merge, adoption, checkpoint transfer or automatic next task. A follow-up requires a reviewed specification and owner authorization.
