# T0107/002 — supervisor fail-closed repair and evaluator carry-forward

Status: **passed** (structural REP status; not scientific acceptance).

- Task: T0107/002 (#353), IMP+VAL, Mac-only lightweight fixtures.
- Instruction commit: `b6fa25a032654cdb5b99fcd277f01f46927b2688`.
- Tested implementation source: `97f658936542f5fc085edc95d2c587723b77a12b`.
- Recovered immutable attempt-001: head `408a096bd3b19cf6998f9f196f4e4d6b52dd8328`, source `8c7ead0667c333333eb84729c18c1ddf3359e914`; #355 closed unmerged, coordinator review rejected; all 18 files hash-matched and preserved under `experiments/results/T0107/attempt-001/`.
- Pre-fix adversarial regression commit: `cf564acf1826b805c54141c371e9c71dc0a4f010` (18 failures/errors); post-fix focused suite 32 tests `passed`.

## A — supervisor defect closures
- **Termination verification (review finding 1):** every signal requires a fresh nonempty process snapshot containing the exact pid+start identity immediately before signalling; snapshot errors/empty maps/identity mismatch never authorize a signal and report `cleanup_unknown` explicitly. Residual POSIX check-to-signal race and second-resolution lstart are declared, not denied.
- **Heartbeat watchdog (finding 2):** tracks last valid timestamp+sequence advancement independently of file existence. Deleted/missing heartbeat after a valid pulse stops at timeout; unchanged rewrite stops stale/stale-timeout; sequence/timestamp regression fails; resumed advancement before timeout continues.
- **Final telemetry/cleanup (finding 3):** final process snapshot error/empty is explicit unknown (never falls back to last tree); final host telemetry must pass finite/fresh/pressure/reserve/swap/disk checks; startup identity failure performs bounded direct-child cleanup while reporting unresolved descendant cleanup; exceptions in sampling/logging still trigger cleanup and write blocked summary.
- **Session/orphan accounting (finding 4):** unseen reparented session children are detected when the exact root leader is present; leader PID reuse and unseen session members after reuse are explicit unknown; polling limits state that transient processes between samples are unobservable and absolute prevention is not claimed.
- **Pre-spawn deadline (finding 5):** expired deadline before spawn returns blocked `deadline_before_spawn` with `spawned: false` and no Popen; deadline rechecked immediately before spawn.
- Admitted complete+nested fixture: status `complete`, max owned 3, max aggregate RSS 64274432 B, max process RSS 21430272 B, heartbeat advances 11, final tree/host valid, cleanup_unknown false, no automatic restart.
- Admitted orphan fixture: status `blocked`, stop `orphan_after_parent_exit`, orphans detected 1, termination scope `verified_owned_identities`, cleanup status `verified_complete`, owned remaining [].
- Admitted stale-heartbeat fixture: status `blocked`, stop `stale_heartbeat`.

## B/C — retained evaluator and tiny SPLOT adapter
- Stage B checks: {"adversarial": true, "fp64_retained_control": true, "inference_no_grad": true, "isolation": true, "matched_target_bytes": true, "metrics": true, "partition_and_past_logits": true, "physical_accounting": true, "retrieval": true}.
- Stage C checks: {"aligned_per_commit_traces": true, "missing_or_nonfinite_a2_fails": true, "operator_observed_not_proven_root": true, "separate_tolerance_and_independent_envelope": true}.
- Tiny synthetic-weight SPLOT adapter: checks {"actual_stable_d2_traces_frozen_partitions": true, "exact_byte_denominator_and_independent_scalar": true, "inference_mode_no_saved_gradients": true, "shift_is_p_plus_one_and_wrong_shift_differs": true, "shifted_output_matches_independent_per_position_oracle": true}; max logits diff vs fresh-prefix per-position oracle 5.960e-08, NLL delta 2.442e-08; stable/D2 frozen partition signatures reproducible; no checkpoint, no accelerator, no performance/learned-quality/architecture claim.

## Verification
- Focused tests: `passed`, 32 tests, exit 0.
- Full CPU/REP CI: `passed`, 169 scripts / 141 REP reports, source `97f658936542f5fc085edc95d2c587723b77a12b`.
- REP validator: `python tools/rep/validate_result.py experiments/results/T0107/attempt-002 --task T0107 --source 97f658936542f5fc085edc95d2c587723b77a12b --checks preservation,recovered_attempt001,pre_fix_regressions,admission,process_tree_safety,heartbeat_watchdog,final_telemetry_cleanup,identity_containment,locator_hygiene,causal_metrics,retention_causality,physical_accounting,retrieval_probe,splot_adapter,mtp_oracle,operator_caveat,privacy,regression`.

## Limitations
- Polling cannot observe or prevent a transient process born/exited entirely between samples; POSIX check-to-signal race and second-resolution lstart remain. No absolute containment claim.
- Tiny CPU/mock/synthetic-weight fixtures only; no real checkpoint, accelerator, learned-context quality, speed, heavy-workload qualification or architecture adoption/rejection claim.
- T0106 historical evidence untouched; T0106 remains blocked. Original #355 attempt-001 is preserved rejected/immutable, not accepted. Linux T0095 untouched; native MTP retained. No self-merge, default change, weight transfer or automatic next task.
