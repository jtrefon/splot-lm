# T0107/001 — process-tree safety and causal retention evaluator repair

Status: **passed** (structural REP status; not scientific acceptance).

- Task: T0107/001 (#353), IMP+VAL, Mac-only lightweight fixtures.
- Instruction commit: `49c6ac42feb92a7041ec739b9439412172369272`.
- Tested source commit: `2c64c984529c8ec6609080d418c397c2d5ba782c`.
- Scope: no real checkpoint load, no accelerator workload, no training, no Linux intervention, no restart of T0106; native MTP retained; no default change.

## Stage A — supervisor safety
- Current host admission passed with explicit reserve/caps: memory level 59%, available 5009276928 B, swap 2105739837 B, headroom 3667099648 B. This is fixture-scale admission only; heavy/real-weight work still requires fresh admission and separate owner authorization.
- Admitted complete+nested fixture: status `complete`, 12 samples, max owned processes 3, max aggregate RSS 64241664 B, max process RSS 21479424 B, max swap growth 0.0 B; fresh handshake and advancing heartbeat verified; no automatic restart.
- Admitted orphan fixture: status `blocked` stop_reason `orphan_after_parent_exit`; 1 orphan detected; bounded teardown scope `verified_owned_identities`; no owned process remains.
- Implemented stable PID+start identity tracking (PID reuse rejected), recursive owned descendants/session enumeration, aggregate and peak per-process RSS, independent host memory/pressure/available/swap/disk checks, fail-closed missing/NaN/stale telemetry, explicit reserve/caps, verified-owned-only TERM/KILL, atomic evidence, deadline propagation, and log sanitization. Machine-specific locator defaults were removed from T0106 task-local drivers/finalizer; explicit inputs are required.

## Stage B — causal evaluation and memory accounting (fixture only)
- Tiny deterministic fixture <= 44 tokens (bound <=128), CPU inference mode, no saved gradients.
- Metrics: target bytes matched across contexts (30 B), shifted logits/labels, independent scalar float64 NLL/BPB with unequal token byte lengths, BOS/EOS and boundary masks all pass; all Stage B checks: {"adversarial": true, "fp64_retained_control": true, "inference_no_grad": true, "isolation": true, "matched_target_bytes": true, "metrics": true, "partition_and_past_logits": true, "physical_accounting": true, "retrieval": true}.
- Causal retention: identical candidate/full partitions and past logits; eviction changes future attended set and demotion changes encoded values; future logits change while past logits remain unchanged; absolute RoPE and document isolation pass; FP64 retained-set control max abs diff <= 1e-4.
- Physical accounting: identical page sizes; backing/scales/metadata/slack/scratch/peak reported; full cache released before candidate; no hidden full cache; nonbinding and inadmissible budget probes declared explicitly.
- Retrieval: 6 fixture rows with same prompt before divergence, matched target lengths, teacher-forced previous-token positions, counterfactual needle swap, absent needle and chance baseline; no all-one claim. "Measured fixture behavior only; no learned quality or speed claim."

## Stage C — A2/MTP oracle repair (tiny fixture only)
- Checks: {"aligned_per_commit_traces": true, "missing_or_nonfinite_a2_fails": true, "operator_observed_not_proven_root": true, "separate_tolerance_and_independent_envelope": true}.
- Replaced missing/nonfinite A2 next-logits/control with failure; exact keys/shapes/dtypes; actual aligned per-commit events/calls/replay; fixed same-partition tolerance 1e-4/1e-5 separated from an independent-baseline-only D0038 cross-partition envelope; deliberated perturbations and self-derived comparator non-inflation pass.
- Operator first divergence remains observed hook output only, not a proven arithmetic root; no timing or architecture claim.

## Verification
- Focused tests: status `passed`, 18 tests, exit 0.
- Full CPU/REP CI: status `passed`, 167 scripts / 140 REP reports, source `2c64c984529c8ec6609080d418c397c2d5ba782c`.
- REP validator command: `python tools/rep/validate_result.py experiments/results/T0107/attempt-001 --task T0107 --source 2c64c984529c8ec6609080d418c397c2d5ba782c --checks preservation,admission,process_tree_safety,heartbeat_telemetry,causal_metrics,retention_causality,physical_accounting,retrieval_probe,mtp_oracle,operator_caveat,locator_hygiene,privacy,regression`.

## Limitations and next action
- Tiny CPU/mock fixtures only; no real checkpoint, accelerator, learned-context quality, speed, heavy-workload qualification or architecture claim. Native MTP retained.
- T0106 historical blocked evidence is preserved unchanged; T0106 remains blocked. No Linux intervention or automatic continuation.
- Owner/coordinator review only; no merge, adoption, default change, weight transfer or automatic next task.
