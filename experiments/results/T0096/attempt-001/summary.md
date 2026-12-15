# T0096/001 — trained-checkpoint evaluation harness and precision-first retention

**Task:** [T0096-trained-retention.md](../../tasks/T0096-trained-retention.md) · issue [#319](https://github.com/jtrefon/splot-lm/issues/319)
**Class:** IMP+VAL · **Host:** Apple M4, 16 GiB, macOS 27.2.1 arm64 · **Date:** 2026-12-10
**Instruction commit:** `db05c1b07ba7ef0f1e67f0bf7808fd77d8279209`
**Tested implementation:** `64922a50dafd4b9405d5aa90696ae1c3b8a98c6c`
**Branch:** `research/T0096-attempt-001`
**Preregistration SHA-256:** `d4a5a02701f9b220a58134db106eede05ffea58087b510f2fbf12a613bdcb849`
**Pin manifest SHA-256:** `07eca7e74c16ab52467701ebf1726c81482507a30f475fd3fc2fe908a25a1f63`

## Outcome

The reusable checkpoint-ready harness and the precision-first retention policy
are delivered and tested. **No trained checkpoint was locally admitted**, so
the learned gate is **blocked**; no learned acceptance or rejection is
reported. On the new synthetic adversarial holdout, precision-before-eviction
**beats page eviction at matched physical bytes**, but the predeclared
absolute worst-case gate **fails at 50% and 25% on 4K traces** while recall
stays 1.000. At 75% (1K only) both candidate arms pass every absolute gate.
The page-only and token-compacted engineering go/no-go checks therefore fail;
this is a retention-policy result, not a learned architectural verdict.

## What was delivered

- `tools/t0096_checkpoint.py` — reusable admission harness: strict SHA,
  config, tokenizer, data-rights identity, checkpoint schema, strict state-dict
  load, parameter digest, finite weights, provenance and architecture checks;
  `torch.load(weights_only=True)` prevents checkpoint code execution.
- `tools/t0096_learned.py` — checkpoint-ready frozen-text protocol: full BF16
  reference, mixed full-storage reference, precision arms, pooled BPB with
  exact byte denominators, logit divergence, greedy agreement, authored
  retrieval/counterfactual probes, in-distribution/extrapolation separation,
  causal future-independence check, paired bootstrap and predeclared guards
  (BPB +0.01, retrieval −5 pp, zero leaks, physical budget attainment;
  insufficient support = inconclusive).
- `tools/t0096_policy.py` — precision-first budget: demote candidate K to INT4
  first, V only when not sensitive BF16 or explicitly allowed, then evict or
  compact survivors; one measured scratch bound for every arm; device-correct
  token compaction.
- `tools/t0096_traces.py`, `t0096_study.py`, `t0096_oracle.py`,
  `t0096_model_probe.py`, `t0096_preregister.py`, `t0096_pin.py`.
- 32 focused tests: 11 checkpoint, 10 policy, 6 learned/guard, 5 protocol/gate;
  the preserved T0094 suites remain 12/12 and 10/10.
- No changes to `src/`, `configs/`, training, corpus, tokenizer, default model
  path or the T0093/T0094 sources (`preservation.json`).

## Checkpoint admission and learned gate

A workspace-wide search found **no** `.pt`, `.safetensors`, `.bin` or `.ckpt`
file; no trained manifest was supplied. Public evidence records 54
`local_only` Linux checkpoint hashes from T0090/011 without local paths. This
lane did not wait for, search for or transfer Linux artifacts. The harness
therefore reports:

- fixture admission: `fixture_admitted` (179,952-parameter deterministic
  fixture, BPE-reference tokenizer roundtrip, explicit fixture scope);
- trained admission: `blocked`, `manifest_missing`;
- learned protocol: `blocked`, “no admitted trained checkpoint”; the fixture
  exercise is `inconclusive` by design.

The fixture admission is correctness evidence only. It cannot satisfy
`learned_context`, and no random-weight BPB or retrieval number is presented
as a learned result.

## Preregistration and development calibration

Frozen before outcomes: development seed **52**; holdout seeds **61/62/63**
(disjoint from T0094’s 42/43/44/46); 7 adversarial families; 1K/4K; budgets
**75/50/25%** of the qualified mixed INT8/BF16 physical layout; 9-config
salience/recency factorial covering **recent=0 and 0.5**; value, uncertainty
and recurrence fixed at 0; half-life 512. Selection rule: maximise dev planted
recall subject to mean FMM ≤ 0.05, tie-break lower mean/worst FMM. No holdout
outcome was read before selection.

Selected on dev seed 52 only: `(value=0, uncertainty=0, recent=0.5,
recurrence=0, salience=1.0, half-life=512)`, dev recall **1.000**, mean FMM
**0.003767**, worst FMM **0.098223**. The factorial is in
`dev-calibration.json`; recent=0 + salience=1 was also strong on dev (recall
1.000), but the frozen tie-break selected recent=0.5. No post-hoc retuning.

## Holdout results (793 groups; seeds 61/62/63, page 128)

| Budget | Arm | Recall | Mean FMM | p95 FMM | Worst FMM | Within cap |
|---|---|---|---|---|---|---|
| 75% (1K) | demote_evict | 1.000 | 0.0000 | 0.0000 | 0.0000 | yes |
| 75% (1K) | demote_token | 1.000 | 0.0000 | 0.0000 | 0.0000 | yes |
| 50% | demote_evict | 1.000 | 0.0093 | 0.0103 | **0.2713** | yes |
| 50% | demote_token | 1.000 | 0.0091 | 0.0074 | **0.2366** | yes |
| 25% | demote_evict | 1.000 | 0.1345 | 0.4947 | **0.6564** | yes |
| 25% | demote_token | 1.000 | 0.1250 | 0.4639 | **0.6251** | yes |

Predeclared absolute gates were recall ≥ 0.95, p95 FMM ≤ 0.05 and worst FMM
≤ 0.10. The 50% and 25% candidate arms pass recall and budget parity but fail
the worst-FMM gate; at 25% they also fail p95. The failures are concentrated
at 4K: at 50%, 1K worst FMM is 0.0252/0.0216 but 4K is 0.2713/0.2366. The
75% rows are 1K only (4K was predeclared at 50/25). No gate was relaxed.

Controls at the same budgets: sliding 50% recall 0.357 / mean FMM 0.2329 and
25% 0.214 / 0.5176; random 50% 0.591 / 0.1836 and 25% 0.409 / 0.4683.
Cross-document mass is **0.0** everywhere.

## Precision-first comparison

The task’s comparative hypothesis holds: demotion before eviction is better
than eviction at the same retained bytes.

- 50%: precision page 0.0093 vs eviction 0.0718 mean FMM; precision token
  0.0091 vs token eviction 0.0441.
- 25%: precision page 0.1345 vs eviction 0.3271; precision token 0.1250 vs
  token eviction 0.2352.
- Recall is not worse (1.000 vs 1.000/0.964); the `precision_first_relative`
  gate passes.

The **demotion-only** ablation is inadmissible at every measured budget
because protected sensitive BF16 V alone leaves it over cap; those decisions
are recorded, never substituted. A separate **sensitive-V demotion** ablation
at 50% is admissible with mean FMM 0.00046 and worst 0.0379 — better on this
holdout than the protected-V candidate. It is not adopted: it removes the
sensitive-value guard and was predeclared as a separate ablation, and no 25%
case was run.

## Physical budget and accounting

894 main holdout groups are all within their per-lane retained-byte caps and
all decisions are admissible; per-group caps are identical across arms
(`cap_parity` true). 200 diagnostic/ablation/full-storage groups are recorded
separately. Retained bytes include codes, scales, positions, documents,
page summaries, tombstones and capacity slack. Transient single-page
re-encode scratch is reported separately as `peak_kv_bytes` and is not
charged to the retained KV cap; it is bounded by the policy and the host RSS
is supervised. Measured cost across 1,094 groups: 28.74 s selection and
287.25 s prefill (CPU, shared host; not a speed claim).

## Independent oracle and invariants

- Independent FP64 stored-code oracle: **216 cases**, retained worst nRMSE
  **5.006e-7**, full-cache worst **8.146e-7**, tolerance 1e-5; all pass.
- Zero-eviction retention is **bitwise equal** to the exact T0093 runner for
  both BF16 and mixed INT8/BF16 on CPU and MPS.
- Future-token independence: prefix logits change by at most **1.05e-6** when
  future tokens change, with **0** elements above the declared 1e-5 tolerance;
  this is a numerical tolerance for shape-dependent FP reduction, not a relaxed
  causal gate.
- Absolute positions/documents, six GQA caches and GDN recurrence are
  preserved; snapshot/rollback and all-masked/document-isolation tests remain
  from T0094.

## Actual-model CPU and MPS (fixture only)

CPU, 512 tokens: zero-eviction bitwise for BF16 and mixed; mixed full vs BF16
nRMSE 1.84e-4; peak RSS 211 MB; candidate nRMSE 0.0627/0.0399 at 50% and
0.1395/0.1369 at 25%; all within cap.

MPS, 128 tokens, under the unchanged independent supervisor: admitted with a
workload-sized 0.5 GB envelope + 2.5 GiB reserve against a measured baseline
minimum of **4.142 GB** available, normal pressure and stable swap. Completed
with no violation: max RSS **615 MB**, footprint **14 MB**, MPS driver
**30.6 MB**, cache **63.7 KB**, wall **4.80 s**; zero-eviction bitwise for both
tiers; candidate nRMSE 0.0424/0.0116 at 50%, within cap.

These are random-fixture correctness cells. They are not trained-model quality
evidence and do not determine learned acceptance or rejection.

## Verification

- Focused tests: 11/11 checkpoint, 10/10 policy, 6/6 learned/guard, 5/5
  study/protocol; T0094 retention 12/12 and policy/trace 10/10 preserved.
- Exact-source CPU/REP gate at `64922a5` from a clean checkout: **exit 0**,
  **143 scripts / 124 REP reports**, no unexpected skips.
- REP validator and evidence-head hosted CI are recorded after `result.json`
  assembly; see `result.json`, `regression.json`, `full-cpu-ci-source.txt`.
- `utility-matrix.json` is a faithful compact holdout projection (793 groups,
  735 KB); `utility-matrix-dev.json` holds 301 development groups. Gates and
  parity were recomputed from the compact projection and matched the full
  matrix exactly; no group or value was dropped from gate computation.

## Deviations

1. Two matrix invocations failed in reporting/serialization after completing
   the scan and wrote no result: a missing `prefill_seconds` key in the
   Quest-resident branch, then `UACRConfig` not JSON serializable. The harness
   was fixed and the same frozen protocol rerun; no fixture, coefficient,
   budget, denominator or gate changed. Bounded sanitized tracebacks are in
   `matrix-first-failure.txt` and `matrix-second-failure.txt`.
2. The first supervised MPS attempt hit a CPU/MPS keep-mask placement bug in
   the shared T0094 token-survivor helper. A T0096-local device-correct copy
   replaced it without touching T0094; the supervisor then correctly refused
   the stale pin manifest before any worker launch, and the run was repeated
   with a regenerated pin.
3. Unlike T0094/001, MPS admission was granted for this task’s measured
   0.5 GB workload envelope + 2.5 GiB reserve; the earlier 1.5 GB envelope
   was not reused and no cap was relaxed.
4. Trained-checkpoint admission and learned evaluation were not executed
   because no local checkpoint existed; this is the task’s explicit blocked
   path, not a measurement.

## Limitations

- The adversarial traces are synthetic, not natural language; they do not
  establish language ability or learned capability.
- The actual-model cells use random fixture weights and are numerical
  correctness evidence only.
- The 50% worst-FMM failure is a small number of 4K probes; it is not pooled
  away, and the predeclared gate fails. The 25% failure is broader.
- The sensitive-V ablation is 50% only and is not adopted.
- Cost is CPU wall time on a shared host; no speed, production,
  lossless-compression, novelty or superiority claim is made.
- No 100M-vs-mature comparison was possible because neither checkpoint was
  locally admitted.
- The MPS cell is a 128-token fixture, not a trained long-context evaluation.

## Proposed next action

No merge, adoption or automatic next task. A new reviewed task should:
(1) admit a known local trained checkpoint with verified tokenizer and rights
identity and run the delivered frozen PL/EN protocol; (2) investigate the 4K
worst-FMM failure stratum and the sensitive-V trade-off with a fresh
preregistration; (3) keep page selection as a control and token-survivor
selection as a candidate. No coefficients may be retuned from this holdout.
