# T0108/001 — mature-checkpoint native MTP trajectory workbench

Status: **passed** (structural REP status; not scientific acceptance).

- Task: T0108/001 (#358), IMP+VAL, Mac-only executable preparation.
- Instruction commit: `570b8779c88ac6739cd3c1ffc4aec4a68b058d4d`.
- Tested source commit: `a7d61cee4149aa1b0213f3def7d898d77dfd0ae1`.
- Protocol digest: `138b2d3bd3bcffc395aeef2562ecf87ba830b797c9a15f1f17b0041d66026693`; fixture panel digest: `b02e599d2e7d3b036a46fee252430da91643f168b916278d14a2af1586a31433` (fixture-scope panel only; real Linux owner must supply/freeze actual panel before evaluation).
- Scope: CPU/mock/tiny synthetic weights only; no existing real checkpoint load, accelerator, training, transfer, Linux access or intervention. T0095 untouched; native MTP retained; all architectural candidates preserved; no default change.

## A — checkpoint/panel contract
- Frozen protocol declares proposed T0095 7 milestone checkpoints (0/100M/250M/500M/1B/1.5B/2B) as unadmitted declarations with no fabricated hashes; 36,763,620 parameters are separate from content targets and unique tokens; trajectory is not a matched training ablation.
- Explicit T0108 manifests require checkpoint/config/tokenizer/panel/source/rights/admission digests, milestone/actual target count, unique tokens, R2/A2/I0 objective identity and explicit paths; no hardcoded paths, discovery or missing-identity fallback. T0096 strict admission is reused; tamper, absent, shape, NaN, missing-field and sealed-panel cases fail closed.
- Fixture panel freezes seed/order, dev/held_authorized splits only, 128/512 mandatory contexts, 1024 optional later, budget 32 with EOS, prompt/counterfactual/gold digests; never consumes sealed splits.

## B — exact verification, maturity measures and transactions
- Exact transaction checks cover D0 target-only reference, ordinary joint D2, anchored full-depth D2 and T0105 partition-stable candidate (D1 explicit unavailable), verified against D0 committed tokens, ordered routes, EOS, bonus/reject/correction, remaining budget 1, rollback/mutable alias, continued decode, call roles/exhaustion and independent fresh/incremental references via T0107 per-commit A2/NTP structure and independent-baseline D0038 envelope (fixed 1e-4/1e-5 tolerance unchanged).
- Two tiny T0096 fixture checkpoints (seed 42/43, 179,952 synthetic parameters each) across 2 fixture families x 2 contexts (128/512) x 5 variants (4 available) = 40 planned fixture rows: 32 passed, 8 explicit unavailable D1, 0 failed/missing. EOS and forced bonus/reject/correction fixtures pass. No timing claim for unavailable/failed cells.
- Teacher-forced NTP (target=source+1) and native A2 (target=source+2) use shifted masks and exact same-position target bytes (32 bytes per 32-token target; independent scalar float64 NLL/BPB agrees <=1e-9). Greedy acceptance, intrinsic A2 accuracy and teacher-forced metrics are separate; gold/true continuation is never used as draft. Fixture tokenizer byte tokens are all length 1; focused tests additionally verify unequal byte lengths, BOS/EOS exclusion and boundary masks on actual tiny SPLOT synthetic weights.
- All candidate failed cells publish full failure and no timing claim; adverse cases cover corrupted output/cache/A2, invalid manifests, missing/mixed cells and missing baseline.

## C — prospective reporting, practical gate and cost plan
- Deterministic paired report covers one row per checkpoint x family x context x variant x repeat with complete denominators, explicit missing/blocked/unavailable, family-cluster paired bootstrap (seed 20261215, 2000 draws), per-context medians/worst and no pooling away failure; maturity differences are descriptive paired changes across checkpoints, not independent samples or causal A2 training proof.
- Prospective sample size: 16 families/language/context (en/pl; contexts 128/512), 1 correctness + 5 timing repeats frozen; no mature endpoint variance is available on Mac, so power is not claimed; fixture smoke profile (2 checkpoints/2 families/1 repeat) is explicitly not the real sample size.
- Historic practical gate preserved (>=10% median paired decode reduction in both 128 and 512, worst >=-5%, no e2e median regression, correctness prerequisite); fixture gate is **blocked** because no real hardware timing is measured on Mac.
- Cost plan separates correctness from uninstrumented synchronized warmup/alternating matched-arm timing, records prefill/decode/total wall, latency per committed token, throughput, peak memory, compute counts and requires all-arm forecast/live admission; no launch authorization on Mac. Separate future matched A0/A2 training overhead design note included; no training now.

## Verification
- Focused tests: `passed`, 9 tests, exit 0.
- Full CPU/REP CI: `passed`, 170 scripts / 142 REP reports, source `a7d61cee4149aa1b0213f3def7d898d77dfd0ae1`.
- REP validator: `python tools/rep/validate_result.py experiments/results/T0108/attempt-001 --task T0108 --source a7d61cee4149aa1b0213f3def7d898d77dfd0ae1 --checks checkpoint_contract,frozen_panel,causal_metrics,exact_transaction,adverse_cases,matched_reporting,prospective_cost,scope_privacy,regression`.

## Limitations
- Executable preparation with tiny CPU/synthetic fixtures only; no real Linux checkpoint manifest/panel supplied, no existing real checkpoint loaded and no accelerator workload.
- No learned-quality, benchmark speed, architecture adoption or rejection claim; practical gate blocked until later reviewed Linux measurement with fresh admission and named owner authorization.
- Single T0095 trajectory cannot establish net benefit of training native A2; D1 arm explicitly unavailable; fixture tokenizer lacks multi-byte tokens (unequal-length denominator covered in test fixtures).
- T0106/T0095 historical evidence untouched; T0095/Linux unchanged; native MTP retained; no self-merge, default change or automatic next task.
