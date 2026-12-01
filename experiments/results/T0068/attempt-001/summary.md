# T0068 attempt-001 — device greedy/joint R2 decode blocked on cache equivalence

**Task:** T0068 IMP+VAL, attempt 001; issue #212; D0034/D0037; merged specification `176786579df943668baf7fd007816dcf4d8ad042`.
**Tested/source commit:** `621b19f0afbae2cb71c4901caf4cb629272016df`.
**Branch:** `research/T0068-native-fast-decode-attempt-001`.
**Outcome:** **failed / candidate blocked before timing.** The opt-in device-resident greedy D0, device-only D2 and joint R2 shared-prefix D2 paths were implemented and pass the CPU tiny oracle. On the actual T0066 A2 checkpoint, all 32 frozen prompt/context groups produce **identical greedy target tokens** and next logits (max abs 5.72e-6), but **3/32 groups fail the fixed cache allclose gate** (`atol=1e-4`, `rtol=1e-5`), with maximum absolute cache difference **1.58e-4**. Device D0 itself fails on those groups, so the optimized baseline and joint candidate are not cache-accepted. Per the specification, the dependent speed benchmark was **not run**; there is no latency or ≥10% claim.

## Scope and safety

- Linux RTX 4090 only; bounded 180-minute authorization; evidence elapsed ~30 minutes.
- Exact T0066 A2 checkpoint (`3c80c816…`, 319,655,743 B, step 384, A2), T0060 config/manifest/panel reused read-only; no retraining, new data, test text, acquisition, install, cloud or private transfer.
- Frozen prompt set: the T0066 old eight (hashes re-verified) plus eight new blocks chosen before timing from distinct group/component metadata, four PL and four EN. Old eight contain one historical duplicate group (`comp:a799265e…` twice); new eight have eight distinct groups. No re-selection after timing.
- Stochastic CPU float64 reference in `src/splot/speculative.py` is unchanged. The new path is opt-in and default-off.

## Implementation

`src/splot/fast_decode.py` adds:

- `DeviceRunner` for target-only (`readouts=(2,)`), shallow (`readouts=(1,)`, offset2 depth 1), and joint R2 (`readouts=(1,2)`, offset2 depth 1) execution. Logits and caches stay on device; greedy selection transfers only the selected scalar token.
- `greedy_token` with finite/shape checks and deterministic first-index tie-breaking.
- Optimized device D0, device-only D2 with separate target/shallow runners, and joint D2 using one prelude/first-pass forward with distinct Q1/Q2 coda states and distinct logical GDN/GQA cache keys.
- Transactional joint D2: draft from committed Q1/offset2, verify with Q2 on the joint cache, retain the verified joint state on full acceptance, and on rejection discard the verified suffix and advance the retained committed joint state by accepted tokens + correction only. Bonus uses the verified Q2 state. No shallow committed replay is required for joint D2.
- Forced-draft hooks are test-only; the measured path uses normal device drafts. EOS/limit and wrong-cache-signature paths fail closed.
- CPU tiny oracle: **9 tests pass** — D0/separate/joint tokens match the stochastic reference, forced first/second rejection, budgets 1/2/3, EOS, ties/nonfinite, Q1/Q2 distinct pointers, no alias, wrong cache signature rejected, no hidden extra forward, cache not mutated.

## GPU correctness on the actual A2 checkpoint

| Check | Result |
|---|---|
| Frozen prompt/context groups | 32 (16 prompts × 128/512) |
| Greedy tokens equal across reference D0, device D0, reference D2, device separate D2, joint D2 | **32/32** |
| Next-logit max abs vs reference | **5.72e-6** |
| Cache allclose (`atol=1e-4`, `rtol=1e-5`) | **29/32 pass, 3/32 fail** |
| Max cache absolute difference | **1.58e-4** |
| Forced first/second rejection, EOS, budgets 1/2/3 | pass |
| Wrong cache signature rejected | pass |
| Q1/Q2 distinct logical states, no alias | pass |
| Hidden extra forward | none in CPU oracle; GPU call counts recorded |

Failing groups:

| Prompt | Context | Failing logical state(s) | Max abs diff |
|---|---:|---|---:|
| 22134 | 128 | `C1` GQA K/V | 1.03e-4 |
| 23718 | 512 | `C1` GQA K/V (two tensors) | 1.24e-4 |
| 23742 | 128 | `Q2` coda K/V; `C2` GQA K/V | 1.58e-4 |

The difference is incremental token-by-token decode versus one-shot fresh prefill FP32 GQA K/V rounding. It is not a token or next-logit error, but it exceeds the fixed elementwise cache tolerance. Device D0 also fails on these groups, so this is not a joint-only defect.

## Why the benchmark was not run

The specification says: numerical cache tolerances are `atol=1e-4, rtol=1e-5`; if mismatch, block the candidate, no retry. The project safety interlock also blocks dependent execution after a failed scientific gate. Therefore:

- No optimized D0/D2/joint decode timing was collected.
- No ≥10% decode reduction was measured or claimed.
- No default adoption, merge or next task.
- The failed correctness run and resource telemetry are preserved; the candidate is blocked pending a reviewed decision on the cache reference/tolerance or a cache-update correction.

## Resource envelope (correctness gate only)

Supervisor completed the correctness gate in **89.03 s**; max owned GPU **1.05 GB**, max RSS **2.06 GB**, min GPU free >20 GB, no pressure/OOM/stage/liveness failure. Scratch 72 KB. No benchmark arm was allocated.

## Next action

1. Reviewed decision: is the transactional cache check to use a **chunking-consistent fresh replay** (same one-token advancement as decode) rather than a one-shot prefill, or should the fixed tolerance be amended? This is a methodology question, not an execution retry.
2. Alternatively, fix the GQA K/V cache update so incremental and one-shot FP32 states agree within the existing tolerance, then re-run the frozen correctness gate.
3. Only after that gate passes: run the preregistered device D0 / separate D2 / joint D2 benchmark and evaluate the ≥10% paired decode target.

## Limits

- No speed result; the task's acceleration target is unevaluated, not negative.
- Cache failure is small (1.58e-4) but above the fixed tolerance; exact tokens/logits do not substitute for the cache gate.
- One checkpoint, one frozen prompt set, one seed; no retraining, 100M, dense campaign, default change, test metric, merge or automatic next task.

## Validation

```bash
python3 tools/rep/validate_result.py experiments/results/T0068/attempt-001 \
  --task T0068 --source 621b19f0afbae2cb71c4901caf4cb629272016df \
  --checks environment,corpus,greedy_correctness,joint_cache,paired_inference,resource_efficiency,handover
```

Clean-tree CPU regression: **75 scripts / 76 REP reports**, exit 0. Structural validation is not scientific acceptance.

No merge, closure, 100M training, default adoption or automatic next task. Maintainer review is requested.
