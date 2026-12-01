# T0070 attempt-001 — matched-partition recurrent transactions qualified; joint D2 decode +22.8%

**Task:** T0070 IMP+VAL, attempt 001; issue #217; D0034/D0038; merged specification `33d143a279161171f55d9d6f12c52d43ada967ec`.
**Tested/source commit:** `258ca7fc99e6e456d3204902e89b407ca1bb563b`.
**Branch:** `research/T0070-shared-recurrent-transaction-attempt-001`.
**Outcome:** **passed within the prospective scoped transaction.** EOS cache commitment, prefix ownership/length/readout/device validation, -inf greedy support, low-sync argmax, returned shallow state and per-round transactional replay are implemented. The prospective gate passed on the frozen 16 prompts/32 contexts: exact tokens 32/32, per-round matched-partition transaction max **2.38e-5**, forced first/second rejection, EOS, budgets 0/1/2/3 and prefix rejection all pass. The original T0068 one-shot cache failures remain **3/32** and are preserved, not relaxed or claimed resolved. The fair frozen benchmark then measured **joint D2 paired median decode reduction +22.82% overall** (512: +26.49%; 128: −8.39%) against optimized device D0, with identical tokens. No default adoption, merge or automatic next task.

## Corrections implemented

- D0 now advances/commits EOS into its cache exactly like the reference; forced EOS truncates proposals; draft/correction/bonus EOS paths are covered.
- `DeviceRunner` validates supplied prefix cache owner, depth/readout/algorithm, cache row/length, device, logits shapes, R1/offset-2 presence, and rejects incompatible joint R1/R2 recurrence configurations.
- `greedy_token` uses low-sync `argmax` with first-index tie behavior, supports valid `-inf`, and rejects NaN, `+inf` and all-masked logits.
- Separate D2 returns the shallow prefix; joint D2 keeps distinct Q1/Q2 coda and logical GDN/GQA states; no alias or mutation across rollback.
- `commit_observer` exposes every committed chunk for independent same-partition replay.
- 9 T0070 CPU transaction tests pass, in addition to the 9 existing fast-decode tests and the unchanged stochastic reference tests.

## Prospective gate (not a retroactive T0068 pass)

| Check | Result |
|---|---|
| Frozen prompt/context controls | 32 (16 prompts × 128/512) |
| Exact greedy tokens vs reference/device D0/separate/joint D2 | **32/32** |
| Per-round matched-partition transaction max (cache/logits) | **2.38e-5** |
| Candidate cross-partition drift vs independent separate control | pass per corresponding logical key |
| Historical one-shot cache failures | **3/32 preserved**: 22134/128 C1 GQA; 23718/512 C1 GQA; 23742/128 Q2/C2 GQA |
| Forced first/second rejection, exact offsets | pass |
| EOS draft/correction/bonus, prefix rejection, budgets 0/1/2/3 | pass |
| Continued 32-token target-only generation from joint final state | exact next tokens |

The transaction is qualified under matched chunking. The historical one-shot numerical gate remains failed and is reported separately; no one-shot equivalence or production qualification is claimed.

## Frozen paired benchmark (after gate)

16 prompts × contexts 128/512 × 3 rotated repeats, 32 greedy tokens, optimized device D0 vs device separate D2 vs joint D2. Warmup and memory probes were separate.

| System | Decode 128 | Decode 512 | Paired median reduction |
|---|---:|---:|---:|
| Optimized D0 | 0.4844 s | 0.4836 s | — |
| Device separate D2 | 0.6564 s | 0.5174 s | **−10.62%** |
| Joint D2 | 0.5253 s | **0.3553 s** | **+22.82%** |

- Joint D2: **overall +22.82%** (target ≥10% met); **512 +26.49%**, **128 −8.39%**; old prompts +23.03%, new independent prompts +15.23%.
- Separate D2: 512 −6.97%, 128 −35.89%, overall −10.62% (slower).
- TTFT: D0 0.0384/0.0468 s; joint 0.0609/0.0673 s; separate 0.0810/0.0989 s.
- Calls: D0 32 target/0 shallow; joint 29.5/21 target and 0 shallow; separate 29.5/21 target plus 19/21 shallow.
- Joint D2 acceptance (derived from recorded proposed/rejected/unexamined counts): 128 offset1 635/722 (87.9%), offset2 196/634 verified (30.9%), 87 unexamined, 180 bonus; 512 offset1 528/528, offset2 528/528, 480 bonus.
- Memory probe: D0 174.7 MB allocated / 243.3 MB reserved; joint 191.4/243.3 MB; separate 191.8/243.3 MB.
- Exact output hashes all groups; no correctness failure. Context 128 is a disclosed regression; the target is met overall and at 512, not at 128.

## Resource envelope

Gate 169.29 s; benchmark 161.25 s; max owned GPU 1.47 GB / 1.06 GB; max RSS 2.04 GB / 1.94 GB; no pressure, OOM, stage-stale or liveness-stale event. All commands ≤600 s, arms ≤1200 s, reserved ≤18 GiB. Scratch 1.1 MB.

## Historical preservation and limits

- T0068’s failed one-shot gate (`experiments/results/T0068/attempt-001/`) is untouched; its three failures remain in `partition_numerics.json`.
- The cross-partition one-shot differences are consistent with FP32 partition-dependent GQA K/V arithmetic; the baseline hypothesis is supported by the independent separate control but not proven by a high-precision oracle.
- One checkpoint, one seed, one frozen prompt set; 15 reported family groups (one duplicated PPC group); no population/general speed claim, no retraining, 100M, dense campaign, default adoption, test metric, merge or next task.
- Step 4 (re-evaluate T0066 A0/A2 panel with corrected p+offset content mask) was **deferred** at the 180-minute boundary; no historical overwrite.

## Validation

```bash
python3 tools/rep/validate_result.py experiments/results/T0070/attempt-001 \
  --task T0070 --source 258ca7fc99e6e456d3204902e89b407ca1bb563b \
  --checks environment,corpus,greedy_correctness,joint_cache,partition_numerics,paired_inference,resource_efficiency,handover
```

Clean-tree CPU regression: **76 scripts / 77 REP reports**, exit 0. Hosted CI on the evidence head is recorded in the PR. No merge, closure, default adoption or automatic next task.
