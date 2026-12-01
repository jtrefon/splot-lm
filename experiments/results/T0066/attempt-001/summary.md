# T0066 attempt-001 — hardened GDN graph path and native MTP A2 learning/inference

**Task:** T0066 IMP+VAL, attempt 001; issue #207; D0034/D0036; merged specification `df4a3c388d88b6f746a6d64d31b06b2bdc763bf2`.
**Tested/source commit:** `64eae7380e1506f91222ca3acdb2fc41a1476249`.
**Branch:** `research/T0066-native-mtp-learning-attempt-001`.
**Outcome:** **passed on graph hardening, MTP learning guardrail, resume and exact inference; negative on the decode-speed target.** A0/A2 continuation from the exact T0060 5M checkpoint trained the native offset-2 head on real data, A2 preserved final NTP BPB within the preregistered 2% guardrail, all greedy D1/D2 outputs exactly matched D0, and cache/logit replay passed within the declared FP32 tolerance. The ≥10% decode target was **not met**: D1 was 13.26% slower; D2 was 4.56% faster overall and 9.65% faster at context 512. No adoption, merge or automatic next task.

## Scope and safety

- Linux RTX 4090 only; bounded 180-minute owner-authorized window; evidence elapsed ~45 minutes.
- T0060 verified manifest/tokenizer/panel/checkpoints reused read-only; no new acquisition, tokenizer, install, cloud, private transfer or test read. Test split never read.
- A0 and A2 continued from the exact same T0060 5M checkpoint (`957d7e41…`, step 1,344) with identical initial model/optimizer digests, order, seed, FP32 R2/B8/T512 and optimizer.
- Graph was not enabled for the MTP arms; both used the unchanged eager path. Prior T0064 speed evidence is retained, not re-claimed here.

## Graph hardening (T0066 step 1)

`src/splot/delta_graph.py` now enforces the exact supported signature and fails closed:

- All six inputs checked for CUDA device/index, FP32 dtype, shape, row-major/non-overlapping layout; q/k/v/g/beta `requires_grad`; state grad flag matched to the captured signature (`state_requires_grad`).
- Capture stream and autocast checks; single-forward/single-backward runner contract; second backward raises and poisons.
- No pool close while active or with pending backward; `HybridLM.disable_delta_graph` enforces the same.
- Capture: conservative 128 MiB first-slot bound, aggregate free/reserve and process-cap checks before each slot, separate capture allowance, over-limit slot discarded, no silent allocator-cap increase, and fail-closed capture OOM/error (no partial pool).
- Replay OOM/error raises instead of falling back eagerly; coverage counters exclude inactive/eval calls and report inactive reasons separately.
- CPU tests: **14** guard/lifetime/replay tests pass. CUDA regression: one-step 48/48 graph calls bitwise, mixed 42 graph + 6 shape fallbacks bitwise, two-step slot reuse bitwise, actual fresh reference/candidate 2+2 resume bitwise. Graph remains default off.

## Native MTP A2 learning (T0066 step 2)

384 matched updates per arm, 3,072 unique continuation blocks, **1,405,005 unique content targets**, 1,408,095 NTP labels, 1,411,185 valid tokens. A0 continued the original objective; A2 used the existing native MTP objective with depth/offset weights .25/.25. Offset-2 labels were verified exactly within documents: **15,476 checked, 0 bad**. A0's offset head received no gradient in all 384 steps; A2's offset projection/norm received finite gradients in all 384 steps.

| Metric | A0 | A2 |
|---|---:|---:|
| Panel NTP BPB | **1.8516741** | **1.8618723** (+0.55%) |
| Full validation BPB | **1.5603332** | **1.5659102** (+0.36%) |
| Early NTP accuracy | 28.53% | 29.55% |
| Offset-2 depth-1 accuracy | 0.0153% (untrained) | **14.04%** |
| Offset-2 depth-2 accuracy | 0.0153% (untrained) | **13.35%** |
| Offset-2 mean BPB | 4.8391 | **2.5608** |
| Offset-2 depth-2 ECE | 0.0359 | **0.0245** |
| Training loop | 243.51 s | 266.73 s (+9.5%) |
| Full wall incl. validation/checkpoint | 406.20 s | 433.47 s (+6.7%) |
| Peak allocated / reserved | 5.03 / 6.89 GB | 6.80 / 7.25 GB |

- A2 final NTP regression is **+0.55% panel / +0.36% full validation**, inside the preregistered ≤2% guardrail. The head is genuinely trained: offset-2 held accuracy rises from near chance to ~14%, and offset-2 loss falls from 11.07 to 6.21 during continuation.
- A0/A2 routing is not identical (different objective), but both satisfy the routing assignment invariant. No objective-total comparability or superiority claim is made.

## Trained-checkpoint D0/D1/D2 inference (T0066 step 3)

Eight independent eligible validation prompts (4 Polish social-science, 4 English education/life-science/math/physical-science), contexts 128/512, 32 greedy tokens, 3 paired repeats after warmup, same A2 target checkpoint. No raw prompt or output text is published; only token hashes and counts.

- **Exact target-token equality: all 144 measured runs** (D1 and D2 equal D0).
- Cache/logit replay: target and shallow caches/pending logits match a fresh prefill within `atol=1e-4, rtol=1e-5`; maximum observed absolute delta **1.14e-4** on a large logit, within allclose tolerance. Final cache lengths match; no rollback mismatch.
- Stochastic D2 trace validated (32 tokens, acceptance 0.571); no seed-identical sampled-sequence claim.

| System | Decode 128 | Decode 512 | Acceptance 128/512 | Target calls | Shallow calls |
|---|---:|---:|---:|---:|---:|
| D0 target-only | 0.3870 s | 0.3899 s | — | 33 | 0 |
| D1 serial shallow | 0.4962 s | 0.4350 s | 0.891 / 1.000 | 25 / 22 | 25.5 / 23 |
| D2 independent offset-2 | 0.4916 s | **0.3523 s** | 0.643 / 1.000 | 30 / 22 | 16 / 12 |

- **D1 paired median decode reduction: −13.26% (slower).**
- **D2 paired median decode reduction: +4.56% overall; +9.65% at context 512; negative at 128.**
- The preregistered ≥10% decode target is **not met**. This is a negative performance result, not a correctness failure; no speed/adoption claim is made.
- Bottleneck: target `verify`/`bonus` remains the largest phase, followed by shallow committed replay; D1 pays serial shallow draft + replay, while D2 at 512 reduces target calls but still pays target verification, bonus and shallow replay. The exact reference also transfers FP32 logits to CPU float64 for every proposal/verification (≈4.5–6.0 MB per 32-token run at V16384). Next actionable mechanism: a device-resident greedy verifier and reuse of the shallow verified-prefix cache (or a bounded shallow-state replay optimization), targeting ≥10% decode reduction at equal outputs.

## Resource envelope

Independent T0066 supervisor with **separate stage progress and liveness**, owned process group, deadline, host/GPU/RSS/swap checks:

| Arm | Elapsed | Min GPU free | Max owned GPU | Max RSS |
|---|---:|---:|---:|---:|
| A0 | 407.9 s | 17.86 GB | 7.38 GB | 2.93 GB |
| A2 | 435.1 s | 17.50 GB | 7.74 GB | 2.65 GB |
| Inference | 76.0 s | 24.15 GB | 1.09 GB | 1.93 GB |

All commands ≤600 s, arms ≤1800 s, CUDA reserved ≤18 GiB, ≥4 GiB GPU/host free, scratch 2.1 GB (<10 GiB). No pressure, OOM, stage-stale or liveness-stale event in a measured arm.

## Procedural notes

- Two tooling/smoke failures were fixed before measured arms: a missing `training_objective` import in the preflight helper, and an empty steady-list on a 2-update smoke. No measured arm was retried.
- The first graph regression run failed only the synthetic guard fixture because it used a grad-requiring state against the new default signature; one-step/mixed/slot/resume had already passed. The fixture was aligned to the explicit `state_requires_grad` contract and the full regression passed.
- The combined offset-2 panel aggregation was corrected from a two-depth sum to a per-depth mean; A0/A2 panels were re-evaluated from their saved checkpoints. Training and checkpoints were unchanged.
- The first full inference selector was found to choose only 1 Polish prompt; it was replaced before freezing with a balanced 4 PL / 4 EN selector. Both selection audits were negative on the ≥10% target; the balanced result is the published one. No acceptance gate was relaxed.
- T0060/T0064 evidence and checkpoints were preserved read-only.

## Limits

- One seed, one continuation segment and one A2 checkpoint; descriptive, not a population or superiority claim.
- Offset-2 held accuracy is modest (~14%); no claim of frontier MTP quality.
- The exact D0/D1/D2 reference is not an optimized production decoder; latency includes CPU float64 probability work and host/device transfer.
- The ≥10% decode target is not met; D2 at 512 is 9.65% faster but overall only 4.56%.
- No 100M training, dense campaign, architecture/default change, production freeze, test metric, merge or automatic next task.

## Validation

```bash
python3 tools/rep/validate_result.py experiments/results/T0066/attempt-001 \
  --task T0066 --source 64eae7380e1506f91222ca3acdb2fc41a1476249 \
  --checks environment,corpus,graph_hardening,mtp_objective,integrity_resume,matched_learning,mtp_inference,resource_efficiency,handover
```

Clean-tree CPU regression: **72 scripts / 74 REP reports**, exit 0. Hosted CI on the evidence head is recorded in the PR. Structural validation is not scientific acceptance.

No merge, closure, 100M training, default adoption or automatic next task. Maintainer review is requested.
