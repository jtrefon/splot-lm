# T0064 attempt-001 — supported opt-in GDN graph execution and sustained training

**Task:** T0064 IMP+VAL, attempt 001; issue #202; D0034; merged specification `a3a4a7c2c793f31a422a35244735199311e9ec1e`.
**Tested/source commit:** `7037de5d718a2e84c5ed4d40b199b550453f3e50`.
**Branch:** `research/T0064-gdn-graph-integration-attempt-001`.
**Outcome:** **passed** — the T0062 prototype was promoted to an explicit, default-off SPLOT execution path with no global monkeypatch, bounded progressive capture, per-step lifetime guards and eager fallback. The preregistered 512-update matched SPLOT-only run reduced median whole-update time by **34.69%** (1.531×), with bitwise model/optimizer/RNG state, identical per-step objectives, identical 160-block panel BPB and identical full validation. The T2048 pool cap was reduced from T0062's 13.19 GB to 11.35 GB at equal throughput. No dense campaign, 100M training, architecture/default change, test metric, merge or automatic next task.

## Scope and safety

- Linux RTX 4090 only, bounded 180-minute owner-authorized window; actual evidence elapsed ~42 minutes.
- T0060 verified cohort/config/checkpoints reused read-only: manifest `5c49109c…`, tokenizer `4a79f541…`, 9,544,139 train content targets, sealed test. No new acquisition, tokenizer, install, cloud, private transfer or test read.
- Noise controls: FP32, chunk64, loops 2, B8/T512, seed 42, all MoE opt-ins off, same data/order/objective/optimizer for both arms.
- T0060 and T0062 evidence/checkpoints were not modified. The T0060 final checkpoint was used only for the separate 2+2 continuation qualification; sustained training started from fresh init as the specification permits.

## Integration

The supported path is `src/splot/delta_graph.py` plus explicit model/layer hooks:

- `HybridLM.enable_delta_graph(...)`, `disable_delta_graph`, `begin_delta_graph_step`, `end_delta_graph_step`, `abort_delta_graph_step`, `delta_graph_stats`.
- `GatedDeltaNet.set_delta_graph` / `clear_delta_graph`; default `delta_graph=None` executes the original eager `delta_chunk64`.
- `splot.gdn.delta_chunk64` is never reassigned. The CPU test asserts the module symbol is unchanged and that the graph pool is absent from `state_dict`.
- Guards cover step activity, poisoned state, training/eval, grad/no-grad, inference mode, autocast, CUDA device/index, capture stream, q/k/v/g/beta/state shapes, FP32 dtype, row-major non-overlapping layout, input `requires_grad`, and bounded slot exhaustion. Unsupported calls fall back to eager and record a stable reason.
- Lifetime: each call consumes a unique slot for the step; a backward hook counts pending work; `end_step` fails closed if backward is pending; `abort_step` poisons graph use; replay exceptions fall back eager and poison the pool. No static backward buffer is reused within a step.
- Capture: finite per-process CUDA cap, separate capture allowance, progressive slots, cache clear before capture, private-pool accounting via device free-memory delta, RNG snapshot/restore, and explicit `stopped_reason`.
- Checkpoint: the pool is not serialized; only graph configuration metadata is recorded. Optimizer state is canonicalized to contiguous tensors on load so Muon's BF16 Newton–Schulz step is bitwise reproducible across processes. Graph buffers are reconstructed after resume, never loaded from a checkpoint.

## Correctness

| Check | Result |
|---|---|
| CPU float64 oracle (scan vs chunk64) | output/state/grad max abs **2.78e-17 / 4.51e-17 / 4.34e-18**, passed |
| Full-length CUDA one step | loss bitwise, gradient max abs **0**, model/optimizer/RNG digests equal, 48/48 graph calls |
| Mixed-length fallback | loss/grad/model/optimizer/RNG bitwise, 42 graph + 6 shape fallbacks |
| Repeat slots across two steps | bitwise, 96 graph calls, two steps |
| Actual T0060 checkpoint 2+2 resume | reference and candidate both bitwise; reference=candidate; no graph keys |
| Guards | eval, no-grad, autocast, shape, dtype, pool-exhaustion reasons correct |
| Resource probe | 16 of 64 slots captured under a 1.5 GiB allowance; 20 pool-exhaustion + 12 shape fallbacks; no OOM |

## Pool trade-off and preregistered deployment

Fixed-shape profile, 12 synchronized updates per configuration, separate process per configuration:

| Shape | Pool | Median | Speedup | Reduction | Capture used | Peak reserved |
|---|---:|---:|---:|---:|---:|---:|
| T512 | 8 | 0.4965 s | 1.056× | 5.3% | 0.57 GB | 5.44 GB |
| T512 | 16 | 0.4464 s | 1.175× | 14.9% | 1.09 GB | 5.77 GB |
| T512 | 32 | 0.3806 s | 1.378× | 27.4% | 2.12 GB | 6.47 GB |
| **T512** | **48** | **0.3120 s** | **1.681×** | **40.5%** | **2.82 GB** | **6.96 GB** |
| T2048 | 4 | 0.4116 s | 1.168× | 14.4% | 1.95 GB | 7.83 GB |
| T2048 | 8 | 0.3505 s | 1.371× | 27.1% | 3.88 GB | 9.53 GB |
| **T2048** | **12** | **0.2917 s** | **1.648×** | **39.3%** | **5.80 GB** | **11.35 GB** |
| T2048 | 16 | 0.2928 s | 1.642× | 39.1% | 7.73 GB | 13.19 GB |

Reference medians: T512 **0.5244 s**, T2048 **0.4807 s**. Preregistered deployment: **T512 pool 48, capture limit 4 GiB, process cap 16 GiB**; **T2048 pool 12, capture limit 8 GiB**. Pool 12 matches pool 16 throughput at T2048 while reserving **1.84 GB less**, directly addressing T0062's unnecessary 13 GB reservation. No general memory-reduction claim.

## Sustained matched training

512 updates, 4,096 unique blocks, **1,782,549 unique content targets**, 1,786,704 NTP labels, 1,790,859 valid tokens, 7,079,969 token bytes, 60.62T analytical ideal MACs. Both arms start from fresh init with seed 42 and the same order. The reference captures the same pool but leaves it idle to match allocator state across processes; its execution remains eager. The no-pool profile reference is also reported.

| Metric | Reference | Candidate |
|---|---:|---:|
| Median whole update | **0.624052 s** | **0.407563 s** |
| Training loop | 320.842 s | 213.731 s |
| Full wall, process launch to exit | 489.459 s | 377.186 s |
| Tokens/s | 5,583.7 | 8,383.5 |
| Peak allocated | 5.713 GB | 5.218 GB |
| Peak reserved | 7.371 GB | 7.009 GB |
| Final panel BPB | **2.3562766435388656** | **2.3562766435388656** |
| Full validation BPB | **2.0192401353030265** | **2.0192401353030265** |

- **Speedup 1.531×; median reduction 34.69%; paired per-step median reduction 34.64%; full-wall reduction 22.94%.**
- Per-step objectives are bitwise equal for all 512 updates; order/labels equal; final model digest `564a31b1…`, optimizer digest `c8da2e13…`, RNG digest `ee7bb48f…` equal; routing invariant equal.
- Training graph coverage **66.88%** (16,674/24,930 delta calls); all 8,256 fallbacks are `qkv_shape_mismatch` on shorter document runs. Per-step coverage min 22.2%, median 62.5%, max 100%. No graph is used in eval/inference.
- Candidate capture: 48 slots, **0.911 s**, **2.785 GB** used under a 4 GiB capture allowance and 16 GiB process cap.
- Candidate peak reserved **7.009 GB** and reference **7.371 GB** in this matched run; the candidate is not claimed to reduce memory generally, because the matched reference also reserves the idle pool and capture adds 2.785 GB.

## Resource envelope and first failure

- Minimum GPU free during candidate run: **17.18 GB** (≥4 GiB); maximum owned GPU: **8.06 GB** (≤18 GiB); maximum RSS: **2.92 GB** (≤8 GiB); maximum swap: **96 MB**; all commands ≤600 s and both real arms ≤1800 s.
- The first reference run trained all 512 steps but was terminated at 352.04 s with `progress_stale` during final validation, because progress stopped before the heartbeat timeout. No checkpoint or metric from that run was used. An independent heartbeat thread was added; the rerun completed in 489.46 s. The failed run is preserved in `first-failure.json` and the sanitized supervisor logs.
- No resource-pressure, owner-stop, telemetry-loss or OOM event occurred in the final measured arms.

## Post-capture bottleneck and next mechanism

- Sustained candidate component shares: backward **38.0%**, forward **30.9%**, data **21.3%**, optimizer **6.2%**, checks **3.5%**, log **0.07%**.
- Post-capture inclusive module shares: **GDN 32.9%** (backward 18.3%, forward 14.6%), **GQA 23.4%**, **MoE 11.4%**. GDN remains rank 1, but its share is far below the reference's 69.9%.
- The remaining GDN cost is dominated by short-document fallback: **33.1% of delta calls** still use eager because the fixed 512-token graph shape does not match. The actionable next mechanism is **bounded per-length or padded-bucket GDN graph pools** for the most common short run lengths, keeping the same bitwise/lifetime contract; require ≥10% additional median reduction and unchanged BPB before adoption. GQA graph capture (23.4%) is the second candidate.

## Limitations

- One seed, one T0060 checkpoint/profile batch and one 512-update matched run; descriptive, not a population or superiority claim.
- Fixed 512/2048 graph shapes; mixed training coverage is 66.9%, with short-document eager fallback.
- The matched reference captures an idle pool to make cross-process Muon steps bitwise; this adds reference memory and makes the speed result conservative relative to the no-pool profile reference.
- Full wall includes setup, capture, initial/final validation, routing and checkpoint; it is not a pure training-loop number.
- Checkpoint files differ by metadata (`mode`, `graph_config`); model/optimizer tensors are bitwise equal and no graph buffers are serialized.
- No 100M training, dense repeat campaign, architecture/default change, production freeze, test metric, merge or automatic next task.
- T0060/T0062 evidence and checkpoints were preserved read-only.

## Validation

```bash
python3 tools/rep/validate_result.py experiments/results/T0064/attempt-001 \
  --task T0064 --source 7037de5d718a2e84c5ed4d40b199b550453f3e50 \
  --checks environment,corpus,graph_integration,candidate_correctness,resource_safety,matched_learning,resource_efficiency,handover
```

Local CPU regression on the clean tested source: **68 scripts / 72 REP reports**, exit 0. A post-assembly dirty-tree rerun hit the repository's clean-checkout guard (`tools/experiment.py`), not a test failure; hosted CI runs from a clean checkout and is authoritative for the evidence head. Structural validation is not scientific acceptance.

No merge, closure, 100M training, default adoption or automatic next task. Maintainer review is requested.
