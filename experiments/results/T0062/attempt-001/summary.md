# T0062 attempt-001 — architecture-first sparse training efficiency

**Task:** T0062 IMP+VAL, attempt 001; issue #197; D0034; merged revised spec.
**Instruction commit:** `098329ca1bb653b2ac31968b2c55db1064141c2c`.
**Tested/source commit:** `8e0f6dcd3653344f32e2dbd133d6f0334dbc0ab7`.
**Branch:** `research/T0062-measured-quality-cost-attempt-001`.
**Outcome:** **passed** — the exact FP32 chunk64 R2 reference was profiled, one substantive GDN execution candidate was implemented and qualified bitwise, and the candidate reduced measured end-to-end update time by **32.8%** on the mixed-document 128-update run and **42.3%/41.0%** at T512/T2048, with identical model/optimizer state and panel BPB. No dense repeat campaign, 100M, default change or test metric.

## Cohort and scope

- T0060 verified cohort/config/checkpoints reused read-only: manifest `5c49109c694b558db75b2ed6509cf971f502afe5f4d87af69ec1cc90e9c0bdef`, tokenizer `4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc`, 9,544,139 train content targets, test sealed.
- No new acquisition, tokenizer, corpus, install, cloud or private transfer. Test was never read.
- Reference is the exact SPLOT FP32 chunk64 R2 path, all MoE opt-ins off, same seed/order/objective.

## Measured bottleneck

| Shape | Step ref (s) | GDN fwd/bwd (s) | GDN share | GQA (s) | MoE (s) | Optimizer (s) | Checks (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| B8/T512 | 0.5226 | 0.1234/0.2420 | 69.9% | 0.0570 | 0.0361 | 0.0257 | 0.0148 |
| B2/T2048 | 0.4788 | 0.1026/0.2171 | 66.8% | 0.0575 | 0.0354 | 0.0258 | 0.0148 |

GDN is rank 1 by measured Amdahl leverage (elimination bound 3.32× at T512). Attention, MoE, optimizer and fail-closed checks are smaller. Harness overhead is separately measured in `matched-learning.json`: data/stream 15.5%, finite checks 2.3%, label logging 0.04% of end-to-end time; no check was removed.

## Selected candidate

**Bounded CUDA-graph pool for the exact eager `delta_chunk64` kernel** (`tools/t0062_delta_graph.py`, default off).

- Captures the same eager forward/backward for fixed 512/2048-token runs; each graph owns static buffers; no graph is reused within a step.
- Falls back to eager for shorter document runs, eval/no-grad, unsupported shapes or pool exhaustion.
- No arithmetic change: bitwise output, state, gradients, optimizer step and RNG in the one-step check; 128-update model and optimizer digests are bitwise equal to the reference.
- Rejected alternatives: larger GDN chunks (T0054 step gate), Inductor GDN compile (1.85× but step gate 6.3e-5), shared per-function graph (wrong backward inputs), whole-step graph (capture rejected by `segments().tolist()`), grouped MoE (T0052 ~0.88%).

## Matched learning

128 updates, same init/order/seed/objective, 1,024 unique blocks, fixed 160-block T0060 panel.

| Arm | Panel BPB before | Panel BPB after | Median end-to-end step | Peak allocated | Peak reserved |
|---|---:|---:|---:|---:|---:|
| Reference | 4.101966 | 2.978472 | 0.6276 s | 4.85 GB | 5.14 GB |
| Candidate | 4.101966 | 2.978472 | 0.4218 s | 5.18 GB | 7.10 GB |

- **Speedup 1.488×; median end-to-end reduction 32.8%.**
- Model digest equal: `6cadc725d120df79f06d52d8e3a231758c826a4332073e67c02dbe3590b52b62`; optimizer digest equal; panel BPB identical; no quality regression.
- Graph coverage 53.2% of delta calls on mixed documents; all 512-token runs use graphs, shorter runs fall back.

## Profile and resource effect

| Shape | Ref step | Cand step | Speedup | Reduction | Ref reserved | Cand reserved |
|---|---:|---:|---:|---:|---:|---:|
| B8/T512 | 0.5226 | 0.3018 | 1.732× | 42.3% | 5.34 GB | 6.96 GB |
| B2/T2048 | 0.4788 | 0.2826 | 1.694× | 41.0% | 6.18 GB | 13.18 GB |

- GDN inclusive forward/backward fell from 0.1234/0.2420 s to 0.0557/0.1001 s at T512.
- **Memory is a regression, not a win:** reserved rose from 5.14 to 7.10 GB mixed and from 6.18 to 13.18 GB at T2048; all below the 18 GiB cap.
- Capture is one-time (0.954 s mixed) and excluded from steady-state medians.
- GPU utilization is an instantaneous `nvidia-smi` snapshot, not an average; delta memory traffic is an analytical I/O estimate, not a DRAM counter.

## Correctness and resume

- CPU float64 oracle: output/state/grad max abs 2.78e-17/4.51e-17/4.34e-18; passed.
- CUDA one-step: loss bitwise, gradient max abs 0, model/optimizer/RNG digests equal.
- Candidate-mode 2+2 resume equals uninterrupted 4 updates for model, optimizer and RNG.
- Reference 9M-to-final fresh-load resume rechecked and passed; T0060 provided the same-path pre-existing preflight before T0062 learning.

## Limits

- Fixed 512/2048-token graph path; shorter document runs fall back. Mixed-document coverage is 53.2% of delta calls.
- Reserved memory is higher; no memory-reduction claim.
- One seed, one checkpoint/batch profile and one 128-update matched run; no population-level claim.
- T0060 reference cost was ~5.305× dense update time; this candidate reduces the reference by 32.8%, but does not establish sparse-vs-dense parity or theoretical sparse benefit.
- No dense repeat-epoch campaign, 100M training, architecture/default change, production freeze, test metric, merge or automatic next task.

## Proposed next action

Extend the bitwise graph-pool approach to the remaining short-document GDN runs (per-length pools or a reviewed padded-bucket kernel), then GQA attention. Success threshold: >=20% additional median end-to-end update reduction with step relative L2 <=1e-5 and unchanged BPB. Human review is required before adoption or a larger change.
