# T0078 attempt-001 — exact IO-aware GQA execution and measured CUDA cost

- **Task:** T0078 IMP+VAL, issue #241, D0045/#85/#10/#2.
- **Tested source:** `c8830d656e3e0f4ae6a7f569a3dd533138165aef`.
- **Task commit:** `2c5b52a6f44bc7c0aaf03f3ef6cacc47c02576c1`.
- **Branch:** `research/T0078-exact-attention-attempt-001`.
- **Real checkpoint:** T0073 seed42-I0, SHA-256 `8c02939e12fbf79fb06d96701c761b91dec4e9205a9b2586f19ca186cbdf98df`, 319,831,551 B, step 1,618, 6,007,539 targets; config `30f37905…`.
- **Outcome:** **inference exact and measured; training gate failed; no matched continuation run.** No merge or default adoption.

## Backend dispatch

Actual forced-dispatch inventory on RTX 4090, PyTorch 2.10.0+cu128, FP32, TF32 disabled:

| Backend | FP32 availability | Actual result |
|---|---|---|
| FlashAttention | no | `No available kernel` |
| cuDNN attention | no | `No available kernel` |
| mem-efficient | **yes** | `fmha_cutlassF_f32_aligned_64x64_rf_sm80` |
| math | yes | SGEMM/elementwise kernels |
| tiled candidate | yes | exact reference math, bounded query blocks |

The fused mem-efficient kernel is real but **fails the fixed FP32 parity gate**: full-model 128-token logits max abs **1.92e-5** (> 1e-5). Math SDPA reaches 1.33e-5 and also fails. The isolated tiled backend is **bitwise exact** (logit max 0.0) and preserves the state dict/weights.

## Exactness

- CPU FP64 independent GQA oracle: 4/4 pass (gated/ungated, grouped heads, RoPE, multi-document, invalid/pad, cached lower-right single/multi-token append, fail-closed attachment).
- Real I0 prefill parity: 12/12 prompt/context checks, logit max **0.0**, cache exact; append cache exact.
- Timed inference: **288 runs / 144 reference-candidate pairs, 0 exactness failures**; greedy tokens, forced tokens, prefill logits and output hashes equal.
- Corrected panel: NTP content BPB **1.913262** both; offset2 depth-2 BPB **2.616247** both.
- D2 joint/separate tokens, acceptance/rejection stats, forced rejection and EOS are equal, but D2 cache states diverge: joint/separate max abs **1.45e-3** (> 1e-5). This is a real failed cache gate, not hidden.

## Measured inference (candidate/reference)

| Scope | Reference | Candidate | Candidate change |
|---|---:|---:|---:|
| 128 prefill median | 23.37 ms | 23.56 ms | +0.8% slower |
| 128 total (prefill+forced32+greedy32) | 977.9 ms | 987.4 ms | +1.0% slower |
| 384 prefill median | 28.68 ms | 30.29 ms | +5.6% slower |
| 384 total | 1457.3 ms | 1473.5 ms | +1.1% slower |
| natural 512 prefill | 31.2–32.1 ms | 33.3–34.0 ms | ~+6–8% slower |
| synthetic 2048 prefill | 70.2 ms | 81.5 ms | +16% slower |
| synthetic 4096 prefill | 134.4 ms | 176.4 ms | +31% slower |

At 4096 the candidate reduces peak **allocated** bytes from 1.797 GB to 1.232 GB (−31.4%), but reserved bytes are unchanged (2.521 GB) and latency is worse. There is no ≥10% end-to-end speed benefit. The candidate is not a provisional engineering success.

Training-step diagnostics: B1/T512 candidate 0.106 s vs reference 0.121 s; B8/T512 0.648 s vs 0.556 s (slower). Losses are identical. These are cost diagnostics only; the training numerical gate failed.

## Training gate — failed

- Gradient max abs 6.2e-8 and `allclose`; loss max abs 0.0.
- Actual Muon/AdamW one-step **parameter/optimizer relative L2 = 3.62e-5**, above the fixed 1e-5 limit.
- D2 joint/separate cache max diff 1.45e-3, above 1e-5.

Therefore the conditional 256-update matched continuation was **not started**, no continuation checkpoint was written, and no quality comparison is claimed. This is a preserved failed path, not a retried or selectively reported run.

## Resource envelope

- Benchmark completed in 365.7 s; preflight and dispatch completed; no OOM or pressure termination.
- Benchmark max owned GPU 7.56 GB; preflight two-model peak 12.67 GB (within the 12 GiB allocator cap / 16 GiB owned limit); RSS ≤2.5 GB; no test split read.
- No install, cloud, new corpus, 100M, dense campaign, default adoption, merge or next task.

## Limitations

- The exact candidate is tiled reference math, not a fused kernel; its only measured advantage is lower allocated peak at 4096 with worse latency and unchanged reservation.
- Fused FP32 mem-efficient and math SDPA are reported as failed numerical paths, not candidates.
- D2 cache and optimizer-step gates fail; therefore no matched learning, quality, or benefit claim.
- One checkpoint, one seed, descriptive engineering evidence only; no population or quality-superiority claim.
