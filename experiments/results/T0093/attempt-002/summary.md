# T0093 attempt-002 — corrected supervision, paired fidelity and actual ultra-long frontier

Task: #304 / T0093/002, IMP+EXP+VAL, C0048/D0048. Attempt: 002.
Instruction/task commit: `1f00c873a172aa582ab2543a0489acc9dfb7fe90`
(`experiments/tasks/T0093-attempt-002-ultralong-kv.md`, blob
`c9291f55e1cf9bbeb168d374a4c7a48e9cf84983`).
Frozen tested source: `a17a0d29ef0d13b3eb23d87a6ce49c64ab563075`.
Paired fidelity was measured at
`82fc593802177f0038d6271787feb4fd3c59596a`; CPU oracles were regenerated at
`a17a0d29ef0d13b3eb23d87a6ce49c64ab563075`. The only later changes are
frontier-worker periodic MPS allocator release and supervisor `top`-footprint
telemetry. `src/splot/long_context.py`, `tools/t0093_fidelity.py` and
`tools/t0093_oracle.py` are byte-identical between the two commits.
Branch: `research/T0093-attempt-002`.
Evidence directory: `experiments/results/T0093/attempt-002/`.

## Outcome

**Failed / blocked, reported honestly.** The corrected independent supervisor,
grouped codecs, direct BF16-reference paired fidelity, bounded page reads,
lineage-checked cache transactions and strict actual-model parity were
implemented and tested. The predeclared paired fidelity gate **failed**: no
FP8/INT8 arm passed every required 4K/16K workload and seed cell against the
direct BF16 reference. The reviewed engineering-only diagnostic lane therefore
applies to the actual contiguous capacity runs; no qualified quantisation,
learned-quality or deployment claim is made.

Actual contiguous FP8 diagnostic prefill/decode completed at 64K, 128K and
256K, and matched BF16 at 64K, 128K and 256K. **512K and 1M were not
completed.** The independent host `memguard`
launch agent enforces a 6144 MB per-process `top` footprint; the first 512K
attempt was stopped at 493,568/524,288 tokens at 6160 MB, and the bounded
attempts stopped at 417,792 and 327,680 tokens under the 6000/6100 MB
supervisor caps. The 1M attempts reached 120,832 and 112,640 tokens before
operator stop for remediation. This is a genuine host resource-safety blocker,
not a capacity-only claim or padded result. No host guard, reserve or
scientific gate was relaxed.

## Supervisor corrections and validation

- Real current swap parsed from `sysctl vm.swapusage` with binary units; the
  previous cumulative `Swapouts` counter is no longer treated as current swap.
- Cumulative `Pageouts`/`Swapouts` are kept separate from current swap and
  converted to delta/rate over a declared window.
- Missing or malformed telemetry fails closed; there is no zero fallback.
- Preflight admission uses `envelope + reserve`; in-run samples use only the
  reserve, so the prospective envelope is not double-counted after allocation.
- Worker source/config is pinned by SHA-256 manifest; a stale manifest or
  mismatched worker fails closed before launch.
- Supervisor-issued run ID, worker PID, monotonic heartbeat sequence and actual
  progress value are validated. Re-reading an unchanged atomic file is normal
  and does not reset either watchdog; a changed payload with a non-advancing
  sequence or a counter reset fails closed.
- Owned process-group RSS and PID membership are sampled; termination is
  bounded to the owned group (SIGTERM, grace, SIGKILL).
- `PYTORCH_ENABLE_MPS_FALLBACK=0`, an explicit finite MPS fraction, finite cache
  capacity `N+16`, page bound and cache-byte cap are enforced.
- Focused supervisor tests: **23/23** (malformed/missing telemetry, swap units,
  reserve/admission split, counter reset, stale/missing progress, RSS/MPS/
  footprint caps, owner stop, pinned manifest, child/PID handling and bounded
  termination).
- A real 4K MPS supervised probe completed with no violation before the matrix.
- The host runs an independent `memguard` launch agent with a 6144 MB `top`
  footprint cap. The first 512K attempt was stopped by that external agent at
  493,568/524,288 tokens (exit -15) with no supervisor reserve violation. The
  failure is preserved. Remediation: periodic `torch.mps.empty_cache()` every
  four chunks for 512K/1M, plus supervisor `top`-footprint sampling and a
  6000 MB cap below the external limit; the 512K/1M runs were repeated under a
  fresh preflight.

## Paired fidelity — BF16 direct reference

24 fresh supervised processes: lengths 4096/16384, workloads
uniform/mixed/outlier, seed 42 with three repeats and seed 43 confirmation,
arms BF16, FP8 g64, FP8 g32, INT8 g64, INT8 g32. All 24 supervisors completed;
0 failed runs; 96 candidate cell rows. No cell was pooled away.

| arm | cells | passed | worst attention nRMSE | min head cosine | worst logit nRMSE | max physical ratio to BF16 |
|---|---:|---:|---:|---:|---:|---:|
| FP8 g32 | 12 | 2 | 0.0951 | 0.99359 | 0.2976 | 0.5455 |
| FP8 g64 | 12 | 2 | 0.0829 | 0.99601 | 0.2887 | 0.5455 |
| INT8 g32 | 12 | 7 | 0.0182 | 0.99981 | 0.3141 | 0.5455 |
| INT8 g64 | 12 | 7 | 0.0169 | 0.99983 | 0.2227 | 0.5455 |

All arms pass the predeclared attention nRMSE (<=0.10), nonzero-head cosine
(>=0.99) and physical-storage (<=60% of matched BF16) bounds. The failures are
full final-logit nRMSE above 0.10 in multiple workloads and seeds; examples:
FP8 g64 4K mixed seed42 0.289 and 4K uniform seed43 0.163; INT8 g64 4K mixed
seed43 0.223 and 16K mixed seed43 0.114. This is a genuine negative screening
result on random-initialized weights, not a gate relaxation. The deterministic
selection is therefore `UNQUALIFIED-FIDELITY` with original FP8 g64 for the
engineering diagnostic lane.

Packed physical bytes include codes, scales, padding and per-token metadata.
FP8/INT8 are 54.55% of matched BF16 at the tested shapes; group32 uses BF16
scales so it does not add bytes relative to group64 FP32 scales at head_dim 64.

## Correctness oracles

- Grouped FP8 g64/g32 and INT8 g64/g32 codes and scales match the independent
  Python oracle exactly; E4M3FN native in-range codes match PyTorch CPU float8;
  overflow saturates finite; INT8/INT4 packing is exact.
- Tiled attention matches dense across FP32/BF16/FP8/INT8/INT4 at
  T=1/17/127/129/257/513; maximum observed 1.07e-6. Independent Python/FP64
  attention maximum 3.02e-7. Document reset 4.77e-7; uneven tail 5.96e-7;
  group32 2.98e-7; empty and all-masked return exact zeros; future perturbation
  leaves earlier queries unchanged.
- Runtime FP32 RoPE vs independent FP64 on unit input through position
  4,194,303: 0.00941, below the 0.02 threshold; FP64 path 0.0 and high-precision
  path 2.07e-10.
- Cache lineage/owner/epoch, cross-instance/future/corrupted-state rejection,
  rollback/truncate and runner snapshot/restore pass.
- Actual FP32 model vs packed runner strict absolute logit tolerance 1e-5:
  T=17 2.15e-6, T=129 4.60e-6, T=257 6.21e-6, T=513 7.69e-6, matched
  single-partition 4K 7.33e-6. Cross-partition 1K-chunk 4K is reported
  separately at 1.016e-5 and is not substituted into the strict gate.

## Actual contiguous frontier

| dtype | rung | status | prefill s | decode s | cache B | MPS driver B | RSS B | capacity |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| FP8 g64 diagnostic | 65,536 | passed | 83.70 | 15.10 | 113,273,856 | 2,019,000,320 | 2,587,656,192 | 65,552 |
| FP8 g64 diagnostic | 131,072 | passed | 267.58 | 30.95 | 226,520,064 | 2,299,150,336 | 2,565,931,008 | 131,088 |
| FP8 g64 diagnostic | 262,144 | passed | 943.72 | 64.94 | 453,012,480 | 2,725,871,616 | 2,597,437,440 | 262,160 |
| FP8 g64 diagnostic | 524,288 | blocked (host footprint) | — | — | — | — | — | — |
| FP8 g64 diagnostic | 1,048,576 | blocked (host footprint) | — | — | — | — | — | — |
| BF16 | 65,536 | passed | 76.71 | 10.72 | 207,668,736 | 2,243,411,968 | 2,571,780,096 | 65,552 |
| BF16 | 131,072 | passed | 250.94 | 24.28 | 415,286,784 | 2,744,647,680 | 2,467,102,720 | 131,088 |
| BF16 | 262,144 | passed | 901.17 | 48.68 | 830,522,880 | 3,411,951,616 | 2,436,857,856 | 262,160 |

## Resource safety

- 30 supervised runs completed with no reserve, cap, telemetry, heartbeat or
  progress violation: 24 fidelity runs and 6 frontier runs (FP8 64K/128K/256K,
  BF16 64K/128K/256K).
- Frontier maxima: RSS 2,597,437,440 B (FP8 256K), MPS driver
  3,411,951,616 B (BF16 256K), cache 830,522,880 B (BF16 256K), `top`
  footprint 5,996 MB (BF16 256K).
- The independent host `memguard` launch agent enforces a 6144 MB per-process
  footprint. The first 512K run was stopped at 493,568/524,288 tokens at
  6160 MB; bounded attempts stopped at 417,792 and 327,680 tokens under
  6000/6100 MB supervisor caps. 1M attempts reached 120,832 and 112,640
  tokens. BF16 256K first stopped at 6077 MB under the 6000 MB cap, then
  completed at 5996 MB with per-chunk allocator release under the 6100 MB cap.
- No unrelated process was killed and no host guard, system setting or
  scientific gate was relaxed. The failures are preserved in
  `prior-failures.json` and the summary below.

## Learned context

`not_run`: no repository-approved, already-local independently admitted exact
trained Nano R2 I0 checkpoint/tokenizer was present. No transfer or new
training was performed. Random-initialized fidelity and capacity are not
learned language capability.

## Failures and corrections retained

- The first attempt-002 supervisor version double-counted the prospective
  envelope on every in-run sample; corrected to admission-only `envelope +
  reserve` and in-run `reserve`, with a regression test.
- The first version treated an unchanged heartbeat file as a counter violation;
  corrected to accept an unchanged atomic file without resetting the watchdog
  while rejecting a changed payload with a non-advancing sequence.
- The first version did not read the final completed progress after worker
  exit; corrected.
- An early paired-attention helper used normalized tile sums as unnormalized
  sums; corrected to `exp(logsumexp - tile_max)`, restoring exact BF16 pairing.
- An early grouped-codec oracle comparison broadcast scales with the wrong
  shape; corrected to a flat per-group comparison.
- An early runtime-RoPE check compared a unit input against a random-input
  oracle; corrected to the same unit input.

## Reproduction

```sh
python3.13 tools/test_t0093_long_context.py
python3.13 tools/test_t0093_fidelity.py
python3.13 tools/test_t0093_supervisor.py
python3.13 tools/t0093_study.py --mode oracles --task-commit <task> --source-commit <source>
python3.13 tools/t0093_fidelity_study.py --runs <fidelity-runs> --out <fidelity-runs>
python3.13 tools/t0093_supervisor.py --worker tools/t0093_frontier.py ... 
python3.13 tools/t0093_assemble.py ...
python3.13 tools/rep/validate_result.py experiments/results/T0093/attempt-002 \
  --task T0093 --source <source> --checks \
  preservation,codec_oracle,attention_oracle,causal_transactions,rope_oracle,\
actual_model_parity,quant_fidelity,packed_memory,device_backend,\
resource_safety,long_context_frontier,learned_context,privacy,regression
```

## Residuals

- Random-initialized model fidelity is not learned language capability; the
  FP8/INT8 screening failure is an engineering result.
- No qualified FP8/INT8 codec was found at the required 4K/16K cells.
- 512K/1M are blocked by the host 6144 MB per-process footprint guard; the
  preserved partial runs reached 493,568/524,288 (first 512K), 417,792 and
  327,680 (bounded 512K), and 120,832/112,640 (1M) tokens. The verified
  contiguous maxima are 262,144 tokens for both FP8 diagnostic and BF16.
  No completed capacity beyond those maxima is claimed.
- 2M/4M were not run; the measured 1M envelope and quadratic growth did not
  admit a safe admission with the required reserve.
- The runner is an isolated opt-in inference prototype; no default model path,
  cache ABI, training path, architecture or configuration was changed.
