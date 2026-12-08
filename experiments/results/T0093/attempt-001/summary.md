# T0093 attempt-001 — precision-aware ultra-long context on actual SPLOT Nano R2

Task: #304 / T0093/001, IMP+EXP+VAL, C0047/D0048. Attempt: 001.
Instruction/task commit: `427b2a9a3af70265b7a2fa7eb0c12c7870838bc7`
(task filename `experiments/tasks/T0093-ultralong-kv.md`,
blob `0b35b49cf9ad650c6b9972ea5ce0139044ccf7aa`,
content SHA-256 `decdd6c0ed76527c1b9dbf43d45b0ad65e4e08a7ebb778922c3c5f404e6faa1f`).
Tested source commit: `6ed0f17cccc4618c63c8e974b20b69db7d5d2acc`.
Branch: `research/T0093-ultralong-kv`.
Evidence window: 2026-12-08T19:24:00Z to 2026-12-08T20:43:00Z.
Evidence directory: `experiments/results/T0093/attempt-001/`.

## Outcome

**Failed / blocked, reported honestly.** The actual packed KV path, tiled
two-axis online-softmax attention, actual Nano R2 inference runner, independent
oracles, strict supervisor and contiguous FP8 frontier were delivered and
tested. The predeclared FP8/INT8 quantisation screening gate did **not** pass at
4K/16K on random-initialized weights, and the 1,048,576-token target was **not
reached**: the maximum safely verified contiguous length was **262,144 tokens**.
The 512K run was stopped by the independent supervisor at 376,832/524,288
tokens and the first 1M attempt at 131,072 tokens because host available memory
fell below the declared reserve. This is a genuine shared-host resource-safety
blocker, not a capacity-only or extrapolated claim.

No default model path, cache ABI, training path or architecture was changed.
No corpus, tokenizer backend, private artifact, Linux dependency or new package
was used. No learned-context or language-quality claim is made.

## Preservation

The reviewed task blob/content, `/009` evidence, `/010` and `/012` evidence,
Linux `/011` task-owned files, the default source files (`dense.py`,
`recurrent.py`, `hybrid.py`, `sparse.py`, `mtp.py`, `gdn.py`, `moe.py`) and the
default configs are unchanged. The source diff from the task commit contains
only the new task-owned files. See `preservation.json`.

## Delivered implementation

- `src/splot/long_context.py`: isolated opt-in inference backend.
  - `PackedKVCache`: append-only pages, actual one-byte E4M3FN codes with
    per-token/head K/V scales, INT8, packed INT4, BF16 and FP32 storage;
    metadata, capacity, owner, truncate/rollback, page and memory accounting.
  - `tiled_gqa_attention`: bounded query/key tiles, online FP32 max/sum/weighted
    value accumulation, causal/document masking, no T x T allocation.
  - `LongContextRunner`: actual `SPLOTLM` Nano R2 block execution, FP32 GDN
    state, six logical GQA caches, coda K/V-only intermediate chunks, optional
    final-position projection, 16-step greedy decode, snapshot/restore.
  - `rope_hp`: explicit higher-precision range reduction (not required by the
    measured error; ordinary RoPE error was 0.0 in FP64).
- `tools/t0093_oracle.py`: independent Python/FP64 E4M3FN, INT8/INT4, RoPE and
  dense GQA attention oracle.
- `tools/t0093_frontier.py` and `tools/t0093_supervisor.py`: actual contiguous
  frontier worker and independent owned-process-group supervisor with host/MPS
  telemetry, caps, heartbeat and owner-stop support.
- `tools/t0093_study.py` and `tools/test_t0093_long_context.py`: evidence
  generator and focused tests.
- No monkey patch, global mutable state or default integration.

## Codec and attention oracles

- E4M3FN codec: **4,109/4,109** values matched the independent oracle; native
  in-range codes matched PyTorch CPU float8; overflow saturated to finite
  `±448`; all zeros canonicalised to `+0`; NaN codes are never produced.
  Scale max absolute error vs the independent oracle: `7.98e-10`.
- INT8/INT4 packing: **0** mismatches; INT4 nibble packing/unpacking exact.
- Tiled attention vs dense: all codecs (FP32/BF16/FP8/INT8/INT4) at T = 1, 17,
  127, 129, 257 and 513; maximum absolute error `< 2e-5`.
- Independent Python/FP64 attention at T = 1, 17, 127: maximum absolute error
  `< 2e-5`.
- Document reset maximum error `4.77e-7`; uneven tile tail `5.96e-7`; future
  perturbation leaves earlier queries unchanged.
- RoPE positions through 4,194,303: ordinary FP64 error `0.0`; high-precision
  variant `2.07e-10`, far below the 0.02 isolation threshold.
- Cache rollback/truncate, stale/owner rejection and runner snapshot/restore
  all passed.

## Actual model parity

CPU actual `SPLOTLM` Nano R2 (`chunk64`, FP32, seed 42) vs the packed runner:

| length | max abs | tolerance | normalized RMSE |
|---:|---:|---:|---:|
| 17 | 2.15e-6 | 2.79e-5 | 9.1e-7 |
| 129 | 5.19e-6 | 2.92e-5 | 1.9e-6 |
| 257 | 7.21e-6 | 2.99e-5 | 2.5e-6 |
| 513 | 9.86e-6 | 3.06e-5 | 3.2e-6 |
| 4096 chunked | 1.016e-5 | 2.56e-5 | 6.4e-6 |

Tiled vs explicit dense dequantised attention was exact within `2.15e-6`.
The packed runner is therefore an exact-given-stored-values implementation of
the actual model on the tested shapes.

## Quantisation fidelity (4K and 16K, MPS)

Pure codec error on the A0 cache, and full-model final-logit error against the
FP32 runner:

| length | workload | arm | codec nRMSE | codec cosine | logit nRMSE | gate |
|---:|---|---|---:|---:|---:|---|
| 4096 | uniform | BF16 | 0.0017 | 1.00000 | 0.1010 | — |
| 4096 | uniform | FP8 | 0.0250 | 0.99969 | 0.1252 | fail |
| 4096 | uniform | INT8 | 0.0059 | 0.99998 | 0.1130 | fail |
| 4096 | uniform | INT4 | 0.1076 | 0.99426 | 0.2247 | exploratory |
| 4096 | mixed | BF16 | 0.0017 | 1.00000 | 0.0275 | — |
| 4096 | mixed | FP8 | 0.0251 | 0.99969 | 0.2374 | fail |
| 4096 | mixed | INT8 | 0.0059 | 0.99998 | 0.0464 | pass |
| 4096 | mixed | INT4 | 0.1076 | 0.99426 | 0.3390 | exploratory |
| 4096 | outlier | BF16 | 0.0017 | 1.00000 | 0.0073 | — |
| 4096 | outlier | FP8 | 0.0251 | 0.99969 | 0.1184 | fail |
| 4096 | outlier | INT8 | 0.0059 | 0.99998 | 0.0382 | pass |
| 4096 | outlier | INT4 | 0.1068 | 0.99435 | 0.4073 | exploratory |
| 16384 | uniform | FP8 | 0.0251 | 0.99969 | 0.0691 | pass |
| 16384 | uniform | INT8 | 0.0059 | 0.99998 | 0.0516 | pass |
| 16384 | mixed | FP8 | 0.0251 | 0.99969 | 0.0751 | pass |
| 16384 | mixed | INT8 | 0.0059 | 0.99998 | 0.0432 | pass |
| 16384 | outlier | FP8 | 0.0251 | 0.99969 | 0.1096 | fail |
| 16384 | outlier | INT8 | 0.0059 | 0.99998 | 0.0292 | pass |

**The predeclared A2/A3 gate failed.** FP8 failed at 4K on all three workloads
and at 16K outlier; INT8 failed at 4K uniform. The pure codec/attention operand
error and per-head cosine pass (FP8 nRMSE 0.025, cosine 0.99969; INT8 nRMSE
0.0059, cosine 0.99998), but the full-model final-logit nRMSE exceeds 0.10 on
the failing cells. BF16 passed all measured cells. Random-initialized model
fidelity is not language quality; no gate was relaxed. 64K/128K fidelity was
not completed because the 64K evidence job was terminated under host memory
pressure; it is recorded as not_run/blocked, not as a pass.

## Packed memory

Actual cache bytes at equal length (4K/16K):

| dtype | bytes/token | ratio to FP32 | ratio to BF16 |
|---|---:|---:|---:|
| FP32 | 6,144 | 1.000 | 1.973 |
| BF16 | 3,072 | 0.508 | 1.000 |
| FP8 | 1,536 | 0.277 | **0.545** |
| INT8 | 1,536 | 0.277 | 0.545 |
| INT4 | 768 | 0.154 | 0.273 |

FP8 is **54.5% of BF16 KV bytes**, satisfying the ≤60% storage requirement.
The 256K FP8 run used 456,523,776 B of cache (1,741 B/token including pages,
scales, positions and documents) with 2,289,188,864 B MPS driver memory.

## Actual contiguous frontier

Each rung is a fresh contiguous document of actual synthetic model token IDs
processed through prelude, both recurrent passes and coda; all six logical GQA
cache lengths equal the prefix length after prefill and prefix+16 after decode;
positions are contiguous; GDN state is present; final logits are finite; 16
actual greedy decode steps were executed. Token digests are recorded.

| length | prefill s | cache B | MPS driver B | process RSS B | 16-step decode | status |
|---:|---:|---:|---:|---:|---|---|
| 4,096 | 2.503 | 10,616,832 | 1,367,310,336 | 692,781,056 | yes | passed |
| 16,384 | 9.932 | 31,850,496 | 1,532,198,912 | 737,820,672 | yes | passed |
| 65,536 | 70.635 | 116,785,152 | 1,726,660,608 | 749,240,320 | yes | passed |
| 131,072 | 229.682 | 230,031,360 | 1,930,330,112 | 1,805,484,032 | yes | passed |
| 262,144 | 828.413 | 456,523,776 | 2,289,188,864 | 1,619,329,024 | yes | passed |

**Maximum verified contiguous length: 262,144 tokens.** The 1,048,576-token
target was not reached. The 512K attempt reached 376,832/524,288 tokens before
the supervisor stopped it because available host memory fell below the 2.5 GB
reserve; the first 1M attempt reached 131,072 tokens before the supervisor
stopped it below the 1.5 GB reserve while a concurrent evidence job was running.
The 64K fidelity job was separately terminated under host pressure. The
supervisor, progress, swap/pageout and violation records are preserved in
`supervised.json` and `resource-safety.json`. 2M and 4M were not run because the
measured quadratic growth and shared-host memory envelope did not admit a safe
run.

## Device and resource safety

MPS was available and used; model parameters and packed pages were on MPS; no
silent CPU fallback was observed. The independent supervisor sampled owned RSS,
host available memory, MPS driver memory, pageouts and swap, and terminated only
its owned process group on pressure. The maximum completed-rung RSS was
1.62 GB and MPS driver 2.29 GB at 256K. The 512K attempt peaked at 1.49 GB RSS
and 2.61 GB driver before the host-pressure stop. No unrelated process was
killed and no system setting was changed.

## Checks

- `preservation` — passed: task content and protected files unchanged.
- `codec_oracle` — passed: E4M3FN/INT8/INT4 exact vs independent oracle.
- `attention_oracle` — passed: tiled vs dense/FP64 across codecs and tails.
- `causal_transactions` — passed: rollback/truncate/owner/stale/snapshot.
- `rope_oracle` — passed: positions through 4,194,303 far below threshold.
- `actual_model_parity` — passed: actual Nano R2 vs packed runner within the
  declared FP32 tolerance, including 4K chunked.
- `quant_fidelity` — **failed**: FP8/INT8 full-model logit gate at 4K/16K;
  BF16 passed; 64K/128K not completed under host pressure.
- `packed_memory` — passed: FP8 is 54.5% of BF16 bytes.
- `device_backend` — passed: MPS available and used.
- `resource_safety` — blocked: completed rungs safe; 512K/1M stopped by host
  memory pressure; no target padding.
- `long_context_frontier` — **blocked**: 262,144 verified; 1,048,576 not reached.
- `learned_context` — **not_run**: no admitted trained Nano R2 I0
  checkpoint/tokenizer was present; no transfer or new training.
- `privacy` — passed: evidence scan found no private path, hostname, username,
  credential, binary or oversized file.
- `regression` — passed: focused T0093 tests and local CPU/REP regression
  (133 scripts / 117 existing REP reports at the tested source).

## Development failures and corrections

1. The first tiled online-softmax draft used the normalised softmax tile sum as
   the unnormalised sum; the tile sum is now `exp(logsumexp - tile_max)`, and
   tiled attention matches dense to `<2e-5`.
2. The first chunked runner used chunk-local key indices, so later chunks did
   not attend to the full prefix; absolute cache indices are now passed
   explicitly and 4K chunked parity is exact.
3. The first chunked coda path skipped the first coda block's attention output,
   which feeds the second coda block; the first coda block now runs fully for
   intermediate chunks while the last coda block remains K/V-only.
4. The study codec and fidelity helpers initially unpacked the second return of
   `quantize_kv` (V codes) as scales; both now unpack the K scale explicitly.
5. A RoPE evidence helper passed a different number of positions than time
   steps; corrected.
6. The first 1M run was stopped by the supervisor at 128K because a concurrent
   evidence job plus the frontier exhausted the host reserve. The subsequent
   128K/256K runs were executed alone; the 512K attempt was also stopped by the
   supervisor at 376,832/524,288. These failures are retained, not hidden.

Reproduction: `python3.13 tools/test_t0093_long_context.py`; the frontier worker
and supervisor commands are recorded in `execution.log`.

## Limitations and recommendation

- Random-initialized model fidelity is not learned language capability; the FP8
  and INT8 screening failures are engineering results, not LM quality claims.
- 1M was not reached; the verified maximum is 262,144 tokens under the measured
  shared-host envelope. 512K/1M are blocked by host memory pressure, not by a
  correctness failure.
- 2M/4M were not run; the quadratic attention growth and resource model do not
  admit them in this session.
- 64K/128K fidelity was not completed under host pressure; only 4K/16K are
  reported, and they are not extrapolated.
- The long-context runner is an isolated opt-in inference prototype; no default
  forward, training, checkpoint ABI or production path was changed.
- No accelerator speed guarantee, learned-context claim, corpus/tokenizer claim
  or default adoption is made.

**Recommendation:** retain the exact codec/attention/runner and the 262,144-token
verified frontier as a scoped engineering result. A 1M run requires a less
memory-pressured host or a reviewed resource plan; FP8 KV requires a different
scale/grouping or trained-weight qualification before it can be called
qualified. No merge, default change or automatic next task.

## Next action

Maintainer review of the tested evidence PR. No merge, default adoption,
architecture promotion or automatic next task.
