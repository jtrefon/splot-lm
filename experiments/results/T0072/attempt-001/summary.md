# T0072 attempt-001 — sparse decode dispatch and expert locality

- **Task:** T0072 IMP+VAL, issue #222, #6/#85/#10/D0039.
- **Instruction/integration commit:** `3e188a3` (zero open PRs at start).
- **Tested/source commit:** `09fc7aa242d44ab5e89fdfc0cf19b77099fe58f9`.
- **Branch:** `research/T0072-sparse-decode-locality-attempt-001`.
- **Host:** Linux RTX 4090 24 GiB, Python 3.12.7, torch 2.10.0+cu128; bounded 180-minute window.
- **Status:** passed within the scoped single-token CUDA FP32 A2 transaction; no merge and no default adoption.
- **Measurement window (UTC):** `2026-12-01T20:47:11Z` (prompt freeze) through `2026-12-01T21:26Z` (evidence packaged), within the authorized 180 minutes.

## What was implemented

An explicit per-model opt-in `SPLOTLM.enable_sparse_fast_decode()` and a `SparseFFN` B1/T1 eval/no-grad path. The default reference path is unchanged. The fast path:

- reads selected expert IDs once, then reads their weights;
- computes the shared expert exactly once;
- executes exactly the selected experts, never the unselected ones;
- accumulates in ascending physical-expert order, preserving router probabilities, selected weights, shared arithmetic and output semantics;
- guards training, grad mode, shape, device, dtype, layout, mask and validity, and falls back to the exact reference with a recorded reason; it never falls back after an error.

The contract-valid synthetic trace and aggregate profile are published; the raw actual event sequence remains local-only.

## Prospective correctness

- 48/48 prompt-context checks exact: generated tokens, logits (atol `1e-4`, rtol `1e-5`), cache, routing and natural forced advancement.
- 288 timed runs: every reference/fast pair had the same output SHA-256.
- Fast-path dispatch statistics: 13,824 calls per pool, zero fallbacks in the timed workload.
- CPU oracle: 5 dispatch tests and 5 trace/replay tests pass, including ties, invalid masks, T2/T3/layout, training/grad fallback, atomic-pair LRU, over-capacity streaming and contract rejection.

## Measured decode result

| Scope | Paired median decode reduction |
|---|---|
| All 24 prompts (288 runs) | **+16.13%** |
| Context 128 | +16.26% |
| Context 384 | +16.03% |
| Natural held-token forced advance | +16.26% |
| End-to-end prefill+decode | +15.29% (128 +15.46%, 384 +15.11%) |
| Old 16 T0068 prompts | +16.09% |
| New 8 independent groups | +16.17% |

All 48 prompt-context pairs and all 23 family medians are positive; family medians range from +15.16% to +16.81%. The >=10% end-to-end decode target is met. Prefill medians are unchanged (about 23.1 ms at 128 and 28.2 ms at 384) because prefill uses the reference fallback; the 48-check prospective correctness phase ran before timing and served as separate untimed warmup. This is a B1/T1 decode claim only; T2/T3 and prefill show no fast-path speed claim.

## Expert profile and locality

- Reference timing: B1/T1 decode 14.27 ms, T2 15.61 ms, T3 17.14 ms; prefill 128/384/512 22.39/28.05/30.54 ms.
- Selected expert work is 25.0% (T1), 37.5% (T2) and 54.7% (T3) of the dense-mask eight-expert work; prefill selects all eight. The previous grouped-training dispatch <1% result is not retested and is not the mechanism here.
- Trace: 25,088 events, 3,993,276 B, all contract bounds valid; one routed expert is 2,359,296 B, all 32 routed experts 72 MiB.
- Natural decode atomic-pair LRU: 61.79% hit at 2 experts/pool, 79.12% at 4, 99.91% at 8 (32 cold misses only). Generated traces: 69.87%, 85.99%, 99.74%.
- R1/R2 same-position physical expert overlap is 99.62%; consecutive-token overlap is 66.0% (R1) and 70.8% (R2) median per pool.
- Profiler (separate from wall timing): reference 4,352 nonzero calls and 3,586 synchronizations versus fast 256 and 2,306 for the same 32-step diagnostic. This identifies per-expert scans and host synchronization as the removed cost; expert arithmetic itself was already selected-only in the reference.

## Residency economics

Pinned-host H2D measurements on the same device:

- one 2.25 MiB expert: 0.170 ms median, 13.85 GB/s;
- selected 4.5 MiB pair: 0.332 ms, 14.41 GB/s;
- full 18 MiB pool: 1.291 ms, 14.69 GB/s;
- two-expert B1/T1 arithmetic: 0.055 ms, so the measured pair transfer is about 6x the arithmetic.

Replaying the actual decode trace with those measured per-copy costs: a 4-expert/pool cache (36 MiB) saves 36 MiB but adds a modeled 0.57 ms/token (3.99% of the measured 14.27 ms step); a 2-expert/pool cache adds 1.04 ms/token (7.30%). All 72 MiB of routed experts is 0.30% of the 24 GiB device. All-resident is strictly preferable; selective expert residency is **not** a credible memory-latency trade-off here. This is a serialized model from measured copy latency and trace misses, not an integrated offload measurement.

## Limitations

- One A2 checkpoint, one seed, one frozen prompt set; 8 new independent groups plus the old 16 prompts (15 old family groups, one duplicated PPC group).
- Fast path is B1/T1 only; prefill, T2/T3 and training intentionally use the reference.
- Generated reference continuations are repetitive (1 to 36 unique tokens in 32/64 tokens); they are reported separately from natural continuations and support no quality claim.
- Trace replay assumes uniform 2.25 MiB experts and deterministic LRU/reset policies; capacity is per pool.
- Residency totals are modeled from measured copies; no real offload path, async overlap or end-to-end offload benefit is claimed.
- The all-resident conclusion is specific to this 24 GiB device and does not change the hardware-independent mission.
- Raw actual trace is local-only; no prompt text, token IDs, logits, hidden states or private paths are published.
- Step 5 A0/A2 panel BPB correction was not attempted; it is deferred to #10 as permitted by the task.

No retraining, dense campaign, further MTP tuning, 100M run, default architecture change, test read or merge was performed.
