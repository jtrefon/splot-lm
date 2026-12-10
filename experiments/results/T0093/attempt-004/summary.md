# T0093 attempt-004 — actual million-token frontier with bounded arena slabs

Task: #304 / T0093/004, IMP+EXP+VAL, C0050/D0048/D0058. Attempt: 004.
Instruction/task commit: `dcde3c30d0f0097122fe91106ef1dda7e9a48a04`
(`experiments/tasks/T0093-attempt-004-million-token-frontier.md`).
Starting evidence merge: `f965d731e91845bb468348759819f9f358d4593f`.
Tested implementation commit: `ecf9aa24d5efacdb909f966dc167daae2e5b6683`.
Earlier paired baseline source: `2f6c594f789cc8940f7bf03298818abd606b7977`.
Branch: `research/T0093-attempt-004`.
Evidence directory: `experiments/results/T0093/attempt-004/`.

## Outcome

**Actual 1,048,576-token contiguous prefill plus 16 greedy decode steps passed
on MPS under the unchanged 6,144 MB host guard.** The page-aligned arena
remediation cut the 128K peak from 2,943 MB to 1,905 MB and made 256K, 512K and
1M completions possible. All six logical caches reached 1,048,592 tokens, with
finite full logits, contiguous positions, true GDN/coda counters and a 5,045 MB
measured peak. 2M and 4M are not admitted by the measured envelope and guard.
The independent precision continuation and the BF16 matched control are
reported below. **A separate fidelity outcome qualified**: the preregistered
INT8 g64 codec with both P/0/0 and P/0/1 V tensors in BF16 passed every
4K/16K cell, including the new seed45 holdout, at 0.59635 of matched BF16.
The capacity lane itself remains the FP8 g64 engineering diagnostic; no
capacity run was made with the qualified codec.

## What changed

- **SplitEmbedding hardening.** Negative and out-of-range token IDs are rejected
  deterministically before lookup; empty and zero-width inputs return the
  reference empty shape; every valid row is covered; chunk-shape validation is
  explicit. CPU and MPS tests compare the split lookup and projection bitwise
  with the reference embedding.
- **Bounded page-aligned arena slabs.** The per-page cache allocated four small
  MPS tensors per page. At long context the allocator rounding of thousands of
  page tensors dominated the process footprint. The opt-in arena allocates bounded contiguous
  slabs of page slots per cache, with each slab held below the measured ~10 MB
  large-pool threshold (8 MiB validation), and exposes pages as views. The default per-page layout is unchanged. Reads, rollback, truncate,
  snapshot/restore and runner logits are bitwise identical to the page layout
  in the oracle suite.
- **Measured throughput choice.** The reviewed larger grid
  `chunk/page/query/key = 2048/1024/1024/2048` with arena 8 was compared with
  the low grid `1024/384/1024/1024` with arena 32 on a safe 64K paired run.
  The larger grid was faster and stayed inside the measured envelope, so the
  1M run uses it. The 64K–512K capacity runs use the low grid.

## Footprint attribution

Peak is the independent supervisor maximum `phys_footprint`; final is the
per-rung sampled footprint after decode. One supervised workload at a time.

| run | length | grid / arena | prefill s | decode s | cache B | final MB | peak MB |
|---|---:|---|---:|---:|---:|---:|---:|
| non-arena | 65,536 | 1024/384 / 0 | 93.06 | 13.08 | 106,980,864 | 1,404 | 2,276 |
| non-arena | 131,072 | 1024/384 / 0 | 335.11 | 23.86 | 213,935,616 | 1,942 | 2,943 |
| non-arena | 262,144 | 1024/384 / 0 | stopped 227,328 | — | 370,999,296 | — | 3,524 |
| arena low | 65,536 | 1024/384 / 32 | 89.73 | 12.41 | 107,163,648 | 1,847 | 1,857 |
| arena large | 65,536 | 2048/1024 / 8 | 77.26 | 8.15 | 108,625,920 | 1,086 | 1,991 |
| arena low | 131,072 | 1024/384 / 32 | 310.23 | 24.65 | 214,327,296 | 1,918 | 1,905 |
| arena low | 262,144 | 1024/384 / 32 | 1,207.45 | 50.82 | 428,027,904 | 2,139 | — |
| arena low | 524,288 | 1024/384 / 32 | 4,811.22 | 87.15 | 856,055,808 | 3,207 | 3,205 |
| arena large | 1,048,576 | 2048/1024 / 8 | 17,009.18 | 237.17 | 1,712,947,200 | 4,236 | 5,045 |

The arena removed the large non-arena growth: 128K peak fell from 2,943 MB to
1,905 MB, and 256K completed at a 2,139 MB final footprint instead of stopping
at 227,328 tokens with a 3,524 MB peak. The bounded slabs keep each allocation
below 8 MiB and avoid the MPS large-pool segment.

## Capacity frontier

**Actual contiguous prefill plus 16 greedy decode steps, one supervised process
per rung (the 256K/512K rungs were sequential in one supervised process):**

| path | rung | result | prefill s | decode s | cache B | footprint MB |
|---|---:|---|---:|---:|---:|---:|
| FP8 low + arena | 65,536 | passed | 89.73 | 12.41 | 107,163,648 | 1,847 |
| FP8 low + arena | 131,072 | passed | 310.23 | 24.65 | 214,327,296 | 1,918 |
| FP8 low + arena | 262,144 | passed | 1,207.45 | 50.82 | 428,027,904 | 2,139 |
| FP8 low + arena | 524,288 | passed | 4,811.22 | 87.15 | 856,055,808 | 3,207 |
| **FP8 large + arena** | **1,048,576** | **passed** | **17,009.18** | **237.17** | **1,712,947,200** | **4,236 (peak 5,045)** |
| BF16 low + arena | 131,072 | passed | 568.88 | 37.48 | 403,439,616 | 3,913 |
| BF16 low + arena | 262,144 | stopped 172,032 | — | — | 528,482,304 | peak 4,837 |

The 1,048,576-token run used all six logical caches (each 1,048,592 after
decode), contiguous positions, true GDN and coda counters, finite full logits
and 16 actual greedy decode steps. Peak `phys_footprint` was 5,045 MB with a
3,049 MB MPS driver peak; the run completed with no supervisor violation and
stayed below the unchanged 6,144 MB host guard. The 1M cache is
1,712,947,200 B (1,633.6 B/token including metadata).

2M and 4M were **not admitted**: the measured 1M peak is 5,045 MB, and a 2M
FP8 cache would add about 1.71 GB, projecting a peak above both the reviewed
5,800 MB supervisor cap and the unchanged 6,144 MB host guard; the available
host memory at the measured 1M peak (about 3.8 GiB) would also fall below the
2.5 GiB reserve. They are reported as blocked estimates, not runs.

The BF16 matched control reached 131,072 tokens + 16 decode steps at a 3,913 MB
footprint. BF16 256K was safely stopped by the 2.5 GiB reserve at
172,032/262,144 tokens with a 4,837 MB peak; the BF16 cache is twice FP8 and
does not fit the current host envelope at 256K.

## Grid comparison (64K paired)

| grid | arena | prefill s | decode s | cache B | final MB | peak MB |
|---|---:|---:|---:|---:|---:|---:|
| 1024/384/1024 | 32 | 89.73 | 12.41 | 107,163,648 | 1,847 | 1,857 |
| 2048/1024/1024x2048 | 8 | 77.26 | 8.15 | 108,625,920 | 1,086 | 1,991 |

The larger grid is 1.16x faster in prefill and 1.52x in decode, with a 134 MB
higher peak and a lower final footprint. Both fit the measured envelope; the
larger grid was chosen for the 1M rung by the predeclared envelope-then-
throughput rule. Independent 4K full-logit parity for the larger grid/arena
path is 9.33e-6 (<=1e-5); the low grid cross-partition value is 1.109e-5 and is
reported separately, not substituted into the strict matched-partition gate.

## Precision continuation

The nine missing `selective_v_int8` 16K cells were completed on the frozen /003
policy. The arm now has all 30 required cells but **fails 16K/mixed/s43** with
logit nRMSE 0.17325; the previously missing cells were not treated as a
failure or a qualification until measured.

Two candidates were preregistered from seed42 diagnostics before any new run:

| arm | spec | required cells | worst logit nRMSE | worst attention nRMSE | min head cosine | storage / BF16 | qualified |
|---|---|---:|---:|---:|---:|---:|---|
| `int8_v64_p00v` | INT8 g64/FP16, P/0/0 V BF16 | 36 | 0.13949 | 0.00952 | 0.99995 | 0.55599 | no (16K/uniform/s43) |
| `int8_v64_p00p01v` | INT8 g64/FP16, P/0/0 and P/0/1 V BF16 | 36 | **0.01975** | **0.00729** | **0.999972** | **0.59635** | **yes** |

The qualified arm passed every 4K/16K uniform/mixed/outlier cell for seeds
42/43/44 and the new seed45 prospective holdout, with 3 seed42 repeats and one
repeat for seeds 43/44/45. The gate was the predeclared attention
nRMSE <= 0.10, every nonzero sampled head cosine >= 0.99, full-logit
nRMSE <= 0.10 and measured physical storage <= 0.60 of matched BF16. No forced
routes, threshold relaxation, pooling or post-hoc per-cell selection were used.
The capacity frontier remains the separate FP8 g64 engineering diagnostic lane;
the qualified codec is a fidelity outcome, not a capacity or quality claim.

## Correctness

- Arena read, transaction, runner snapshot/restore and logits are bitwise
  identical to the per-page layout in `causal-transactions.json` and
  `actual-model-parity.json`.
- Independent codec, attention, causal, RoPE and preservation oracles pass.
- SplitEmbedding invalid/empty/boundary semantics are tested on CPU and MPS.
- Focused tests: 37/37 long-context (includes the new arena and split tests).
- The frontier rungs check all six logical caches, contiguous positions, GDN
  state, finite logits, cache capacity and 16 actual greedy decode steps.

## Limitations and deviations

- Actual model is random-initialized; random-weight fidelity and capacity are
  not learned language capability.
- The capacity runs use the FP8 g64 UNQUALIFIED-FIDELITY engineering
  diagnostic lane; no quality claim is made for them. The qualified INT8 codec
  is a 4K/16K paired-fidelity result, not a long-context quality claim, and no
  qualified-codec capacity run was made.
- The actual 1,048,576-token FP8 run passed; 2M and 4M were not admitted by the
  measured envelope and the unchanged 6,144 MB host guard. No extrapolated
  maximum is claimed.
- The BF16 matched control reached 128K; BF16 256K was safely stopped by the
  reserve at 172,032/262,144 tokens.
- The low-grid 1M branch was deliberately stopped at 19,456 tokens for the
  reviewed 64K grid comparison; it was not a host-pressure failure. The 256K
  and 512K rungs completed before the stop and are preserved.
- The precision matrix combines the 21 completed attempt-003 selective_v_int8
  rows (source `407068a`) with 9 new selective cells and 36 new candidate cells
  at `ecf9aa2`; the combined matrix retains the per-run provenance and does not
  pool cells. The new selective cells revealed a real 16K/mixed/s43 failure
  that the missing cells had not established.
- The non-arena paired 64K/128K baseline was measured at `2f6c594`; the arena
  runs were measured at `ecf9aa2`. The arena is opt-in and the default page
  layout is unchanged.
- Long-context timing is single-host MPS work, not a throughput guarantee.
- No default model path, cache ABI, training path, corpus, tokenizer backend,
  Linux dependency or new package was changed. Linux work was untouched.

## Proposed next action

Maintainer review of the evidence PR. A 2M/4M run needs a quieter or
larger-memory host, or a further measured footprint reduction, plus fresh owner
authorization. A long-context run with the newly qualified INT8 codec is a
separate optional follow-up; it was not part of this capacity lane. No merge,
default adoption, architecture promotion or automatic next task.
