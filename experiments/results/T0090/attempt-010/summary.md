# T0090 attempt-010 — exact bounded causal-address reuse and cost frontier

Task: #275 / T0090, IMP+VAL, C0045/D0048. Attempt: 010.
Instruction/task commit: `2e751cef7b8f8ea62a10a5d33d252e210194cb26`
(task filename `experiments/tasks/T0090-engram-address-cost.md`,
blob `d79ff6df62838b5f9f5d9e7fa1f7332d43cab577`,
content SHA-256 `da0976b9ed74aeac52d01c1024058eeb59041bb7864d22a49328bcf1b221f7b0`).
Source and tested commit: `89054353fb1e78507f4bb4326c4725b63950c2b4`.
Branch: `research/T0090-address-cost`.
Evidence window: 2026-12-07T10:25:00Z to 2026-12-07T10:27:59Z; handover
prepared 2026-12-07T10:28:49Z.
Evidence directory: `experiments/results/T0090/attempt-010/`.

## Outcome

**Passed** for the reviewed lightweight scope. The repository now has an
isolated, task-owned, exact opt-in causal-address adapter with finite
deterministic LRU memoization, an independent standard-library scalar oracle,
row/mask/state/stats parity across the frozen workload matrix, adversarial
cache tests and a measured cost frontier against the actual
`CausalMemoryAddresser`.

This is an **address-stage engineering result only**. It is not end-to-end
model speed, GPU speed, learned quality, actual-vocabulary evidence or an
architecture/default change. The adapter is not wired into any model, trainer
or inference path.

## Preservation

`/004` remains `6fe78eeff92c0434dc29a97eebaadfdc4bb080dc`; `/005`
`243abf3ade28c38cc34fe68ae4d712c47f8d7f2b`; `/006`
`906529b2ffb5efcd0d30c478f8ce968ba036d21d`; `/007`
`c4c9c8d2a0ffc8d9cdbe57c2d83d118a5fc8e827`; `/008`
`c37a502334a2d908dfff73ded13c7c51c40e9ad6`. The original M0
preregistration (`6d6fdb60…`), late supplement (`cfdd91f2…`), frozen T0092
plan (`d522db39…`), reviewed task content (`da0976b9…`), Linux `/009` task
blob (`cc366b6e…`), M0 implementation files and historical index rows
`/004`–`/008` are unchanged. See `preservation.json`.

## Reference and candidate

The reference is the actual `splot.conditional_memory.CausalMemoryAddresser`
at the tested commit. The candidate re-executes the same causal state machine
and emits the same `rows`, `mask`, `MemoryRowState` tuple and per-call stats,
but:

- memoizes the pure `(order, head, key_tokens) -> row` function in a finite
  deterministic LRU (capacity 0, 256, 4096 or 16384) whose namespace is the
  full addressing identity (orders, heads, rows, seed, vocabulary, specials,
  BOS/EOS and sentinel policy);
- hashes one packed `(order, head, seed, tokens…)` payload per miss instead of
  four `update` calls; and
- assembles the address matrix in flat Python lists and creates the long/bool
  tensors once, instead of one tensor item assignment per address and mask.

The cache stores only token-n-gram → row values. It never stores document,
position or history state; causal state is only the caller-visible returned
tuple. There is no module-level, class-level or cross-instance cache. Capacity
0 disables storage while keeping the exact same outputs. A cache-namespace
change clears all entries and counters.

## Independent oracle and exact parity

The independent module `tools/t0090_address_cost_reference.py` imports neither
`torch` nor `splot`. It re-derives validation, document/position transitions,
BOS/EOS/PAD/control handling, n-gram windows, BLAKE2b rows, missing `-1`/mask
`False`, stats and an independent LRU model from scratch.

- **72/72 frozen cells** (3 seeds × 2 row capacities {4096, 64} × 4 shapes
  {B1T128, B1T512, B8T128, B8T512} × 3 workloads {repetitive, unique, mixed})
  matched the actual addresser on rows, mask, states and stats; the same
  **72/72** matched the independent scalar oracle.
- The frozen configuration is the actual `(2,3)`-order, 4-head, 4096-row path
  plus the required 64-row collision stress. Shapes are `[B,T]` token metadata
  only; no model parameter was allocated.
- `stats` parity includes `lookups`, `missing`, `unique_keys`,
  `duplicate_lookups`, `collisions` and `rows_used`. At 64 rows the mixed
  workload produced 720 collisions over 1,184 unique keys; the candidate
  reproduced every counter and address exactly.

## Causal boundaries

- BOS at position 0 and the configured sentinel exception, EOS termination,
  PAD and other control tokens that break history, and a fresh-document BOS
  were checked explicitly; missing addresses stayed `-1`/`False`.
- Multiple documents: the same raw bigram in two documents receives the same
  pure hash address, while document/position/history state remains
  document-local. Running the second document alone reproduces its addresses.
- **Row 0** was found deterministically for order 2 / head 0 and is a valid
  masked address, not missing (`row == 0`, `mask == True`); an under-history
  position remains `-1`/`False`.
- Full versus uneven chunks (`[1, 63, 66]`) versus tokenwise (32 × width 1)
  reproduced identical rows/mask/final states; `lookups` and `missing` are
  additive, while chunk-local `unique_keys`/`duplicate_lookups` differ by
  construction and are reported.
- A **true no-alias** fixture (repetitive B1T128) has 200 unique raw keys, 200
  distinct `(order, head, row)` identities, 200 rows used and **0 collisions**.
- Changing a future token at index 100 leaves every earlier address, mask and
  state unchanged; the first differing address is exactly index 100. There is
  no lookahead and no canonical remap: the cache key is the complete raw token
  tuple.
- Padding tail resets the row state to no document and emits no addresses.

## Cache semantics and adversarial eviction

- **48/48** LRU cells (3 seeds × 2 T512 shapes × 2 workloads × 4 capacities)
  matched the independent LRU counter on hits, misses, evictions and entries;
  `hits + misses == lookups` and `hash_calls == misses` held everywhere.
- **20/20** adversarial sequence/capacity cases matched the oracle, including
  a 257-key cyclic thrash at capacity 256 (0 hits, 2,314 evictions over 2,570
  accesses), hot/cold cycles, 5,000 sequential unique keys and a single
  repeated key.
- Empty cache, cache pre-warmed with the same input, cache pre-warmed with an
  unrelated workload and capacity 0 all produced the **same address digest**
  for the measured call, proving the first result is independent of warmth.
- A configuration-namespace change cleared all entries and counters; two
  adapters with different seeds remained independent and neither had model
  tensor attributes.
- Cache state is computational only: a mid-call validation failure can retain
  pure entries computed before the failure, but no causal state is retained and
  the next valid call still matches the reference exactly (tested).

## Cost accounting

Predeclared gate (fixed in source before measurement): for repetitive and
mixed workloads at capacity 4096 and 4096 rows, both **cold** (fresh cache)
and **warm** (one unmeasured same-input prime) median address-stage reduction
must be ≥20% for B1T512 and B8T512; unique-heavy median regression must be
≤10% for both shapes. Five paired repeats per cell, random reference/candidate
order, pooled over seeds 0/1/2 (15 paired samples per clause).

| clause | regime | workload | shape | median ratio | result |
|---|---|---|---:|---:|---:|
| reduction | cold | repetitive | B1T512 | 0.1578 | **84.22%** |
| reduction | cold | repetitive | B8T512 | 0.1413 | **85.87%** |
| reduction | cold | mixed | B1T512 | 0.2166 | **78.34%** |
| reduction | cold | mixed | B8T512 | 0.2259 | **77.41%** |
| regression | cold | unique | B1T512 | 0.2755 | −72.45% (improvement) |
| regression | cold | unique | B8T512 | 0.3053 | −69.47% (improvement) |
| reduction | warm | repetitive | B1T512 | 0.1432 | **85.68%** |
| reduction | warm | repetitive | B8T512 | 0.1402 | **85.98%** |
| reduction | warm | mixed | B1T512 | 0.1378 | **86.22%** |
| reduction | warm | mixed | B8T512 | 0.2311 | **76.89%** |
| regression | warm | unique | B1T512 | 0.1492 | −85.08% (improvement) |
| regression | warm | unique | B8T512 | 0.3063 | −69.37% (improvement) |

**All 12 clauses pass.** Unique-heavy workloads were not slower than the
reference at all, so the ≤10% regression allowance was unused.

Representative pooled medians at capacity 4096 / 4096 rows (milliseconds,
address stage including tensor conversion, lookup, hashing and assembly):

| shape | workload | cold reference | cold candidate | cold ratio | warm reference | warm candidate | warm ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| B1T512 | repetitive | 7.444 | 1.176 | 0.158 | 7.464 | 1.062 | 0.142 |
| B1T512 | mixed | 16.503 | 3.569 | 0.217 | 16.563 | 2.253 | 0.136 |
| B1T512 | unique | 18.644 | 5.159 | 0.277 | 18.623 | 2.760 | 0.148 |
| B8T512 | repetitive | 59.557 | 8.403 | 0.141 | 59.135 | 8.296 | 0.140 |
| B8T512 | mixed | 132.369 | 29.934 | 0.226 | 132.165 | 30.375 | 0.230 |
| B8T512 | unique | 152.586 | 46.421 | 0.304 | 151.925 | 46.742 | 0.308 |

Phase measurements (seed 0, descriptive medians): tensor conversion ≤0.074 ms;
a 16,384-entry lookup sweep ≤1.385 ms; hashing all lookups ≤18.0 ms; the
reference residual after measured hashing was 2.6–137.3 ms; the isolated
per-element write microbenchmark was 3.5–113.1 ms (an upper bound on the
reference scatter, not an additive decomposition).

### Cost frontier (all shapes, seeds, both regimes, 4096 rows)

| capacity | workload | median reduction | min–max ratio | mean hits | mean misses | max entries | cache estimate |
|---:|---|---:|---|---:|---:|---:|---:|
| 0 | repetitive | 74.7% | 0.233–0.274 | 0 | 5,086 | 0 | 128 B |
| 0 | unique | 74.1% | 0.238–0.419 | 0 | 11,070 | 0 | 128 B |
| 0 | mixed | 75.1% | 0.216–0.281 | 0 | 9,910 | 0 | 128 B |
| 256 | repetitive | 85.9% | 0.120–0.196 | 4,986 | 100 | 200 | 73,872 B |
| 256 | unique | 70.3% | 0.261–0.451 | 0 | 11,070 | 256 | 73,872 B |
| 256 | mixed | 74.2% | 0.243–0.419 | 2,056 | 7,854 | 256 | 73,872 B |
| 4096 | repetitive | 86.0% | 0.104–0.180 | 4,986 | 100 | 200 | 1,179,664 B |
| 4096 | unique | 72.1% | 0.130–0.418 | 615 | 10,455 | 4,096 | 1,179,664 B |
| 4096 | mixed | 78.0% | 0.129–0.387 | 4,574 | 5,336 | 4,096 | 1,179,696 B |
| 16384 | repetitive | 86.0% | 0.120–0.179 | 4,986 | 100 | 200 | 50,264 B |
| 16384 | unique | 73.4% | 0.132–0.613 | 1,599 | 9,471 | 16,384 | 4,849,296 B |
| 16384 | mixed | 79.3% | 0.123–0.299 | 7,038 | 2,872 | 15,976 | 3,791,064 B |

Cache-disabled (capacity 0) already removes about 74–75% of measured
address-stage time through batched assembly. Memoization adds the large
repetitive gain; the **unfavorable case** is unique-heavy at capacity 256,
where every access misses and eviction overhead makes the adapter about 14.6%
slower than its own capacity-0 form (0.2966 vs 0.2589 ratio), while still
70.3% below the reference. At capacity 4096 the same comparison is about 8.0%
slower than capacity 0; at 16384 about 2.8% slower. The cost frontier is
reported in full and was not used to retune the gate.

Cold hit rates at capacity 4096 illustrate the regimes: repetitive
68%/88%/96%/98% for B1T128/B1T512/B8T128/B8T512; mixed 22%/38%/41%/43%;
unique 0% within a single call beyond birthday duplicates.

CPython shallow-size estimates are about 288 B per entry (256 entries
73,872 B; 4,096 entries 1.18 MB; 16,384 entries 4.85 MB, about 1.16× the
4 MiB FP32 table). Measured `tracemalloc` current for adapter+cache was
193 KB / 1.15 MB / 4.45 MB at 256/4096/16384 entries. These are Python
allocation measurements, not process RSS or GPU memory.

## Resource safety

Authored fixture peak was **379,288 B** against the 128 MiB cap. The largest
cache estimate was 4.85 MB. `tracemalloc` peaks including temporary tensor-host
lists were 8.2/8.2/8.7/10.5 MB at capacities 0/256/4096/16384. Process peak
RSS was 239.9 MB including the Python/PyTorch runtime; this is reported, not
gated. No model parameter was allocated, `torch.cuda` was unavailable and no
MPS operation was used. The host reported `kern.memorystatus_level` 43 at
generation.

## Determinism

All three benchmarked capacities produced stable in-process digests and cache
snapshots, and an independent fresh Python process reproduced the same digest
and first-call cache snapshot. See `determinism.json`.

## Actual-vocabulary audit

**Blocked.** A repository-only scan found no approved
`splot-production-tokenizer-v1` artifact with tokenizer JSON. No corpus,
tokenizer backend or private file was searched or transferred. See
`actual-vocab-audit.json`.

## Checks

- `preservation` — passed: `/004`–`/008`, frozen criteria, T0092, task
  content, Linux `/009` task, M0 implementation and historical index rows are
  unchanged.
- `exact_address_oracle` — passed: 72/72 actual parity and 72/72 independent
  scalar-oracle parity on rows/mask/states/stats.
- `causal_boundary` — passed: specials, multi-document isolation, row 0,
  true no-alias, changed-future prefix, chunking/tokenwise and padding.
- `cache_eviction` — passed: 48/48 LRU cells, 20/20 adversarial sequences,
  warmth independence, config rebinding, instance independence and
  collision-key distinctness.
- `resource_safety` — passed: fixture and cache caps, no model tensors, CPU
  only, bounded entries.
- `cost_accounting` — passed: 576 timed cells, zero parity mismatches, zero
  counter mismatches, positive medians, phase and frontier accounting.
- `practical_gate` — passed: all 12 predeclared clauses.
- `privacy` — passed after scan of all evidence files.
- `regression` — full local CPU/REP gate at tested source `8905435`: exit 0,
  **129 scripts / 114 existing REP reports** (`full-cpu-ci.txt`). Focused
  tests: **24/24 pass** in about 1.5 s. Hosted exact-head CI is reported in
  the evidence PR and issue #275.

## Development failures and reproduction note

1. The first draft evidence run at `614a3ee` reported `status: failed`. The
   cause was a constant bug in the new generator: the reviewed task-spec
   **blob** field held the file's content SHA-256 instead of
   `d79ff6df…`. Both values are now recorded separately; no measurement,
   test or acceptance criterion was changed. Draft evidence was discarded and
   regenerated after the fix.
2. The first full gate at `64ca5ec` failed because the untracked draft
   evidence directory inside the repository tripped an existing
   "run from clean checkout" regression test. The draft was removed and all
   formal evidence is generated outside the checkout, then moved in after the
   tested-source gate. The tested-source gate at `8905435` passed cleanly.
3. The first no-alias fixture compared distinct row *numbers* instead of
   distinct `(order, head, row)` identities (198 vs 200). The identity was
   corrected; the final fixture has 200/200/200 and 0 collisions.

Reproduction: `python3.13 tools/ci_cpu.py` from a clean checkout at
`8905435`; evidence generation command is recorded in `execution.log`.

## Limitations and recommendation

- Workloads are authored synthetic PL/EN-shaped token-ID sequences. They
  exercise repetition, uniqueness, special boundaries and collisions, but are
  not an actual tokenizer, corpus, vocabulary distribution or learned model.
- Timings are descriptive single-process CPU address-stage measurements on one
  host with the existing environment; they are not GPU/MPS speed, end-to-end
  throughput, training time or a production latency guarantee.
- The adapter is an isolated prototype. It is not connected to model forward,
  training, checkpointing, the sparse optimizer or any default path.
- Cache storage is measured as Python allocation; process-level RSS includes
  the framework runtime. The 16,384-entry cache is larger than the FP32 table
  and is reported as a cost, not recommended by default.
- The unique-heavy small-capacity overhead shows that memoization must be
  capacity-aware; no adaptive policy was implemented or tuned.
- Actual-vocab audit remains blocked without an approved artifact.

**Recommendation:** retain as a tested exact opt-in address prototype. Any
production integration, adaptive capacity policy, accelerator path or actual
model-loop speed claim requires a separate reviewed task with explicit owner
authorization. No learned-quality or adoption claim is made.

## Next action

Maintainer review of the tested evidence PR. No merge, default adoption,
architecture promotion or automatic next task.
