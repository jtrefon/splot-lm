# T0090 attempt-012 — opt-in exact actual-M0 causal-address integration

Task: #275 / T0090/012, IMP+EXP+VAL, C0046/D0048. Attempt: 012.
Instruction/task commit: `5cd8a5bd78e710d5555d302ee77792225d33c509`
(task filename `experiments/tasks/T0090-engram-address-integration.md`,
blob `087920ff19c4aac15f9b701d2a6ff1d9c1e8bb77`,
content SHA-256 `db5d0afc5d03c73d91f06d3a47b6d88e73ac1f4653f4fb772fa72b4917b05823`).
Source and tested commit: `a34fce4abdbba60b2a842876df5e49c292c6d84c`.
Branch: `research/T0090-address-integration`.
Evidence window: 2026-12-08T09:17:24Z to 2026-12-08T09:18:12Z.
Evidence directory: `experiments/results/T0090/attempt-012/`.

## Outcome

**Passed** for the reviewed lightweight scope. The repository now has an
isolated opt-in exact address adapter and a minimal explicit integration point
in the actual `SPLOTMemoryLM`. The reference addresser, default M0/I0
configuration, architecture inventory, state dict, checkpoint ABI and
mathematical hash are unchanged.

This is an **address-stage and bounded tiny-model engineering result**. It is
not a full-model or accelerator speed claim, not learned-quality evidence, not
actual-vocabulary evidence and not an adoption or default change. No full
100M model, corpus, tokenizer backend, teacher data, training run or accelerator
workload was used.

## Preservation

The reviewed task blob/content, `/010` tools and evidence, `/009` evidence,
Linux `/011` task-owned tools/configs, `src/splot/conditional_memory.py`,
`src/splot/m0_training.py`, the default T0090 configs, the original M0
preregistration (`6d6fdb60…`), late supplement (`cfdd91f2…`), frozen T0092 plan
(`d522db39…`) and historical `/004`–`/008` trees are unchanged. The source diff
contains only the seven new/modified task-owned files:

- `src/splot/conditional_memory_opt.py` (new adapter module)
- `src/splot/splot_memory.py` (opt-in `addresser=` constructor and batch branch)
- `tools/t0090_address_integration_common.py`
- `tools/t0090_address_integration_resume.py`
- `tools/t0090_address_integration_study.py`
- `tools/test_t0090_address_integration.py`
- `tools/test_t0090_address_integration_resume.py`

See `preservation.json`.

## Reference and opt-in adapter

The reference is the actual `splot.conditional_memory.CausalMemoryAddresser`.
`OptimizedCausalMemoryAddresser` re-executes the same causal state machine and
returns the same `rows`, `mask`, `MemoryRowState` tuple and per-call stats, but:

- memoizes only the pure `(order, head, complete raw-ID n-gram) -> row`
  function in a finite deterministic LRU (capacity 0, 256 or 4096) whose
  namespace covers orders, heads, rows, seed, vocabulary, specials, BOS/EOS and
  sentinel policy;
- hashes one packed `(order, head, seed, tokens…)` payload per miss instead of
  four `update` calls; and
- assembles the address matrix in flat Python lists and creates the long/bool
  tensors once at the end.

The cache stores only integer row IDs. It stores no tensors, learned values,
document/position/history state or checkpoint data. Cache mutations are staged
in a copy and committed only after the whole call succeeds, so an invalid input
cannot change cache contents or counters. Capacity 0 disables storage while
keeping the same call contract. There is no module-level or cross-instance
cache.

Integration is explicit: `SPLOTMemoryLM(..., addresser=...)` accepts an
addresser instance whose config must equal `memory_config`; omitting it keeps
the reference `CausalMemoryAddresser`. The default model path does not import
or construct the adapter. The adapter is not an `nn.Module`, is absent from
`state_dict`, is not serialized in checkpoints, and does not change parameter
counts or `memory_config` digests. The checkpoint topology identity uses the
same `memory_config_id` as the reference.

The adapter deliberately rejects a previous-state batch whose length differs
from the actual tensor batch even when the flattened token count is divisible.
The reference currently reshapes according to the supplied state and accepts
that malformed case; the opt-in path fails closed before any cache or output
mutation. Valid calls remain exact.

## Independent oracle and exact parity

The independent module `tools/t0090_address_cost_reference.py` imports neither
`torch` nor `splot`; it re-derives the validation, document/position
transitions, BOS/EOS/PAD/control handling, n-gram windows, BLAKE2b rows, missing
`-1`/mask, stats and an independent LRU counter from scratch.

- **72/72 frozen cells** (3 seeds × 2 row capacities {4096, 64} × 4 shapes
  {B1T128, B1T512, B8T128, B8T512} × 3 workloads {repetitive, unique, mixed})
  matched the actual addresser on rows, mask, states and stats; the same
  **72/72** matched the independent scalar oracle.
- Every frozen cell was also reproduced exactly at cache capacities **0, 256
  and 4096** (216/216 candidate comparisons).
- The matrix includes the 64-row collision-stress path. The actual component
  at 4096 rows shows the expected raw-hash birthday collisions while remaining
  exact (unique workload: 3,936 unique keys, 210 collisions; mixed: 2,172
  unique keys, 66 collisions).
- The no-alias repetitive fixture has 200 unique keys, 200 distinct
  `(order, head, row)` identities and 0 collisions.

## Causal boundaries and adversarial cases

- BOS at position 0 and the configured sentinel exception, EOS termination,
  PAD and other control tokens that break history, and a fresh-document BOS
  were checked explicitly; missing addresses stayed `-1`/`False`.
- Multiple documents: the same raw n-gram in two documents receives the same
  pure hash address while document/position/history state remains
  document-local.
- **Row 0** is a valid masked address (`row == 0`, `mask == True`), distinct
  from missing `-1`/`False`; the row-zero fixture also confirms a genuinely
  missing position.
- Full versus uneven chunks (`[1, 63, 66]`) versus tokenwise (128 × width 1)
  reproduced identical rows/mask/final states.
- Changing a future token at index 100 leaves every earlier address, mask and
  state unchanged; the first differing address is exactly index 100. There is
  no lookahead and no canonical remap.
- Cold, same-input-warmed, unrelated-warmed and capacity-0 runs produced the
  same address digest for the measured call, proving the result is independent
  of cache warmth.
- A stale address plan is rejected by fingerprint/payload verification before
  any forward side effect; a malformed plan construction leaves cache calls
  and the gradient handle untouched.

## Input validation

Invalid list/tensor shape, dtype, device, token bounds, padding metadata,
noncanonical config and capacity are rejected. Malformed previous-state
containers are rejected before cache access. A two-row tensor chunk with one
previous row is rejected even though the flattened length is divisible. The
cache snapshot is unchanged after every rejected case. See
`input-validation.json`.

## Actual component parity

Using the actual `config-M0.json` memory configuration
(`d=384`, `(2,3)` orders, 4 heads, 4,096 rows, `row_dim=32`, V16k, seed 42),
the adapter reproduced reference rows/mask/stats/state exactly for
repetitive/mixed/unique B1T512 at capacities 0 and 4096. Actual
`ConditionalMemory` forward output, `W_mem`/`W_gate` gradients, selected table
reads and compact row-gradient groups/values were exact. No default component
was changed.

## Integrated tiny native-A2 R2 M0

The tiny model is the actual `SPLOTMemoryLM` with 49,765 parameters, a
16,384-byte memory table and the native A2/R2 objective, FP32, CPU. Reference
and adapter models are initialized from the same seed.

- State dict keys and tensor values are identical; parameter count and
  `memory_config_id` are identical.
- Forward logits, final NTP, offset-2 output and total loss are bit-exact.
- The model-owned address-plan path is bit-exact and its rows/mask/stats/state
  match the reference plan.
- All parameter gradients and all compact row-gradient groups are bit-exact.
- Two full training/update steps produce identical losses, model digest, base
  optimizer state and sparse optimizer state.
- One-step parity also passed for capacities 0 and 256.
- No default I0/M0 behavior changed.

## Atomic fresh-process resume

Strict fresh-process **2+2 vs uninterrupted 4** resume was run for capacity
4,096 with cold, same-input-warmed and unrelated-warmed cache, and for capacity
0 cold. Every variant matched the direct run on loss rows, model digest, base
optimizer digest, sparse optimizer digest, RNG digest, cumulative memory
statistics and checkpoint identity. The generated checkpoint binary
(626,499 B) was hashed, recorded as local-only and deleted from the evidence; it
is not published. The checkpoint contains no cache keys, and a fresh process
starts with an empty cache. Reference and adapter direct runs are also
bit-identical.

## Cache bound and storage

| capacity | entries after mixed B1T512 calls | estimated bytes | tracemalloc peak |
|---:|---:|---:|---:|
| 0 | 0 | 128 | 610,077 B |
| 256 | 256 | 73,840 | 689,741 B |
| 4096 | 2,172 | 506,208 | 1,041,616 B |

Entries never exceed capacity; capacity 0 stores nothing and has zero hits;
only integer row IDs are present; two adapters are independent; namespace
rebind and explicit clear reset entries and counters. No cache key appears in
the model `state_dict` or checkpoint. The 2,172-entry mixed-workload cache is
about 506 KB; the per-entry shallow-size estimate is roughly 233–288 B
depending on key length. These are CPython allocation measurements, not
process RSS or device memory.

## Cost accounting

Predeclared gate (fixed in source before measurement): at capacity 4096 and
4,096 rows, both **cold** (fresh cache) and **warm** (one unmeasured same-input
prime) median address-stage reduction must be ≥20% for repetitive and mixed
workloads at B1T512 and B8T512; unique-heavy median regression must be ≤10%.
Five paired repeats per cell with randomized reference/candidate order, pooled
over seeds 0/1/2 (15 paired samples per clause). Exactness was required for
every timed call.

| clause | regime | workload | shape | median ratio | result |
|---|---|---|---:|---:|---:|
| reduction | cold | repetitive | B1T512 | 0.1535 | **84.65%** |
| reduction | cold | repetitive | B8T512 | 0.1370 | **86.30%** |
| reduction | cold | mixed | B1T512 | 0.2111 | **78.89%** |
| reduction | cold | mixed | B8T512 | 0.2223 | **77.77%** |
| regression | cold | unique | B1T512 | 0.2683 | −73.17% (improvement) |
| regression | cold | unique | B8T512 | 0.2988 | −70.12% (improvement) |
| reduction | warm | repetitive | B1T512 | 0.1391 | **86.09%** |
| reduction | warm | repetitive | B8T512 | 0.1349 | **86.51%** |
| reduction | warm | mixed | B1T512 | 0.1420 | **85.80%** |
| reduction | warm | mixed | B8T512 | 0.2287 | **77.13%** |
| regression | warm | unique | B1T512 | 0.1597 | −84.03% (improvement) |
| regression | warm | unique | B8T512 | 0.3042 | −69.58% (improvement) |

**All 12 clauses pass.** Unique-heavy workloads were not slower than the
reference; the ≤10% regression allowance was unused. All **1,080** timed calls
were exact.

Representative pooled medians (milliseconds, address stage including
validation, lookup, hashing, assembly and tensor creation):

| shape | workload | reference | cap 0 | cap 256 cold | cap 256 warm | cap 4096 cold | cap 4096 warm |
|---|---|---:|---:|---:|---:|---:|---:|
| B1T512 | repetitive | 7.462 | 1.859 | 1.145 | 1.037 | 1.140 | 1.040 |
| B1T512 | mixed | 16.451 | 3.997 | 4.201 | 4.084 | 3.456 | 2.328 |
| B1T512 | unique | 18.451 | 4.645 | 5.474 | 5.374 | 4.941 | 2.947 |
| B8T512 | repetitive | 58.962 | 15.090 | 8.227 | 8.040 | 8.150 | 8.080 |
| B8T512 | mixed | 133.424 | 33.146 | 34.540 | 34.332 | 29.250 | 30.248 |
| B8T512 | unique | 153.019 | 40.476 | 46.470 | 45.965 | 45.955 | 46.554 |

Cache-disabled vectorized construction alone removes about 73–76% of measured
address-stage time. Memoization adds the large repetitive gain. The
**unfavorable case** is unique-heavy: every access misses, and eviction/copy
overhead makes capacity 256 about 15–18% slower than the same adapter with
cache disabled (and capacity 4096 about 6–14% slower depending on shape), while
still about 70% below the reference. This frontier is reported in full and was
not used to retune the gate.

## Bounded actual-model cost

The tiny actual model was measured on CPU for B1T64 and B1T128 with five
repeats per arm. These are descriptive tiny-model numbers, not a general
end-to-end speed claim:

| shape | arm | median step | forward | backward |
|---|---|---:|---:|---:|
| B1T64 | reference | 105.45 ms | 39.26 ms | 57.68 ms |
| B1T64 | adapter 4096 | 102.50 ms | 36.33 ms | 57.50 ms |
| B1T128 | reference | 179.90 ms | 67.08 ms | 104.48 ms |
| B1T128 | adapter 4096 | 171.53 ms | 59.46 ms | 103.02 ms |

The adapter reduced the tiny-model forward phase by about 7.5% (B1T64) and
11.4% (B1T128) while the backward phase was essentially unchanged; total step
medians were about 2.8% and 4.7% lower. The address stage is only a fraction of
a real model step, so no general end-to-end speedup is claimed. Row/mask
transfer accounting was 46,080 B at B1T64 and 92,160 B at B1T128, with 16,000
and 32,000 B of metadata. No accelerator was used; MPS was available but not
qualified, and no MPS/MLX exactness or speed claim is made.

## Resource safety

The address-stage authored fixture peak was **693,533 B** against a 128 MiB
cap. The largest measured cache estimate was 506,208 B. Process peak RSS was
**376,651,776 B** including the Python/PyTorch runtime (reported, not gated).
The tiny model has 49,765 parameters and a 16,384-byte table. `torch.cuda` was
unavailable; no MPS operation was used; one CPU thread was used for the
deterministic runs. Host `kern.memorystatus_level` was 55 at generation.

## Checks

- `preservation` — passed: protected task/history/source/config paths unchanged;
  only the seven task-owned files appear in the source diff.
- `oracle_parity` — passed: 72/72 actual and 72/72 independent-oracle cells;
  216/216 capacity comparisons; causal/adversarial/no-alias/collision/row-zero/
  changed-future/warmth/stale-plan checks.
- `input_validation` — passed: invalid list/tensor/config/state cases rejected
  before cache mutation; tensor previous-batch mismatch rejected despite
  divisible flattened length.
- `actual_component_parity` — passed: actual M0 rows/mask/stats/state, forward,
  W_mem/W_gate gradients, table reads and compact row gradients exact.
- `integrated_forward_backward` — passed: 54 exactness checks on tiny native-A2
  R2 M0, including two full updates and capacities 0/256/4096.
- `atomic_resume` — passed: primary and no-cache cold/warm/unrelated 2+2 vs 4
  exact; reference direct matches adapter direct.
- `cache_bound` — passed: bounded entries, capacity-0 isolation, purity,
  independence, rebind/clear, no cache in state dict or checkpoint.
- `address_cost` — passed: 1,080/1,080 timed calls exact; predeclared gate
  12/12.
- `device_cost` — passed: CPU-only device/transfer accounting and bounded
  tiny-model phase measurements; accelerator preflight explicitly not run.
- `resource_safety` — passed: 693,533 B address-stage peak vs 128 MiB cap; no
  model/accelerator workload outside the tiny model.
- `privacy` — passed: 16 evidence files scanned; no home/temp path, hostname,
  username, credential, private key, NUL binary or file over 1 MiB.
- `regression` — full local CPU/REP gate at tested source `a34fce4`: exit 0,
  **132 scripts / 116 existing REP reports**. Focused tests: 20/20 plus 1/1
  fresh-process resume test. Hosted exact-head CI is reported in the evidence
  PR and issue #275.

## Development failures and reproduction note

1. The first focused-test draft asserted a missing address at token 1 of the
   row-zero fixture. That position is a valid BOS-sentinel order-2 window; the
   assertion was corrected to token 0, which is missing for every order. No
   implementation, measurement or criterion changed.
2. The first focused-test draft read compact row gradients without passing the
   strict handle; the test now captures the handle before backward. No
   production code changed.
3. The first resume-compare draft compared the second-phase loss list against
   the whole direct loss list; it now aligns by step. No measurement or
   acceptance criterion changed.

Reproduction: `python3.13 tools/ci_cpu.py` from a clean checkout at
`a34fce4`; focused tests and the evidence-generation command are recorded in
`execution.log`.

## Limitations and recommendation

- Workloads are authored synthetic bilingual PL/EN-shaped token-ID sequences.
  They exercise repetition, uniqueness, special boundaries, document resets
  and collisions, but are not an actual tokenizer, corpus, vocabulary
  distribution or learned model.
- Timings are descriptive single-process CPU measurements on one host; they
  are not GPU/MPS speed, end-to-end throughput, training time or a production
  latency guarantee.
- The adapter is an isolated opt-in prototype. It is not connected to default
  model forward, training, checkpointing, the sparse optimizer or any default
  path.
- Cache storage is measured as Python allocation; process RSS includes the
  framework runtime.
- Unique-heavy small-capacity workloads pay eviction/copy overhead; no
  adaptive capacity policy was implemented.
- The actual-vocabulary audit remains blocked because no repository-approved
  production tokenizer artifact is present. No corpus or private file was
  searched.
- Accelerator execution is not claimed; no independently qualified
  workload-sized MPS/MLX preflight was established.

**Recommendation:** retain as a tested exact opt-in address integration and
bounded tiny-model prototype. Any production integration, adaptive capacity
policy, accelerator qualification, actual-vocabulary audit or full-model speed
claim requires a separate reviewed task and explicit owner authorization. No
learned-quality, default-adoption or automatic-next-task claim is made.

## Next action

Maintainer review of the tested evidence PR. No merge, default adoption,
architecture promotion or automatic next task.
