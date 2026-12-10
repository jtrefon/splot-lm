# T0093 attempt-005 — qualified mixed INT8 long context (host-blocked)

Task: #304 / T0093/005, IMP+EXP+VAL, C0051/D0048/D0057. Attempt: 005.
Instruction/task commit: `ddce64d83731021aa046a484231d39819483ffdb`
(`experiments/tasks/T0093-attempt-005-qualified-long-context.md`, blob
`39683583a9b960bcb10032448889f5c39a701292`).
Tested implementation commit: `921371695e77fecbc69e3984d3e75ebdcb812431`.
Branch: `research/T0093-attempt-005`.
Evidence directory: `experiments/results/T0093/attempt-005/`.
Source pin manifest:
`978559583913fc8b6c78691346ec163e93dd8f96fa2236d85f6d101d18a55f5c`.

## Outcome

**The independent correctness gap is closed; the actual long-context frontier
is blocked on host admission, not on a code or numerical failure.**

- The streamed FP64 full-prefix oracle now reads the actual stored codes,
  scales and metadata of every stored key/value, with explicit causal masks,
  contiguous positions, stable online softmax and exact prefix key counts. It
  is independent of the candidate cache reader, codec and tiled attention.
- The /004 diagnostic-label contradiction is fixed prospectively. The capacity
  diagnostic lane is labelled from its own arm (`fp8g64` is
  `UNQUALIFIED-FIDELITY` even when a different INT8 codec qualifies), and
  `qualified_max` is computed only from actual qualifying-policy capacity
  runs, never from shorter-context fidelity alone.
- The frozen `int8_v64_p00p01v` policy (INT8 g64/FP16, P/0/0 and P/0/1 V
  BF16) is verified on an actual MPS runner. Two 4K paired cells passed,
  including an independent model/token seed 46 cell, and the stored-code
  oracle passed all six GQA caches on both.
- **No 16K, 32K, 64K, 128K, 256K, 512K or 1,048,576-token run was admitted.**
  The independent supervisor measured a 2,197 MB process footprint for a 4K
  cell and then observed available host memory near 4.0–4.4 GB with
  `kern.memorystatus_level` 44–51. With the unchanged 2.5 GiB reserve, even
  the measured 4K cell needs about 4.7 GB available. A 1.5 GB MPS cap failed
  with a genuine macOS memory-pressure violation; a 1.0 GB cap failed with
  MPS OOM while loading the model. The guard, reserve and caps were not
  relaxed, and no unrelated process was terminated.

## A — independent full-prefix correctness

The /004 evidence contained a paired BF16 re-quantisation attention check but
no oracle that read the candidate's stored packed codes/scales over the whole
prefix. That gap is reported and closed here.

New modules:

- `tools/t0093_full_prefix_oracle.py` — pure NumPy/Python FP64 oracle. It
  re-derives the E4M3 table from `t0093_oracle`, reconstructs INT8/FP8/INT4/
  BF16/FP32 stored values from codes and scales, and streams every key/value
  page with a stable online softmax. It never calls `dequantize_kv`,
  `cache.read` or `tiled_gqa_attention`.
- `tools/t0093_stored_oracle.py` — bridge that copies raw page codes/scales,
  positions and documents to NumPy and compares the FP64 result with the
  actual captured runtime `q`/`y`. It also verifies the live policy and the
  physical/logical/slab-slack accounting.

The coda K/V-only path in `src/splot/long_context.py` now computes the sampled
query outputs through the same runtime `tiled_gqa_attention` function when a
capture is requested. This does not change the cache or the default K/V-only
workload; it makes all six GQA caches available to the oracle at early, mid
and end queries instead of only the final chunk.

Measured short oracle cases:

| case | length | keys scanned | keys used | attention nRMSE | min cosine |
|---|---:|---:|---|---:|---:|
| INT8 K + INT8 V | 129 | 129 | exact `1..129` | 1.74e-7 | 0.99999999999998 |
| INT8 K + BF16 V (P-layer policy) | 129 | 129 | exact `1..129` | 1.74e-7 | 0.99999999999998 |

Actual MPS 4K cells (all six caches, predeclared early/mid/end and chunk
boundary queries):

| cell | attention nRMSE | position nRMSE | min cosine | position min cosine | logit nRMSE | storage / BF16 | stored-oracle worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| seed42/model42 uniform, supervised | 0.007059 | 0.012105 | 0.999972 | 0.999910 | 0.004590 | 0.596354 | 3.495e-7 |
| seed46/model46 mixed, descriptive | 0.005663 | 0.006684 | 0.999983 | 0.999977 | 0.001153 | 0.596354 | 3.949e-7 |

The supervised 4K cell had a 2,197 MB process peak and 1,383 MB MPS driver
peak. Its admission envelope was set to 1.5 GB, below its measured peak; this
is disclosed and it is not used to admit a larger rung. The seed46 cell was a
direct MPS run with an explicit 6,144 MB worker cap, not a supervisor run, so
it is descriptive only.

## B — frozen qualified policy and frontier preparation

The policy is frozen in `tools/t0093_policy.py`:
`int8_v64_p00p01v` = INT8 group 64, FP16 scales, K INT8 everywhere, V BF16 in
P/0/0 and P/0/1, V INT8 in the four other GQA caches. `policy-verification.json`
reads the actual MPS cache inventory (six caches) and confirms the exact
`k_dtype`/`v_dtype`, group size and scale dtype, with no forced routes or fake
quantisation.

The fidelity driver now supports independent model seeds and a stored-code
oracle; the fidelity study separates the 4K/16K qualification matrix from the
32K/64K/128K long-context matrix and never promotes a shorter qualification to
a longer context. The assembler computes:

- `qualified_max` only from `fidelity_arm` runs that are in the qualified-arm
  list and actually passed;
- `oracle_validated_max` only from those same runs with a passed stored-code
  oracle;
- `max_paired_fidelity_context` from the separate long-context matrix;
- `diagnostic_max` and `diagnostic_label` from the diagnostic arm itself.

The prior /004 qualification remains preserved and is included as prior
evidence (`precision-diagnosis.json`). The /005 4K MPS cells reproduce the
qualified codec; no long-context fidelity claim is made.

## C — safety and admission

The unchanged limits were used: 6,144 MB host guard, <=5,800 MB supervisor
footprint cap, 2.5 GiB reserve, normal memory pressure, stable swap/pageout,
one workload, live progress and owned-process termination. Admission attempts:

| attempt | cap | admission | observed | outcome |
|---|---:|---|---|---|
| 4K seed42 supervised | 2.0 GB | 1.5 GB + 2.5 GiB | 2,197 MB peak, 1,383 MB MPS | completed |
| 4K repeat at lower availability | 2.0 GB | 1.5 GB + 2.5 GiB | 3.999 GB available | blocked before launch |
| 4K at 1.0 GB MPS cap | 1.0 GB | 1.0 GB + 2.5 GiB | MPS OOM while loading | failed, preserved |
| 4K at 1.5 GB MPS cap | 1.5 GB | 1.5 GB + 2.5 GiB | macOS pressure not normal | failed, preserved |

The projected qualified 1M cache is 1,924,743,168 B with an estimated peak of
about 5,257 MB (the /004 FP8 1M peak 5,045 MB plus the qualified-codec cache
increase), needing about 7.8 GB available with the 2.5 GiB reserve. The host
remained near 4.2 GB available. A 2M qualified cache is about 3.84 GB and the
projected peak about 7.18 GB, above the unchanged 6,144 MB guard; 4M is not
admitted. No 2M/4M retry was attempted without a changed envelope.

## Verification

- New focused tests: 5/5 (`tools/test_t0093_attempt005.py`) — mixed label
  semantics, qualified-only frontier maxima, stored full-prefix oracle exact
  key counts, policy verification and slab-slack accounting.
- Existing focused tests: 37/37 long-context, 5/5 fidelity.
- Clean source CPU/REP gate at `9213716`: exit 0, **136 scripts / 121
  REP reports**.
- `attention-oracle.json` includes the stored full-prefix INT8 and mixed
  P-layer cases; `codec-oracle.json`, `causal-transactions.json`,
  `rope-oracle.json`, `actual-model-parity.json` pass.
- REP validator: `STRUCTURALLY VALID: blocked (not scientific acceptance)`.

## First failure and reproduction

The first admission failure was the repeat 4K launch at 08:22 local:
`baseline available memory below admission envelope` with
`available_min_bytes = 3,998,777,344` and a 4.0 GB admission requirement.
Reproduction is the supervisor command recorded in `execution.log` with
`--envelope-gb 1.5 --reserve-gb 2.5 --mps-cap-gb 2.0`; it stops before the
worker starts. The stricter 1.5 GB cap later failed on
`macOS memory pressure is not normal`, and the 1.0 GB cap failed on
`MPS backend out of memory` during model transfer.

## Limitations and deviations

- The actual long-context frontier (64K, 128K, 256K, 512K, 1M) and the 16K+
  paired fidelity extension are **not run** because the host stayed below the
  measured admission envelope. This is a resource-safety blocker, not a
  numerical or implementation pass.
- The successful 4K cell's 1.5 GB admission envelope was below its 2,197 MB
  measured peak. The supervisor recorded no runtime violation, but the cell
  is not used to justify a larger rung.
- The seed46 4K cell is a direct worker run with an explicit 6,144 MB cap, not
  an independent supervisor run; it is descriptive.
- No 1M oracle validation exists; `oracle_validated_max = 0`.
- The actual model is random-initialized; random-weight fidelity and capacity
  are not learned language capability. Learned context remains `not_run`.
- No default model path, cache ABI, training path, corpus, tokenizer backend,
  Linux dependency or new package was changed. T0090/T0090-011 and all prior
  T0093 evidence are untouched.

## Proposed next action

Resume on a quieter host with at least the measured workload + 2.5 GiB
reserve available (about 4.7 GB for 4K, and about 7.8 GB for the qualified 1M
rung), then run the 16K/32K/64K/128K paired fidelity ladder and the actual
64K→128K→256K→512K→1,048,576 frontier rung by rung. No merge, default
adoption, architecture promotion or automatic next task.
