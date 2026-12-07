# T0090 attempt-008 — packed conditional-memory rows

Task: #275 / T0090, IMP+VAL, C0043/D0048. Attempt: 008.
Instruction/task commit: `480765955bd7cb368e787c7c9dc8c4f4e37eca05`
(spec blob `bd9a9716d0905ce0d3035d89b43bd233ea8a15aa`).
Source and tested commit: `6ecb8f0861bab4a04ccab6b010a9caebc6006163`.
Branch: `research/T0090-engram-packed-rows`.
Session window: 2026-12-06T16:14:03Z to 2026-12-06T16:38:08Z.
Evidence directory: `experiments/results/T0090/attempt-008/`.

## Outcome

**Passed** for the reviewed lightweight scope. The repository now has an
isolated, versioned P0 FP32 / P1 per-row INT8 / P2 physically nibble-packed
INT4 selected-row representation study against the actual M0
`ConditionalMemory` component, with an independent scalar codec oracle,
strict fail-closed serialization, causal fixtures and byte accounting.

This is a **representation and codec study only**. It is not a learned-quality,
training, native-INT4-compute, device-speed or architecture-adoption result.
The P1/P2 forward equivalence claim is against an independently dequantized
FP32 reference table, not an exact P0 claim.

## Preservation

The `/004` tree remains `6fe78eeff92c0434dc29a97eebaadfdc4bb080dc`;
`/005` remains `243abf3ade28c38cc34fe68ae4d712c47f8d7f2b`; `/006` remains
`906529b2ffb5efcd0d30c478f8ce968ba036d21d`; `/007` is
`c4c9c8d2a0ffc8d9cdbe57c2d83d118a5fc8e827`. The original M0 preregistration
(`6d6fdb60…`), late supplement (`cfdd91f2…`), frozen T0092 plan
(`d522db39…`), task spec blob (`bd9a9716…`), M0 implementation files and
historical index rows `/004`–`/007` are unchanged. See `preservation.json`.

## Codec and independent oracle

- **P0** serializes the actual FP32 table losslessly. **P1** stores one
  symmetric INT8 code per element (`qmax=127`). **P2** stores signed INT4 codes
  physically two per byte (`qmax=7`, low nibble first, `-8` unused, canonical
  zero high-nibble padding for odd widths).
- Every row has one FP32 scale: `max(abs(row))/qmax`, with the canonical
  positive scale `1.0` for an all-zero row. Rounding is deterministic
  nearest-with-ties-to-even. No global calibration, QAT or native quantized
  compute is used.
- The independent scalar reference re-derives scale, rounding, packing,
  unpacking, strict checks and the serialized envelope without importing the
  candidate or torch.
- **81 codec conditions** (3 seeds × 9 distributions × 3 modes) at
  `(2,4,64,32)`: candidate bytes were **bitwise equal to the scalar reference**
  in all 81; full dequantized tables were bitwise equal to the scalar full
  dequant in all 81; selected-row decodes were bitwise equal in all 81.
- **24 odd-width conditions** at `(2,4,7,7)` and `(2,4,5,9)` with INT8/INT4:
  byte and selected-value parity held; canonical zero padding held.
- **35 strict-format cases** passed: bad magic/version/mode, zero dimensions,
  wrong payload/scale lengths, truncation, trailing bytes, digest corruption,
  `NaN`/`Inf`/zero/negative scales, INT8 `-128`, INT4 `-8`, nonzero odd-width
  padding, scalar digest corruption, file truncation/digest/code corruption and
  out-of-bound gather. Invalid serialized codes are rejected, never clamped.

Representative normal-table row error maxima were **0.000388** (INT8) and
**0.007134** (INT4); all row-wise maxima were within
`0.5*scale + 4*eps_f32*max_abs_dequant`. Zero, constant, small/large dynamic
range, ties, saturation and invalid-value fixtures are reported individually in
`codec-oracle.json`; no condition was omitted.

## Selected lookup and actual component forward

- The file-backed candidate gathers only requested `(order, head, row)` scales
  and payloads with `pread`; no full decoded table is materialized on the
  operational path. Repeated requests are deduplicated and sorted; missing rows
  are masked by the actual address mask; valid out-of-bound rows are rejected.
- For the authored actual-component fixture (batch 2, width 20, raw token IDs,
  BOS/EOS/PAD, multiple documents, repeated rows), **124 mask entries**
  collapsed to **61 unique rows** and **1,220 bytes** of selected INT4 data
  (20 bytes per row). The maximum temporary dequant buffer was **8,192 bytes**
  versus the 4 MiB reference table.
- **P0 parity: 6/6 conditions bitwise equal to the actual
  `ConditionalMemory.forward`** at seeds 0/1/2 and normal/outlier tables.
  The predeclared fallback tolerance was `atol=1e-7`, `rtol=1e-6`.
- **P1/P2 reference parity: 12/12 conditions bitwise equal to the actual
  forward using an independently scalar-dequantized FP32 table.** All outputs
  were finite; masked hidden states were exactly unchanged.

Representative representational perturbation (quantized output versus the
actual P0 output, all seeds, normal and selected-row outlier tables):

| mode | output RMSE max | output max abs | output rel L2 max | residual `u` rel L2 max | gate rel L2 max |
|---|---:|---:|---:|---:|---:|
| INT8 | 0.003246 | 0.04094 | 0.002457 | 0.005354 | 0.000384 |
| INT4 | 0.057229 | 0.5831 | 0.04332 | 0.09562 | 0.007220 |

These are measured representation errors, not a quality margin or a pass/fail
threshold. Outlier rows were deliberately forced into the selected set: normal
INT4 output RMSE was about `2.2e-4`–`2.4e-4`, while the selected-outlier case
was about `5.4e-2`–`5.7e-2`; INT8 rose from about `1.2e-5` to `3.0e-3`–`3.2e-3`.
The full distribution is in `forward-fidelity.json`.

## Storage accounting

Actual component shape `(2,4,4096,32)`: 32,768 rows, 4,194,304 table bytes,
393,216 `W_mem` bytes and 3,076 `W_gate` bytes; total FP32 component
4,590,596 bytes. Serialized file bytes include a 67-byte header+digest, the
per-row scale block and the payload:

| mode | payload B | scale B | file B | fraction of FP32 table | total component B | equal-byte rows/head |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 4,194,304 | 0 | 4,194,371 | 1.0000 | 4,590,663 | 4,095 |
| INT8 | 1,048,576 | 131,072 | 1,179,715 | 0.2813 | 1,576,007 | 14,563 (3.56×) |
| INT4 | 524,288 | 131,072 | 655,427 | 0.1563 | 1,051,719 | 26,213 (6.40×) |

The total-component fraction is 0.3433 for INT8 and 0.2291 for INT4. Packing
therefore saves bytes with metadata included, but it still pays one scale fetch
per selected row, decode work and a temporary FP32 buffer. Descriptive warmed
CPU medians: encode 2.812 ms FP32 / 3.747 ms INT8 / 3.940 ms INT4; selected
lookup of 256 INT4 rows 4.131 ms; full oracle decode of the 4,096-row INT4 table
518.85 ms (not the operational path). Raw samples are preserved in
`storage-accounting.json`. No GPU speed, end-to-end throughput or process-memory
savings claim is made.

## Causal fixtures and determinism

- `main`, `no_alias` and `changed_future` fixtures were checked with raw token
  IDs and no canonical address remap. BOS/EOS/PAD are all-missing; main has 124
  lookups with 60 repeated lookups and 3 collisions; `no_alias` has zero
  repeated lookups; three document boundaries are present.
- Full processing equals two-chunk processing exactly. Changing a future token
  leaves all earlier addresses unchanged; the first address difference is at
  the changed position 6.
- Encoding is stable in-process and in a fresh process for all three modes;
  input tables are unchanged; adapter forwards do not mutate module parameters
  or transaction state. See `causal-fixtures.json` and `determinism.json`.

## Actual-vocab audit

**Blocked.** No repository-approved `splot-production-tokenizer-v1` artifact
with tokenizer JSON is present in this checkout. The optional audit is not a
dependency of P0/P1/P2; no corpus, tokenizer backend or training data was
accessed. See `actual-vocab-audit.json`.

## Checks

- `preservation` — passed: `/004`–`/007`, frozen criteria, T0092, task spec
  blob, M0 implementation and historical index rows unchanged.
- `codec_oracle` — passed: 81/81 byte/value parity, 24/24 odd-width parity.
- `strict_format` — passed: 35/35 rejection cases, no silent code clamp.
- `selected_lookup` — passed: repeats, missing, out-of-bound, sorted-unique,
  byte accounting and causal fixtures.
- `fp32_parity` — passed: 6/6 bitwise actual-forward parity.
- `quantized_forward` — passed: 12/12 bitwise dequantized-reference parity.
- `numerical_frontier` — passed: every row within the stated bound; measured
  RMSE/max/relative-L2, residual and gate perturbation reported for all seeds.
- `storage_accounting` — passed: payload/scale/header/file/component bytes,
  equal-byte capacity, temp buffer and warmed raw timings.
- `determinism` — passed in-process and fresh-process; no model mutation.
- `privacy` — passed after scan.
- `regression` — full local CPU/REP gate at tested source `6ecb8f0`: exit 0,
  **127 scripts / 112 existing REP reports** (`full-cpu-ci.txt`). Hosted
  exact-head CI is reported in the evidence PR and issue #275.

## Development failure and reproduction note

A draft evidence-generator run before the committed source raised
`NameError: name 'BOS_ID' is not defined` because the study script had not
imported the authored token constants. The import was added, the draft was
rerun, and the committed source passed. No acceptance criterion, test or
threshold was changed to accommodate it. The first formal full local CPU run at
`6ecb8f0` passed with exit 0. Reproduction:
`python3.13 tools/ci_cpu.py` from a clean checkout.

## Limitations and recommendation

- Tables and fixtures are synthetic/authored; no trained checkpoint, corpus,
  teacher or learned-table update was used.
- P1/P2 decode to FP32 for the existing component. Native INT8/INT4 compute,
  QAT, optimizer interaction and trained-checkpoint quantization were not
  tested.
- The P1/P2 parity check proves codec/gather correctness against the
  independently dequantized table, not that quantized representation preserves
  learned quality.
- Outlier rows show materially larger error than normal rows; no quality
  threshold is inferred.
- Descriptive CPU timings are not device-speed or end-to-end throughput.
- The actual-vocab audit remains blocked without an approved artifact.

**Recommendation:** retain this as an isolated representation prototype and do
not promote it from synthetic measurements. A trained-checkpoint precision
follow-up would require a separate reviewed task, frozen quality criteria and
explicit owner authorization.

## Next action

Maintainer review of the tested evidence PR. No merge, default adoption,
architecture promotion or automatic next task.
