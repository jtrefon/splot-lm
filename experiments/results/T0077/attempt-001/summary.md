# T0077 attempt-001 — partial conditional-memory correctness closure

- **Task:** T0077 IMP+VAL, issue #237, D0042/D0043/D0044.
- **Instruction/main commit:** `7678ec5` (zero open PRs at start).
- **Tested/source commit:** `705e9e078c9ce8825a6a41e23926c8366430937d`.
- **Outcome:** compact vectorized optimizer, gradient lifecycle, missing-head fix
  and a genuine R2/A2 two-seed synthetic comparison are implemented; **3/3
  T0077 hosted tests passed**. Closure is **partial/blocked**: memory-aware cache,
  fresh serialized checkpoint recovery, actual v4 fixture/causal interventions
  and MPS execution remain unqualified.

## 1. Host qualification

Authoritative `kern.memorystatus_vm_pressure_level` was **1 (normal)** in all
three samples over 10.05 s. Available was **4.99/5.08/4.98 GiB**, swap
**3.66/3.66/3.65 GB**, and pageouts were unchanged. The historical absolute swap
value was not used as a veto. The host gate qualified, but **no MPS worker or
allocator attestation was implemented and executed in this closure window**;
MPS is `not_run`, not claimed.

## 2. Corrected compact optimizer

- Unique selected rows are gathered into a detached leaf; `table.grad` remains
  `None`.
- A single outstanding per-forward compact gradient transaction is enforced;
  inference under `no_grad` does not gather `requires_grad` leaves.
- `step_grads` validates all keys/shapes/dtype/device/finiteness before mutation,
  groups rows by table/head, and performs vectorized AdamW with tensor stacks and
  `index_put_`. Python remains only for row metadata mapping, disclosed.
- Missing-head zero uses `[B,T,row_dim]`, not `[B,T,d]`.
- Tests cover lifecycle rejection, missing/row0, selected gradients and exact
  per-row oracle behavior.

## 3. R2/A2 matched synthetic comparison

R2 max/default 2, A2 objective final + 0.25 early + 0.25 offset2, all base and
memory projection/gate parameters trainable, table via compact rows, seeds 0/1,
16 updates/arm, independent held documents:

| Seed | Memory | Params | Train initial → final | Held NLL |
|---:|---|---:|---:|---|
| 0 | no | 83,776 | 8.383828 → 3.441962 | 2.544020 / 2.485615 |
| 0 | yes | 85,377 | 8.384065 → 3.438040 | 2.542540 / 2.483208 |
| 1 | no | 83,776 | 8.438407 → 3.420065 | 2.532926 / 2.493226 |
| 1 | yes | 85,377 | 8.439512 → 3.413829 | 2.528507 / 2.492150 |

This is a controlled synthetic optimization diagnostic. It is **not** an actual
v4 fixture, has no zero-residual/shuffled-address interventions, no content-byte
NTP/EOS/offset accuracy reporting, and no quality or generalization claim.

## 4. Explicit gaps / blockers

- No memory-aware address cache wrapper or memory-enabled full/chunk/token cache
  parity; only base recurrent cache parity and address JSON rollback exist.
- No fresh-process serialized checkpoint with model, dense/sparse optimizer, RNG,
  data cursor and next labels; resume evidence remains in-process.
- No actual tiny v4 builder fixture or causal intervention arm.
- Host qualified, but MPS was not executed; no allocator/backend/parity/resource
  claim.
- Allocation correction remains design-only: early `dK+2d` once, 16 R2 expert
  calls, P1 near-parameter and A1 near-active; shared width still tied.

## 5. Validation

- Hosted CPU CI `46860068134`: **3/3 T0077 tests** in 1.689 s; full regression
  4m14s.
- No local torch/tests/MPS/model/corpus; T0073 source `9dfbf39` untouched.
- No merge or next task. A further closure task is required before treating
  conditional memory as qualified for integrated learning.
