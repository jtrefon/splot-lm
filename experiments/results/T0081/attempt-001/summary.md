# T0081 attempt-001 — partial recurrent KV replay closure

- **Task:** T0081 IMP+VAL, issue #247, D0046.
- **Instruction/main commit:** `61bc3ac`.
- **Tested/source commit:** `b7ea559552fff27beebbc996871b1ebef40b36c1`.
- **Outcome:** immutable `ReplayBank` transaction primitive added to the actual
  `SPLOTLM` R1 writer/R2 reader; T0079 reference still passes. **5/5 T0079 and
  2/2 T0081 hosted tests passed.** Full-model cache parity, independent FP64
  oracle, native A2 optimizer/serialized resume and MPS remain blocked/not_run.

## Host and MPS gate

Authoritative `kern.memorystatus_vm_pressure_level` was **nonnormal in all 3
samples** over 10 s; available was **3.55/3.56/3.56 GiB**, below the 3.75 GiB
start envelope. Swap and pageouts were stable. Per D0043, no local CPU/MPS
worker, probe, torch import, model or allocator was launched. No MPS claim is
made; this is blocked, not an accelerator fault.

## Implemented

- `ReplayBank` immutable owner/config/device/dtype current-document K/V bank.
- Append requires continuation positions and concatenates K/V; rollback returns
  a truncated immutable snapshot; invalid document/gap/NaN/shape/device/dtype
  cases fail before mutation.
- Existing actual-SPLOTLM R1 core-GQA writer/R2 fresh-Q reader remains:
  independent GDN/coda/MoE/A2/balance, `replay=False` exact control, unsupported
  cache/depth rejected.

## Blocked / missing

- Full-model RecurrentCache integration for R1/R2 banks; full/chunk/token parity,
  lower-right mask, EOS/rejection/MTP rollback.
- Independent FP64 writer/reader hand oracle and all selected-route/balance
  gradient equality.
- Actual A2 optimizer step and fresh subprocess serialized model/optimizer/RNG/
  cursor 2+2 vs4 resume.
- Actual bank tensor-byte measurement; only 179,952-param analytical inventory.
- MPS parity and allocator attestation.
- Real matched Linux learning is design-only; no corpus/training.

This is not the requested complete closure. It preserves the implemented bank
transaction and exact explicit blockers rather than claiming readiness.
