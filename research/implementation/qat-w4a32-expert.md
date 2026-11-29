# Expert-first W4A32 QAT: strict format, atomic wrapping and schedules

2026-11-29 | T0039 / issue #136 | Experimental; not adopted

## Scope

`training.qat` remains an optional explicit policy for the **FP32 chunk64
SPLOT** path only:

```json
{"enabled": true, "policy": "w4a32_group64_expert_only",
 "version": 1, "group_size": 64, "selection": "routed_experts",
 "total_updates": 10, "switch_update": 9}
```

`total_updates` is the fixed update budget. `switch_update` is the zero-index
first QAT update: `0` is from-start QAT, `floor(0.9*total_updates)` is the
late schedule, and `total_updates` is the PTQ baseline (unquantized training,
then same-format export/evaluation after the final update). At least one QAT
update is required for a QAT schedule (`switch_update < total_updates`).

Only physical routed-expert `gate`, `up` and `down` Linear weights are
fake-quantized. Shared experts, routers, norms, attention, embeddings/tied
head, recurrence state and MTP remain FP32. Master parameters, optimizer state
and state_dict keys are unchanged; forward dequantized FP32 GEMM is used with
identity straight-through gradients.

## Strict codec

`src/splot/qat_codec.py` is a self-contained standard-library encoder/decoder
with no torch import. The canonical v1 artifact is:

- magic `SPW4A32\x01`, little-endian uint32 header length, canonical JSON;
- exact header/tensor fields, formats, version, group 64, policy and order
  strings; no unknown fields;
- exact non-bool integer types, positive bounded dimensions/counts and safe
  sorted unique ASCII names;
- derived groups/tail/byte counts; bounded header, tensor, dimension, parameter
  and payload totals checked before allocation;
- low-nibble-first signed two's-complement codes in `[-7,7]` (`-8` invalid),
  zero tail codes and zero final pad nibble;
- little-endian finite positive FP32 scales with overflow margin;
- exact payload length, so truncation and trailing bytes fail.

All malformed input paths raise `ValueError`. Valid T0037 artifacts remain
byte-compatible; the T0037 encoder output is a checked fixture and the new
encoder reproduces it byte-for-byte.

## Atomic wrapping

`select_expert_qat` validates the whole physical inventory before mutation:
chunk64 SPLOT structure, every routed expert Linear, FP32 finite 2-D weights,
unique names, no duplicate module or weight aliases, and no pre-existing
wrapper. `QATState.wrap` then installs all forwards transactionally and
restores every prior forward on exception. Reapplying a wrapped state is
rejected; `remove` is idempotent. There is no stale dequantization cache.

## Schedule and deployment

The schedule is part of the immutable config/checkpoint identity. Resume before,
at or after `switch_update` reconstructs wrappers from history length and
reproduces model/optimizer/RNG/non-timing history exactly. Cross-policy,
total-update, switch-update or precision mismatch is rejected before state
mutation. `--steps` may be a partial target but cannot exceed the fixed budget;
only a complete run exports the packed artifact and evaluates the deployed
representation.

The PTQ baseline never installs wrappers during training. At the final update it
exports the same packed format, strictly decodes it, temporarily installs the
decoded weights for synthetic validation, and restores the FP32 masters. QAT
arms follow the same final export/deployed path. Master and deployed validation
are reported separately; there is no cross-mode loss acceptance gate.

The report includes full mixed theoretical weight payload: selected packed
bytes plus unselected FP32 parameters. This is not deployed or runtime memory.

## Boundaries and limitations

- No native INT4 GEMM, kernel, package or storage reduction; no speed or
  deployed-memory claim.
- No real corpus, real checkpoint, learning-quality, QAT-adoption or default
  claim. Scan remains default; native FP8 and BF16 paths are unchanged.
- CUDA work is limited to four fresh synthetic Nano A0/B1/T512/R2 one-update
  processes (seeds 42/43 reference/QAT), after all CPU gates and validated
  V16384 input bounds. No corrective rerun without a new owner authorization and
  attempt.
- A matched QAT/PTQ learning study requires a separate reviewed spec and
  qualified corpus.
