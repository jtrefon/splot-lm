# Expert-first W4A32 QAT correctness path

2026-11-29 | T0037 / issue #130 | Experimental; not adopted

## Scope

`training.qat` is an optional explicit policy for the **FP32 chunk64 SPLOT**
training path only:

```json
{"enabled": true, "policy": "w4a32_group64_expert_only",
 "version": 1, "group_size": 64, "selection": "routed_experts"}
```

It fake-quantizes the physical routed-expert `gate`, `up` and `down` Linear
weights for forward evaluation. Shared experts, routers, norms, attention,
embeddings/tied head, recurrence state and MTP remain FP32. Master parameters,
optimizer state and state_dict keys are unchanged; forward dequantized FP32
GEMM is used with identity straight-through gradients.

The quantizer is symmetric W4A32 group64 along the input dimension per output
row: FP32 detached `max(abs(group))/7` scales, zero-group scale one, nearest-even
rounding, signed codes `-7..7` (`-8` invalid), zero padded tail with logical
shape retained, and no cache between updates. NaN/Inf, active autocast,
non-FP32 weights and nonzero groups with zero/nonfinite scales fail closed.

The optional `splot-w4a32-packed` artifact uses deterministic low-nibble-first
signed two's-complement codes and little-endian FP32 scales with canonical
metadata. An independent stdlib decoder validates magic, version, canonical
header, names, shapes, counts, tails, codes and scales. Packed artifacts are
private synthetic data; only metadata and SHA-256 are published.

## Boundaries and limitations

- No native INT4 GEMM, kernel, package or storage reduction. This is a
  correctness/format path, not a speed or deployed-memory result.
- No real corpus, real checkpoint, learning-quality, QAT-adoption or default
  claim. Scan remains default; native FP8 and BF16 paths are unchanged.
- Only FP32 chunk64 SPLOT routed experts are supported. A QAT config with BF16,
  FP8, dense family, scan or another group/policy fails closed.
- Explicit checkpoint identity includes the QAT policy; absent QAT preserves
  legacy config/report/state_dict behavior. Cross-mode or policy resume is
  rejected before state mutation.
- A next matched PTQ/from-start/late-QAT learning task is separate and requires
  its own reviewed authorization.
