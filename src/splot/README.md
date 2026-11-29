# SPLOT reference implementation

Trainable PyTorch research architecture. The dense baseline is retained for correctness and future matched comparisons; the full SPLOT implementation is not an optimized production backend.

| Module | Responsibility | Contract |
|---|---|---|
| `dense.py` | Dense GQA control, norms, tied embeddings, causal masks/cache | [Dense](../../research/implementation/dense-reference.md) |
| `recurrent.py` | Shared 2/4/2 stack, logical per-pass states, fixed depths | [Recurrence](../../research/implementation/recurrent-reference.md) |
| `mtp.py` | Native offset-2 head, A0/A1/A2 objectives | [MTP](../../research/implementation/native-mtp.md) |
| `gdn.py`, `hybrid.py` | Learned GDN recurrence, hybrid GDN/GQA, dense FFN control | [Hybrid](../../research/implementation/hybrid-gdn.md) |
| `moe.py`, `sparse.py` | Eight routed experts, top-2 + shared, FP32 routing and balance | [Sparse SPLOT](../../research/implementation/sparse-moe.md) |
| `speculative.py` | Exact D1/D2 sampling and retained-prefix replay, single row; optional trace v2 | [Speculation](../../research/implementation/exact-speculation.md) |
| `fp8.py` | Native selected linear autograd, device scales, audits, opt-in weight reuse | [FP8](../../research/implementation/fp8-autograd.md), [reuse](../../research/implementation/fp8-weight-reuse-pilot.md) |

Nano (43,055,076 physical parameters at V32768) has passed RTX 4090 synthetic CUDA training including native FP8 + Muon and contiguous T4096 qualification. Mini (146,987,784) inventory is implemented; sustained GPU training is not qualified. FP32/BF16 controls retained. The real-data loader and 16K corpus are available; first actual run accepted as bounded feasibility with documented deviations in [#92](https://github.com/jtrefon/splot-lm/pull/92). [T0018](../../research/implementation/mtp-benchmark-contract.md) D0 and exact trace v2 accepted; no trained-checkpoint benchmark. See [current state](../../PROJECT_STATE.md) and [experimental evidence](../../experiments/results/INDEX.md).

From a clean checkout with a compatible existing PyTorch runtime:
```bash
PYTHONPATH=src:tools python tools/ci_cpu.py
PYTHONPATH=src:tools python tests/test_moe.py
PYTHONPATH=src:tools python tests/test_speculative.py
```

The GDN scan, attention and routing are slow correctness references, not optimized kernels; D1/D2 sampling is CPU float64 and retains separate shallow/target state. Do not interpret synthetic losses or single-step timings as production performance. GPU runs require reviewed task and explicit local authorization.

**Current opt-in prototypes:** FP32 chunk64 passed T0033 synthetic complete updates and T0035 descriptive real pilot; scan remains default, BF16/FP8 scan unchanged. `qat.py` is experimental expert W4A32 fake quantization; [T0037 partial review](../../research/evaluation/T0037-disposition.md) was followed by [T0039](../../research/evaluation/T0039-acceptance.md) strict codec and synthetic schedule qualification; real learning remains untested. No native INT4 execution.

[T0041](../../research/evaluation/T0041-acceptance.md) matched synthetic schedule and byte-level accounting accepted; no real stream training or QAT superiority. T0043 prospective real pilot on existing T0016 only.

[T0043](../../research/evaluation/T0043-acceptance.md) matched real T0016 QAT accepted descriptively, no default adoption; T0045 trained-checkpoint route/locality replay next, no actual offload.

[T0044](../../research/evaluation/T0044-disposition.md) opt-in MPS FP32 and real stream pilot, no default change or cross-device claim; T0046 matched real MPS. [T0045](../../research/evaluation/T0045-disposition.md) blocked locality probe; no hardware results.

[T0046](../../research/evaluation/T0046-disposition.md) real MPS matched-label learning, better BPB but 15.16× slower updates than dense; T0048 performance diagnosis, no architecture/default change. [T0045/002](../../research/evaluation/T0045-attempt-002-disposition.md) serial cache replay accepted, hardware blocked.

[T0048](../../research/evaluation/T0048-disposition.md) opt-in SPLOT_MOE_DENSE_DISPATCH=1, MPS-oriented dense-masked expert execution (all 8 experts), not sparse compute, default unchanged; qualification partial (absent vs zero gradients, resume identity). [T0047](../../research/evaluation/T0047-disposition.md) actual packed device decode microbenchmark and matched-label CUDA pilot, no offload/quality-cost win.
