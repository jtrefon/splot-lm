# Research tooling

| Tool | Purpose |
|---|---|
| `ci_cpu.py` | Discover CPU regression suites and validate REP result integrity |
| `experiment.py` | Deterministic training/evaluation, strict resume, FP32/BF16/FP8, AdamW or hybrid Muon, explicit checkpoint cadence; default SPLOT plus explicit `dense-ntp` A0 family |
| `optimizers.py` | Semantic hybrid Muon/AdamW parameter partition |
| `accounting.py` | Physical parameters, active capacity, SPLOT and dense causal contraction MACs; analytical only, not measured hardware FLOPs |
| `fp8_probe.py`, `context_probe.py` | Native GEMM and contiguous-context qualification |
| `data_fixture.py`, `corpus_reference.py`, `bpe_reference.py`, `tokenized_shards.py` | Synthetic reproducible data/tokenizer oracles |
| `production_tokenizer.py`, `pilot_dataset.py` | Bounded real corpus materialization, pinned optional tokenizer backend |
| `pilot_ingestion.py` | Verify independently pinned real-pilot manifest, tokenizer/shards and masks; legacy V32768 or exact actual manifest vocab |
| `pilot_v2.py`, `test_pilot_v2.py` | Standalone synthetic `splot-pilot-blocks-v2` schema, hardened bounded stream verifier, exact token-byte/BPB helper and tamper tests; **not** accepted training input |
| `pilot_v2_producer.py`, `test_pilot_v2_producer.py` | Deterministic synthetic v2 producer from explicit source/segment/token records; canonical six-file output, coverage precheck and existing-output refusal; **not** an acquisition or training pipeline |
| `pilot_stream.py`, `test_pilot_stream.py` | Standalone `splot-pilot-stream-v1` bounded streaming JSONL verifier with preflight metadata/file-set checks, incremental source/document/shard hashes, immutable verified identity, train/validation block iterators and streamed target/BPB checks; **not** accepted training input |
| `pilot_stream_producer.py`, `pilot_stream_audit.py` | Deterministic exclusive-staging stream-v1 producer with mandatory verification, streamed logical hash and write caps; independent incremental source/document/shard auditor; synthetic scale qualification only |
| `speculation_trace.py` | Exact D0 baseline, trace v2 reducer, actual model calls and full decode timing; no performance claim |
| `test_dense_harness.py` | Hosted tiny-fixture dense NTP parity, accounting, partition, resume, ingestion and family rejection |
| `gdn_fp32_probe.py`, `test_gdn_fp32_harness.py` | Opt-in FP32-only chunk64 packed/cache/resume and complete-update qualification; no BF16/FP8 chunk path |
| `rep/validate_result.py`, `rep/compare_resume.py` | Structural result gate and exact trusted local checkpoint comparison |

Use an existing compatible PyTorch runtime; optional tokenizer dependencies have separate version/pin evidence. 
```bash
PYTHONPATH=src:tools python tools/ci_cpu.py
```
For actual runs follow [reviewed task files](../experiments/tasks/README.md), [REP](../EXECUTION.md) and [dataset regeneration instructions](../research/data/pilot-dataset.md). Keep run outputs outside checkout. GPU evidence is local execution, not hosted CI reproduction.

## T0036 / T0037 — integrated research tooling
- `pilot_stream_corpus.py`, `pilot_stream_producer.py`, and tests: bounded producer preallocation and real-corpus/tokenizer adapter feasibility. No training-input approval; see [T0036 disposition](../research/evaluation/T0036-disposition.md).
- `qat_probe.py`, `test_qat_harness.py`, `src/splot/qat.py`: opt-in expert W4A32 FP32 chunk64 correctness prototype. Packed decoder hardening and procedural qualification remain open; see [T0037 disposition](../research/evaluation/T0037-disposition.md).

## T0038 / T0039 / T0041
- `pilot_stream_pipeline.py`, `pilot_stream_training.py`: sanitized reproducible drivers and standalone synthetic-qualified stream adapter; rights gate remains blocked, no real adapter approval or real-corpus training. [Review](../research/evaluation/T0038-disposition.md).
- `qat_codec.py` (in src/splot), QAT harness/probe: strict codec, atomic wrapping and fixed-budget PTQ/from-start/late schedule synthetic qualification. [Review](../research/evaluation/T0039-acceptance.md). No learning/adoption or native INT4.
- `synthetic_stream_cli.py`, `test_synthetic_stream_cli.py`, stream configs: opt-in synthetic stream-v1 CLI, exact manifest/artifact/table/V/sequence identity, bounded batches, per-target/language/family NLL/BPB and matched 10-update PTQ/from-start/late QAT accounting. [Contract](../research/implementation/stream-qat-cli.md). No real corpus, transfer or GPU use.
- `expert_locality_probe.py`, `test_expert_locality_probe.py`: T0045 bounded trained-checkpoint routing, exact CPU cache replay and isolated CUDA transfer/decode/expert-compute measurements; 96-forward cap, private traces, no training/offload. [Contract](../research/implementation/expert-locality-probe.md).
- `expert_locality_hardware.py`, `test_expert_locality_hardware.py`: T0047 zero-model-forward hardware recovery from saved activations and exact P checkpoint/packed artifact; corrected staging/timing and elementwise correctness gates. [Contract](../research/implementation/expert-locality-hardware.md).

C0006: `pilot_stream_real.py`, `mps_preflight.py`, `stream_checkpoint_eval.py` and `experiment.py` opt-in real stream/MPS; [T0044 review](../research/evaluation/T0044-disposition.md) partial. `expert_locality_probe.py` is blocked prototype; [T0045 review](../research/evaluation/T0045-disposition.md), do not execute as qualified until T0047. Original evidence immutable.

C0007: `ppc_corpus.py` reproducible sample and term extraction/build driver, `stream_initial_validation.py` evaluation helper, provenance hardening; [T0046 review](../research/evaluation/T0046-disposition.md). `expert_locality_probe.py` revised routing/replay works on trained traces, hardware path unqualified; [T0045/002 review](../research/evaluation/T0045-attempt-002-disposition.md).

C0008: [T0047](../research/evaluation/T0047-disposition.md) hardware-only entrypoint and independent PPC CUDA learning; recovery deviations retained. [T0048](../research/evaluation/T0048-disposition.md) mac_audit.py, mps_profile.py, qualify_moe_dispatch.py, opt-in SPLOT_MOE_DENSE_DISPATCH=1 computes all experts then masks. Default sparse path retained, no production use; exact resume and inactive expert semantics outstanding. New scalable stream T0050 distinct from pilot v1.

## C0009 review — 2026-11-29
T0049 acquired 62.47M provisional train tokens, but the reservoir and derived tokenizers are quarantined: ambiguous licenses, mutable upstream pins, inadequate grouping/near-dedup, 8/12 domains and ~4.04% Polish natural-language bytes. T0050 independently built a 5.19M-content-token three-domain v2 qualification mixture and ran a single matched CUDA pair (1,996,938 labels each; BPB SPLOT/dense 1.859479/2.049411; 6719/35488 labels/s training-only). Descriptive only; no quality-cost win, production corpus/tokenizer or architecture adoption. Stream boundedness, document contract and checkpoint identity remain partial. T0051/#171 and T0052/#172 next; no 10M launch.
- C0043: `t0090_address_identity.py`, `t0090_address_study.py`, and focused tests provide isolated CPU NFC address/oracle and collision evidence; actual tokenizer audit blocked, no model wiring. [Review](../research/evaluation/T0090-attempt-007-disposition.md).
