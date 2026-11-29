# Real-stream adapter contract (T0044)

`splot-pilot-stream-v1` is unchanged. T0044 adds an **explicit opt-in real mode**
(`training.data = "real-stream-v1"`) on top of the accepted stream format rather
than mutating it.

## Provenance gate (`tools/pilot_stream_real.py`)

A real run requires:

- `--dataset-root`, `--manifest-sha256`, `--tokenizer-artifact`;
- `--provenance` and `--provenance-sha256` pinning an external record whose
  schema is `splot-T0044-provenance-v1`.

Before any batch is read, the record must reconcile with the verified dataset:

| Check | Requirement |
| --- | --- |
| manifest | `manifest_sha256` equals the frozen dataset manifest |
| corpus | official provider host, language `pl`, domain `parliamentary` |
| rights | text `public-domain`; annotations `CC-BY` without NC/ND; evidence host reviewed; attribution, basis, exclusions present |
| archive | reviewed host, ≤128 MiB, SHA-256 and byte count recorded |
| extraction | utterance-only, raw text not included |
| tokenizer | artifact and table SHA-256 plus vocabulary match the bound artifact |
| counts | per-split block and content-token counts equal the manifest |
| splits | provenance family assignment equals the manifest, no family crosses splits |
| held test | `test_used_for_training` is false |

Synthetic fixtures remain guarded by exact identity: `verify_fixture` recomputes
the canonical CLI fixture source registry and rejects any dataset that differs in
source ID, family, split, language, URL, revision, rights URL, raw hash or
content hash. A real run must not set `synthetic_stream_fixture`, and a synthetic
run must not pass a provenance record.

## Bounded validation accounting

`evaluate_bounded` streams one canonical batch at a time and keeps only running
sums per target kind, family and language, plus a streamed order digest. It does
not retain a per-target NLL list (`per_target_nll_retained: false`). Denominators
are explicit: content labels/bytes, EOS labels, control labels, ordinary NTP
labels. BPB uses content NLL over content target bytes.

An independent float64 `log_softmax` oracle samples up to eight spread targets;
the declared tolerance is 1e-5 and a failure aborts the run.

## Device policy

- `--device mps` is explicit; `PYTORCH_ENABLE_MPS_FALLBACK=0` is forced and
  checked, so an unsupported op raises instead of running on CPU.
- FP32 only. `torch.use_deterministic_algorithms(True)` stays on CPU/CUDA and is
  disabled on MPS; CUDA deterministic identity is not asserted for MPS.
- Synchronization uses `torch.mps.synchronize()`; RNG snapshot/restore includes
  the MPS generator; checkpoints record and restore MPS RNG state.
- Memory reporting uses `torch.mps.current_allocated_memory()` and
  `driver_allocated_memory()` per step.

## Qualification

`tools/mps_preflight.py` compares an identical tiny fixture on CPU and MPS:
logits (`1e-4 + 1e-4·|ref|`), gradients (relative L2 `1e-3`, near-zero absolute
`1e-5`), a complete finite optimizer step, and checkpoint resume. The measured
Muon parameter drift after one step is reported as a diagnostic, not an
acceptance gate, because the declared tolerances cover logits and gradients.

**Coordinator C0006:** [T0044 disposition](../evaluation/T0044-disposition.md). Real learning observation accepted, MPS evaluation recovery deviation retained. Provenance schema currently trusts caller-pinned assertions, insufficient as independent source authorization; T0046 hardens actual archive/source/tokenizer linkage, size guards and bounded evaluation. No general corpus authorization or default change.
