# T0038 stream-v1 training adapter contract

2026-11-29 | T0038 / #135 | Standalone, bounded, read-only | **Not CLI-integrated, not training approval**

`tools/pilot_stream_training.py` exposes a standalone adapter over a verified `splot-pilot-stream-v1` dataset. It is compatible with the existing `experiment.py` collate block shape but is not wired into the training CLI and performs no model training.

## 1. Open and identity

```python
from pilot_stream_training import StreamTrainingAdapter
adapter = StreamTrainingAdapter.open(
    dataset_root, manifest_sha256,
    tokenizer_artifact=optional_private_tokenizer_json,
    expected_vocab=optional_int,
)
```

`open` performs one full `pilot_stream.load_stream_dataset` verification and builds a small byte-offset index for train and validation shards only. It records a frozen `AdapterIdentity` containing:

- dataset manifest, tokenizer, source-registry, document-metadata and logical SHA-256;
- sequence length and vocabulary;
- train/validation/test block counts;
- canonical counts JSON;
- optional tokenizer artifact binding (artifact SHA-256/bytes, actual vocab, token-byte table SHA-256, dataset-table match).

The tokenizer artifact is bound by reconstructing the ByteLevel token-byte table from the artifact JSON and requiring exact equality with the dataset `tokenizer-bytes.json` table and manifest vocabulary. A missing, malformed or mismatched artifact fails closed. No test shard is indexed.

The primary stream verifier now also compares the computed logical SHA-256 with the manifest; this closes a T0036 provenance gap discovered by the adapter tamper tests.

## 2. Bounded blocks and batches

`memory_accounting(batch_size)` reports index entries/bytes, maximum block bytes, resident blocks and an estimated resident footprint. Only the block index and at most one requested batch are resident; full block lists are never materialized.

```python
for index, block in adapter.iter_blocks("train", epoch=0, seed=42, shuffle=True):
    ...
for batch in adapter.iter_batches("train", batch_size=8, epoch=0, seed=42):
    ...
```

- `block_order(split, epoch, seed, shuffle)` uses a deterministic `random.Random(seed + epoch)` permutation, matching `experiment.py` batch semantics.
- `batch_indices(split, batch_size, step, seed)` maps a global step to `epoch, batch` and returns only that batch.
- `iter_steps(split, batch_size, start_step, seed)` resumes at a bounded step.
- `resume_state`/`validate_resume` bind resume identity to dataset manifest, split, seed, batch size, step and block count.

## 3. Labels, masks and document isolation

Every read block is re-parsed canonically and validated for:

- sequence-length arrays and strict bool/int types;
- valid-mask prefix and padding consistency;
- BOS/EOS boundaries, contiguous positions and content-token range;
- control-mask boundaries;
- offset-1/offset-2 labels only within the same document run; padding labels `-100`;
- no label crossing a document or padding boundary.

The test suite contains an independent oracle for legacy-compatible labels/control masks and compares it with every synthetic train/validation block.

## 4. Targets and BPB lockstep

`iter_targets(split)` yields only train/validation content/EOS/control target records with `manifest_sha256`, token ID, byte length, kind, block index, position, family and language.

- `verify_targets(split, targets)` streams expected/provided records in lockstep and rejects missing, extra, duplicate, forged or wrong-type identities.
- `aggregate_bpb(split, targets)` verifies the same identity and aggregates caller-supplied NLL. It never invents an NLL.
- `target_summary(split)` reports per-family/language content labels and target bytes plus EOS/control labels.
- Synthetic tests use a constant NLL only to check arithmetic; no model or corpus-quality claim.

## 5. Test exclusion and audit

`split` is restricted to `train` and `validation`. `iter_blocks`/`iter_targets`/`batch_indices` reject `test`. `test_audit()` returns only audited test block/token counts and `test_blocks_exposed=false`; test blocks and targets are never returned.

## 6. T0040 hardening

- Tokenizer artifact must be present whenever an artifact hash is required; it must be a regular file <=4 MiB, model type `BPE`, ByteLevel pre-tokenizer/decoder on the real path, and the exact `<pad>/<bos>/<eos>/<unk>/<res0..3>` ID mapping. The real path requires an explicit expected artifact SHA-256.
- Index construction pins each shard to the verified manifest SHA-256/byte count; each train/validation block also stores its original line SHA-256, recomputed before canonical parse to detect post-open mutation.
- Batch size is capped at 64 and checked in block/batch/resume/memory APIs.
- Resume identity validates manifest, split, seed, batch size, step and block count types; missing or mismatched state fails closed.
- Synthetic negative tests cover oversized artifact, missing/wrong artifact hash, non-ByteLevel artifact, special-ID corruption, canonical-valid block replacement, oversized batch, missing/mismatched resume identity and held-test refusal.
- T0032/T0036 fixture identities remain unchanged.

## 7. Compatibility and limits

- Legacy v1/v2 and the T0032 synthetic identity are unchanged.
- The adapter is read-only and has no CLI integration, optimizer, model, checkpoint or training path.
- The real T0036 corpus adapter preflight remains blocked by item-specific rights-evidence archival (see `pilot-stream-provenance.md`); synthetic adapter qualification is complete.
- No concurrent-mutation guarantee is claimed beyond the static private-root assumption already documented for stream-v1.

**Coordinator C0004 disposition:** [T0042 review](../evaluation/T0042-disposition.md) supersedes the reported rights clearance for authorization purposes. Technical read-only preflight accepted; territorial/edition rights and procedural gaps remain. No expanded-corpus training, transfer or redistribution approval.
