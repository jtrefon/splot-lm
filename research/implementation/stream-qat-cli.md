# Synthetic stream-v1 CLI and matched QAT accounting

2026-11-29 | T0041 / issue #141 | Synthetic CPU-only; not real-data approval

## Scope

`training.data = "synthetic-stream-v1"` is an opt-in synthetic CLI mode for the
accepted standalone `splot-pilot-stream-v1` adapter. It requires:

```json
{"data": "synthetic-stream-v1", "synthetic_stream_fixture": true,
 "sequence_length": 12, "batch_size": 3}
```

and the CLI arguments `--dataset-root`, `--manifest-sha256` and
`--tokenizer-artifact`. The fixture marker is mandatory; real-corpus training and
private artifact transfer are not authorized by this mode. Legacy
`synthetic-v1`, `synthetic-shards-v2`, `pilot-blocks-v1`, scan default and
BF16/FP8 paths are unchanged.

`tools/synthetic_stream_cli.py` builds a deterministic synthetic stream-v1
fixture (four train blocks in two shards, two validation blocks, one test block,
T12, V264), writes the actual tokenizer JSON artifact implied by the dataset
table, and provides bounded batch/accounting helpers. It does not edit the
Mac-owned adapter or pipeline.

## Identity and bounded access

- The adapter verifies the dataset once at open, binds the actual tokenizer
  artifact SHA-256 to the dataset `tokenizer-bytes.json` table, and requires
  exact vocabulary and sequence-length agreement with the model/config.
- The CLI records manifest, dataset tokenizer, artifact SHA/bytes, table SHA,
  source-registry, document-metadata, logical SHA, counts, block counts and
  test-audit counts (test never exposed).
- An integrity snapshot hashes every dataset file (manifest, tokenizer table,
  source registry, documents, all shards, source raw/content) and the actual
  artifact with bounded reads. It is checked before training and after
  validation; a change fails closed.
- Training reads exactly one global batch per step across epochs. Validation
  reads blocks in canonical order; no train/validation/test block list is
  materialized. The test split contributes integrity/audit counts only.
- Checkpoint identity includes the stream identity, train/validation split,
  seed, batch size, fixture marker and tokenizer artifact; cross-identity resume
  is rejected before state mutation.

## Validation accounting

For offset-1 validation targets in canonical block/position order:

- per-target NLL with exact token ID, byte length, kind, block index, position,
  family, language and split identity;
- content BPB excluding EOS: `content_nll_sum / (ln(2) * content_bytes)`;
- ordinary token-weighted NLL including EOS/control targets;
- aggregate, per-language and per-family totals;
- separate target-identity and NLL-value SHA-256 hashes.

The same accounting is run on FP32 masters and, for complete QAT arms, on
temporarily installed independently decoded W4A32 weights. The master and
optimizer are checked unchanged after restoration. There is no cross-mode loss
acceptance gate.

## Matched schedule fixture

Three CPU-only 10-update arms share seed, data/order, model initialization,
optimizer partition and label budget:

| Arm | switch_update | quantized updates |
|---|---:|---:|
| PTQ | 10 | 0 |
| from-start QAT | 0 | 10 |
| late QAT | 9 | 1 |

The evidence records master/deployed NLL and content BPB, packed bytes/SHA,
quantized counts and exact 5+5 resume equality for the from-start arm on the
tiny synthetic fixture. These are descriptive synthetic values only.

## Limits

- No real corpus, rights approval, private transfer, test evaluation, package
  installation, GPU execution or real learning.
- The fixture is not a tokenizer-quality, corpus-quality, QAT-superiority,
  throughput, deployed-memory or production-streaming claim.
- The retained per-target validation records are bounded synthetic evidence,
  not a production streaming service; analytical MAC accounting is not
  computed in this mode.
- A matched real-data QAT study requires separate rights, artifact availability,
  transfer authorization and a prospective reviewed protocol.
