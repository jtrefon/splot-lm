# T0041 attempt-001 — synthetic stream-v1 CLI and matched QAT accounting

Task T0041 (IMP), issue #141, parents #136/#135/#126/#85/#10. Base/instructions `c20aa36a51296a46344cfb26c98eed4ce601dfee`; tested implementation `8b5c8d795b9fca71743581165ddcb7020476bf87`; branch `feat/T0041-stream-qat-cli-attempt-001`. Overall: **passed** — opt-in synthetic stream-v1 CLI integration, exact manifest/artifact/table/V/sequence identity, bounded batch access, per-target/language/family accounting and matched 10-update PTQ/from-start/late QAT passed on CPU. No real corpus, GPU, installation, private transfer, test evaluation, merge or learning claim.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `source-files.json`, `execution.log` |
| identity | passed | `identity.json`, `stream-identity.json`, `fixture` hashes |
| adapter_cli | passed | `adapter_cli.json`, `stream-tests.txt`, `cpu-tests.txt` |
| evaluation | passed | `evaluation.json`, `run-*.json`, `stream-tests.txt` |
| schedule | passed | `schedule.json`, `resume-comparison.json`, `identity-rejection.json`, `run-*.json` |
| handover | passed | `summary.md`, `execution.log`, `source-diff.patch`, `source-files.json` |

## Identity and adapter

- Opt-in `training.data="synthetic-stream-v1"` requires `synthetic_stream_fixture=true`, `--dataset-root`, `--manifest-sha256` and `--tokenizer-artifact`; missing/mismatched identity fails before output.
- Dataset manifest `0a22ecffc8b2153bb495d7d02c5b8d805e76da7355afead34c5707ce7e1d8139`; dataset tokenizer table `c81e77db83340575c37e2f3e381053da8d9a0ba502dd0e74742eaf8f2355a1c0`; actual artifact `1850ae914231eef7f4e634914d03402e463f4ac2c5c279c533e90865a40e4ed2` (3158 B); table `47135b502e720b704e8af36995be45035c653516c143bc7482813805fd3f8a8b`; V264; T12; source registry `8429d5c118449c4e4362879b831910aba01cc03cba67d6fa11b42ee557ebf7c9`; documents `f3f9dd308ddd6812aff69b45410d389ac82f91511fabb07eb273515285298f63`; logical `3e3eeee7d5e6cf4f5d3102e890bdc04b44072e3944879dbb687a0e528cdaaffe`.
- The actual artifact SHA and table are bound to the dataset; vocabulary and sequence match the model/config.
- Every dataset file and source raw/content plus the artifact is hashed before and after; aggregate `1f2db761d7599fee3262e2976bf23becf926a847c72446c0b4690da7c284d7d5` unchanged.
- Training reads one bounded batch per step; 4 train blocks at batch size 3 exercise the final 3+1 partial batch and cross-epoch 5+5 resume. Validation is canonical-order blocks only; test audit is 1 block, never exposed.
- Memory accounting: index 6 entries, max block 521 B, estimated resident 1939 B, `full_block_materialization=false`.

## Synthetic fixture

T12, V264, 4 train blocks (2 shards), 2 validation blocks, 1 audited test block. Counts: train 40 valid/32 content/36 NTP labels; validation 14 valid/10 content/12 labels (10 content + 2 EOS); test 3 valid/1 content/2 labels audited only. The fixture is deterministic and synthetic; only identity/hashes and bounded records are published.

## Validation accounting

- 12 validation targets in canonical block/position order with exact token ID, byte length, kind, block index, position, family, language and split identity; target identity hash `1fc83ecb7fbb385e033073b44ed78e687bd840ae9b5345c3d9b2206a01989c80`.
- Aggregate content BPB excludes EOS; ordinary NLL is token-weighted including EOS. Per-language (`en`, `pl`) and per-family (`fam-val-en`, `fam-val-pl`) totals are in `evaluation.json`.
- Hand fixture NLLs 0.1..1.2: content NLL 6.0 / 10 bytes, EOS NLL 1.8 / 2 labels, ordinary NLL 7.8, content BPB 6.0/(ln2*10). The existing evaluator over the same bounded fixture matched 12 labels and NLL within test tolerance.
- Master and independently decoded deployed weights use the same accounting; master/optimizer are checked unchanged.

## Matched 10-update arms

| Arm | Mode | switch | QAT updates | Master NLL | Master BPB | Deployed NLL | Deployed BPB | Packed bytes | Packed SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ptq | ptq | 10 | 0 | 4.753004273 | 6.835768076 | 4.753047864 | 6.835549245 | 121,367 | `727674f4c2786ad0…` |
| from-start | from_start | 0 | 10 | 4.748760859 | 6.834387950 | 4.748991807 | 6.834456880 | 121,367 | `2af69b8e47b9134d…` |
| late | late | 9 | 1 | 4.753018061 | 6.835631247 | 4.752782146 | 6.835114198 | 121,367 | `a037483ab3113f76…` |

All arms share seed, data/order, model initialization `7dfabf5ad6d6194a19f82d2d29b0c23e129290bedaa008cdc1651e33d53226b6`, optimizer plan `6ed97f708a5a6387dba3d79c93705f66660b90ac92d2e86fabebba9072bcbc99` and label budget. Values are descriptive synthetic diagnostics only; no cross-mode loss acceptance, quality, learning, speed or memory claim.

## Resume and rejection

- Continuous 10 vs 5+5 from-start: model, optimizer, RNG, non-timing history, validation, packed SHA and deployed aggregate all equal.
- Changed seed on resume: exit 1, `run identity mismatch`, checkpoint SHA unchanged before/after.
- Changed tokenizer artifact bytes and wrong sequence config are rejected before run output in the stream suite.

## Limits

- Synthetic fixture only; no real corpus, rights approval, artifact transfer, test evaluation or real learning.
- CPU only; no GPU, native INT4, deployed-memory, throughput or production-streaming claim.
- Per-target records are bounded synthetic evidence, not a production streaming service. No analytical MAC estimate in stream mode.
- A matched real-data QAT study requires separate reviewed rights, artifact availability/transfer and prospective protocol.

## Handover

Validator command:

```bash
python3 tools/rep/validate_result.py experiments/results/T0041/attempt-001 \
  --task T0041 \
  --source 8b5c8d795b9fca71743581165ddcb7020476bf87 \
  --checks environment,identity,adapter_cli,evaluation,schedule,handover
```

Validator output is reported in the PR body. T0041 remains open; no merge, closure or next task.
