# T0045 attempt-001 — blocked after 96 diagnostic forwards

Task T0045 (VAL+IMP), issue #151, parents #6/#126/#85/#146/#10. Source `b28a0ba3368ffc6a42e58347733ec3ad4804c022`; branch `research/T0045-expert-locality-attempt-001`. **Outcome: blocked** — the single authorized GPU probe completed all 96 validation forwards and wrote six private route traces, then failed in the CPU replay setup before routing aggregates, locality replay or hardware measurement. No retry was made.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| checkpoint_identity | passed | `checkpoint-identity.json`, `artifact-inventory.json`, `config-P/F/L-seed42.json` |
| routing | blocked | `routing-partial.json`, `trace-inventory.json`, `failure.txt` |
| locality_replay | blocked | `failure.txt`, `trace-inventory.json` |
| hardware_measurement | blocked | `failure.json`, `environment.json` |
| handover | passed | `summary.md`, `execution.log`, `failure.json`, `source-files.json` |

## What completed

- Exact T0016 dataset pins; exact T0043 seed42 P/F/L checkpoint bytes/SHA and GPU-derived packed artifacts match the recorded hashes.
- 96 forwards (3 checkpoints x master/deployed x 16 validation blocks) and six private master/deployed traces, each 128 invocation groups.
- No test targets; no training or optimizer update; no additional GPU forwards.

## Failure

The probe completed the forward and trace phases, then failed in the CPU replay item-size helper:

```
TypeError: tuple indices must be integers or slices, not str
```

`_artifact_item_bytes` was passed the `(metadata, records)` tuple rather than the records mapping. Because the task forbids unauthorized retries and the 96-forward budget is consumed, routing aggregate values, CPU replay and hardware measurement are not reported.

## Limits

- No routing loads/entropy/margins, master/deployed agreement, locality replay or hardware transfer/decode/compute results.
- No raw tokens, activations, tensors, traces or checkpoints published; private traces/artifacts are represented only by hashes/bytes.
- A new attempt requires corrected tooling and explicit owner authorization; no retry is implied here.

## Handover

Validator command:

```bash
python3 tools/rep/validate_result.py experiments/results/T0045/attempt-001 \
  --task T0045 \
  --source b28a0ba3368ffc6a42e58347733ec3ad4804c022 \
  --checks environment,checkpoint_identity,routing,locality_replay,hardware_measurement,handover
```

T0045 remains open; no merge, closure or next task.
