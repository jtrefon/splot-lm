# T0045 attempt-002 — blocked after routing/locality; hardware helper failed

Task T0045 (VAL+IMP), issue #151. New attempt 002; source `ec08464575b3722152432b5ac93a29814e924f65`; branch `research/T0045-expert-locality-attempt-002`. **Outcome: blocked** — the corrected probe completed 96 validation forwards and persisted routing/locality/activation phases, then failed before the first hardware repetition. No retry or extra GPU forward was made.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| checkpoint_identity | passed | `checkpoint-identity.json`, `artifact-inventory.json`, configs |
| routing | passed | `routing.json`, `trace-inventory.json`, `activation-inventory.json` |
| locality_replay | passed | `locality.json`, `trace-inventory.json` |
| hardware_measurement | blocked | `failure.json`, `failure.txt`, `activation-inventory.json` |
| handover | passed | `summary.md`, `execution.log`, `source-files.json` |

## Completed

- Exact T0016 pins and exact T0043 seed42 P/F/L checkpoint/packed identities.
- 96 forwards; six private traces; master/deployed NLL exact and 5,250 labels each.
- Routing aggregates: per-checkpoint set top2 agreement P/F/L `0.991645/0.992736/0.991811`; ordered `0.988060/0.989532/0.988725`; entropy/load/margin/reuse summaries and per-physical-block logical overlap in `routing.json`.
- CPU replay: six traces x capacities 1/2/4/8/16/32, FP32 equal-unit and W4 equal-unit plus equal-byte-budget; Belady <= LRU <= no-cache; synthetic oracle and logical-repeat check in `locality.json`.
- Expert sizes: FP32 `2,359,296` B/expert; W4 code+scale `331,776` B/expert; shared header `11,147` B plus 12 B framing.

## Failure

The first hardware helper call failed with:

```
ValueError: not enough values to unpack (expected 6, got 3)
```

`_packed_raw_for_expert` returns three `(code, scale)` pairs; the measurement helper expected a flat six-value tuple. No hardware repetition ran. See `failure.json`/`failure.txt`.

## Limits

- Hardware transfer/decode/expert-GEMM measurements and their numeric comparisons are not reported.
- No additional GPU forwards or retries; 96-forward budget consumed for this attempt.
- No raw tokens, activations, traces, artifacts or weights published; only hashes/bytes/metadata.
- No training, optimizer update, full offload, test evaluation, source-model edit, install or download.

## Handover

Validator command:

```bash
python3 tools/rep/validate_result.py experiments/results/T0045/attempt-002 \
  --task T0045 \
  --source ec08464575b3722152432b5ac93a29814e924f65 \
  --checks environment,checkpoint_identity,routing,locality_replay,hardware_measurement,handover
```

T0045 remains open; no merge, closure or next task.
