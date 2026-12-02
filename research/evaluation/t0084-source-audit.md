# T0084 source audit and residual gap closure

Date: 2026-12-02. Task: T0084 / #253. Instruction commit:
`1c8d35de2f71d01ee4af1b7125d0ce9b74151509`. T0083 v1 artifacts remain
immutable; this task adds v2 contracts and executable qualification.

## Inputs read

- `experiments/tasks/T0084-executable-capability-evaluation.md` and D0048.
- T0083 v1: `tools/t0083_evidence.py`, `tools/t0083_audit.py`,
  `tools/t0083_capability.py`, tests/schema/contract/preregistration and the
  T0083 source audit.
- Actual SPLOT model code: `src/splot/sparse.py`, `hybrid.py`, `recurrent.py`,
  `dense.py`, `moe.py`; checkpoint-loading patterns in
  `tools/stream_checkpoint_eval.py`, `tools/t0060_resume.py`,
  `tools/t0073_eval.py`.
- Existing reference tokenizer/corpus bridge: `tools/bpe_reference.py`,
  `tools/production_tokenizer.py` (format/provenance only).
- T0082 was not accessed: no outcome, runner, data, worker state or
  specification artifact. T0073 pin `9dfbf39` was not touched.

## T0083 residual gaps and T0084 disposition

| Residual | T0083 behavior | T0084 disposition |
|---|---|---|
| Actual targets | run `targets` had to equal nominal checkpoint; overshoot was separate and could drift | v2 requires `actual_targets = nominal_targets + target_overshoot`, enforces per-checkpoint `max_overshoot`, strict actual exposure growth and exact paired actual counts |
| Paired prefix identity | prefix chain checked within one arm only | v2 requires equal prefix digest and parent digest across paired arms at each seed/checkpoint |
| Identity/cost boundary | identity partly checked; cost boundary not a typed cross-check | v2 has explicit identity keys and a typed `cost_boundary` shared by manifest/runs; Pareto ranking is disabled for reconstructed cost |
| Validation membership | group sets compared across arms; common omissions could pass | v2 requires identical membership/metadata across all measured runs and an independently frozen inventory for a completeness claim; absent inventory reports unavailable |
| Raw vs attestation | input hashes reported; external hashes only format/chain checked | v2 separates `raw_replayed_evidence` from `attestations`; a `replayed=true` claim is rejected |
| Metric-only reports | v1 manifest required threshold/margin | v2 threshold/margin are optional; missing values disable time-to-quality and adoption decisions |
| Bounded parser | aggregate size checked before read but JSON/JSONL whole-file behavior and deep/integer cases were not fully covered | v2 checks file size before read, hashes the exact parsed bytes, verifies unchanged file identity, caps record/aggregate/record-count/JSON depth/integer width during streaming, and rejects symlinks/non-regular files |
| Capability distance | token distance deliberately pending | v2 measures frozen tokenizer support-to-query and answer spans; no character proxy; truncation rejected |
| Reset/control | metadata labels only | v2 emits actual document IDs and position-reset masks, and tests them against the model |
| Forced choice | no candidate-likelihood scorer | v2 adapter scores full-context candidate tokens plus EOS with explicit mean normalization/tie rule; free generation is separate and chance-free |
| Checkpoint adapter | contract only | v2 loads the actual SPLOT class/state-dict format; tiny actual-SPLOT CPU fixture and independent logits oracle qualify the path |

## Local checkpoint search

A read-only search of the local project/home locations used for this lane found
no `checkpoint-final.pt`, no `checkpoint-9000000.pt`, and no compatible SPLOT
checkpoint/tokenizer pair. No checkpoint was acquired, transferred or
downloaded. Therefore:

- the adapter is implemented and hosted-CPU qualified with a deterministic tiny
  actual SPLOT fixture;
- the qualification is explicitly random-weight plumbing, not learned
  capability;
- the CLI reports the precise missing-checkpoint limitation rather than
  substituting a surrogate model.

## Historical evidence status

T0060/T0069/T0073 remain as audited in
`research/evaluation/t0083-source-audit.md`. No historical aggregate is
backfilled with missing per-group NLL/EOS, no 9,810-group T0060 bootstrap is
re-run under the new cap, and no T0073 negative result is reinterpreted. T0084
v2 accepts only newly supplied complete records; it does not require or alter
historical artifacts.

## Verification distinction

For every T0084 bundle the auditor hashes exactly the bytes it parses and
rejects a changed file. Source, tokenizer, checkpoint and prefix hashes remain
reported attestations unless an artifact is actually supplied and replayed.
The adapter separately records checkpoint/config/tokenizer/prompt hashes and
the model/tokenizer vocabulary binding.

## Limitations

- No trained checkpoint result, natural-context capability result, production
  tokenizer claim or T0082 interaction.
- T0083 v1 and its evidence are preserved unchanged.
- The fixture tokenizer is a declared reference BPE, not a production tokenizer.
- The tiny SPLOT fixture proves executable forward/scoring/mask/causality
  plumbing, not learned quality.
