# T0084 attempt-001 — executable capability evaluation and evidence integrity

- **Task / issue:** T0084 / #253
- **Class:** IMP+VAL
- **Instruction commit:** `1c8d35de2f71d01ee4af1b7125d0ce9b74151509`
- **Source/tested commit:** `527ef1b3535452117b1f04c7cea5ab32aeb790dc`
- **Branch:** `research/T0084-executable-capability`
- **UTC window:** 2026-12-02T16:53:37Z – 2026-12-02T17:19:21Z
- **Outcome:** passed for the implemented and hosted-CPU-qualified scope; no
  trained-checkpoint capability result was possible because no compatible local
  checkpoint was available.

## What changed

### A. Evidence integrity v2

`tools/t0084_evidence.py` and `tools/t0084_audit.py` implement a versioned
`splot-t0084-evidence-v2` interchange without changing T0083 v1 artifacts.
The auditor now enforces:

- `actual_targets = nominal_targets + target_overshoot`;
- a per-checkpoint `max_overshoot` cap and strictly increasing actual exposure;
- exact paired actual counts, prefix digests and parent-prefix digests per
  seed/checkpoint;
- identity consistency across arms/checkpoints, with optimizer/schedule
  matched across seeds;
- a typed cost boundary shared by manifest and runs;
- identical validation group membership/component/support/covered-byte/EOS-count
  metadata across all measured runs and milestones;
- an independently frozen group inventory. Without it the report explicitly
  marks completeness unavailable instead of inferring completeness from common
  omissions;
- raw replayed input bytes separated from external hash attestations; a
  `replayed=true` claim is rejected;
- optional preregistered threshold/margin. Without a threshold, metrics remain
  descriptive and time-to-quality/adoption decisions are disabled;
- bounded reads before allocation, streaming line caps, exact-byte hashing,
  unchanged-file/inode checks, regular-file/no-symlink handling, duplicate
  key/record rejection, deep-JSON and integer-overflow errors, and sealed-test
  rejection.

### B. Tokenized capability probes v2

`tools/t0084_capability.py` generates 48 cases (24 dev, 24 held) in 24 matched
pairs across six tasks and PL/EN. The frozen reference byte-BPE tokenizer
(vocab 320) is declared in the manifest; each case records measured
support-to-query and answer token spans. Filler is inserted between supporting
evidence and the query. Pairs cover:

- reset/control with identical input tokens but actual different document IDs
  and position resets;
- near/far measured token distance;
- distractor vs a matched neutral-value distractor with identical token
  distance;
- factual/counterfactual with the same choice set and different answers;
- copy vs retrieval with the same answer/choices.

Choice order is deterministic, balanced across all four answer positions and
independent of the answer string. Answer/choice prefixes are rejected. Forced
choice uses full-context candidate mean log-probability including EOS with a
lowest-choice-ID tie rule; free generation is a separate exact-match report with
no invented chance baseline.

### C. Read-only SPLOT adapter

`tools/t0084_adapter.py` loads the actual `SPLOTLM` class and existing
checkpoint state-dict layout. It validates checkpoint/config/tokenizer/source
commit/prompt/split hashes, model-tokenizer vocabulary identity, document IDs,
position resets and the valid mask. Candidate scoring is full-context with an
explicit boundary token and EOS. `prove_controls()` demonstrates reset/control
document masks, counterfactual input separation and causal prefix invariance.

A deterministic tiny actual SPLOT model (random weights) was saved in the real
checkpoint format, loaded through the adapter and run on 12 dev cases. The
report explicitly distinguishes `random_weight_fixture` from learned capability.
No trained local checkpoint or production tokenizer was found; no checkpoint
was acquired or transferred.

## Verification

| Check | Result |
|---|---|
| Hosted CPU CI `46932328216` | success, 5m36s |
| T0084 evidence tests | 21/21 |
| T0084 capability tests | 12/12 |
| T0084 adapter tests | 6/6 |
| Full CPU regression | 95 scripts / 91 REP reports |
| Local clean-head full regression | 95 scripts / 91 REP reports |
| Structural validator | run after evidence commit in the PR |

Hosted test output is in `test-output.txt`. The synthetic v2 audit demo has
`status=valid`, control BPB `1.5`, treatment BPB `1.49`, delta `-0.01`,
actual targets `6,000,007` and `24,000,011`. Those are hand-fixture values, not
model measurements.

## Acceptance criteria

- [x] Actual target/overshoot, paired prefix/actual matching and bounded-parser
  fixes are implemented with adversarial tests.
- [x] Raw evidence and attestations are separated; missing inventory/threshold
  cannot silently become completeness/decision claims.
- [x] Genuine tokenized PL/EN probes use measured token distance, matched
  controls, balanced choices, reset document IDs, counterfactual pairs and
  separate forced/free scoring.
- [x] Read-only actual SPLOT adapter, independent logits oracle, multi-token
  normalization, prefix-boundary, causality and truncation tests are hosted-CPU
  green.
- [x] Existing local checkpoint search is reported; no acquisition/training/
  test split/T0082 outcome access.
- [x] REP evidence, schemas, contracts, preregistration and index rows are
  supplied; no merge or next task.

## Limitations and non-claims

- The evidence demo is synthetic; no real model metric.
- No compatible trained checkpoint or production tokenizer was locally
  available, so learned capability is **not** reported.
- The tiny SPLOT adapter result proves executable plumbing only; its random
  accuracy is not meaningful.
- The reference byte-BPE tokenizer is a fixture, not the project production
  tokenizer.
- No natural-context generalization, contamination, MPS/CUDA, training or
  architecture-superiority claim is made.
- Preregistration margins remain unfilled and authorize no run.
- Historical T0060/T0069/T0073 evidence remains audited, not backfilled.

## Next action

Maintainer review of the evidence PR. No merge, default adoption or follow-on
task was performed by this execution.
