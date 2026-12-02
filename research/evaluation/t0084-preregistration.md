# T0084 preregistration reconciliation — future 30M–100M+ paired evaluation

Status: **design only, not executed**. This supersedes the conditional T0083
planning note for new work while preserving the T0083 artifacts unchanged. It
does not authorize training, checkpoint acquisition, test evaluation, T0082
access or any model run. Margins remain intentionally unfilled until a reviewed
amendment before outcomes are observed.

## Question

At a declared model-scale band, does a candidate architecture improve held
validation content BPB at matched actual exposure and matched cost versus its
immediate control, without crossing a capability or long-range guardrail?

## Scale bands and milestones

The future comparison is planned for three declared scale bands:

| Band | Approximate model parameters | Purpose |
|---|---|---|
| 30M | 30 million class | first executable paired comparison |
| 60M | 60 million class | intermediate scale check |
| 100M+ | 100 million or larger | final planned band, only if prior gates pass |

Parameter counts are declared from the actual config, not inferred from names.
No band may be silently substituted for another after outcomes.

Exposure checkpoints are nominal unique content targets at 6M, 12M and 24M.
For each run:

```
actual_targets = nominal_targets + target_overshoot
```

The overshoot must be non-negative and no larger than the checkpoint's
preregistered `max_overshoot`. Actual targets must strictly increase, and paired
arms within a seed/checkpoint must have exactly the same actual count, prefix
digest and parent-prefix digest. The T0084 v2 evidence contract enforces this.

## Design

- Two arms: control and one declared architecture treatment.
- Three independent seeds, paired within seed; no post-outcome seed or
  treatment selection.
- Fresh matched initialization per seed; identical optimizer, schedule,
  tokenizer, manifest, validation cohort and unique-target ledger.
- The only permitted difference is the declared treatment field.
- Validation group membership, component IDs, support and covered bytes must be
  identical across arms, checkpoints and seeds.
- An independently frozen group inventory must be supplied before outcomes; if
  absent, the report marks completeness unavailable rather than claiming it.

## Endpoints

- Primary: pooled held-validation content BPB
  `sum(content NLL nats) / (ln2 * sum(covered UTF-8 bytes))`.
- Separate EOS accuracy/NLL.
- Per-domain/language/source cells with minimum group coverage.
- Fixed-seed paired component bootstrap conditional on the measured
  checkpoint, shared across arms/milestones; capped at 2,000 components and
  1,000 replicates; unavailable rather than silently subsampled.
- Actual full wall/cost boundary including setup, training, validation,
  checkpoint and cleanup.
- Time to the preregistered BPB threshold, interval-censored between measured
  checkpoints; right-censored when unreached.
- T0084 tokenized capability probes and a future held natural-context panel,
  reported separately.
- Both iso-target and iso-cost views, separately.

## Decisions disabled until margins exist

The T0084 auditor deliberately supports descriptive metric-only reports. With
no `preregistered.bpb_threshold` or `margin`, it reports metrics but:

- `time_to_quality.available = false`;
- threshold crossings are not computed;
- adoption is disabled.

Before any future outcome is observed, a reviewed amendment must fill:

- primary content-BPB margin and direction;
- critical per-domain/language regression bound and minimum group/byte coverage;
- capability forced-choice noninferiority margin with coverage;
- held natural-context guardrail;
- long-range retrieval guardrail;
- exact all-arm time/disk/memory/cost budget and stop conditions.

These placeholders are not inferred from T0082 or any prior outcome.

## Data, test and resource discipline

- Future corpus/panel must be separately qualified; no T0082 outcome, runner,
  data or specification is changed here.
- Tokenizer, manifest, validation cohort and panel identities are frozen before
  training.
- Test split remains sealed; no test metric or test-driven selection.
- No new training, local model, MPS/CUDA, corpus acquisition or paid resource is
  authorized by this document.
- A future launch requires a named owner authorization, prospective all-arm
  budget, independent supervisor where resource-intensive, live pressure/swap
  evidence, finite allocator caps, bounded owned-process termination and an
  explicit stop condition.
- Negative and incomplete results are preserved.

## Handover

This is a planning reconciliation only. It authorizes no run, sets no
post-outcome margin and does not alter the immutable T0083 evidence or any
running T0082 work.
