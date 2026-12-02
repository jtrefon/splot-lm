# T0080 preregistration — future I0 vs stable-delta comparison

Status: **design only, not executed**. This does not authorize training, corpus
acquisition, a test-set read, checkpoint transfer or default adoption. Margins
and gates must be filled in a separately reviewed amendment before outcomes.

## Question

Does the KDA+ stable delta-rule candidate improve held validation quality per
matched resource versus the existing I0 SPLOT/GDN reference at a declared scale,
without a recurrent-state, capability or long-range regression?

## Required prerequisite

A future comparison requires the separately qualified T0082/T0085 corpus,
train-only token accounting and production tokenizer/checkpoint integration.
The current T0080 qualification is synthetic and tiny; it is not a learning
result.

## Design

- Arms: I0 (existing GDN/SPLOT baseline) and stable-delta candidate.
- Model scale bands: 30M, 60M and 100M+ parameters, declared from actual config
  and not inferred from a name.
- Three independent seeds per band; paired fresh initialization within seed.
- Identical corpus, tokenizer, manifest, validation cohort, unique-target order,
  optimizer, schedule, precision and measurement boundary; the only permitted
  difference is the recurrent mixer.
- Exposure checkpoints at 6M, 12M and 24M actual unique content targets.
  `actual_targets = nominal + overshoot`; report overshoot, enforce a
  preregistered maximum, and match actual counts and prefix digests across arms.
- No test data. No post-outcome arm/seed selection.

## Primary and secondary endpoints

- Primary: pooled held-validation content BPB
  `sum(content NLL nats) / (ln2 * sum(covered UTF-8 bytes))`.
- Separate EOS accuracy/NLL; per-domain/language/source cells.
- Actual full wall including setup, training, validation, checkpoint and cleanup;
  separate iso-target and iso-cost views.
- Fixed-seed paired component bootstrap conditional on the measured checkpoint;
  no silent subsampling.
- Stable-state diagnostics: maximum recurrent-state norm/entry, no-write
  transition norms, finite FP32/FP64 trajectories, and any overflow/NaN events.
- T0084 tokenized capability panel and a future held natural-context panel,
  reported separately.
- Time-to-threshold interval/right censoring; no interpolation as observation.

## Gates to fill before outcomes

- Primary content-BPB margin and direction.
- Critical per-domain/language regression bound and minimum coverage.
- Stable-state guardrail: maximum state norm/entry, no-write amplification and
  finite-precision failure rules.
- Capability noninferiority margin and coverage.
- Long-range retrieval guardrail.
- All-arm time/disk/memory/cost budget and stop conditions.
- Seed-level interpretation rule (three seeds are descriptive, not population
  significance).

These placeholders are intentionally unfilled.

## Resource and execution gate

A future resource-intensive launch requires named owner authorization, prospective
all-arm resource budgets, independent supervisor and live telemetry, finite
allocator caps, bounded owned-process termination, stable pressure/swap, and a
defined stop condition. No local 30M–100M+ training follows from this document.
Current evidence is limited to tiny CPU/MPS phase characterization and synthetic
correctness/resume checks.

## Handover

This is a planning document only. It does not rank the candidate, claim a
quality gain, or authorize a training run.
