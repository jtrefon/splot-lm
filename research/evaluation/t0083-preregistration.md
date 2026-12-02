# T0083 conditional preregistration — paired scale comparison

Status: **prepared, not executed**. This plan is conditional on a future
qualified T0082 corpus/panel and separate owner approval. It does not use or
predict T0082 outcomes, does not change the T0082 runner/spec/data, and does not
authorize local training.

## Question

Does a candidate architecture improve held content BPB at matched exposure and
matched cost versus its immediate control, without a capability or long-range
regression outside a preregistered guardrail?

## Design

- Two arms: control and one architecture treatment. No additional treatment
  selection after outcomes are observed.
- Fresh matched initialization within each seed, identical optimizer/schedule,
  identical unique target order and target ledger, identical tokenizer,
  manifest and validation cohort; the only permitted difference is the declared
  treatment field.
- Three independent seeds (planning minimum), paired within seed.
- Exposure checkpoints at 6M, 12M and 24M unique content targets, with actual
  overshoot reported and identical across arms within a seed. No schedule reset
  at intermediate checkpoints.
- Primary endpoint: pooled held-validation content BPB =
  `sum(content NLL nats) / (ln2 * sum(covered UTF-8 bytes))`. EOS accuracy/NLL
  are separate secondary endpoints.
- Secondary endpoints: per-domain/language cells with minimum group coverage,
  component-level paired bootstrap conditional on the fixed checkpoint, actual
  full wall/device cost, time to the preregistered BPB threshold, capability
  probes, and long-range retrieval diagnostics.
- Report both **iso-target** (same unique content targets per arm) and
  **iso-cost** (same declared wall/device cost boundary) views separately. Do
  not claim both are matched if they are not.

## Uncertainty and decision rules

- Seed-level uncertainty is descriptive mean/SD/range across three seeds; three
  seeds are not a population-significance claim.
- The group/component bootstrap is a fixed-seed conditional interval, shared
  across checkpoints and arms. It is not seed-level variability. It is
  unavailable if more than 2,000 groups/components would be resampled; no
  silent subsampling.
- No equivalence or superiority claim unless the preregistered margin and
  interval rule are met. A non-significant result is not equivalence.
- Time-to-quality crossings are interval-censored between measured checkpoints;
  unreached thresholds are right-censored. No interpolation is presented as an
  observation.
- Pareto/ranking comparisons require a compatible measurement boundary and
  complete measured arms; otherwise report unavailable.
- Architecture-by-exposure contrast is `delta24M − delta6M` on exact common
  matched checkpoints only and is not a causal historical comparison.

## Preregistered guardrails (to be fixed before outcomes)

- Primary content BPB margin: `<FILL BEFORE RUN>` (absolute or relative,
  declared with direction).
- Critical per-domain/language regression bound: `<FILL BEFORE RUN>`, with a
  minimum group/byte coverage rule.
- Capability probe noninferiority margin: `<FILL BEFORE RUN>`; chance-adjusted
  values reported with coverage.
- Long-range retrieval margin: `<FILL BEFORE RUN>` on a frozen, held,
  document-disjoint panel.
- Cost boundary: actual full wall including setup, training, validation,
  checkpoint and cleanup; separate from reconstructed component sums.

These placeholders are intentionally unfilled. Filling them is part of a future
reviewed amendment, before any outcome is observed.

## Capability probes

Use `tools/t0083_capability.py` fixtures (or a reviewed successor) with the
adapter contract in `t0083-capability-contract.md`. Dev is for prompt/adapter
debugging; held is evaluated once after freeze. Token distance must be measured
with the frozen tokenizer; no character proxy. Synthetic probes are not a
contamination or natural-context claim.

## Data and test discipline

- Use only the future T0082-qualified corpus/panel after separate approval.
- Freeze tokenizer, manifest, train/validation splits and panel hashes before
  training.
- Keep any test split sealed; no test metric or test-driven selection.
- Preserve negative and incomplete results.
- No corpus acquisition, private transfer, or Linux runner/spec changes under
  this plan.

## Resource and execution gate

A future launch must be separately reviewed and owner-authorized, with a
prospective all-arm budget including initialization, training, all validations,
checkpoints, capability probes, cleanup and evidence. No local model, MPS, large
corpus or paid compute follows from this document. If the live host gate fails,
the future attempt records blocked status and does not substitute a smaller
convenience arm.

## Handover

This preregistration is a design artifact only. It does not authorize training,
does not rank architectures, and does not use T0082 outcomes. A future task must
fill the margins, freeze identities, and obtain explicit approval before
execution.
