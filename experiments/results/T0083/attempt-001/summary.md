# T0083 attempt-001 — independent scale-aware evidence auditor and capability probes

- **Task:** T0083 IMP+VAL, issue #251, D0047.
- **Instruction/task commit:** `224ca89147487d77e96788e9711d239cc8fda52b`.
- **Tested/source commit:** `f12bcc1324d6a50ffc11ae4d3526706a3ff84108`.
- **Hosted CPU CI:** run `46902663112`, success (5m16s). **31/31 evidence
  auditor tests + 7/7 capability tests = 38/38 T0083 tests**; full CPU regression
  **92 scripts / 90 REP reports**.
- **Outcome:** working standard-library auditor, bounded schema/parser,
  independent metric/oracle path, capability fixture generator/scorer, source
  audit, adapter contract and conditional preregistration. No model, corpus,
  MPS or T0082 outcome was used.

## A. Audit and bounded interchange

`tools/t0083_evidence.py` and `tools/t0083_audit.py` implement the versioned
`splot-t0083-evidence-v1` JSONL/JSON interchange:

- one immutable manifest with source family/hash, permitted treatment
  difference, tokenizer/manifest/validation hashes, precision, measurement
  boundary, checkpoints and preregistered threshold/margin;
- per-run matched identity (initial state, optimizer, schedule, seed, order,
  target ledger), checkpoint labels/overshoots, prefix attestations and actual
  wall/device/host status;
- per-group component/domain/language/source/support/covered UTF-8 bytes,
  content NLL nats, and separate EOS count/correct/NLL;
- caps: 64 MiB aggregate, 64 KiB record, 100k records, 20k groups, 3 seeds,
  5 checkpoints, 2,000 bootstrap groups/components, 1,000 replicates;
- duplicate-key/record, nonfinite, test-split, unmatched-arm/group/support/bytes,
  prefix-chain, wall/target-monotonic and denominator failures are fail-closed;
- canonical machine report and Markdown, with input bytes hashed but identity/
  prefix/checkpoint hashes explicitly labeled reported-not-replayed.

The source audit (`source-audit.json`, `research/evaluation/t0083-source-audit.md`)
records why T0060/T0069/T0073 cannot be retrofitted: T0060 has 9,810 groups
(over the bootstrap cap) and no per-group NLL/EOS; T0069's adapter was not
executed and has no paired arms; T0073's delivered evidence lacks per-group
NLL/bytes for independent component bootstrap. T0082's specification was read
for alignment only; no outcome or Linux artifact was accessed.

## B. Independent numerical oracle

- Pooled content `BPB = sum(content NLL nats) / (ln2 * sum(covered UTF-8
  bytes))`; mean group BPB is only a diagnostic.
- EOS accuracy/NLL are separate.
- Paired delta is treatment minus control; relative reduction is
  `(control - treatment) / control`.
- Component-level paired bootstrap is deterministic, shared across milestones
  and arms, capped at 2,000 groups/components and 1,000 replicates; over-cap
  reports unavailable without subsampling.
- One/two seeds remain descriptive; three seeds report mean/SD/range without a
  population/significance claim.
- Time-to-quality crossings are interval-censored; unreached thresholds are
  right-censored; no interpolation is presented as observed.
- Exposure contrast reports exact common matched checkpoints
  (`delta24M - delta6M`) with `causal_claim = false`.
- Pareto/ranking comparisons require a complete compatible boundary; metric
  dependence, ranking reversal and instability are reported.
- Synthetic hand oracles cover constant effect, byte weighting, underpowered
  cells, source confounding, ranking reversal, unmatched support, missing
  milestone, censored target and malformed rows.

## C. Capability design

`tools/t0083_capability.py` deterministically generates **48 synthetic cases**
(24 dev, 24 held; six tasks × two languages × two cases) with:

- PL/EN retrieval, multi-hop association, distractor, counterfactual,
  context-distance and copy-versus-retrieval tasks;
- answer/foil/counterfactual pairs, unique stable IDs/content hashes and
  disjoint dev/held hashes;
- document reset/control, causal perturbation, chance/floor/ceiling and
  chance-adjusted diagnostics;
- `distance.tokens = null` with `frozen_tokenizer_at_execution`; no character
  proxy;
- normalized exact-match scoring with missing responses reported, not zero;
- max case size **2,129 bytes** (cap 4,096), 48 unique IDs and 48 unique hashes.

`research/evaluation/t0083-capability-contract.md` defines the future read-only
adapter identity and failure modes. `research/evaluation/t0083-preregistration.md`
prepares a conditional three-seed 30M–100M+ matched comparison with separate
iso-target/iso-cost views and unfilled margins; it authorizes nothing.

## D. Execution, resources and limitations

The 14:10Z local preflight passed (pressure level 1, stable pageouts/swapouts,
≥4.32 GB available). The stdlib-only working-tree precheck ran **38/38** tests
before the later post-check. At 14:25Z pressure became abnormal (level 2) and
pageouts changed, so local workers stopped; the final exact head was verified on
hosted CPU CI. No local torch/model/MPS/corpus, no T0082 outcome, and no T0073
interaction occurred.

Limitations:

- The demo report is synthetic and is not a model result.
- Historical T0060/T0069/T0073 artifacts are audited, not backfilled.
- Bootstrap intervals are fixed-seed conditional, not seed-level uncertainty.
- Capability probes are synthetic and do not establish natural-context
  generalization, contamination or a universal IQ.
- The preregistration margins are intentionally unfilled and must be fixed in a
  future reviewed amendment before outcomes.
- Local RSS was not separately instrumented; the local precheck was short and
  stdlib-only, and final verification is hosted CI.

No merge, default adoption or next task is performed.
