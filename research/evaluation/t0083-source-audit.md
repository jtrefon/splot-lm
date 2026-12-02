# T0083 source audit — historical evaluation evidence and interchange gaps

Date: 2026-12-02. Task: T0083 / #251. D0047. This audit reads only evidence
already merged on the Mac/coordination lane and the T0082 specification. It did
**not** access T0082 outcomes, the Linux worker, its data, or its runner.

## Purpose

The T0083 auditor is a new, bounded, standard-library interchange for paired
scale-aware evidence. Historical T0060/T0069/T0073 artifacts are audited here
for fields that can and cannot be mapped without fabrication. The auditor does
not retroactively require unavailable historical data, and it does not
recompute the historical published aggregates as if they were new
measurements.

## T0060 — 9M matched learning, three seeds

Evidence read: `experiments/results/T0060/attempt-001/summary.md`,
`group-bpb.json`, `matched-learning.json`, `cost.json`.

Available:

- Three seeds (42/43/44), matched SPLOT/dense arms, 9M unique content targets
  per arm, paired order hashes, aggregate full-validation content BPB.
- Per-group rows with `arm`, `seed`, `group`, `blocks`, `content_bpb`,
  `content_bytes`, and `content_labels`.
- Aggregate per-domain/language/source BPB and a reported group-cluster 95% CI.
- Reconstructed full wall from measured components; the original end-to-end
  wall was not instrumented.

Gaps for the T0083 interchange:

- No per-group NLL in nats; only BPB and bytes. NLL could be algebraically
  reconstructed, but that is not raw NLL evidence.
- No separate EOS count/correct/NLL per group.
- No single standardized matched component/support ledger in the T0083 schema.
- `group-bpb.json` reports 9,810 rows/groups, above the T0083 bootstrap cap of
  2,000 groups. The existing T0060 group-cluster CI is retained as historical
  evidence, not silently re-run under the new cap.

Disposition: cite the historical aggregate, do not fabricate missing NLL/EOS,
do not claim a T0083 bootstrap result for T0060.

## T0069 — strict offset accounting and panel adapter

Evidence read: `experiments/results/T0069/attempt-001/result.json`,
`panel_adapter_plan.json`, `byte_accounting.json`, and the T0069 disposition.

Available:

- Nine hosted CPU tests, strict source/intermediate/target validity, content
  bytes, EOS/invalid aggregates, negative-NLL rejection, and per-offset/depth
  accounting.
- A planned panel adapter accepting `block`, `nll_1`, `nll_2`, and optional
  correctness rows.

Gaps:

- The panel adapter is `implemented_not_executed`; no actual checkpoint
  evaluation or throughput was run.
- No paired treatment/control learning arms.
- No complete per-group NLL/bytes/EOS bundle in the T0083 interchange.
- JSON object keys need integer normalization at the adapter boundary; this is
  a documented integration detail, not silently assumed.

Disposition: T0069 supplies useful metric semantics (content bytes, EOS
separation) but not a paired scale comparison. It is not retrofitted.

## T0073 — matched recurrent reinjection, six arms

Evidence read: `experiments/results/T0073/attempt-001/summary.md` and the T0073
disposition.

Available:

- Six fresh matched A2 arms, three seeds, 6.006–6.010M unique content targets
  per arm, 36,047,968 target presentations.
- Full-validation content BPB per arm, paired relative reductions, full wall
  ratio, panel diagnostics, exact 2+2 resume, checkpoint hashes.
- Explicit negative result: mean relative reduction −0.556%, 0/3 seeds improved.

Gaps:

- Delivered evidence is aggregate/checkpoint-level; the disposition records that
  the requested per-group bootstrap uncertainty was not independently present.
  The T0083 component bootstrap therefore cannot be replayed from T0073 alone.
- The routing-depth overlap field counts any intersection, not mean top-k
  overlap; it must not be interpreted as a mean overlap.
- Full wall is not a single uniform external process-wall measurement.
- One 6M budget and one architecture family; no scale contrast.

Disposition: preserve the negative result and its caveats. Do not manufacture
per-group rows or a new significance claim.

## T0082 specification

The T0082 task specification was read for alignment only. It requires a
qualified corpus, 6M/12M/24M checkpoints, three seeds, full validation, group
bootstrap, and actual wall/cost reporting. No T0082 outcome, Linux worker state,
or data artifact was accessed. T0083 does not change the T0082 spec, runner,
data, or gates.

## Interchange mapping

| T0083 field | T0060 | T0069 | T0073 |
|---|---|---|---|
| per-group content NLL nats | absent (BPB/bytes only) | planned `nll_1/2` | not delivered per group |
| covered UTF-8 bytes | present | present in aggregates | aggregate |
| EOS separate | absent | present in aggregates | not delivered per group |
| group/component IDs | group string includes component | block-level planned | aggregate |
| matched treatment identity | SPLOT/dense | not applicable | I0/I1 |
| actual full wall | reconstructed | not run | reported, not uniform external |
| bootstrap units ≤2,000 | 9,810 rows | not applicable | not delivered per group |

## Verification distinction

For a new T0083 bundle the auditor hashes the actual input bytes and validates
the internal manifest/prefix/checkpoint hash formats and chain. Source,
tokenizer, checkpoint and corpus hashes remain **reported attestations**; they
are not replayed against external artifacts. Historical aggregates above are
reported evidence, not new measurements.

## Limitations

- No historical artifact is modified, backfilled, or treated as a new run.
- T0060's 9,810 groups exceed the T0083 bootstrap cap; the historical cluster CI
  remains separate.
- T0069 is an unexecuted adapter, not a scale comparison.
- T0073's negative result is preserved; missing per-group uncertainty is not
  reconstructed.
- No T0082 outcome or Linux artifact was read.
