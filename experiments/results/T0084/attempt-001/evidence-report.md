# T0084 evidence audit — fixture-v2

- **Status:** `valid`
- **Schema:** `splot-t0084-audit-report-v2`
- **Raw input bytes:** 10389
- **Records:** 21
- **Raw bytes hashed exactly as parsed:** `True`
- **Attestations:** reported, not independently replayed

## Manifest
- Control/treatment: `I0` / `I1`
- Measurement boundary: `train+validation+checkpoint+cleanup`
- Precision: `fp32`
- Cost boundary: `full_wall`
- Group inventory: `frozen_inventory`
- Preregistered BPB threshold: 1.495000
- Preregistered margin: 0.010000

## Primary paired content BPB
| Seed | Checkpoint | Nominal | Actual | Control | Treatment | Delta | Relative |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | 6M | 6000000 | 6000007 | 1.500000 | 1.490000 | -0.010000 | 0.667% |
| 42 | 24M | 24000000 | 24000011 | 1.500000 | 1.490000 | -0.010000 | 0.667% |

## Fixed-seed paired bootstrap
| Seed | Available | Components | Replicates | Note |
|---:|---|---:|---:|---|
| 42 | True | 4 | 64 | Fixed-seed conditional interval over matched components; shared resample across milestones and arms. It is not seed-level variability or a population/significance claim. |

## Seed summary (descriptive)
| Checkpoint | Seeds | Mean relative | Sample SD | Range |
|---|---:|---:|---:|---:|
| 6M | 1 | 0.666667 | unavailable | 0.000000 |
| 24M | 1 | 0.666667 | unavailable | 0.000000 |

## Architecture-by-exposure contrast
`24M` delta − `6M` delta (not causal):
- seed 42: +0.000000 BPB

## Time to preregistered BPB threshold
Available: `True`; threshold 1.495000, margin 0.010000; crossings are interval-censored.
- seed 42 `I0`: right-censored at 242.00 s
- seed 42 `I1`: 6M in [0.00, 152.00] s

## Pareto/ranking sensitivity
- Ranking available: `True`
- Metric-dependent: `True`
- Ranking reversal: `False`
- Unstable across cells: `False`
- Ranking is descriptive and limited to this boundary.

## Decision
- Adoption: `False` (no reviewed adoption rule; descriptive evidence only)
- Threshold: `True`

## Limitations
- Input bytes were hashed exactly as parsed; source, tokenizer, checkpoint and prefix hashes are reported attestations and were not independently replayed against external artifacts.
- The paired bootstrap is a fixed-seed conditional interval over matched components; it is not seed-level or population uncertainty.
- One or two seeds are descriptive only; three seeds permit descriptive mean/SD/range, not a significance or equivalence claim.
- Architecture-by-exposure contrasts compare exact matched checkpoints only and are not causal historical cohort comparisons.
- No test split is accepted; test data must remain sealed.
- No model was run; all metrics are derived from supplied evidence.
- Group completeness is claimed only when an independently frozen inventory is supplied and matched exactly.
- Threshold crossing and adoption decisions are disabled when no preregistered BPB threshold is supplied.
