# T0058 attempt-001 — replication and expert-specialization diagnostics

**Task:** T0058 IMP+VAL, attempt 001; issue #187; merged C0012.
**Instruction commit:** `d0ea03db5e30863d759f44463378db501fa58da1`.
**Tested/source commit:** `3bd5e5f55fa9e34c0ac7fd0ec46a592b06287093`.
**Branch:** `research/T0058-replication-specialization-attempt-001`.
**Outcome:** **blocked at the conditional replication gate; checkpoint diagnostics completed.**
The rights-eligible T0056 subset has **9,776,767 BPE16k train tokens**, below
10,000,000. Seeds 43/44 were not launched and no data were substituted or
repeated. Saved-checkpoint routing, checkpoint curves and matched-load expert
ablations are reported descriptively on a 7-domain eligible panel.

## Checks
| Check | Status | Evidence |
|---|---|---|
| environment | passed | environment.json, execution.log |
| corpus | blocked | corpus.json, rights-gate.json |
| integrity_resume | passed | verification.json, resume-diagnostic.json |
| routing_instrumentation | passed | routing-instrumentation.json, panel.json |
| checkpoint_probes | passed | checkpoint-probes.json |
| causal_ablation | passed | causal-ablation.json |
| matched_learning | blocked | matched-learning.json, rights-gate.json |
| cost | blocked | cost.json |
| handover | passed | summary.md, execution.log, cpu-tests.txt |

## T0056 verification and resume
- Stream manifest `4684b185…`, tokenizer `f2eddff6…`, all eight seed42
  SPLOT/dense checkpoints, order/history logs matched T0056 evidence.
- Original checkpoints were copied, never mutated.
- 1M checkpoint identity, prefix history/order and RNG state verified.
- Two fresh-load replays of the next update produced **exact model and optimizer
  equality**. The first attempt reused optimizer tensors in place and was
  discarded; the fresh-load path is the valid resume diagnostic.

## Rights gate and panel
- T0056 retained 11,237 documents; independently verified eligible subset
  10,977 documents.
- Excluded 260 documents: 252 Wolne Lektury, 5 USGS, 3 NASA, because their
  evidence-page bytes are not independently verified. No substitution.
- Eligible train: 37,925,344 B / **9,776,767 BPE16k tokens** < 10,000,000.
- **Strict seed43/44 replication blocked.** Cost-matched dense extension also
  blocked for lack of an eligible unique 10M corpus.
- Eligible diagnostic panel: **160 blocks, 7 domains, 101 groups, 7 sources**.
  The ≥8-domain requirement is **not met** (general/history/literature/
  geography/engineering unavailable or excluded).

## Checkpoint panel curves
| Checkpoint | Panel content BPB |
|---|---:|
| initial | 4.269526 |
| 1M | 2.688366 |
| 5M | 2.191596 |
| 10M | 1.879362 |
| final | 1.879701 |

## Routing instrumentation
- Actual content-target mask; segment-level domain/language/source/group;
  assignment invariant **2×N**; global dead vs cell absences; entropy, margin,
  effective load, top-2 coactivation and per-pool/pass temporal overlap.
- 824 aggregate rows on the final checkpoint over 7 pool/pass × segment cells.
- Known-route synthetic fixtures: 2/2 passed.
- No per-token routes, text or tensors published.

## Matched-load expert ablation
- Three deterministic expert-ID permutations matched load, position, pool/pass;
  shared expert unchanged; normalized top-2 weights preserved; no parameter updates.
- Mean panel ΔBPB vs baseline:
  - initial **0.001612**
  - 1M **0.012319**
  - 5M **0.095984**
  - 10M **0.172652**
  - final **0.171729**
- Positive deltas grow with training, but the panel is only 7 domains and
  source/domain/language confounded. This is **not** a causal semantic-
  specialization claim.

## Limits
- Strict replication blocked; no seed43/44 or cost-matched dense extension.
- 260 rights-unresolved documents excluded from new-learning eligibility.
- Panel <8 domains; 160 blocks; unbalanced cells; no claim of representativeness.
- Only saved-checkpoint diagnostics; no new training, test metric, 100M,
  architecture/default change, production tokenizer freeze or merge.
- Raw T0056 text/tokenizer/checkpoints remain private.

## Proposed next action
Resolve archived evidence-page bytes and expand a rights-eligible corpus to at
least 10M unique train tokens and ≥8 shared domains before authorizing seeds
43/44. The saved-checkpoint diagnostic is available for review now.
