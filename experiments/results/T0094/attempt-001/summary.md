# T0094 attempt-001 — utility-adaptive context retention (UACR)

Task: #315 / T0094/001, RES+IMP+EXP+VAL, Mac CPU-first with conditional MPS.
Instruction commit: `d63f139351736769dcb69eb3f3a06422e8080831`
(`experiments/tasks/T0094-utility-adaptive-context-retention.md`).
Tested implementation: `f06ca6d79bc4a9ff7f1d6165c18324a73231aa80`.
Branch: `research/T0094-attempt-001`.
Evidence directory: `experiments/results/T0094/attempt-001/`.
Source pin manifest SHA-256:
`7b02803dcd635e064eebf3978d3f5061b47b801eaa021afdbbbf5a44d9ba4ef3`.

## Outcome

**The synthetic planted-retrieval hypothesis is partially supported; the
predeclared engineering go/no-go is not met.**

- The best candidate is `uacr_token`: content salience (page maximum K/V norm)
  plus recent-key similarity, with token-level survivor compaction. On the
  unseen 43/44/46 holdout at **50% physical KV** it passes every synthetic
  quality gate: 1.000 planted recall, mean future-missed-mass 0.0047,
  p95 0.024, worst 0.058, mean output nRMSE 0.005.
- At **25% physical KV** it keeps 0.996 planted recall, mean FMM 0.012 and
  p95 0.040, but the **worst FMM is 0.511** on one lane of the
  cross-topic-composition fixture (seed 44, 1K). One of two required plant
  pages was evicted. The gate therefore fails; it is not relaxed.
- The page-only arm `uacr` fails at 50% on the topic-switch fixture
  (seed 43, 1K): all three lanes lose the old rare key. Token compaction
  fixes that case but not the 25% cross-topic case.
- **The actual random-weight Nano R2 short cells fail the fidelity gate
  decisively** at 50% and 25% budgets (full-logit nRMSE 0.34–1.11, sampled head
  cosine min 0.45 to −0.99). Zero-eviction retention is bitwise identical to
  the exact T0093 runner, so the failure is caused by evicting a dense random
  context, not by a cache or attention implementation defect.
- **No MPS run was admitted.** The independent supervisor refused a 128-token
  MPS cell before launch: available memory was 4.079 GB against the unchanged
  1.5 GB measured-envelope + 2.5 GiB reserve requirement (4.295 GB). The
  envelope was not lowered to force a launch.

This is a diagnostic, not an adoption. No default model, cache ABI, training
path, corpus, tokenizer or Linux task changed. T0093 and T0090/T0091 are
untouched (see `preservation.json`).

## Prior art

Six primary papers were read at abstract plus full-text section level and
registered in `prior-art.json`: H2O (arXiv:2306.14048v3), Quest
(arXiv:2406.10774v2), DMS/NeurIPS 2025 (arXiv:2506.05345v2), KVP
(arXiv:2602.10238v2), QEvict (arXiv:2608.05326v1) and FAS-KV
(arXiv:2611.40486v1, EACL 2027). The register distinguishes query-time page
selection (Quest), permanent eviction (H2O, KVP, FAS-KV), graded precision
(QEvict), learned policy (DMS, KVP) and consolidation. No novelty claim is
made.

## Stage A — causal utility scoring

Fixture generator: `tools/t0094_traces.py`. Seven adversarial families
(delayed rare key, topic switch A→B→A, repeated distractors, near duplicates,
sink/recency, multiple documents, late cross-topic composition), three
qualified-layout lanes (P/0/0 K INT8/V BF16; C/1/0 and Q/2/0 K/V INT8), FP16
scale group 64. Probes are **future chunk-boundary queries**: the policy decides
at token `p-1`, the probe query is at `p`, and the future query is never an
online feature. Labels come from a separate unbounded exact reference.

Preregistration is frozen in `preregistration.json`. Development calibration
used seed 42 only (1K and 4K, 50% and 25% budgets; 72 preregistered coefficient
combinations). The selected configuration is
`(value=0, uncertainty=0, recent=0.5, recurrence=0, salience=1.0,
half-life=512)`. It is a content-salience + recency policy: past attention
mass, value-impact and recurrence did not improve the dev objective once
salience was present. Holdout seeds 43/44/46 were then run once.

Holdout summary (1,124 groups, all `utility-matrix.json`; candidate and
baselines at the same measured byte caps):

| budget | policy | planted recall | mean FMM | p95 FMM | worst FMM | mean output nRMSE |
|---|---:|---:|---:|---:|---:|---:|
| 50% | sliding | 0.320 | 0.679 | 1.000 | 1.000 | 0.619 |
| 50% | random | 0.496 | 0.505 | 1.000 | 1.000 | 0.438 |
| 50% | H2O-like | 0.786 | 0.218 | 1.000 | 1.000 | 0.153 |
| 50% | Quest-derived evict | 0.929 | 0.073 | 0.509 | 0.531 | 0.141 |
| 50% | UACR page | 0.960 | 0.044 | 0.057 | 0.998 | 0.043 |
| 50% | **UACR token** | **1.000** | **0.0047** | **0.024** | **0.058** | **0.005** |
| 25% | sliding | 0.214 | 0.784 | 1.000 | 1.000 | 0.676 |
| 25% | random | 0.302 | 0.700 | 1.000 | 1.000 | 0.612 |
| 25% | H2O-like | 0.643 | 0.362 | 1.000 | 1.000 | 0.326 |
| 25% | Quest-derived evict | 0.429 | 0.576 | 1.000 | 1.000 | 0.524 |
| 25% | UACR page | 0.964 | 0.043 | 0.490 | 0.515 | 0.078 |
| 25% | **UACR token** | 0.996 | 0.012 | 0.040 | **0.511** | 0.016 |

The cross-document check passes: worst wrong-document attention mass is 0.0 on
all multi-document groups. All main arms are inside their byte caps and
admissible (`full-budget-parity.json`).

Failure analysis: the 25% worst case is one lane of
`cross_topic_composition`, seed 44, 1K. The frozen recency coefficient keeps a
newer page; one of the two old plant pages is lost. A post-hoc sensitivity with
recent=0 passes that lane, but it was **not** used: the coefficients were
frozen before holdout and are not retuned. The 50% page-arm failure is the
topic-switch seed 43 case, where the page containing the old rare key is
evicted before the future query; token compaction fixes it.

Page-granularity sensitivity (seed 43, 1K, 50%): UACR passes delayed-rare-key
and topic-switch at page 64 and 128; at page 256 and 1024 the topic plant is
lost. Sliding fails the topic plant at every page size and passes delayed only
at page 64. This supports the small-page choice but also shows the candidate
depends on page granularity.

Quest resident (full 100% storage, matched attended-key count) achieves 1.000
recall and 0.001–0.0025 FMM on four 1K cells. It is not a memory-saving arm; it
demonstrates the advantage of query-aware selection when storage is not
reduced.

## Stage B — representation and physical retention

`src/splot/retention.py` is an isolated opt-in cache. It stores absolute token
positions and documents separately from page slots, never renumbers RoPE,
keeps strict causal/document masks, and preserves the six logical GQA caches
and GDN recurrence. Zero eviction is **bitwise identical** to the exact T0093
`tiled_gqa_attention` output (tested at 700 tokens and in all seven actual-model
cells). Snapshots pin pages; eviction becomes irreversible only after release
and reclaim. Append after holes, truncate, deterministic ties, all-masked rows,
document isolation and bounded per-page summaries are tested.

Physical bytes counted include codes, scales, positions, documents, live masks,
mean-key/bounds/salience summaries, tombstones and page slack. Token compaction
reallocates a smaller page and measures the copy. INT4 demotion re-encodes
stored values into half-width codes; BF16 V is guarded and requires the
explicit demotion arm.

Precision-demotion diagnostic at the 50% cap on delayed/cross-topic 1K: all
tokens remain resident, no eviction, FMM 0.0; 48–52 pages are demoted per arm.
Resident bytes at probes are within the cap, but eight early decisions are
marked inadmissible because protected exact tokens alone exceed the cap before
enough candidates exist to demote. This is recorded, not substituted.

Cost (CPU, two threads; no speed claim): mean selection time per decision is
6.4 ms (sliding), 6.5 ms (H2O-like), 9.3 ms (UACR page) and 13.8 ms (UACR
token); mean prefill wall is 0.22–0.24 s over the 1K/4K groups. Effective
attended keys and resident/cap bytes are in `cost-accounting.json`.

## Stage C — actual SPLOT Nano R2

The actual random-weight Nano R2 (config `splot-nano-v16384-fp32-chunk64`,
FP32, qualified `int8_v64_p00p01v` policy) was run on CPU with the exact T0093
runner and the retention runner on identical weights, token IDs, chunk
partition and capture rows. Seven cells are in `model-probe-summary.json` and
the raw `model-probe-*.json` files.

| length | budget | logit nRMSE | logit cosine | attention worst | sampled head cosine min | retained tokens / cap |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 50% | 0.342 | 0.941 | 0.161 | 0.451 | 728 / 246,784 B |
| 512 | 50% | 0.850 | 0.639 | 0.742 | −0.654 | 1,476 / 493,568 B |
| 512 (seed46 mixed) | 50% | 0.871 | 0.617 | 0.589 | −0.525 | 1,475 / 493,568 B |
| 512 | 75% | 0.320 | 0.949 | 0.131 | 0.765 | 2,230 / 740,352 B |
| 1024 | 50% | 1.099 | 0.395 | 0.927 | −0.920 | 2,977 / 987,136 B |
| 1024 | 75% | 0.615 | 0.811 | 0.445 | −0.918 | 4,488 / 1,480,704 B |
| 1024 | 25% | 1.109 | 0.381 | 1.545 | −0.993 | 1,470 / 493,568 B |

Zero-eviction parity is bitwise at every length, and the captured attention
and GDN states are identical (worst captured attention nRMSE 0.0). The
candidate failure is therefore selection-induced. The predeclared actual-model
gate (logit nRMSE ≤0.10, sampled head cosine ≥0.99 at 50%) **fails**. Random
weights have dense, unstructured attention; evicting half of that context
cannot preserve outputs. This is engineering evidence, not learned language
capability.

The 128-token MPS admission probe was refused before worker launch:
`available_min_bytes` 4.079 GB vs the 4.295 GB required by the unchanged 1.5 GB
envelope plus 2.5 GiB reserve. No swap, offload, cap relaxation or unrelated
process termination was used. See `mps-admission.json`.

## Verification

- Focused retention tests: 12/12 (`tools/test_t0094_retention.py`).
- Focused policy/trace tests: 10/10 (`tools/test_t0094_policy.py`).
- Independent retained-set FP64 oracle: 144 cases, worst nRMSE
  **5.54e-7**, min cosine 0.99999999999988; full-cache FP64 worst 5.41e-7
  (`retained-oracle.json`). It reconstructs stored codes/scales and never calls
  the runtime attention.
- Clean CPU/REP gate: exit 0, **138 scripts / 122 REP reports**
  (`full-cpu-ci.txt`).
- REP validator: see `result.json`; the attempt is structurally valid and
  records the failed utility gate rather than claiming a pass.

## First failure and reproduction

The first candidate failure was the 25% cross-topic holdout case:
`tools/t0094_worker.py --family cross_topic_composition --length 1024 --seed 44
--policies uacr_token --budgets 0.25` with the frozen coefficients. It records
0.833 planted recall and 0.511 worst FMM on one lane. Reproduction is exactly
that command plus the coefficient arguments in `dev-calibration.json`. The
first actual-model gate failure is the 512-token 50% cell above; it is
reproduced by `tools/t0094_model_probe.py --length 512 --budget 0.5`.

## Deviations

- One internal holdout rerun was made after fixing retained-byte accounting in
  the token-survivor path; the corrected matrix supersedes it. No fixture,
  coefficient, budget or gate was changed. The dev calibration used the page
  arm, which the accounting fix does not affect.
- The 1K/25% cross-topic page fixture is not satisfiable at page granularity
  for two plant pages; the token arm is the explicit compaction diagnostic.
  The page-arm result is preserved.
- MPS was not run because admission was refused; CPU actual-model cells are the
  actual execution evidence.

## Limitations

- All synthetic traces are adversarial fixtures with planted relevance, not
  natural language. They test policy behaviour, not language ability.
- The actual model is random-initialized; no learned checkpoint or tokenizer
  was admitted. `learned_context` is `not_run`.
- The frozen holdout has one worst-case FMM failure at 25% and a page-arm
  failure at 50%. No post-hoc coefficient change is claimed as a result.
- Precision demotion was measured only on synthetic traces; it was not run on
  the actual model.
- Quest resident uses full storage; it is a matched-compute reference, not a
  memory-budget competitor.
- Cost is CPU wall time on a shared host; no speed or production claim.
- No novelty, lossless-compression or semantic-memory claim is made.

## Proposed next action

Do not adopt. If the line is continued, the next reviewed task should
preregister a **new** coefficient set (including recent=0 vs 0.5 as a
factorial), evaluate a trained admitted checkpoint rather than random weights,
and test token-level survivor selection as the primary arm with page-granular
selection as a control. Any further MPS work requires a quieter host with the
measured envelope plus reserve; the 6,144 MB guard, 5,800 MB supervisor cap,
2.5 GiB reserve and all gates remain unchanged. No automatic next task.
