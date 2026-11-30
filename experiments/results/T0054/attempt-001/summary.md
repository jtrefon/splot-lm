# T0054 attempt-001 — GDN cost attribution and portable corpus bridge

**Task:** T0054 IMP+VAL, attempt 001; issue #177; merged C0010.
**Instruction commit:** `4a7a7ac8f49ee1cd87c2c394d9a657b961e949de`.
**Tested/source commit:** `4bb6ad93367e18dc2ee90b928b1f86f350344981`.
**Branch:** `research/T0054-gdn-corpus-bridge-attempt-001`.
**Device:** Linux RTX 4090, FP32, B8/T512, seed 42.
**Outcome:** **failed performance gate / negative-partial.** The exact GDN
candidate passes every correctness/resume gate and preserves BPB/NLL exactly,
but the matched update-time reduction is **1.53%**, below the predeclared 20%
gate. No gate relaxation, retry, adoption or merge.

## Checks
| Check | Status | Evidence |
|---|---|---|
| environment | passed | environment.json, execution.log |
| stream_schema | passed | stream-schema.json, bridge-vocab.json, source-diff.patch |
| integrity_resume | passed | integrity-resume.json, bridge-resume.json, resume-check.json |
| corpus | passed | corpus.json, bridge-parity-t0050.json |
| backend_qualification | passed | backend-qualification.json, preflight-cpu.json, preflight-cuda.json |
| gdn_profile | passed | gdn-profile.json, profile-reference.json, profile-candidate.json |
| candidate | passed | candidate.json, preflight-*.json, gdn-block-scan.json |
| matched_learning | failed | matched-learning.json, run-S-*.json, paired-analysis.json |
| handover | passed | summary.md, execution.log, cpu-tests.txt |

## Portable bridge v4
- Format `splot-pretraining-stream-v4`; stable special IDs and byte table;
  **V8192/V16384/V32768** uint16 support, synthetic fixtures at all three.
- Strict item-level registry pins: immutable revision, licence/version/URL/
  evidence hash, attribution, record/item hash, item URL prefix, derivation,
  parent/family keys and retrieval time. Unknown/missing fields fail closed.
- Explicit domain/language per document; independent external SQLite sort;
  disk-backed exact, normalized, near-duplicate and family indices; transitive
  family components may not cross train/validation/test; page cache bounded to
  8 pages/8 MiB.
- Test split is written under a sealed handle with counts/hash only; training
  readers do not expose test blocks or targets.
- Synthetic tests: **11/11 passed** (metadata, duplicates, family crossing,
  corruption, seal tamper, cache, variable vocab).
- Historical T0050 V16k: **5,028 admitted documents** matched v2
  token-for-token and content-for-content; **3 normalized-duplicate TLDR
  documents** (two train, one validation) were rejected by the new cross-split
  rule and are listed explicitly. Admitted counts: train
  **5,194,139** content
  tokens, validation **477,378**,
  test **44,589** sealed.
- Train-only bytes: PL **4,933,698**, EN
  **2,665,186**, code **3,778,028**.
  PL/(PL+EN) = **64.93% bytes**; PL token
  share **35.39%**.
- Only three of twelve domains; T0050 source/group holdout only. No T0051
  transfer or private path dependence; not production admission.

## GDN attribution
Reference B8/T512, 11 complete updates per arm:
- Mean step **0.4892 s**; forward GDN
  **0.906297 s**, attention
  **0.257958 s**, MoE
  **0.119039 s**, other
  **0.132359 s** over 8 measured
  updates.
- Backward GDN **1.805439 s**,
  attention **0.203158 s**,
  MoE **0.146634 s**, other
  **0.159502 s**.
- GDN is **64.0%** of
  forward and **78.0%**
  of backward time. Kernel counts/sync/buckets: 77,576 kernels, 182 syncs
  (profiler observations).
- Larger 128/256/512-token blocks cut delta time by 1.9–4.4× but changed
  Muon step relative L2 to **2.70e-4/2.59e-4/2.65e-4 > 1e-5**; rejected.

## Exact candidate
- Opt-in `SPLOT_GDN_EXACT_OPT=1`, default off: remove the redundant identity
  matrix in the unitriangular solve; no precision, architecture, route,
  default or grouped-dispatch change.
- CPU B2 and CUDA B8 preflights: routes, logits, gradients and optimizer steps
  **bitwise exact** (0.0); mixed-document batch and 19-token tail included;
  inactive experts preserved.
- CUDA 4-step resume: model, optimizer, order and cumulative labels equal.
- A first variant that also reused `exp(cumulative)` changed backward
  accumulation order (grad 6.18e-7, Muon step 2.45e-4) and was rejected before
  the final exact candidate; preserved in evidence.

## Matched learning
- 256 fresh updates each, **931,136 labels**, identical
  order `6e98d47af26bab8d…`, full validation before/after,
  checkpoint interval 64.
- Reference/candidate BPB **2.218360806**;
  NLL **2.703647455**; ΔBPB **0.0**
  (gate ≤0.01 passed).
- Step sums **137.673/135.562 s**;
  speedup **1.53%** (gate ≥20% failed).
- Peak reserved **4,972,347,392 B** each; analytical
  selected top-2 index MACs **31,587,222,647,808**, 2209
  segments, index equality true. Not measured FLOPs.
- Per-domain BPB is in matched-learning.json.

## Limits and first failures
- One seed, one provisional three-domain corpus, no test metric, no
  10M/100M/500M training, no production tokenizer or architecture adoption.
- Historical T0050 v2 has three normalized duplicates; the bridge rejects
  them and v4 block counts consequently differ from v2. No silent drop.
- The exact candidate is only a small materialization win; the faster block
  variants fail the explicit optimizer-step gate. No retry or gate change.
- Raw text, tokenizer table, weights, activations and checkpoints remain
  private/local-only. No merge, closure or automatic next task.

## Proposed next action
Review the negative speed result. Keep the default chunk64 path. Do not adopt
the exact materialization change as a performance win; a future candidate needs
a larger exact speedup while preserving the 1e-5 optimizer-step gate. T0053/
T0054 evidence remains available for the next corpus/GDN decision.
