# T0098/001 — Mac mature-model research workbench and long-document corpus

**Task:** [T0098-mac-research-workbench.md](../../tasks/T0098-mac-research-workbench.md) · issue [#326](https://github.com/jtrefon/splot-lm/issues/326)
**Class:** DATA+IMP+EXP+VAL · **Host:** Apple M4, 16 GiB, macOS arm64 · **Date:** 2026-12-11
**Instruction commit:** `07fd2ccac032bf08204949f3e067676720e0d0ec`
**Tested implementation:** `38bdd87ff777166e5f8e8ef96c05d845cb405237`
**Branch:** `research/T0098-attempt-001`
**Launch gate:** reviewed spec merged; open-PR query empty; owner named T0098/001.

## Outcome

All four workstreams were delivered and independently tested:

- **A — corpus:** 112,220,797 provisional content tokens in 2,125 documents
  (99,995,232 EN / 12,225,565 PL), **111,143,929 genuine within-document
  positions beyond 512**, 1,336 documents ≥8K tokens, five lawful sources,
  immutable local corpus with a frozen registry, exact/near/family dedup,
  dev/corpus split, independent re-hash/recount and a T0097 packing adapter.
- **B — unified evaluation:** executable checkpoint/tokenizer/rights/plan
  admission, 34 frozen cells (NTP BPB, native-A2 BPB, PL/EN retrieval,
  multihop, counterfactual and copy probes, pass routing, packed/retained/full
  cache controls, exact MTP acceptance), resumable without double counting and
  with explicit mismatch rejection.
- **C — native MTP:** measured shallow draft+commit path as the largest role;
  an opt-in exact prefix-reuse verifier reduces generated shallow token
  forwards (96→88) with token-identical output; adversarial rejections, EOS,
  document reset, all GQA caches and GDN state were checked. Tiny-fixture
  wall-clock was neutral (1.0003×); no speed extrapolation is made.
- **D — interventions:** checkpoint-compatible Engram M0, pass-specific
  router, routed-expert W4A32 QAT and recurrent depth-4 adapters, each with
  unchanged-tensor identity, deterministic new-parameter initialization,
  warm-start versus exact-resume semantics, finite forward/backward, causal
  checks, checkpoint roundtrip, rejection of incompatible state and frozen
  preregistration templates.

**Real learned long-context evaluation is `not_run`.** No local trained
checkpoint with verified tokenizer/data-rights identity exists and no Linux
artifact was requested or transferred. Random-weight results establish
engineering and numerical correctness only; no learned quality claim is made.

## A — actual long-document corpus

Local-only root, outside the repository; raw and normalized text are not
published. Evidence contains aggregates, hashes and bounded window records.

| Source | Documents | Provisional tokens | Rights scope |
|---|---:|---:|---|
| Project Gutenberg EN/PL | 1,107 | 95,772,601 | research-only, US public-domain basis |
| Wolne Lektury PL | 385 | 12,225,565 | research-only, free-culture collection |
| Python 3.15 documentation | 498 | 3,761,883 | release-compatible, PSF-2.0 |
| The Rust Book | 106 | 297,831 | release-compatible, MIT/Apache-2.0 |
| Wikipedia EN featured articles | 29 | 162,917 | release-compatible share-alike, CC-BY-SA-4.0 |

- Total: **2,125 documents, 112,220,797 tokens, 539,915,107 UTF-8 bytes**.
- Language: EN 1,740 docs / 99,995,232 tokens; PL 385 / 12,225,565.
- Rights: 1,492 research-only docs / 107,998,166 tokens; 604
  release-compatible / 4,059,714; 29 share-alike / 162,917.
- Dev split is family-disjoint: 53 dev docs / 3,098,800 tokens; 2,072 corpus
  docs / 109,121,997 tokens.
- Dedup: exact 0, family 0, near 0 dropped at final assembly after source
  family grouping; independent verify found **0 exact/near cross-split
  duplicates**.
- Long-document coverage (positions at absolute index ≥512):
  **111,143,929**. Documents ≥1K: 1,898; ≥2K: 1,775; ≥4K: 1,576;
  ≥8K: 1,336. Total tokens inside ≥1K/2K/4K/8K documents:
  112,076,877 / 111,886,418 / 111,292,350 / 109,846,496.
- Length distribution (provisional tokens): EN p50 21,875, p90 154,841,
  max 842,716; PL p50 9,026, p90 89,715, max 523,066.
- 24 independent sample re-hashes/recounts matched the manifest, including
  simhash and per-document token counts.
- Packing adapter: 183 sampled windows at 512/1024/2048/4096/8192 all passed
  the T0097 independent label oracle. Full-corpus eligible full windows:
  218,124 / 108,512 / 53,758 / 26,412 / 12,777. A document longer than the
  T0097 8,192-token document cap is sampled by its capped prefix and flagged;
  the full text remains in the immutable corpus.
- Wikipedia PL was blocked by Wikimedia HTTP 429; recorded as blocked with
  Wolne Lektury as the Polish alternative. Wikipedia EN was partial (29 of 40
  requested; 11 fetch failures), not silently completed.
- Provenance, terms, license, attribution, catalog/raw hashes, acquisition
  status and disk envelope are in `corpus.json`; the source registry SHA is in
  the manifest.

The tokenizer is the declared **provisional `unicode-wordpiece-v1`**
(Unicode word or single punctuation). It is not the production tokenizer;
exact UTF-8 byte totals and a retokenization/packing adapter are provided
instead of a production-token claim.

## B — unified mature-checkpoint evaluation

The runner integrates T0084's candidate contract, T0096's pooled-BPB/guard
convention and T0097's probe/curve path rather than duplicating them.
Admission requires a versioned plan, checkpoint SHA, model digest, tokenizer
SHA and data-rights registry; sealed plans are rejected.

Fixture end-to-end run (random weights, correctness only):

- **34 cells**: 9 NTP BPB, 6 native-A2 BPB, 16 capability probes, 1 routing,
  1 retention/full-cache control, 1 exact MTP acceptance.
- NTP BPB 8.0714 over 13,536 target bytes; native A2 BPB 8.0600 over 7,266
  target bytes, reported separately.
- Capability: PL/EN × retrieval/multihop/counterfactual/copy × short/long, 16
  probes, all candidate/label/distance/leakage oracles passed. Fixture
  accuracy is 0/16 and is **not** a learned result.
- Routing: both logical passes observed, 4,736 expert assignments, balance
  loss 1.0058; per-pass expert loads retained.
- Retention controls: packed full cache and retention-without-eviction both
  matched native argmax exactly; max logit delta 2.91e-3 (bf16 KV), cache
  49,152 / 51,648 bytes.
- MTP acceptance: 4/4 accepted, 0 rejected, token-identical to the greedy
  reference.
- Resume: a second invocation reused all 34 cells with `doubly_counted=0` and
  an unchanged deterministic cell SHA.
- Mismatch tests reject changed tokenizer SHA, changed checkpoint SHA and a
  sealed plan; a missing trained manifest yields `blocked` /
  `real_learned_evaluation=not_run`.

## C — native MTP exact verifier and cost

Profile of the actual stochastic D1 decoder on the tiny native-A2 SPLOT
fixture (CPU, 7 phase runs, median):

- Shallow role 50.3% of decoder time; target role 49.1%. The largest single
  phase was `shallow/shallow_committed_replay` at 22.9%, statistically close
  to target verification at 22.7%.
- Opt-in improvement: retain the immutable shallow prefixes generated during
  drafting and commit by pointer, advancing only the correction/bonus suffix.
  No arithmetic, acceptance rule, sampling or RNG draw changed.
- Exactness: improved vs baseline tokens and counts equal in identical,
  adversarial-rejection and EOS cases; target caches bitwise equal; improved
  shallow state equals an independent token-wise replay within 1e-6 (observed
  ≤2.98e-8); rejected suffixes are never committed.
- Efficiency: 96→88 shallow forwarded tokens on the identical case; shallow
  model calls did not increase. Wall-clock 1.0003× on the random tiny fixture,
  so this is **not** a speed claim. No learned acceptance or throughput
  extrapolation.
- Greedy oracle matches the independent D0, anchored-D2 and separate-D2 paths
  token-for-token. Document reset max delta 7.45e-8. GDN state and all GQA
  caches are compared through the exactness cases.
- Device decoders (paired, uncontended): D0 0.0635 s, anchored D2 0.0663 s,
  separate D2 0.0853 s for the same 64-token prefill and 24-token continuation.
- Feasible-shape check: 192-token prefill / 12-token continuation is exact under
  the same cases, accepted-length history `{2: 4}`, document boundary passed,
  298,975,232 B peak RSS, wall-clock 1.0038× (neutral).

## D — checkpoint-compatible interventions

Common base: actual 35,096-parameter SPLOTLM fixture, native A2, model digest
`1ef1e8dc…`, checkpoint `splot-t0092-checkpoint-v1` (483,015 bytes).

| Candidate | New params | Resume semantics | Key checks |
|---|---:|---|---|
| Engram M0 | 2,593 | warm start; fresh memory optimizer state; table fixed | unchanged tensors identical; W_mem/W_gate finite non-zero grads; causal; roundtrip |
| Pass-specific router | 512 | warm start; cloned pass routers need fresh state | clones equal first pass; 256 pass-2 route changes after perturbation; causal; roundtrip |
| Routed-expert QAT | 0 | exact state-dict resume | 96 tensors, 56,663 packed bytes, max fake-quant error 5.47e-3; schedule switches at update 90; masters restored; state keys unchanged |
| Recurrent depth 4 | 0 | topology-change warm start | loops-2 logits bitwise equal to base; loops-4 finite; fixed-topology control; causal; roundtrip |

Rejection checks passed for an incompatible Engram width, QAT on a dense model
without routed experts, and unsupported recurrent loops=5. Frozen
preregistration templates (SHA-256 `df0495f7…`) cover capacity-matched Engram,
unchanged-S versus router, PTQ versus QAT, and fixed-topology recurrent
controls, with seeds 101/102/103 and no post-hoc retuning. No adapter claims
that retrofitting equals from-scratch training; no defaults changed.

## Resource safety

CPU only; MPS was available but not required. The integrated evidence study
measured **901,136,384 B peak RSS** with **4,186,144,768 B available before**;
available-minus-peak **3,285,008,384 B (3.06 GiB)** exceeded the 2.5 GiB
reserve. Memory status level 48→47, swap used unchanged at 982,515,712 B,
disk free 72.6 GB. The earlier 2,048-token BPB document prefix was reduced
from 4,096 to 2,080 tokens to lower peak RSS from 1.36 GB to 0.90 GB while
preserving absolute positions and exact denominators. No MPS/CUDA allocation,
memory stress test, package/system change, unrelated process termination or
global setting change occurred. No Linux access or transfer.

## Preservation

Only task-owned `tools/t0098*`, `tests/test_t0098*`, evidence and documentation
changed. No `src/`, `configs/`, training path, default model path, cache ABI,
previous T0093/T0094/T0096/T0097 evidence, tokenizer or Linux pinned source
change. The local corpus is outside the repository and was not committed.

## Deviations

None. Wikipedia PL and part of Wikipedia EN were blocked by source rate limits
and are reported as blocked/partial with alternatives; they were not silently
replaced or counted as complete. The 8192 packing path uses a capped sample
prefix and explicitly flags it; the full corpus text is retained.

## Limitations

- Corpus token counts are provisional, not production-tokenizer counts.
- Most corpus documents are research-only; release-compatible subsets are
  reported separately. Gutenberg's US public-domain basis is not a per-item
  non-US legal opinion.
- All model results use random weights and authored probes. They establish
  numerical/plumbing correctness only.
- Real learned evaluation is `not_run`; no checkpoint was admitted.
- MTP timings are tiny-fixture engineering measurements; wall-clock was
  neutral, and no speed or learned-acceptance extrapolation is made.
- The corpus packing adapter caps one T0097 document at 8,192 tokens; future
  training must implement sliding document chunks or retokenize explicitly.
- No real-corpus training, default architecture adoption or 1M extrapolation.

## Verification

- Focused tests: **16/16** passed (5 corpus, 4 evaluation, 3 MTP,
  4 interventions).
- Exact-source CPU/REP gate at `38bdd87` from a clean tree: **exit 0**,
  **152 CPU scripts / 126 REP reports**, no unexpected skips.
- Evidence-head gate and hosted CI are recorded after evidence assembly in
  `regression.json`, `full-cpu-ci-source.txt` and
  `full-cpu-ci-evidence.txt`.
- Hosted CPU/REP CI run `48787123207` at `0c7ed89`: **success**.
- REP validator: **`STRUCTURALLY VALID: passed (not scientific acceptance)`**.

## Proposed next action

No merge, adoption or automatic next task. Maintainer review of the
consolidated PR. A future reviewed task should admit a known mature local
checkpoint with verified tokenizer/rights identity, retokenize the local
corpus with the approved tokenizer, and run the frozen matched evaluation and
intervention preregistrations. No learned verdict follows from this package.
