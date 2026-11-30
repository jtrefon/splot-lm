# T0052 attempt-001 — stream hardening and CUDA sparse execution

**Task:** T0052 IMP+VAL, attempt 001; issue #172; merged C0009.
**Instruction commit:** `22dbfe5b47d72a9f8ef46559c935236fc8aba3ab`.
**Tested/source commit:** `2b470a3a036d2e8dc665b20aa6d719cc7856260b`.
**Branch:** `research/T0052-stream-sparse-cuda-attempt-001`.
**Device:** Linux RTX 4090, FP32, B8/T512, seed 42.
**Outcome:** **failed performance gate / negative-partial.** All integrity,
corpus, backend, candidate-correctness and handover checks passed; the
matched run is bitwise equivalent with zero BPB divergence but only 0.88%
faster, below the predeclared 20% speed gate. No adoption, no retry, no
gate relaxation.

## Scope and authorization
Owner message in the current session named T0052 and authorized the bounded
240-minute window, CUDA qualification and real-data experiments. Main was
`22dbfe5b47d72a9f8ef46559c935236fc8aba3ab` with zero open PRs at start. No new acquisition, install,
test metric, 10M launch, architecture/default change, merge or automatic next
task. A same-user llama-server initially held 23,372 MiB; the owner explicitly
authorized stopping PID 6527, after which 24,077 MiB was free. No T0052 CUDA
command ran before the 20 GiB floor was met.

## Check results
| Check | Status | Evidence |
|---|---|---|
| environment | passed | environment.json, execution.log |
| stream_schema | passed | stream-schema.json, source-diff.patch |
| integrity_resume | passed | integrity-resume.json, resume-check.json |
| corpus | passed | corpus.json, stream-schema.json |
| backend_qualification | passed | backend-qualification.json, preflight-cuda.json |
| dispatch_profile | passed | dispatch-profile.json, profile-*.json, sparse-work.json |
| candidate | passed | candidate.json, preflight-cpu.json, preflight-cuda.json |
| matched_learning | failed | matched-learning.json, run-S-*.json |
| handover | passed | summary.md, execution.log, cpu-tests.txt |

## Stream v3
- Manifest `d3721ae7bce89fcae50c5f2cb9ef1f9b83c43f6c940ac4e1e9f586e30881f89f`, 9,223 canonical manifest bytes; v2 manifest
  `2399b12a1c2203a56cee9df8814ccf947002b28e82860b75539c42cf4fb4501d`.
- Train **11,657 blocks /
  5,194,275 content
  tokens**; validation
  **477,450**;
  test **99 blocks audited, never exposed as
  targets**.
- PPC pilot-v1 parity: train and validation blocks are **identical** to the
  T0050 v2 blocks; content-order hashes
  `3f7cdc64be237383…` and
  `0d32489cfee870b3…` are
  equal; counts are equal. Test counts are equal; test content was copied
  only into the isolated split and no test target was trained on, scored or
  exposed.
- Strict `splot-doc-v2` item provenance: source, native ID, domain, language,
  token IDs, content SHA and byte count per item; source registries declare
  allowed domains/languages; mixed items per source are admitted only when
  declared; unknown/missing metadata fails closed.
- Disk-backed admission rejects duplicate documents, segments, exact,
  normalized and near-duplicate content; bounded 8-page/8-MiB cache with
  eviction; streaming integrity does not retain file history.
- Post-open page/shard path swaps and same-inode mutations are rejected;
  changed config, seed, schedule, history and order logs are rejected.
- 10M synthetic fixture: build 13.26 s, read
  7.25 s, peak RSS 25464/
  82844 KiB; bounded cache; no 500M claim.

## Corpus and byte accounting
- Exact T0050 provisional mixture reused; no new acquisition. Pinned TLDR
  `d8cee11…`, CPython `0423fc6…`, PPC snapshot; V16384 tokenizer is a
  provisional compatibility control.
- Train-only bytes: PL **4,933,698**,
  EN **2,665,396**, code
  **3,778,028**. PL/(PL+EN) = **
  64.92% bytes**; PL token share
  **35.39%**.
- Only three of twelve domains are present; source/domain/language are
  confounded. Holdout is source/group-level from T0050; no page/module
  holdout. This is a qualification mixture, not a 500M–1B reservoir.

## CUDA qualification and profiling
- CUDA FP32 preflight and CPU B2/CUDA B8 candidate preflight: routes,
  logits, gradients, inactive-expert semantics and optimizer steps are
  **bitwise exact** (max abs logits 0.0; grad and step relative L2 0.0).
- CUDA resume-check: model, optimizer, order and cumulative label digests are
  equal to an uninterrupted run; atomic checkpoint and fsync used.
- Profile B8/T512: 11 complete updates per arm. Reference mean step
  **0.5000 s**, grouped
  **0.4893 s** (profile speedup
  2.14%). Forward module attribution: GDN
  0.946 s, attention
  0.274 s, MoE
  0.121 s, other
  0.128 s over 8 measured
  updates; backward/optimizer totals are phase-level. Kernel counts, sync
  counts and name-based buckets are in dispatch-profile.json.
- Sparse-work probe: only experts receiving assignments are called; selected
  expert rows are 25% of all-expert rows for top-2 of 8.

## Matched learning
- 256 matched updates each, **931,136 labels each**,
  identical target order `6e98d47af26bab8d…`, full validation
  before/after, checkpoint interval 64.
- Reference final NLL/BPB **2.703647455 /
  2.218360806**.
- Candidate final NLL/BPB **2.703647455 /
  2.218360806**.
- Candidate − reference BPB **0.000000000**
  (gate ≤0.01 passed). Speedup **0.88%**
  (gate ≥20% failed). This is the negative/partial result.
- Per-domain BPB is in matched-learning.json. Peak reserved memory
  **4,972,347,392 B** each. Analytical selected
  top-2 index MACs over the actual 2,048 scheduled blocks:
  **31,587,222,647,808**, 2209 segments, index equality
  true. Not measured FLOPs.
- Dense historical control from T0050: final BPB
  **2.049411427**, NLL
  **2.496281086**; not rerun and not
  used to rank the candidate.

## First failures and limits
- GPU resource preflight was initially blocked by a same-user llama-server;
  owner-authorized stop resolved it. No T0052 compute ran before the floor.
- First local CPU CI run failed four harness scripts only because uncommitted
  implementation files triggered the repository dirty-checkout guard; the
  clean-checkout run passed 55 scripts / 60 pre-existing REP reports.
- Development batched-bmm candidate failed the Muon step gate (7.49e-4
  relative L2 >1e-5) and was replaced by the bitwise-exact segmented
  candidate; no required gate was retried or relaxed.
- One seed, one provisional three-domain corpus, source/language confounding,
  no test metric, no 10M/100M/500M training, no frontier/causal claim.
- Raw text, tokenizer table, model weights, checkpoints and activations
  remain private/local-only; only aggregates and hashes are published.
- No merge, issue closure, automatic next task or production adoption.

## Proposed next action
Review the negative speed result. Do not adopt the grouped dispatch as a
performance improvement without a materially faster sparse kernel/dispatch
that still passes the exact route/gradient/step and resume gates. T0050 dense
values remain historical only.
