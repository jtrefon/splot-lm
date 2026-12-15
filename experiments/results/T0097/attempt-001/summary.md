# T0097/001 — mature-checkpoint context-length continuation harness

**Task:** [T0097-context-curriculum.md](../../tasks/T0097-context-curriculum.md) · issue [#323](https://github.com/jtrefon/splot-lm/issues/323)
**Class:** IMP+VAL · **Host:** Apple M4, 16 GiB, macOS 27.2.1 arm64 · **Date:** 2026-12-11
**Instruction commit:** `d9e81ce38d7d0fdc72e6b1ded9e303704b4c14a4`
**Tested implementation:** `fba22f37f8418a49163aafcd259e07f06dc1d45c`
**Branch:** `research/T0097-attempt-001`
**Preregistration SHA-256:** `000639b7647c8e3d41d9e62646ce7208f367cf5ed70778f57c8c7be8c83f8e19`
**Curriculum plan SHA-256:** `21feda2afbb4825d4df1e7118c517362f865b5f78d4b3fc4c2901d8a789361ce`

## Outcome

The executable continuation/curriculum harness is delivered and tested. The
checkpoint contract, label/mask/position oracle, strict fresh-process resume,
curriculum transition and matched long-context evaluation path all pass on an
actual tiny SPLOT fixture. **No local trained checkpoint exists**, so the real
learned long-context evaluation is **`not_run`**; no learned quality claim is
made. The optional 8192 actual forward was not admitted by measured host
headroom, while the 8192 label/mask oracle passed normally. One capability
result is deliberately absent, not substituted with random-weight quality.

## What was delivered

- `tools/t0097_checkpoint.py` — versioned read-only adapter for the actual
  `splot-t0092-checkpoint-v1` and `splot-native-checkpoint-v2` families.
  Supports strict `resume`, intentional `curriculum` transition and model-only
  `warm_start`; validates source/destination config, architecture, optimizer
  policy, schedule, cursor, model/optimizer digests, finite state, RNG and
  scope. Native v1 requires explicit legacy migration; M0 v5 is rejected for a
  native continuation. `weights_only=True` is used throughout.
- `tools/t0097_curriculum.py` — deterministic T512/1024/2048/4096 planner with
  an opt-in 8192 label smoke, absolute document positions, a two-token
  document lookahead, exact NTP/native-A2 labels, partial windows, document
  reset masks, seeded ordering, cursor resume and a scalar oracle. Documents
  longer than a bucket are split into target windows whose concatenated labels
  equal the contiguous full-document labels; no target is reused or silently
  truncated.
- `tools/t0097_train.py` — actual tiny SPLOTLM/Muon-AdamW/native-A2
  forward/backward fixture, strict 2+2 vs 4 resume at every admitted shape, a
  512→1024 transition, checkpoint export/admission roundtrip and finite
  model/optimizer checks.
- `tools/t0097_oracle.py` — independent manual log-softmax NTP/A2 loss
  reference, second-model-instance logit parity and two-document reset check.
- `tools/t0097_eval.py` — extends T0084/T0096 with measured tokenizer distance
  buckets beyond 512, paired same-document short/long and counterfactual
  probes, no-answer-leakage audit, pooled BPB by language/domain/distance with
  exact target-byte denominators, separate candidate-likelihood and greedy
  diagnostics, causal future-independence and a metric/label oracle.
- `tools/t0097_preregister.py` — frozen prospective matched study design:
  mature common checkpoint; T512 continuation control vs 512→1024→2048→4096
  curriculum; equal content targets, data, order, optimizer and tuning budget;
  seeds 101/102/103; explicit reporting of compute differences; no 1M learned
  extrapolation; no training authorization.
- `tools/t0097_study.py` — bounded fresh-process evidence runner.
- 39 focused tests: 10 checkpoint, 12 curriculum, 5 training, 4 oracle, 8
  evaluation. No `src/`, `configs/`, training, corpus, tokenizer, default model
  path, cache ABI, T0093/T0094/T0096 source or Linux pinned source was changed
  (`preservation.json`).

## Checkpoint contract

Both fixture formats were exported with actual model/optimizer/RNG state and a
T0096-style manifest:

- `splot-t0092-checkpoint-v1`: admitted; model and optimizer digests verified;
  strict continuation preflight passed.
- `splot-native-checkpoint-v2`: admitted; base optimizer, device RNG, policy,
  topology and strict fields verified.
- Model: 35,096 parameters, actual 2-prelude/4-core/2-coda SPLOT with three GDN
  and one gated GQA core, sparse MoE and native A2.
- Fixture model digest:
  `1ef1e8dcaee1609a4cd27ed672ba5ab2694eb3c636b48941e8e1457a5836f9b9`.
- Fixture tokenizer SHA-256:
  `45b74b8eacc70f214566b0f2fd2d8e532c9b1b5addf34ceca112ae2ffcf46f6b`.

Negative admission tests reject missing optimizer, tampered model digest,
non-finite weights, unsupported schema and missing manifest. The trained path
was not exercised because no trained checkpoint/manifest is local; no Linux
artifact was requested or transferred.

## Label, schedule and resume evidence

- 24 fixture windows across four stages; exact NTP/A2 counts; no duplicate NTP
  or A2 target per stage; all positions absolute and all scalar oracle checks
  passed.
- A 700-token document at T512 produced two windows (input lengths 514 and
  702; target lengths 511 and 189). Windowed labels exactly equalled the
  contiguous document: content 700, NTP 701, A2 700.
- Strict fresh-process 2+2 resume at T512/1024/2048/4096 matched uninterrupted
  4 exactly for model digest, optimizer digest, RNG digest, history tail and
  final cursor.
- The 512→1024 curriculum transition matched the uninterrupted comparison for
  model, optimizer, RNG and history tail; stage order was 512, 512, 1024, 1024.
- Objective oracle at all four lengths: manual NTP/A2 loss matched
  `training_objective`, a second model instance produced bitwise identical
  logits, and the two-document reset check passed (max delta 8.94e-8, tolerance 1e-6).

## Matched evaluation fixture

The executable evaluation path ran on the fixture at T512/1024:

- 6 probes: PL short/long and counterfactual at token distances 146/674; EN at
  128/590. Distance buckets are measured from actual tokenizer spans, not
  characters.
- 16 pooled BPB cells by PL/EN × prose/reference × distance bucket with exact
  target-byte denominators; every source token is an NTP target exactly once.
- Candidate likelihood and greedy diagnostics are separate records. The
  candidate/oracle recomputation is exact; greedy is diagnostic only.
- No-answer-leakage audit passed; causal future-change had 0 elements above the
  declared 1e-5 tolerance (max 5.96e-8).
- Fixture BPB is about 8.07 bits/byte and is **not** a learned result.

The trained evaluation record is `blocked`, `real_learned_evaluation =
not_run`, reason `manifest_missing`. No random-weight value was substituted for
a learned verdict.

## Resource safety

CPU only; MPS was available but not used, which is allowed because it was
optional. The largest workload (T4096) ran with max RSS **1,932,001,280 bytes
(1.799 GiB)** against **4.604 GiB** available before and **4.898 GiB** after;
available-minus-peak was **2.805 GiB**, above the 2.5 GiB reserve. No MPS/CUDA
allocation, memory stress test, package/system change, unrelated process kill
or global setting change occurred. The 8192 actual forward was refused because
the measured host did not meet the conditional 8 GiB/level-55 admission; its
label/mask oracle passed.

## Verification

- Focused tests: **39/39** passed.
- Exact-source CPU/REP gate at `fba22f37` from a clean tree: **exit 0**,
  **148 scripts / 125 REP reports**, no unexpected skips.
- REP validator and hosted CI are recorded after `result.json` assembly; see
  `regression.json`, `full-cpu-ci-source.txt` and the test text files.
- Evidence files are flat, sanitized and below 1 MiB each; the evaluation
  report is a faithful compact projection retaining exact NLL, byte
  denominators, oracle flags and gates.

## Deviations

None. The 8192 actual forward is the task's conditional smoke and was not
admitted by measured headroom; this is recorded as a condition, not a silent
failure or a source change. The absence of a trained checkpoint is the
predeclared expected path.

## Limitations

- The fixture uses random weights and authored tokens. It establishes numerical
  and plumbing correctness only, not learned length generalization.
- The fixture tokenizer is a reference byte-BPE, not the production tokenizer.
- No real-corpus training, default adoption, checkpoint transfer or Linux
  access occurred.
- No 1M learned-quality extrapolation is made.
- The prospective matched study remains frozen and unauthorized; it must not
  be launched from this result alone.

## Proposed next action

No merge, adoption or automatic next task. Maintainer review of the tested PR.
A future reviewed task should admit a known mature local checkpoint with
verified tokenizer and data-rights identity, run the frozen matched study, and
report learned length generalization separately from numerical fidelity and
from T0096 retention policy.
