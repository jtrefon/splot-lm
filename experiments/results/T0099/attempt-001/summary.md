# T0099/001 — Mac trained long-context instrument (owner-stopped partial)

**Task:** T0099/001 · issue #329 · **Class:** DATA+IMP+EXP+VAL
**Host:** Apple M4, 16 GiB, macOS arm64
**Instruction commit:** `efa87fc53056588c8e3d3ae97cfc8bf6053b0681`
**Tested/source commit:** `2b54e30515b98fa620e852a80b2985408f95a75d`
**Attempt:** 001 · **Status:** **blocked (owner stop)**

## Outcome

The complete data/tokenizer/packing/evaluation/training workbench was built and
qualified, and a real Mac training trajectory was run to **147,235,600 content
tokens (14.72% of the 1B target)** before the owner stopped the multi-day run
for travel. The final partial checkpoint and the 100M milestone checkpoint are
preserved locally. This report makes **no 1B, long-context or production-model
claim**.

## A — corpus and tokenizer

- Recovered the immutable T0098 corpus (manifest `2f1538512fbf3316…`,
  2,125 docs, 0 hash mismatches) and expanded it to **6,950
  documents / 397,883,446 provisional tokens /
  1,940,346,962 UTF-8 bytes** across 8 lawful sources.
- EN 671.5M / PL 136.6M actual BPE tokens; **808,103,576** total BPE tokens;
  **804,568,487** positions beyond 512; 5,298 docs ≥8K tokens.
- Local **byte BPE16k**: 16,120 merges, artifact SHA `07ab119a5f49d80b9a180bc9be920bbb9a58b960dcf9fc803fd5cd4809a57e28`,
  trained on a 700,091,426-byte train-only stratified sample; roundtrip, byte,
  control-token and determinism oracles passed. Not the Linux tokenizer.
- Lossless sliding-window packing, no 8192 truncation; all four stages exact,
  1,418 long-document windows checked, no target overlap.

## B — preflight and trajectory

- Preflight v4 passed all gates: actual 36,763,620-parameter Nano R2 A2 I0 V16k
  at T512/T1024/T2048; dense expert dispatch exact (routing equal, max logit
  delta 1.79e-6, grad delta 8.64e-7); fresh-process 2+2 vs 4 resume exact;
  T512→T1024 qualification transition exact; poison/config/schedule rejection.
- Frozen schedule `0304577e83ac26208cc7be1b116665628f2c8f5ecc93f9d146f3413959c7a73d`: T512 250M → T1024 250M →
  T2048 250M → T2048 250M = 1B. T4096 was measured blocked by the host
  per-process footprint cap; the final stage repeats T2048.
- Actual training: T512, B1 × 16 accumulation, FP32 Muon/AdamW, dense expert
  dispatch, 250k clean checkpoint restarts. **147,235,600 tokens / update
  18,014**, final checkpoint `t0099-0147235600-final.pt` (SHA
  `060e504151949cc4eb1da91bc84a7045feca1b0328e8d026c6180239d181503c`), model digest `240d0f5464ddd9948f187a0c7dfe9d60b01d666ed790dbb40338e4cf3b5a59da`.
  Average ≈ 935 tok/s; 100M milestone preserved.

## C — partial learned evaluation

Frozen dev inventory (740,352 tokens; exact byte denominators). NTP and native
A2 BPB are separate; T512 training, longer lengths are diagnostics only.

| Length | 100M NTP | 147.2M NTP | Δ | 100M A2 | 147.2M A2 |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.7469598284830974 | 1.696502124625515 | -0.050457703857582414 | 2.324564357733882 | 2.2624581311863343 |
| 1024 | 1.7967252832179699 | 1.7505104893070829 | -0.04621479391088701 | 2.3753258007474396 | 2.315319815047055 |
| 2048 | 1.9057028222179648 | 1.8705363463111522 | -0.035166475906812655 | 2.4922062617055887 | 2.4485715028393127 |

- Authored probes: 0.375 at 100M, 0.1875 at 147.2M (small 16-probe panel;
  chance 0.25; diagnostic only, no population claim).
- Retention: full packed/no-eviction controls pass the T0096 BPB guard; the
  declared recent-window baseline passes the one-sided BPB guard but changes
  argmax (0.918) and is not adopted. Not the full T0096 utility policy.
- MTP: tokens, counts and target caches exact; greedy/boundary pass; shallow
  state delta **4.2e-5** exceeds the strict T0098 1e-6 gate. No speed or
  learned-acceptance claim.

## Owner stop and deviations

The owner stopped the Mac trajectory for travel; the 1B target and the actual
T1024/T2048 stage transitions were not reached. The run had earlier
environmental process-lifetime/OS memory-policy interruptions; they are
recorded in the resource evidence and were handled with exact 250k checkpoint
restarts. No genuine host-pressure stop was recorded by the supervisor.

## Next action

No merge, adoption or automatic next task. A future reviewed task should run
the long 1B trajectory on Linux, publish a known mature checkpoint/tokenizer/
rights manifest to HF, and let the Mac load that artifact for evaluation and
smaller bounded tasks (dataset/vocabulary fitness, tokenizer qualification,
small architectures). Owner authorization is required.
