# T0073 attempt-001 — matched recurrent input-reinjection ablation

- **Task:** T0073 IMP+EXP+VAL, issue #226, #87/#85/#10/#2/D0040/D0041.
- **Tested training source:** `9dfbf39ddbc0408c5a428e6c1d643321f0ca9fb5`.
- **Task amendment commit:** `3f70bfa282fd1c26a5601a589004d38c26f6d01e`.
- **Branch:** `research/T0073-daytime-reinjection-attempt-001`.
- **Window:** `2026-12-02T07:24:30Z` to `2026-12-02T10:03:57Z` (9,567 s actual, 9,919 s frozen forecast, 14,400 s hard limit).
- **Outcome:** **negative for the preregistered candidate.** All six arms completed; I1 convex reinjection did not improve full-validation content BPB.
- **Decision:** `provisional_candidate=false`; mean paired relative reduction **−0.556%**.

## What was tested

Fresh A2 training from independent initialization, exact T0060 eligible cohort, three seeds and a common **6.000–6.010M unique content target** budget per arm:

- **I0:** recurrence `injection=none`, `residual_scale=unscaled`.
- **I1:** recurrence `injection=convex`, `injection_strength=0.20`, `residual_scale=unscaled`; second pass is exactly `0.9h + 0.1z`.
- All other dimensions, optimizer/Muon+AdamW settings, FP32 eager chunk64 GDN, A2 depth/offset/balance weights, tokenizer, manifest, panel and training order were held fixed.
- Order: 42-I0, 42-I1, 43-I1, 43-I0, 44-I0, 44-I1.
- Parameter count is identical (36,763,620); analytical ideal MACs are identical (232,066,646,016 on the first paired batch).

## Primary full-validation result

Content-only NTP BPB, all 3,532 validation blocks:

| Seed | I0 | I1 | I1 relative change | Full-wall ratio |
|---|---:|---:|---:|---:|
| 42 | 1.566510 | 1.568746 | **−0.143%** | 1.0075 |
| 43 | 1.585100 | 1.593020 | **−0.500%** | 0.9963 |
| 44 | 1.588234 | 1.604543 | **−1.027%** | 1.0007 |

- Mean paired relative reduction: **−0.556%**; median **−0.500%**; SD **0.445%**.
- Seeds improved: **0/3**. Worst seed: **−1.027%**.
- Mean full-wall ratio (including evaluation): **1.0015**, within the 1.10 cost bound.
- Worst eligible critical cell (≥10,000 content bytes): **−3.01%** (`math/en`, seed 44); no cell exceeded the 5% regression bound.

The preregistered +2% mean improvement and ≥2/3-seed conditions both fail. This is a clear negative for the tested hypothesis, not a positive or inconclusive claim.

## Secondary diagnostics

Final 160-block panel, corrected with T0069 accounting (zero invalid/unexpected labels; content bytes 202,019 offset 1 and 201,504 offset 2):

| Seed | Panel BPB I0 | Panel BPB I1 | Offset2 d2 BPB I0 | Offset2 d2 BPB I1 | R1/R2 exact I0 | R1/R2 exact I1 |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 1.9133 | 1.9059 | 2.6162 | 2.6238 | 66.26% | 69.06% |
| 43 | 1.9682 | 1.9747 | 2.7029 | 2.6901 | 67.95% | 69.45% |
| 44 | 1.9415 | 1.9696 | 2.6519 | 2.6553 | 67.61% | 69.61% |

- Panel mean BPB: I0 1.9410, I1 1.9500 (I1 slightly worse overall; seed 42 was slightly better, not a consistent gain).
- Offset2 depth-2 mean BPB: I0 2.6570, I1 2.6564 (essentially equal).
- R1/R2 same-position exact route-set equality increased under I1 (about 66–68% → 69–70%) and mean hidden relative delta fell, i.e. the two passes became more similar; this did **not** improve validation quality. Overlap is diagnostic and is not claimed as semantic redundancy.
- Natural held continuations (24 fixed T0072 prompts, 128/384 + 32/64 natural tokens): teacher-forced NLL was slightly lower for I1 in seeds 42/43 and higher in seed 44; generated 32-token diversity was 14.1–16.4 unique tokens on average. No consistent natural-continuation gain.
- Gradient probe on every final checkpoint: offset heads active and finite, route assignment invariant exact, final model digest matches the run record.

## Cost and supervision

- Actual total elapsed: **9,567 s** versus 9,919 s frozen forecast; all six arms completed within the 240-minute window.
- Training-loop wall: 1,082–1,123 s per arm; full validation 56 s; step p90 about 0.597 s.
- Peak owned GPU: 7.24 GB; peak owned RSS: 2.60 GB; minimum free GPU 18.0 GB; minimum available host 26.1 GB; no OOM, pressure, stage-stale or supervisor termination.
- Supervisors: one owned worker at a time, independent process group, 0.5 allocator fraction (about 12 GiB cap), owner-stop sentinel present, no retry.
- Checkpoints at 1M, 3M and final; all final checkpoints re-loaded, SHA-verified and gradient-probed; 1M/3M were read by evaluation. Checkpoints are local-only with published hashes/sizes.

## Limitations

- Three seeds are descriptive, not population-significance evidence; no confidence claim beyond paired seed ranges.
- One architecture scale/model, one corpus cohort, one 6M budget; the negative result applies to this tested configuration and budget.
- The panel is a fixed 160-block validation subset; full validation remains the primary endpoint.
- Natural continuation is a bounded teacher-forced/greedy diagnostic, not a generation-quality benchmark.
- Offset metrics use direct T0069 accounting with target `p+offset`; no raw rows or text are published.
- No test split read, no historical checkpoint overwrite, no new corpus, no 100M training, no default adoption and no merge.
