# T0093 attempt-003 — measured footprint reduction, precision-error localization and the host-pressure frontier

Task: #304 / T0093/003, IMP+EXP+VAL, C0049/D0048/D0058. Attempt: 003.
Instruction/task commit: `9d1e955ab611179bdecf44a175c4e4761ee34ccf`
(`experiments/tasks/T0093-attempt-003-footprint-precision.md`, blob
`a657e67883d85f30104319714d0419307595e9a0`).
Frozen tested source: `407068a` (full SHA in `environment.json` and
`source-provenance.json`). The final source adds opt-in split-embedding and
bounded-GDN-conv layout hooks; the baseline and dense-MoE measurements were
made at `528d807`, and the completed 30-run prior fidelity matrix was made at
`528d807`. The only later change is the low-footprint layout hook plus worker
flags; the default and dense paths are numerically unchanged and were re-run
for parity.
Branch: `research/T0093-attempt-003`.
Evidence directory: `experiments/results/T0093/attempt-003/`.

## Outcome

**Scoped engineering success with a failed fidelity gate and a genuine
host-resource blocker.** The whole-process footprint was reduced by about
3.4 GB at 256K and by about 3.2 GB at 128K. The low-footprint path completed
actual 64K prefill plus 16 greedy decode steps at a 1.24 GB peak footprint.
The paired fidelity gate still failed: no FP8/INT8 candidate passed every
required cell, and the final matrix is incomplete because the host fell below
the reviewed reserve. Actual 128K/256K/512K/1M frontier runs were attempted and
are preserved as host-pressure stops; no capacity beyond 64K is claimed for the
final low-footprint path. No guard, reserve, tolerance or scientific gate was
relaxed.

## What changed

- **Root cause of the previous footprint growth.** The dynamic-shape MoE expert
  dispatch accumulated native Metal-side allocations across chunks. The
  existing stable-shape dense dispatch is numerically equivalent on the tested
  path (max 2.56e-6 at 64 tokens) and removed the growth. At 256K the dense
  path used 2.45 GB instead of 5.42 GB.
- **Large-pool threshold.** PyTorch MPS places any allocation above ~10 MB in a
  1 GiB segment that is counted in `footprint` once touched. The 25 MB
  embedding was the only parameter above that threshold. Splitting it into four
  4096-row blocks gives sub-threshold allocations and avoids the segment.
- **GDN convolution.** The protected `gdn.py` four-tap `unfold` materialised an
  approximately 19 MB tensor at chunk 1024. A tool-level bounded four-shift
  convolution computes the same taps in the same order with a 4.7 MB output.
  It is bitwise identical on CPU and MPS for tested states.
- **Cache/attention layout.** Dense MoE, implicit contiguous-position metadata,
  in-place softmax, split embedding, bounded GDN conv and the reviewed
  `1024/384/1024` chunk/query/key grid keep every transient below the large-pool
  threshold. All are opt-in; defaults are unchanged.
- **Supervisor.** Real zero-swap parsing, negative `vm_stat` rejection,
  `kern.memorystatus_vm_pressure_level`, swapout-rate policy, fast `footprint`
  sampling (5 s) and a 2.5 GB reserve. No guard change.

## Footprint attribution

Peak whole-process `footprint` (MB), same model/IDs, one supervised process at
a time. Baseline is reference MoE; dense is the stable-shape dispatch; low adds
split embedding, bounded GDN conv and the small-tile grid.

| length | baseline | dense MoE | low footprint |
|---:|---:|---:|---:|
| 4,096 | 2,386 | 1,854 | 934 |
| 16,384 | 3,236 | 1,882 | 1,039 |
| 65,536 | 4,483 | 1,992 | 1,417 |
| 131,072 | 4,971 | 2,140 | 1,762 |
| 262,144 | — | 2,465 | blocked (host pressure) |

The low path's 64K cache is 106,980,864 B (1,632 B/token including implicit
metadata, no positions/documents arrays), 128K is 213,916,032 B and 256K is
450,887,680 B by the same layout. The 64K actual frontier peak was 1,253 MB
with a 487 MB MPS driver and 11.9 s for 16 decode steps.

The 64K prefill cost with the low grid was 118.7 s in the footprint worker and
123.5 s in the actual frontier, versus 73.8 s for the dense 2048/2048 grid; the
capacity path trades about 1.7x prefill time for the footprint reduction.

## Precision-error localization (seed42, final source)

At 4K and 16K, with the same actual weights and inputs:

- **P/0/0 is the dominant single-layer source.** Single-layer FP8 g16 at P/0/0
  gives logit nRMSE 0.313 (4K mixed), 0.143 (4K outlier) and 0.098 (4K
  uniform); P/0/1 is secondary. Core GQA and coda layers contribute little.
- **V-side error dominates K-side error.** FP8-K/BF16-V is far closer to the
  BF16 reference than BF16-K/FP8-V at both lengths.
- **Route flips are a major amplifier but not the only one.** Forcing reference
  router indices/weights restores about 81% of FP8 and 92% of INT8 mixed logit
  error, but only about 2% of the FP8 outlier cell. The contrary outlier result
  is retained.
- **GDN state drift grows across recurrent loops.** Last-state nRMSE rises to
  about 0.27 for FP8 mixed, providing a second propagation path.

Detailed per-cell aggregates are in `precision-analysis.json`; per-run
per-layer/router/GDN diagnostics are in `precision-*.json`.

## Candidate gate

Preregistered before seed43/44: `selective_v_fp8` and `selective_v_int8` (P/0/0
V upgraded to BF16, group16, 0.599 of matched BF16). Seed42 4K/16K cells for
both were all below 0.06 logit nRMSE, with per-position attention below 0.013
and 0.995+ cosine.

The completed prior 30-process matrix at `528d807` failed: FP8 g64 2/12,
FP8 g32 2/12, INT8 g64/g32 7/12 cells. The final matrix has 22 completed
processes and 10 host-pressure failures; the completed rows also fail the
all-cell gate (selective_v_int8 worst completed-cell logit 0.0594 but missing
16K mixed/outlier cells; selective_v_fp8 worst 0.2723). **No codec is
qualified.** The reviewed engineering-only diagnostic lane selects original FP8
group64; INT4 is a separate lower-byte diagnostic with no quality claim.

## Actual frontier and blockers

| path | target | result |
|---|---:|---|
| low FP8 | 65,536 | **passed**, 16 decode steps, 1,253 MB footprint |
| low FP8 | 131,072 | stopped by host pressure at ~120K tokens, 1,520 MB |
| low FP8 | 262,144 | stopped at 92,160/262,144 under host pressure, 1,309 MB |
| FP8 | 524,288 | stopped at 301,056/524,288, 2,383 MB |
| INT4 diagnostic | 524,288 | stopped at ~86K, 1,829 MB |
| FP8 | 1,048,576 | admission blocked (2.98 GB available vs 4.5 GB envelope+reserve) |

The host is shared and repeatedly entered macOS memory-pressure warning during
runs, even when the owned process was only 1.3–1.8 GB. With the required
2.5 GB reserve, a 1.0 GB model process already leaves less than the warning
headroom when host availability is about 3.5–4.5 GB. Retries are preserved;
the reserve was not lowered below 2.5 GB and the 6144 MB memguard was not
changed. 2M/4M were not attempted because 1M was not admitted, and BF16
512K/1M were not attempted because the host envelope was already binding.

## Correctness

- Independent codec/attention/RoPE/causal/parity oracles all pass.
- Low-footprint actual-model parity: T17 2.53e-6, T129 4.71e-6, T257 6.41e-6,
  T513 8.46e-6, matched 4K 8.82e-6 (all <=1e-5).
- Dense MoE vs reference max 2.56e-6 at 64 tokens; split embedding and bounded
  GDN output/state are bitwise identical on tested CPU/MPS states.
- Tiled vs dense attention max 1.07e-6; independent FP64 attention 3.02e-7;
  runtime RoPE through 4,194,303 is 0.00941 (<0.02). Cache lineage, rollback,
  document reset, tails and masks pass.
- Focused tests: 30/30 long-context, 5/5 fidelity, 26/26 supervisor.
- CPU/REP gate at `407068a`: exit 0, 135 scripts / 119 existing reports.

## Limitations and deviations

- Random-initialized weights: the fidelity and capacity results are engineering
  measurements, not learned language capability.
- No FP8/INT8 codec passed every required cell; the final matrix is incomplete
  because of host pressure, and the completed prior matrix already failed.
- Only 64K actual decode is claimed for the final low-footprint path; larger
  attempts are preserved as blocked/partial. No extrapolated capacity claim.
- Baseline/dense footprint numbers and the complete prior fidelity matrix were
  measured at `528d807`; the low-footprint measurements and final oracles are
  at `407068a`. The later source only adds opt-in layout hooks and worker flags;
  default/dense parity was re-measured.
- No learned checkpoint/tokenizer was present; learned context is `not_run`.
- No default model path, cache ABI, training path, corpus, tokenizer backend,
  Linux dependency or new package was changed.

## Proposed next action

The measured low-footprint path is ready for a host with normal headroom:
64K at 1.24 GB suggests 256K around 1.6–1.8 GB and 512K around 2.0–2.3 GB, but
those are estimates, not claims. A 1M run needs either a quieter host or a
further contiguous-cache/allocator plan plus fresh owner authorization. No
merge, default adoption, architecture promotion or automatic next task.
