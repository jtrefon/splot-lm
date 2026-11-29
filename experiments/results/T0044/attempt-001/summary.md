# T0044 attempt-001 — open Polish corpus and real Apple Silicon pilot

Task T0044 (ANA+IMP+VAL), issue #150, C0005 revision. Main **c67d62b** with a
clean checkout and zero open PRs at start. Tested implementation
**9fcee1d1817902e4547b6097278bedf962637a42** (training run
**56f644e704c1fc8f99f704e29b92de4725216990**). Overall: **passed**.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| corpus | passed | `corpus.json`, `execution.log`, `source-refs.json` |
| stream_cli | passed | `test-output.txt`, `implementation.files.json` |
| mps_preflight | passed | `mps-preflight.json` |
| real_pilot | passed | `real-pilot.json`, `metrics.jsonl` |
| recovery | passed | `recovery-drill.json` |
| handover | passed | `summary.md`, `source-diff.patch`, `source-refs.json`, `privacy-check.json` |

## Corpus

Official PPC sample: 40,555,062 B, SHA-256 `30deade4…207da`, 154 ZIP entries,
130,668,952 B uncompressed, no traversal/symlinks. Parliamentary text is public
domain per the provider; annotations CC BY; only the utterance text layer is
used. Extraction `ppc-utterance-orth-v1` is utterance-only with a
sensitive-identifier filter.

Manifest `2491cef3c22a7bc407d767b80991c39648aceb305b8b61845d7dface7f77a1fa`:

| Split | Blocks | Content tokens | NTP labels |
|---|---|---|---|
| train | 263 | 131,707 | 131,970 |
| validation | 66 | 33,559 | 33,625 |
| test | 52 | 26,081 | 26,134 (audited only) |

The 500k–800k train target was not reachable from the 39 MB official sample;
actual counts are preserved above the ≥100k / ≥5k floor. Two validation blocks
shared 13-word shingles with train and were excluded before freezing; the
unchanged audit then passed (val 0.093 %, train 0.022 %, test 0.000 %).
Train-only ByteLevel BPE, V=7,211, complete byte alphabet, artifact SHA-256
`786a2d85…5997`.

## Real-stream integration

`splot-pilot-stream-v1` is unchanged. `real-stream-v1` requires a pinned
provenance record reconciling corpus, rights, archive, extraction, tokenizer and
per-split counts with the verified manifest; the synthetic path is guarded by
exact canonical fixture identity. Validation uses incremental sums with no
per-target NLL list and an independent float64 oracle (max error 4.32e-7). Data
tamper, identity, held-test and licence mutations are covered by tests.

## Apple MPS

torch 2.10.0, tokenizers 0.22.2, Python 3.13.18 in an isolated venv; MPS built
and available, CPU fallback disabled. Tiny-fixture CPU vs MPS: logits and
gradients within the declared tolerances, finite complete optimizer step, exact
resume. The Muon step's 3.0e-3 parameter drift from ~1e-6 gradient differences is
reported as a diagnostic, not hidden.

## Real learning pilot

Nano shape (width 384, 8 layers), A0 R2 T512 B1, Muon hybrid, seed 42, 263
updates (full first epoch, no repeat), checkpoints every 64.

| Metric | Initial | Final |
|---|---|---|
| validation mean NLL | 9.2023 | 2.8956 |
| validation BPB | 6.2123 | 1.9488 |
| validation perplexity | 9,919.96 | 18.09 |

- 33,241,188 parameters; 33,625 validation NTP labels.
- 232.2 s update time (0.883 s/update mean), 240.6 s wall, peak MPS driver
  2.48 GB, process max RSS 2.33 GB.
- Checkpoint SHA-256 recorded in `real-pilot.json`; final parameters digest
  differs from the verified initial digest.
- No test metric, no device comparison, no quality-cost superiority claim.

## Deviations and limitations

- Post-training validation crashed on MPS float64 in the oracle; it was fixed
  and evaluation recovered from the authoritative checkpoint with **zero
  optimizer steps**. No retraining or second fresh run occurred.
- Fewer than 512 blocks, so the pilot is one full epoch (263 updates); no
  convergence or sustained-training claim.
- One official sample, Polish parliamentary domain only; no broad language
  quality, production or default-adoption claim.
- The MPS Muon parameter-drift diagnostic exceeds the reference 1e-3 tolerance
  after one step; declared acceptance tolerances cover logits and gradients.

## Handover

Evidence is flat and hashed in `result.json`; raw archive, dataset, tokenizer and
checkpoint remain local-only private scratch. No raw text or weights are in the
PR. No merge, closure or next-task launch.
