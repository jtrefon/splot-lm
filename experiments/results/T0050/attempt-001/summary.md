# T0050 attempt-001 — scalable binary stream and real CUDA throughput qualification

Task T0050 (IMP+VAL), issue #167. Base/spec `364e9023de96ef767e9c7058a0ceab6990109a5c`; tested `41b4c5d31d327af9d50d80233e1045079d81ee91`; branch `research/T0050-pretraining-stream-attempt-001`. Overall: **passed** with explicit descriptive limits. The work delivers a bounded v2 stream, an independently reproduced PPC+TLDR+CPython corpus, CUDA FP32 qualification, two matched real runs, expert observability and measured projections. No merge, test metric, 10M/100M/500M launch or next task.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| stream_schema | passed | `stream-schema.json`, `test_pretraining_stream.py`, `cpu-tests.txt` |
| integrity_resume | passed | `integrity-resume.json`, `preflight.json`, `stream-schema.json` |
| corpus | passed | `corpus-reproduction.json`, `corpus-identity.json`, `archive-downloads.json` |
| backend_qualification | passed | `backend-qualification.json`, `preflight.json` |
| throughput | passed | `throughput.json`, `backend-qualification.json` |
| matched_learning | passed | `matched-learning.json`, `run-S-seed42.json`, `run-D-seed42.json` |
| expert_observability | passed | `expert-observability.json` |
| handover | passed | `summary.md`, `source-files.json`, `execution.log` |

## Stream v2

- Manifest `2399b12a1c2203a56cee9df8814ccf947002b28e82860b75539c42cf4fb4501d`; paged canonical indexes, uint16 shards capped at 256 MiB, records <=4 MiB, lazy SHA/bytes checks, no symlinks/escapes, test audit only.
- Train **11,657 blocks / 5,194,275 content tokens**; validation **1,067 blocks / 477,450**; test **99 blocks audited, never read**.
- Deterministic weighted without-replacement schedule; every block once per epoch; repeat index = epoch+1; actual target-order hash recorded and matched between arms.
- PPC pilot-v1 parity: content tokens `897,910 / 33,894 / 44,589` and bytes `4,933,698 / 170,205 / 233,857` exact; all segment hashes equal. One train block boundary differs (2,052 vs 2,051) with identical token/label/accounting content; recorded as a boundary-only difference.

## Corpus

- Exact PPC snapshot reused; pinned TLDR `d8cee11…` (CC BY 4.0) and CPython `0423fc6…` (PSF-2.0) archives downloaded once: **58,972,571 compressed bytes**, under 512 MiB; raw text private.
- Train-only tokenizer compatibility: exact existing V16384 BPE artifact; no new tokenizer training, no install.
- Natural-language PL share `0.3512`, EN `0.6488`; code `2,936,045` tokens separately. PL/EN is inside 35–65%, but the corpus is thin across the 12-domain blueprint and remains provisional.
- Exact and normalized dedup plus SimHash near-duplicate exclusion; source-group page/module holdouts; test never exposed.

## CUDA qualification and matched run

| Item | S | Dense |
|---|---:|---:|
| Selected B | 8 | 8 |
| Qualification label/s | 6766.2 | 33417.5 |
| Peak reserved B | 4,720,689,152 | 4,720,689,152 |
| VRAM headroom | 0.813 | 0.813 |
| Real steps | 549 | 549 |
| Real NTP labels | 1,996,938 | 1,996,938 |
| Initial NLL/BPB | 9.697753 / 7.969518 | 9.869154 / 8.110154 |
| Final NLL/BPB | 2.264623 / 1.859479 | 2.496281 / 2.049411 |
| Peak reserved B | 4,999,610,368 | 4,999,610,368 |

Paired S−D final NLL `-0.231658384`, BPB `-0.189932906`. **Descriptive only**: one provisional corpus, one seed, different model families/shapes; no significance, equivalence, causal superiority, adoption or cross-device ranking. Both arms used identical target order `0438ccb582ff9b40…`; nine checkpoint writes each (64-step interval + final), finite state, full held validation before/after.

## Throughput projections

Measured training-only label/s and measured checkpoint/validation fractions give arithmetic projections (not guarantees):

| NTP labels | S hours | Dense hours |
|---:|---:|---:|
| 10M | 0.45 | 0.09 |
| 100M | 4.46 | 0.91 |
| 500M | 22.29 | 4.53 |

Ideal analytical MACs are summed over actual contiguous document segments with explicit index equality; they are not measured FLOPs.

## Expert observability

Physical 4 pools × 8 experts, top-2, aggregated by domain/language and pass. Init, step-64 and final train probes plus init/final fixed held-validation probes report valid tokens, assignments, router weight shares, entropy, margins, effective expert counts and dead experts. Gradient exposure distinguishes absent, zero-present and nonzero per routed expert and shared expert. No per-token routes, text or tensors are published. Instrumentation is not evidence of mature specialization or a causal ablation.

## Limits / handover

- No 10M/100M/500M training launch; no test metric; no model architecture or pilot-v1 change.
- No source-model edit, no new install, no PPC re-download, no retry of real runs and no timeout recovery.
- The provisional tokenizer is a compatibility control, not the final bilingual tokenizer; the corpus covers only three of twelve domains and is not a 500M–1B reservoir.
- Validator command:

```bash
python3 tools/rep/validate_result.py experiments/results/T0050/attempt-001 \
  --task T0050 --source 41b4c5d31d327af9d50d80233e1045079d81ee91 \
  --checks environment,stream_schema,integrity_resume,corpus,backend_qualification,throughput,matched_learning,expert_observability,handover
```

T0050 remains open; no merge, closure or next task.
