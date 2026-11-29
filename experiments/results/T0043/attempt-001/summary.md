# T0043 attempt-001 — first matched real-data expert W4A32 learning pilot

Task T0043 (VAL), issue #146, parents #126/#136/#141/#85/#10. Instruction/source `0063ace5570439fd95f783f4cdbf76ee3822e156`; tested source `0063ace5570439fd95f783f4cdbf76ee3822e156`; branch `research/T0043-real-qat-attempt-001`. Overall: **passed** — nine fresh matched runs completed on the exact previously approved T0016 snapshot, with exact identity, 128 updates each, finite state, paired descriptive analysis and private checkpoint/packed inventory. No test evaluation, source edit, download, install, retry, transfer, tuning or superiority claim.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `dataset-identity.json`, `preflight.json`, `config-audit.json`, `source-identity.json`, `execution.log` |
| matched_runs | passed | nine `run-*.json`, `run-timings.json`, `checkpoint-inventory.json`, `packed-inventory.json`, `metrics.jsonl` |
| analysis | passed | `analysis.json`, `metrics.jsonl`, `run-*.json`, `run-timings.json` |
| handover | passed | `summary.md`, `execution.log`, `checkpoint-inventory.json`, `dataset-identity.json`, `cpu-tests.txt` |

## Data and matrix

- Exact existing T0016 `splot-pilot-blocks-v1` snapshot only; not T0036. Manifest `dea9335d…`, source snapshot `c84bd8a6…`, tokenizer `104d3927…`, logical `70ba8d35…`; all five file hashes and 2,727,588 bytes verified. V16384, zero unused IDs, test integrity only.
- 128 train blocks, 16 validation blocks, 16 test blocks; 46,204 valid / 46,076 NTP / 5,250 validation labels; no test training or metrics.
- Nine fresh runs, seeds 42/43/44, order 42:P,F,L; 43:F,L,P; 44:L,P,F; FP32 chunk64 A0 B1 T512, 128 updates, checkpoint interval 16, LR .003 Muon/AdamW, balance .01.
- P=PTQ switch 128 (0 QAT updates), F=from-start switch 0 (128), L=late switch 115 (13). All P/F/L configs differ from T0035 K only by the QAT policy; per-seed init/partition equal; historical T0035 K init/partition matches.

## Per-run results

| Run | Order | QAT updates | Master NLL | Deployed NLL | Deployed−master | Wall s | Step sum s | Validation s | Checkpoint write s | Peak alloc B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P-seed42 | 1 | 0 | 7.380901809 | 7.380894822 | -0.000006987 | 38 | 25.367 | 7.566 | 2.551 | 926,148,096 |
| F-seed42 | 2 | 128 | 7.338715797 | 7.338475586 | -0.000240211 | 47 | 29.839 | 7.449 | 7.438 | 1,074,788,352 |
| L-seed42 | 3 | 13 | 7.381937174 | 7.383693138 | +0.001755964 | 40 | 25.979 | 7.470 | 4.602 | 1,070,349,824 |
| F-seed43 | 4 | 128 | 7.307048177 | 7.307044294 | -0.000003883 | 42 | 29.683 | 7.532 | 2.473 | 1,066,878,464 |
| L-seed43 | 5 | 13 | 7.344501407 | 7.344150181 | -0.000351225 | 39 | 25.671 | 7.479 | 4.201 | 1,073,961,984 |
| P-seed43 | 6 | 0 | 7.345803943 | 7.345313825 | -0.000490118 | 41 | 25.270 | 7.475 | 5.231 | 927,680,000 |
| L-seed44 | 7 | 13 | 7.398788225 | 7.399109282 | +0.000321057 | 39 | 25.650 | 7.392 | 3.513 | 1,065,904,128 |
| P-seed44 | 8 | 0 | 7.398494792 | 7.398594424 | +0.000099633 | 40 | 25.659 | 7.545 | 5.187 | 926,706,176 |
| F-seed44 | 9 | 128 | 7.417139648 | 7.417443894 | +0.000304246 | 44 | 28.432 | 7.629 | 5.507 | 1,067,019,264 |

## Arm summaries

| Arm | Mean master NLL | SD master | Mean deployed NLL | SD deployed | Mean wall s | Mean step sum s | Mean validation s | Mean checkpoint write s | Max peak alloc B | Packed B | Mixed theoretical B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PTQ | 7.375066848 | 0.026825668 | 7.374934357 | 0.027135787 | 39.667 | 25.432 | 7.529 | 4.323 | 927,680,000 | 10,627,991 | 82,184,999 |
| from-start QAT | 7.354301208 | 0.056676378 | 7.354321258 | 0.056879978 | 44.333 | 29.318 | 7.536 | 5.140 | 1,074,788,352 | 10,627,991 | 82,184,999 |
| late QAT | 7.375075602 | 0.027786248 | 7.375650867 | 0.028348444 | 39.333 | 25.767 | 7.447 | 4.105 | 1,073,961,984 | 10,627,991 | 82,184,999 |

## Paired exploratory contrasts

Primary: paired deployed validation token-weighted NLL difference versus P. Negative means lower NLL than P. n=3 seeds; no significance, equivalence, power or generalization claim.

| Pair | Mean Δ | Median Δ | SD Δ | Min Δ | Max Δ |
|---|---:|---:|---:|---:|---:|
| F-P | -0.020613099 | -0.038269531 | 0.034238513 | -0.042419236 | +0.018849470 |
| L-P | +0.000716510 | +0.000514858 | 0.001988663 | -0.001163644 | +0.002798317 |

Raw F-P deployed deltas by seed: 42 `-0.0424192360`, 43 `-0.0382695313`, 44 `+0.0188494699`. Raw L-P deltas: 42 `+0.0027983166`, 43 `-0.0011636439`, 44 `+0.0005148577`. Master deltas are in `analysis.json`; F−P mean `-0.0207656405`, L−P mean `+0.0000087542`.

## Master/deployed and historical checks

- Master validation equals `validation`; deployed labels equal 5,250; deployed-minus-master values are small and reported per run. Master weights preserved; optimizer state finite; selected 96 tensors; all packed artifacts 10,627,991 B and mixed theoretical 82,184,999 B.
- PTQ master NLL exactly matches historical T0035 K for all seeds (delta 0.0) and weighted train NLL sums match exactly. This confirms the intended baseline identity but is not an independent control; the run time/source context differs.
- QAT packed artifact SHA-256 values differ by arm/seed; checkpoint final hashes/bytes are private in `checkpoint-inventory.json`. 8 checkpoint writes per run (interval 16).

## Costs and observations

- Mean wall / update-sum / validation / checkpoint-write times: P `39.667` / `25.432` / `7.529` / `4.323` s; F `44.333` / `29.318` / `7.536` / `5.140` s; L `39.333` / `25.767` / `7.447` / `4.105` s.
- Max peak allocated: P `927,680,000` B; F `1,074,788,352` B; L `1,073,961,984` B. These are observed synthetic-harness allocations, not production VRAM.
- Analytical forward MACs per run: `1,555,549,658,112`. No BPB: legacy `pilot-blocks-v1` lacks byte-target metadata. No route diagnostics were collected; no extra GPU runs.

## Scientific interpretation

The paired F−P deployed NLL mean is negative (`-0.0206`), but the seed deltas are mixed (2 negative, 1 positive) and the sample is three seeds on one tiny reused literary snapshot. L−P is near zero with mixed signs. P reproduces T0035 K exactly, which validates the baseline path rather than providing an independent control. No QAT advantage, equivalence, quality-cost superiority, convergence, generalization or production claim is made.

## Limitations

- Three seeds, one 128-update pass, same tiny corpus; no power, significance, held-test or generalization claim.
- QAT is FP32 fake quantization; no native INT4, optimized kernel, throughput or deployed-memory claim.
- Legacy v1 has no byte-target BPB; route diagnostics unavailable; no test outputs.
- Checkpoints/packed artifacts remain private; only hashes/bytes/metadata are published.
- No source edits, installs, downloads, transfer, tuning, retries or next task.

## Handover

Validator command:

```bash
python3 tools/rep/validate_result.py experiments/results/T0043/attempt-001 \
  --task T0043 \
  --source 0063ace5570439fd95f783f4cdbf76ee3822e156 \
  --checks environment,matched_runs,analysis,handover
```

Validator output is reported in the PR body. T0043 remains open; no merge, closure or next task.
