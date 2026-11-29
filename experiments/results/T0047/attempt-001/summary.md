# T0047 attempt-001 — expert locality recovery and independent PPC CUDA learning

Task T0047 (IMP+VAL), issue #157. Instruction `7e7987a8d37029d76b2b49b6b00cf1a6934b0be2`; tested `47216596c544c84a2a3e282a3a1035656c55458c`; branch `research/T0047-locality-recovery-attempt-001`. Overall: **passed** — zero-forward saved-activation hardware recovery, exact T0046 PPC reproduction and six matched CUDA runs completed. No test metric, source-model edit, full offload, native INT4 or automatic retry.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| trace_recovery | passed | `trace-recovery.json`, `recovered-routing.json`, `recovered-locality.json` |
| cpu_qualification | passed | `cpu-qualification.json`, `hardware-tests.txt`, `cpu-tests.txt` |
| checkpoint_identity | passed | `recovered-checkpoint-identity.json`, `recovered-artifact-inventory.json`, `recovered-activation-inventory.json` |
| routing | passed | `recovered-routing.json`, `trace-recovery.json` |
| locality_replay | passed | `recovered-locality.json`, `trace-recovery.json` |
| hardware_measurement | passed | `hardware.json`, `hardware-run.json`, `hardware-failure-*.json` |
| corpus_reproduction | passed | `corpus-reproduction.json`, `archive.json`, `build-summary.json`, `provenance.json` |
| cuda_learning | passed | six `run-*.json`, six `initial-*.json`, `learning-analysis.json`, `checkpoint-inventory.json` |
| handover | passed | `summary.md`, `execution.log`, `source-files.json` |

## Hardware recovery

- Saved activation sample `299579 B` SHA `ee6781fe…`; P checkpoint `d9d80db7…`; packed artifact `d7046bf4…`.
- Two pre-measurement failures were preserved (checkpoint-wrapper KeyError; unsynchronized event read). The durable partial retained 10 measured iterations.
- Resumed only the remaining 34 formats: 12 experts × 3 formats × (1 warmup + 5 measured) = **216** total / **180** measured, **0 model forwards**.
- All outputs finite and within per-element `1e-5 + 1e-5*abs(ref)`; strict CPU/device decoder agreement `<=1e-6`; extra GPU peak `37,953,536` B.
- Mean FP32 transfer/compute/total: `0.308051` / `0.124307` / `0.476047` ms for expert 0/0. CPU decode dominates its format; per-expert/format values in `hardware.json`.

## Corpus reproduction

- Official archive `2005-2007-tei.zip`, `1,500,327,515 B`, SHA `578892db…`; current rights page `34,923 B`, SHA `f8ba3beb…`, public-domain text / CC BY annotations.
- Isolated tokenizers `0.22.2`; deterministic 24-document selection, 6,052,538 text bytes, five test documents dropped whole for cap.
- Exact T0046 identity reproduced: manifest `314eacee…`, tokenizer `1c7f0abc…`, table `9f34fb9c…`, counts 2,051/76/99, 51,394,412 B; provenance `99f74fea…` verified; test audit only.

## Six matched CUDA runs

| Run | Initial NLL | Final NLL | Final BPB | Valid | NTP labels | Wall s | Updates s | Val s | Peak alloc B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S-seed42 | 9.778346907 | 6.452714885 | 1.856787906 | 339,013 | 338,237 | 182 | 167.868 | 3.894 | 927,405,056 |
| D-seed42 | 9.782625833 | 6.630480894 | 1.907878366 | 339,013 | 338,237 | 40 | 29.648 | 0.876 | 679,107,072 |
| D-seed43 | 9.832594680 | 6.719552830 | 1.933410749 | 335,512 | 334,741 | 40 | 29.599 | 0.894 | 679,847,936 |
| S-seed43 | 9.769745713 | 6.561880905 | 1.888039026 | 335,512 | 334,741 | 181 | 168.888 | 3.899 | 929,312,768 |
| S-seed44 | 9.748380240 | 6.498016030 | 1.870057001 | 337,287 | 336,513 | 183 | 170.124 | 3.987 | 929,653,760 |
| D-seed44 | 9.820509348 | 6.636914464 | 1.909731191 | 337,287 | 336,513 | 39 | 29.434 | 0.896 | 679,107,072 |

All six: 768 updates, matched labels/order within seed, 12 checkpoint writes, finite model/optimizer. Paired S−D final NLL mean `-0.158112123` (median `-0.157671924`, sample SD `0.019437526`, range `-0.177766009..-0.138898434`); BPB mean `-0.045378791`. Descriptive only; no significance, equivalence, causal superiority or hardware ranking. Cross-device T0046 context is confounded.

## Limits and handover

- Analytical per-block MACs unavailable in the current real-stream harness; no compute-match claim.
- Hardware measurements are isolated expert microbenchmarks, not full-model offload, SSD, native INT4 or end-to-end throughput.
- No test metric, source-model edit, install outside isolated tokenizers, download other than one reviewed archive, or automatic retry.
- Validator command:

```bash
python3 tools/rep/validate_result.py experiments/results/T0047/attempt-001 \
  --task T0047 \
  --source 47216596c544c84a2a3e282a3a1035656c55458c \
  --checks environment,trace_recovery,cpu_qualification,checkpoint_identity,routing,locality_replay,hardware_measurement,corpus_reproduction,cuda_learning,handover
```

T0047 remains open; no merge, closure or next task.
