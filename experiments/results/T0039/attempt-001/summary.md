# T0039 attempt-001 — strict W4A32 codec and scheduled QAT qualification

Task T0039 (IMP), issue #136, parents #130/#126/#7/#85. Base/instructions `c20aa36a51296a46344cfb26c98eed4ce601dfee`; tested implementation `05d7465b9ef84bf58c5e8a2413fc73e76d767fa2`; branch `feat/T0039-qat-schedule-attempt-001`. Overall: **passed** — strict torch-free codec, atomic wrapping, fixed PTQ/from-start/late schedules, checkpoint identity, CPU gates and four bounded synthetic CUDA updates passed. No real data, native INT4, FP8 combination, install, default adoption, merge or learning claim.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `preflight.json`, `source-files.json`, `execution.log` |
| decoder | passed | `decoder.json`, `codec-tests.txt`, `t0037-fixture.json` |
| wrapping | passed | `wrapping.json`, `cpu-tests.txt`, `execution.log` |
| schedule | passed | `schedule.json`, `schedule-*-run.json`, `cpu-tests.txt` |
| cuda | passed | four `run-*.json`, `cuda-comparison.json`, `execution.log` |
| handover | passed | `summary.md`, `execution.log`, `source-diff.patch`, `source-files.json` |

## Strict decoder

- `src/splot/qat_codec.py` is a self-contained stdlib module and loads without torch.
- Exact canonical schema/order/version/group; exact non-bool integers; nonempty sorted unique safe ASCII names; no unknown fields or duplicate JSON keys.
- Header, tensor, dimension, count, parameter and payload bounds are checked before allocation/materialization.
- Canonical derived lengths, zero tails, zero final pad nibble, code `-8`, invalid scales, scale/dequant overflow, truncation and trailing bytes all raise `ValueError`.
- **13/13** adversarial tests passed. The 597-byte T0037 fixture decodes strictly and the new encoder reproduces its exact bytes and SHA-256.
- Nano artifacts of 10,627,991 B and 96 tensors strict-decode for both seeds.

## Atomic wrapping

- The whole physical routed-expert inventory is validated before mutation: chunk64 SPLOT, all `gate`/`up`/`down` linears, FP32 finite 2-D weights, unique names, no module/weight aliases and no existing wrapper.
- Wrapping is transactional with full rollback on exception; reapply is rejected; remove is idempotent; no stale cache.
- **96** physical linears selected: 18,874,368 / 36,763,620 weights (51.3398%). Shared experts, router, attention, norms, embeddings/head, recurrence state and MTP remain FP32.
- State_dict keys, parameter object ids, FP32 masters and optimizer partition remain unchanged. STE, finite checks and dormant-expert behavior retain coverage. Component/atomic/deployed suite **16/16**.

## Schedule

- Fixed `total_updates`; zero-index `switch_update`; `switch_update == total_updates` is PTQ, `0` is from-start, `floor(0.9*total_updates)` is late.
- PTQ never installs a wrapper during training and exports/evaluates the same packed format after the final update. QAT schedules install wrappers exactly at the switch.
- Exact resume before/at/after switch and late `9+1` reproduce continuous runs for model/optimizer/RNG/non-timing history/validation/packed SHA/deployed validation.
- Schedule is in config and checkpoint identity; cross total/switch/policy/precision mismatch and steps-over-budget are rejected before mutation.
- Tiny CPU fixtures: from-start 4, PTQ 4, late 10. Master NLL: 5.280428906705 / 5.280620209714 / 4.726163904718; deployed NLL: 5.280182209421 / 5.280584984637 / 4.726174415426. These are diagnostics only; no cross-mode loss acceptance gate.

## Footprint

| Item | Value |
|---|---:|
| Selected tensors | 96 routed-expert linears |
| Selected parameters | 18,874,368 / 36,763,620 (51.3398%) |
| Selected ideal bytes | 10,616,832 |
| Selected packed bytes | 10,627,991 |
| Unselected FP32 bytes | 71,557,008 |
| Mixed theoretical weight bytes | 82,184,999 |
| Whole-model ideal if all W4A32 | 20,679,537 |
| Packed SHA-256 seed42 / seed43 | `bed3b5a0d129edf52d7222eb9a8530b8f7367f59a85e7338b733a5c4fed58aca` / `5458e4706470110e9892eac18a4d5371c30e0b260c9dd18b6a42b29b1c2a0221` |

Mixed bytes are selected packed + unselected FP32 parameters, not deployed or runtime memory. Artifacts/routes remain private; only metadata and hashes are published.

## CUDA (four fresh processes, one complete update each)

| Seed | Arm | Loss total | End-to-end s | Peak allocated B | Peak reserved B | QAT tensors |
|---:|---|---:|---:|---:|---:|---:|
| 42 | reference | 9.808839798 | 0.538417 | 754,585,600 | 853,540,864 | — |
| 42 | QAT | 9.802150726 | 0.576916 | 905,583,616 | 1,002,438,656 | 96 |
| 43 | reference | 9.772180557 | 0.534925 | 754,588,160 | 853,540,864 | — |
| 43 | QAT | 9.771315575 | 0.579767 | 905,583,104 | 1,004,535,808 | 96 |

All four exit 0; finite model/optimizer/gradients; identical physical inventory `36,763,620`; QAT applied once for QAT arms; strict decode passed for both QAT artifacts. Natural route top2 agreement is `85.7421875%` / `87.109375%`, diagnostic only; loads/margins are in `cuda-comparison.json`. No route-equality, speed, memory-saving, native-kernel, cross-mode loss or learning claim is made.

## Process notes and limitations

- The start check found zero open PRs. A T0038 draft result PR (#138) appeared after the start; it is an independent Mac task, not an integration PR, and was untouched.
- No required CUDA process failed, no retry or corrective rerun occurred, and no source changed after the first CUDA process. Each process emitted the existing routing-stats `requires_grad`-to-scalar warning; it is diagnostic, not a gate failure.
- One synthetic update per fresh process, two seeds; tiny CPU schedule fixtures are 4/10 updates. No convergence, held-test, generalization, energy, native INT4, deployed-memory or QAT-superiority claim.
- No real corpus, real checkpoint, package installation, FP8 combination, test evaluation, default change or merge.
- Scan remains default; native FP8 and BF16 paths are unchanged.

## Handover

Validator command:

```bash
python3 tools/rep/validate_result.py experiments/results/T0039/attempt-001 \
  --task T0039 \
  --source 05d7465b9ef84bf58c5e8a2413fc73e76d767fa2 \
  --checks environment,decoder,wrapping,schedule,cuda,handover
```

Validator output is reported in the PR body. T0039 remains open; no merge, closure or next task.
