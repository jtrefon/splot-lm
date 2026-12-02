# T0087 attempt-001 — repaired materialized shard, not qualified to 110M

- **Issue:** #264; source `ebe5664`; reviewed main `ebf441b`.
- **Status:** **blocked/partial**; no training.

## Actual materialized shard

The T0082 raw corpus was repaired by excluding DGT (empty rights digest), CPython (508-doc original repo family spanning splits) and NASA (unresolved rights), then rebuilt as a new v4 stream with the pinned BPE16k tokenizer.

| Quantity | Actual | Gate |
|---|---:|---:|
| Packed train content targets | **30,674,542** | ≥110,000,000 |
| Shortfall | **79,325,458** | 0 |
| Train content bytes | 112,083,552 | — |
| Shared train/val domains | **10** | ≥8 |
| PL / social / PPC train shares | 58.92% / 47.41% / **38.12%** | 35–65% / ≤50% / ≤25% |
| Held PL / EN validation bytes | 1,667,590 / 956,322 | ≥100,000 each |
| Held panel | 160 blocks / 10 domains | frozen |

The stream manifest, registry, panel and counts are frozen. The shard fails the 110M target and the PPC ≤25% token cap; it is therefore **not qualified**. No new-source increment was completed in this attempt.

## Exclusions

- DGT: 6,438 train / 436 validation / 431 test documents — inherited empty rights digest.
- CPython: 341 / 71 / 96 — original repo family spans train/validation/test.
- NASA: 2 / 2 / 1 — unresolved contractor/third-party rights.

No sealed test text was read; no model training, adapter work or default adoption. This is an actual materialized increment, not an audit-only handover, but it does not satisfy the 110M qualification gate.

## Next

Acquire new compatible PL/EN sources, integrate them with a resumable ledger, and trim PPC/social by actual packed tokens; then rebuild and requalify.
