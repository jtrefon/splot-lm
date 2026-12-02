# T0085 attempt-001 — independent T0082 corpus audit (blocked data-only)

- **Task:** T0085 DATA+IMP+EXP+VAL, issue #257, D0049/#8/#85/#89/#90/#10.
- **Tested source:** current branch based on reviewed main `75a1b561854488223232b30a8a02246c4c49820f`.
- **Status:** **blocked** before training. No 25/50/100M arm was started.
- **Reason:** the only local qualified candidate (T0082) fails the T0085 reuse gate; no independently qualified ≥110M replacement was completed in this attempt.

## Audit result

| Gate | Actual | Required |
|---|---:|---:|
| Train-only BPE16k content targets | **40,783,809** | ≥110,000,000 |
| Shortfall | **69,216,191** | 0 |
| PL / social / PPC train shares | 45.42% / 46.76% / 23.15% | 35–65% / ≤50% / ≤25% |
| Cross-split transitive components | **1** (508 CPython docs) | 0 |
| DGT licence pins with empty-byte digest | **3 of 3** | 0 |
| T0084 production adapter qualified | **no** | yes |

The T0082 gate error is confirmed: its reported 33.9M/50.80%/48.81%/20.86% used aggregate all-split numerators over train bytes. The corrected train-only accounting is 40,783,809 targets with PL 45.42%, social 46.76% and PPC 23.15%. Even with the corrected denominator it remains far below 110M.

The transitive family audit used original family keys without split-prefix rewriting. It found one 508-document CPython component spanning train, validation and test; the T0082 split-prefixed group IDs therefore did not prove split isolation. All three DGT source pins carry `e3b0c442…` (SHA-256 of the empty byte string), so the DGT item rights evidence is unresolved. The T0084 adapter report explicitly did not qualify the production BPE16k/checkpoint interface.

## Decision

The T0085 corpus gate is not met and the production evaluation gate is not qualified. No matched SPLOT/dense 25M/50M/100M training, capability probes, checkpoint curves or architecture frontier are claimed. This is a data-only blocked handover with exact gaps; it does not replace T0082 evidence or claim a qualified 100M corpus.

## Next work required

1. Rebuild with train-only accounting, original unsplit family keys, and a nonempty per-item DGT rights digest (or exclude DGT).
2. Acquire/qualify enough additional lawful bilingual material to reach ≥110M actual unique train targets, with social ≤50% and PPC ≤25% by tokens.
3. Qualify the production BPE16k/checkpoint adapter and freeze capability probes.
4. Only then start the fresh matched I0/dense 25/50/100M trajectory.

No test evaluation, default adoption, merge or next task.
