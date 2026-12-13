# T0101/001 — recurrent expert diversity and conditional depth

**Task:** T0101/001 · issue #335 · **Class:** IMP+VAL
**Instruction commit:** `4e2373637fc2f1825cec15473230c0bd795ff4f3`
**Tested/source commit:** `532e00c49144b723812e7190d8d3f4af339c63c1`
**Host:** Apple M4, 16 GiB, macOS arm64 · **Device:** CPU
**Attempt:** 001 · **Status:** **failed**
**UTC start/deadline:** 2026-12-13T18:58:28Z / 2026-12-13T21:22:55Z

## Outcome

This screen measures whether the second recurrent pass changes expert routing in a way associated with its NLL gain, and whether R1 confidence can selectively skip R2 at matched quality. It is offline and hypothetical; no adaptive decoder is implemented and no latency or default claim follows.

## Routing diversity

Per-layer 0/1/2 overlap, Jaccard, entropy/load/utilization, selected weight and margin changes, and the 100-permutation shuffled reference are in `routing.json` and `shuffled.json`.

## Selective-depth candidates

| checkpoint | candidate | EN exit | PL exit | pooled Δ BPB | upper 95% | gate |
|---|---|---:|---:|---:|---:|---:|
| - | - | - | - | - | - | - |

Exploratory gate any_pass: **False**. The gate requires a one-sided 95% upper bound <=0.005 pooled and <=0.01 per language, with at least 25% assessment exits per language. All candidates are reported; this is not a multiple-testing confirmation.

## Verification

- Checks: `{"cost_model": "blocked", "diversity": "passed", "identity": "passed", "panel": "passed", "parity": "passed", "preservation": "passed", "privacy": "passed", "regression": "blocked", "resource_safety": "failed", "routing_oracle": "passed", "selective_quality": "blocked", "split_integrity": "passed", "uncertainty": "blocked"}`
- Worker stop: `{"detail": "'list' object has no attribute 'sum'", "finished_utc": "2026-12-13T18:59:19Z", "reason": "AttributeError", "status": "failed"}`

## Limitations

- One seed, one T512-trained partial trajectory, prose dev only.
- Token-wise selection ignores recurrent state/cache dependence and actual implementation cost.
- Routing associations are not causal routing benefit.
- No 1B, long-context, production, latency or general claim.

## Next action

No merge, adoption, default change, adaptive decoder or automatic next task. A follow-up requires a reviewed specification and owner authorization.
