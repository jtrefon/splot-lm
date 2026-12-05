# T0090 attempt-007 — conservative Engram address identity and collision frontier

Task: #275 / T0090, IMP+VAL, C0042/D0048. Attempt: 007.
Instruction/task commit: `a2eb66de126917adad1fcc80bda9008f450e58cb`
(spec blob `06d13b0cbb61d4c7403700dd7b39d99b51caa16f`).
Source and tested commit: `ee1ec5dca4dba5cab70d83de8621331b4cc3dfbd`.
Branch: `research/T0090-engram-address-identity`.
Session window: 2026-12-05T16:25:26Z to 2026-12-05T16:46:39Z.
Evidence directory: `experiments/results/T0090/attempt-007/`.

## Outcome

**Passed** for the reviewed lightweight scope. The repository now has an
isolated off-model A0/A1/A2 address-identity prototype, independent scalar
oracle, adversarial tests and a matched collision matrix over four authored
fixtures, three prospective seeds, three row capacities, four heads and the
actual M0 `(2,3)`-order hash path.

This is a **mechanism demonstration only**. The actual-vocab audit is
**blocked** because no repository-approved production tokenizer artifact with
tokenizer JSON is present in this checkout. No learned quality, model
integration, training, device speed, tokenizer replacement or architecture
adoption is claimed.

## Preservation

The `/004` tree remains `6fe78eeff92c0434dc29a97eebaadfdc4bb080dc`;
`/005` remains `243abf3ade28c38cc34fe68ae4d712c47f8d7f2b`; `/006` is
`906529b2ffb5efcd0d30c478f8ce968ba036d21d`. The original M0 preregistration
(`6d6fdb60…`), late supplement (`cfdd91f2…`), frozen T0092 plan
(`d522db39…`) and M0 implementation files are unchanged. Historical /004–/006
index rows are byte-identical. See `preservation.json`.

## Canonical identity

- **A0** is the raw token-ID path through
  `splot.conditional_memory.CausalMemoryAddresser`.
- **A1** is a bijective identity map. It reproduced A0 rows, masks, states and
  stats in **36/36** fixture/seed/capacity comparisons.
- **A2** compares only complete, nonempty token byte strings that decode as
  strict UTF-8 under NFC. The representative is the minimum original token ID;
  ordering is stable. Incomplete fragments, unknown/special IDs, case,
  whitespace, controls and cross-token segmentation retain distinct raw
  identities.
- The synthetic vocabulary has 314 IDs: 8 specials, 256 single bytes and 50
  merged entries including a deliberate duplicate-byte pair. 177 IDs have
  complete valid UTF-8 strings; 129 single-byte entries are invalid standalone
  fragments; 12 tokens change under NFC; 13 intended alias groups cover 13
  aliased IDs.
- Identical bytes are vocabulary-identity duplicates, not an assertion about a
  real tokenizer. No NFKC, casefold, accent stripping, stemming or whitespace
  collapse is applied. `①/1`, `ﬁ/fi`, `ß/ss`, `Z/z`, ` /  `, `sad/sąd`,
  `laska/łaska`, `z/ź/ż`, `kot/kota/kotu` and byte fragments remain distinct.
- NFC/NFD pairs (`é/e◌́`, `ą/a◌̨`, `ź/z◌́`, `ż/z◌̇`, `ć/c◌́`, `ń/n◌́`,
  `ó/o◌́`, `ś/s◌́`, authored `sąd/sa◌̨d`, `Zażółć`, `gęślą`, `jaźń`) are
  intentionally equal. The full representative map and digest are in
  `canonical-map.json`.

## Independent oracle and causal boundaries

- The existing T0074 `NgramAddresser` scalar reference matched the actual M0
  addresser in **72/72** A0/A2 runs across all fixtures, seeds and capacities:
  **0 mismatches** (`address-oracle.json`).
- BOS is all-missing at position zero; the first content token has a bigram but
  no trigram; later content has both; EOS and PAD are all-missing. Full versus
  two-chunk processing is exact, and changing a future token does not change
  earlier addresses (`causal-boundaries.json`).
- A2 preserves A0 masks in all 36 matched pairs. The no-alias fixture is
  row-exact between A0 and A2 for every seed/capacity (`main` and
  `near_collision` fixture rows can differ by design).
- Segmentation is not inferred: `["są","d"]` remains different from `["sąd"]`,
  and `["ją","ć"]` remains different from `["jąć"]`.
- Map rebuild, sequence application and address output are stable in-process
  and in two fresh processes. Unicode data version is `15.1.0`; map and recipe
  digests are pinned (`determinism.json`).

## Matched collision matrix

The matrix contains **72 conditions** (4 fixtures × 3 seeds × 3 capacities ×
A0/A2), **20,160 lookups**, four heads and both orders. All seeds are reported;
no favorable seed selection was made. Intended alias groups are counted
separately from physical row collisions. Representative seed-0 counts:

| fixture | rows | arm | lookups | physical collision pairs | alias key groups | max keys/row | full-head signature pairs |
|---|---:|---|---:|---:|---:|---:|---:|
| main | 64 | A0 | 456 | 186 | 9 | 6 | 0 |
| main | 64 | A2 | 456 | 141 | 9 | 5 | 0 |
| main | 256 | A0 | 456 | 50 | 9 | 4 | 0 |
| main | 256 | A2 | 456 | 36 | 9 | 3 | 0 |
| main | 4096 | A0 | 456 | 4 | 9 | 2 | 0 |
| main | 4096 | A2 | 456 | 2 | 9 | 2 | 0 |
| near_collision | 64 | A0 | 560 | 51 | 8 | 4 | 0 |
| near_collision | 64 | A2 | 560 | 37 | 8 | 3 | 0 |
| near_collision | 256 | A0 | 560 | 13 | 8 | 2 | 0 |
| near_collision | 256 | A2 | 560 | 10 | 8 | 2 | 0 |
| near_collision | 4096 | A0 | 560 | 2 | 8 | 2 | 0 |
| near_collision | 4096 | A2 | 560 | 2 | 8 | 2 | 0 |
| no_alias | any | A0/A2 | 72 | exact parity | 0 | 1–2 | 0 |
| segmentation | any | A0/A2 | 32 | 0 | 0 | 1 | 0 |

Observed facts:

- A2 reduced physical collision pairs at the stressed 64-row capacity
  (main 186→141; near-collision 51→37) but the effect is capacity-dependent and
  not universal: main 4096 4→2, near-collision 4096 2→2, and the no-alias
  fixture remains exact. There is no forced positive threshold.
- No full four-head signature collision occurred in these fixtures; the
  signature fields are still recorded because zero is a measured result.
- Intended aliases increase interference risk even when physical collisions
  fall. This task does not measure learned quality or language-model loss.

## Cost accounting

- Compact map estimate: representative table 1,256 B, alias-group encoding
  319 B, digest 32 B, **minimum 1,607 B**; canonical JSON serialization is
  3,005 B. Token bytes remain tokenizer-owned and Python object overhead is
  excluded.
- A2 adds one bounded array fetch per token before the addresser. A0 and A2 use
  the same M0 hash calls (`heads` per lookup); the matrix recorded 20,160 hash
  calls and 2,232 mapped-token fetches.
- **No learned table is allocated** (`0` parameters/bytes). Hypothetical FP32
  table sizes are reported only for context.
- The matrix took 0.246 s of bounded CPU analysis. This is not a device-speed,
  throughput or quality claim.

## Actual-vocab audit

**Blocked.** A bounded scan of repository tokenizer/vocabulary/BPE metadata
found only study summaries, bindings and the `tokenizers` dependency lock; no
`format=splot-production-tokenizer-v1` artifact with tokenizer JSON is
available. No corpus, training data or tokenizer backend was accessed. See
`actual-vocab-audit.json`. The synthetic fixture is therefore only a mechanism
demonstration.

## Checks

- `preservation` — passed: /004–/006, preregistration, late supplement, T0092
  and M0 implementation unchanged.
- `address_oracle` — passed: 72/72 runs, 0 mismatches against T0074 scalar
  reference; actual M0 hash path used.
- `identity_parity` — passed: 36/36 A0/A1 exact comparisons.
- `canonical_safety` — passed: NFC-only aliases, forbidden lookalikes distinct,
  specials and fragments unchanged, identity map bijective.
- `causal_boundaries` — passed: BOS/EOS/PAD/document/chunk/future perturbation.
- `determinism` — passed in-process and in two fresh processes.
- `matched_collision_matrix` — passed: 72 conditions, all masks equal, aliases
  separated from physical collisions, all seeds/capacities reported.
- `cost_accounting` — passed: bounded map/lookup accounting, zero learned table
  allocation.
- `privacy` — passed: no private path/hostname/username/secret, binary, or file
  over 1 MiB.
- `regression` — passed locally at tested source: exit 0, **126 scripts / 111
  existing REP reports** (`full-cpu-ci.txt`); hosted exact-head CI is reported
  in the evidence PR and issue #275.

## First failure and reproduction note

The first full local CPU run at `ee1ec5d` failed four experiment tests because
the untracked draft evidence directory made the checkout dirty
(`run from clean checkout; put outputs outside repository`). The draft was
removed, and the clean rerun passed with exit 0, 126 scripts and 111 existing
REP reports. This was a procedural checkout-hygiene failure, not a code or
scientific gate failure; no test was changed to pass it. Reproduction: run
`python3.13 tools/ci_cpu.py` from a clean checkout.

## Limitations and recommendation

- The vocabulary and fixtures are synthetic and authored; the actual-vocab
  audit is blocked. No real tokenizer alias rate or collision frontier is
  measured.
- Only token-local NFC equality is tested. Multi-token lexical equivalence,
  cross-segmentation identity, NFKC, casefold and accent stripping are
  explicitly not inferred.
- No learned table, model, training, corpus, teacher data, accelerator, device
  timing or quality measurement was used. No default/trainer wiring or
  architecture promotion occurred.
- No full-head signature collision was observed in these fixtures; that does
  not establish collision absence at larger vocabularies or other seeds.

**Recommendation:** retain this as an isolated prototype and do not promote it
from toy measurements. A future actual-vocab audit requires a
repository-approved tokenizer artifact; any matched-learning or quality-cost
qualification requires a separate reviewed task, frozen criteria and explicit
owner authorization.

## Next action

Maintainer review of the tested evidence PR. No merge, default adoption,
architecture promotion or automatic next task.
