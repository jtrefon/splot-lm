# T0087 attempt-004 — anchored MTP, constrained bilingual schedule and targeted growth

Task/attempt: T0087 / attempt-004. Issue: #264. Task commit `f50a89faedb1ed73d2a263d5fa0e23068457b7a4`.
Tested source `1bdc330d2d47569d935a1cebff2c69fdead2df6c`. One tested PR; no merge, pretraining or default adoption.

## Stage A — full-depth anchored MTP

Implemented opt-in anchored greedy D2 in `src/splot/fast_decode.py`: target R2
argmax first, target R2 offset-2 second, both core passes retained, no shallow
coda, and prefix/readout/offset-2 identity bound and fail-closed. The six pinned
T0082 A2 checkpoints (I0/I1 × 6M/12M/24M) match bytes, SHA-256, model digest,
config, tokenizer, manifest and panel identity. Real-checkpoint CPU exactness
passes for D0, shallow D2 and anchored D2, including forced rejection, EOS,
budget 0/1/2, document reset, future perturbation, rollback/continuation and
cache identity.

Paired CUDA cost is **blocked**: `Failed to initialize NVML: Driver/library version mismatch
NVML library version: 580.196`.
No timing gate is claimed. The benchmark harness is ready for a working device.

## Stage B — constrained allocation and ordered blocks

The rejected fixed language-by-domain quota plan is preserved. A capacitated
transportation solver now satisfies declared language and domain marginals
without inventing fixed joint cells. On the attempt-003 reservoir it correctly
fails closed with a **29,864,135**
token domain shortfall. The corrected per-cell selection and token-deficit fair
block order produce an exact ordered schedule with at most one causal prefix
mask per cell.

Final plan: **100,000,000** content targets,
199,398 blocks, 199,413
segments, plan hash `bdfed2b1ff0857e9410ca60da9c2c0a9aa1d3e764312b92947ecf751efd1d5bd`, ordered-block hash
`f60100b66aab9b4811414bd07105023025d2925418696d685522327131ed009e`. Independent shard reconstruction
passed.

## Stage C — targeted acquisition and admission

New/materialised items: **10,201** documents /
**50,004,773** BPE16k tokens. Sources include
OpenStax Attribution titles re-qualified against the official CMS license and
pinned PDF hashes, Project Gutenberg public-domain books, Kubernetes/Docker
technical documentation under their repository licenses, the NKJP 1M CC BY
subcorpus, and additional DGT-TM Polish volumes under EU reuse. DGT historical
empty-pin residual: **resolved**. NC-SA, ambiguous,
unresolved and cross-split items remain excluded.

Admission: **201,271,233** unique
train content targets / 675,621,129
bytes; PL natural share **0.3896**; PPC train token share
**0.0469**; social token/byte share
**0.1938/0.2359**;
held PL/EN **6,819,540/11,868,387**
natural bytes; **11** shared domains. Gate
passed.

Family isolation, exact/normalized/near dedup and independent lineage are
reported in `family.json`, `lineage.json` and `admission.json`. Sealed test text
was never opened.

## Limits

Stage A paired timing is device-blocked. The corpus remains life-science and
literature heavy; the balanced plan selects the declared language/domain
marginals but does not claim a general-purpose web distribution. New Polish DGT
text is legal/technical and is used for the bilingual natural-byte floor, not as
a claim of broad domain balance. No model quality or training claim is made.

## Evidence

`result.json`, `checkpoint-identity.json`, `anchored-exactness.json`,
`paired-cost.json`, `plan.json`, `acquisition.json`, `admission.json`,
`family.json`, `rights.json`, `lineage.json`, `corpus-summary.json`,
`environment.json`, `resource.json`, `metrics.jsonl`, `code-manifest.json`,
`source-diff.patch`, `stage-ledger.json`, `tests.txt`, `execution.log`.
