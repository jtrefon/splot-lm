# T0056 attempt-001 — independent corpus reproduction, real bridge and conditional 10M

**Task:** T0056 IMP+VAL, attempt 001; issue #182; merged C0011.
**Instruction commit:** `9e052348252e074fc02a754ef4ba49b88ad1f37a`.
**Tested/source commit:** `5316c5527ddc793ba64b5c74539527417a99ebad`.
**Branch:** `research/T0056-independent-corpus-10m-attempt-001`.
**Device:** Linux RTX 4090, FP32, B8/T512, seed 42.
**Outcome:** **passed with descriptive limitations.** The independently verified
subset, real v4 adapter, tokenizer, finite/resume preflight and conditional 10M
paired qualification completed. No test metric, production tokenizer freeze,
100M run, architecture adoption, statistical superiority or causal claim.

## Checks
| Check | Status | Evidence |
|---|---|---|
| environment | passed | environment.json, execution.log |
| source_registry | passed | source-registry.json |
| reproduction | passed | reproduction.json, adapter-validation.json |
| stream_schema | passed | stream-schema.json |
| integrity_resume | passed | integrity-resume.json, resume-check.json |
| corpus | passed | corpus.json, real-bridge-check.json |
| backend_qualification | passed | backend-qualification.json |
| matched_learning | passed | matched-learning.json, run-S-summary.json, run-D-summary.json |
| routing | passed | routing.json, routing-*.json |
| cost | passed | cost.json |
| handover | passed | summary.md, execution.log, cpu-tests.txt |

## Independent reproduction
- Target T0053 manifest: **11,245 documents / 65,459,674 B**; target manifest
  `38e67a2e…46bbaa1`.
- Acquisition: **12,681 raw items**, exactly T0053's raw item count; total text
  within 35 B of 86,055,830 B.
- Re-ran admission/components/selection: **11,392 admitted / 7,168 components /
  11,245 selected**; split counts matched exactly (train 7,514, validation 2,148,
  test 1,583).
- All target doc IDs, components, groups, revisions, record IDs and item hashes
  matched after pinning TLDR `0071ecb5…`.
- **8 USGS/NASA PDF-derived records** differed by 44 net bytes under the
  independent Linux pdftotext extraction. They are explicitly excluded, not
  rewritten. Retained **11,237 documents**, every field/content hash matching.
- New provisional BPE16k refit: 52,360,221 train bytes, **13,731,719 tokens**,
  3.813 B/token, zero UNK, zero roundtrip failures, complete byte alphabet.
  This is a new artifact identity, not the T0053 frozen tokenizer.

## Real bridge and corpus
- v4 adapter preserves original `source_id`, `doc_id`, `component_id`, original
  group in document metadata, family keys, **raw item hash separate from
  normalized content hash**, item-specific source pins, rights/evidence and
  sealed test. Block scheduling uses `component_id|source_id`; original group is
  retained in document metadata.
- Counts: train **30,139 blocks / 13,731,719 content targets**, validation
  **1,689,294**, test **1,667,698 sealed** (1,581 documents/4,183 blocks).
- Test never exposed/evaluated. Real CPU/CUDA finite route/gradient preflight and
  exact 4-step CUDA resume passed.
- 11/11 synthetic v4 tests; synthetic V8192/16384/32768 qualification retained
  from T0054.

## Conditional 10M matched qualification
- Whole-batch plan: **2,618 updates / 10,006,190 unique content targets**,
  10,027,359 NTP labels each, no repeated block, identical order
  `abb1338a…` for both arms.
- SPLOT Nano FP32 chunk64 R2 all opt-ins off; dense GQA control ideal forward
  MAC ratio **0.99964** (tolerance 0.2%).
- Full validation before/after; milestone checkpoints at
  **1.0M / 5.0M / 10.0M** content targets plus final, atomic and hashed.

| Item | SPLOT | Dense |
|---|---:|---:|
| Final BPB | **1.603152** | **1.736223** |
| Final NLL | 3.878744 | 4.200700 |
| Step sum | 1419.630 s | 266.448 s |
| Wall | 1834.688 s | 687.485 s |
| Parameters | 36,763,620 | 32,381,440 |
| Peak reserved | 5,020,581,888 B | 3,084,910,592 B |

- ΔBPB S−D **-0.133070**; SPLOT update time is **5.33×** dense.
  One seed, provisional mixture and tokenizer; descriptive only. No frontier,
  equivalence, statistical superiority or adoption claim.
- Per-domain/language, source and group BPB, MACs and checkpoint hashes are in
  matched-learning.json.

## Routing
- Fixed 16-block held-validation probes at init, 1M, 5M and 10M.
- 104 aggregate rows per milestone over pool/pass/domain/language/source/group:
  assignments, router weight shares, entropy, margin, dead experts, effective
  load and same-document temporal overlap/coactivation proxy.
- No per-token routes, text or tensors published; no forced routing or causal
  specialization claim.

## Limits
- Eight PDF-derived records excluded; v4 block counts differ from the exact T0053
  target while retained document content/counts match.
- T0053 source/domain/language composition is confounded; 11 training domains,
  education held-only, code-language cell empty.
- Current evidence-page hashes differ from 268 T0053 archived pins; archived target
  pins are retained and current pages were not silently substituted.
- One seed, provisional 10M qualification; no 100M, test quality, production
  tokenizer freeze, architecture/default adoption or merge.
- Raw text, tokenizer table, weights, activations and checkpoints remain private.

## Proposed next action
Review the descriptive 10M result and decide whether the provisional corpus /
tokenizer are sufficient for a separately authorized next stage. Do not treat
this as a production freeze or frontier claim.
