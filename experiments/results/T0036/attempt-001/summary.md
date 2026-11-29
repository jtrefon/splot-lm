# T0036 attempt-001 — bounded real corpus and train-only tokenizer binding

Task T0036 (IMP+ANA), issue #129, parents #124/#8/#85/#10. Instruction/base `e3bbf4188813e3acf65ddffd8da31f00b15038c2` (merged #131); tested implementation `c897157f336568df5ac890f0f6f6f5890440cdbf`; branch `feat/T0036-real-stream-attempt-001`; draft PR #133. Acquisition window 2026-11-29T08:14:42Z–08:17:41Z; final local evidence sequence from 08:22:21Z.

**Outcome:** **passed locally as a bounded real-corpus and tokenizer-binding handover**. Corrected producer preallocation, froze an author-disjoint 8/4/4 EN/PL registry, acquired 16 lawful official sources, fit a train-only V16,384 ByteLevel BPE, constructed a private stream-v1 corpus, and reconciled it with the primary verifier and independent auditor. No package install, GPU, model training or test evaluation.

## 1. Preflight and scope

- PR #131 merged at `e3bbf4188813e3acf65ddffd8da31f00b15038c2`; zero open integration PRs verified before branch creation.
- Concurrent T0037 PR #132 appeared at 2026-11-29T08:22:12Z; unrelated and untouched.
- Local macOS 27.2.1 arm64 Apple M4, 10 cores / 17,179,869,184 B RAM, CPU only.
- Stdlib/evidence runtime CPython 3.15.2; tokenizer runtime `/usr/bin/python3` CPython 3.9.6 with existing `tokenizers==0.22.2`; torch absent.
- No install, GPU/MPS, training, test evaluation, uploads of raw/derived corpus or tokenizer artifact, or v1/v2/CLI change.

## 2. Producer preallocation correction

- `_sources` validates all source types/lengths and the aggregate 128 MiB cap before content UTF-8 decode.
- `_segments_preflight` validates segment type, intervals, token length/type/range and token-byte total before `_documents` or `_pack`; token length is checked before tuple conversion.
- `_pack_plan` computes per-split blocks and packed positions before packing structures; planned counts must match final counts.
- `_documents` caches full-document SHA/UTF-8 by source interval.
- Adversarial tests instrument `_documents`/`_pack` and a non-iterable oversize token sequence to prove early rejection.
- T0032 manifest `24c677ce…5a3dba` remains byte-identical; 44 local tests pass.

## 3. Frozen registry

`research/data/source-registry-T0036.json`/`.md` freeze **16 author-disjoint families**: 4 EN + 4 PL train, 2 EN + 2 PL validation, 2 EN + 2 PL test. Faraon was dropped; Prus is train-only. The known T0034 Prus train/test overlap is eliminated. Cross-split author overlap: **none**.

Multi-volume Wolne Lektury book XML manifests were resolved to the official volume XMLs before extraction; no work, author or split was substituted. The normal single-volume book XML is retained where it contains the full text.

Rights: Standard Ebooks CC0 production/underlying public domain; Wolne Lektury public-domain text with separately licensed annotations/motifs excluded. US/EU/Polish territory caveats, not legal advice. Exact revisions and freeze methods are in the registry and acquisition manifest.

## 4. Acquisition, extraction and dedup

| Item | Value |
|---|---:|
| Sources / part requests | 16 / 343 |
| Raw bytes | 17,526,608 |
| Extracted content bytes | 14,523,377 |
| Corpus output bytes | 76,754,232 |
| Private total (source + corpus) | 108,804,217 B of 128 MiB |
| Max raw / content file | 2,734,087 / 2,102,239 B |
| Input / kept paragraphs | 60,993 / 60,443 |
| Exact / normalized duplicates | 483 / 67 |

13-word-gram cross-split overlap was **0.0** for train, validation and test (threshold 0.1%). No test text was inspected beyond automated integrity/extraction. Raw/content and token arrays remain private and are not published.

## 5. Tokenizer binding

- Existing HF Tokenizers `0.22.2`, ByteLevel BPE, no normalization, no prefix space.
- Train-only deterministic sample: 4,194,301 B / 18,457 paragraphs from the 8 train families.
- Vocabulary: **16,384** (8 reserved IDs + 16,376 content IDs); complete 256-byte alphabet; no artificial padding.
- Round-trip verified on all **60,443** extracted paragraphs, including Polish diacritics; token-byte concatenation equals source UTF-8.
- Tokenizer artifact: 1,163,263 B, SHA-256 `c56f7e2781f4a74937a75fbf3103c4dbbe01117b6d272c7b2857ae82b3d2e85c` (private).
- Token-byte table SHA-256: `936a8e5c814e35be7fe1ac6898f23ff32f5d3454f80a78489bc19fbf06daa8d1`.
- 16,105 distinct content tokens occur in the bounded corpus; the remaining learned vocabulary entries are not artificial padding.

## 6. Private stream-v1 corpus

Manifest **`9a77fb287951d852ea037cf47fecc04aa7f9ab0c52f0adddd2c6deb07f02daa3`**.

| Split | Blocks | Valid tokens | Content tokens |
|---|---:|---:|---:|
| train | 1,767 | 771,065 | 746,695 |
| validation | 95 | 41,063 | 39,853 |
| test | 94 | 40,622 | 39,752 |
| total | 1,956 | 852,750 | 826,300 |

- Generated files: 76,754,232 B (cap 128 MiB); 13,225 segments; <=20,000 documents; <=1.6M positions.
- Train content is **746,695** vs the 800k aim; Time Machine's 53,065-token shortfall is reported, not oversampled.
- Write / load / audit: 3.546 / 2.287 / 2.429 s; total process 14.450 s.
- Peak RSS: 380,796,928 B (explicit in-memory `StreamSpec` build).
- Primary verification and independent audit counts match; **94 test blocks audited, 0 exposed**; `iter_blocks`/`iter_targets` refuse test.
- Validation target verification: 40,458 targets; constant-NLL 0.5 arithmetic BPB 0.1880014304 is synthetic only, not a model result.
- Private-storage durability rechecked after construction: 32 raw/content files, 343 part files, tokenizer artifact and 42 dataset files verified by size/SHA-256; available only in private scratch.

## 7. Tests and hosted CI

- Local: **44/44** tests (stream 13, corpus adapter 6, v2 verifier 19, v2 producer 6); py-compile and diff-check pass.
- Hosted CPU: implementation run [46242381724](https://github.com/jtrefon/splot-lm/actions/runs/46242381724) **success**; evidence run [46242641087](https://github.com/jtrefon/splot-lm/actions/runs/46242641087) **success**.
- Full local `ci_cpu.py` is not runnable because torch is absent; hosted CPU is the complete CPU gate.

## 8. Limitations and disclosures

- Real corpus is private; only metadata, hashes, counts and sanitized summaries are published.
- Wolne Lektury upstream XML is mutable; current local SHA-256 values are the frozen snapshots and differ from historical T0016 pins where upstream changed.
- The initial Wolne book XML for three multi-volume works was a volume manifest; it was resolved to official volume XMLs before extraction and is documented, not a silent substitution.
- Train content is 746,695, below the 800k aim because Time Machine is a short novella; no oversampling or cap relaxation.
- The build holds explicit sources/segments in memory; peak RSS is reported. It is not an unlimited streaming acquisition engine.
- No model training, test metrics, quality, generalization or training-input approval.
- Concurrent T0037 PR #132 appeared after the zero-PR preflight; unrelated and untouched.
- No merge, closure or next-task launch; no shared roadmap/state edit.

## 9. Handover

Evidence: acquisition manifest (official URLs, revisions, rights, per-part hashes, retrieval times), tokenizer summary (artifact/table hashes, sample/round-trip counts), corpus identity (manifest/counts/shards/selection), independent audit, corpus verification, producer preallocation checks, negative-case matrix, implementation/source/registry/schema hashes, environment, metrics, execution log and exact source diff.

Validator:

```bash
python3 tools/rep/validate_result.py experiments/results/T0036/attempt-001 \
  --task T0036 --source c897157f336568df5ac890f0f6f6f5890440cdbf \
  --checks environment,producer,registry,acquisition,tokenizer,audit,handover
```

Output: STRUCTURALLY VALID: passed (not scientific acceptance). No merge, closure or next-task launch.
