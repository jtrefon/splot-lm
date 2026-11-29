# T0038 attempt-001 — bounded stream training adapter and provenance closure

Task T0038 (IMP+ANA), issue #135, parents #129/#8/#85/#10. Instruction/base `c20aa36a51296a46344cfb26c98eed4ce601dfee`; tested implementation `ab96ec91ac6810cfb9995510b6a1b09987e2b99e`; branch `feat/T0038-stream-adapter-attempt-001`; draft PR #138. Local evidence sequence from 2026-11-29T09:24Z.

**Outcome:** **blocked on item-specific rights evidence; synthetic adapter and read-only provenance qualification passed.** The recovered T0036 private state is intact and hash-consistent, complete private bytes are reconciled within the 128 MiB cap, and the standalone bounded stream-v1 adapter is implemented and tested. The real-corpus adapter preflight was not run because 0/16 item-specific rights statements/digests are archived.

## 1. Preflight

- Main synchronized at `c20aa36a51296a46344cfb26c98eed4ce601dfee`; clean checkout; zero open integration PRs before branch creation.
- Local macOS 27.2.1 arm64 Apple M4, 10 cores / 17,179,869,184 B RAM, CPU only.
- Stdlib CPython 3.15.2; existing tokenizer runtime `/usr/bin/python3` CPython 3.9.6 with `tokenizers==0.22.2`; torch absent.
- No new network acquisition, install, GPU/MPS, model training, test evaluation, private transfer or CLI integration.

## 2. Provenance closure

Published sanitized drivers in `tools/pilot_stream_pipeline.py` with exact acquisition/train-only-fit/build/provenance invocations and registry/private-root arguments. Extraction/dedup/chunking remain in `tools/pilot_stream_corpus.py`; source/part identities remain in the frozen T0036 registry. No private path or corpus text is published.

Recovered T0036 private state:

| Item | Value |
|---|---:|
| Files | 444 |
| Complete private bytes | 129,662,166 B |
| Available cap | 134,217,728 B |
| Within cap | True |
| Hash failures | 0 |
| Rights archived / missing | 0 / 16 |

- 16/16 raw/content and 343/343 part files matched published sizes/SHA-256.
- Tokenizer artifact 1,163,263 B and SHA-256 `c56f7e27…b3d2e85c`; token table SHA-256 `936a8e5c…06daa8d1`.
- Corpus manifest `9a77fb28…02daa3`; read-only reload and independent audit counts match; train 758,880 NTP, validation 40,458, test 94 blocks audited/0 exposed.
- Complete bytes include parts, raw/content, tokenizer, corpus, metadata and incidental inspection files; T0036's earlier 127,494,088 B was a pre-incidental subset. T0036 peak RSS 380,796,928 B is reported from its build evidence; T0038 did not re-measure a build peak.
- The primary stream verifier's missing logical-hash comparison was found by adapter tamper tests and restored in `tools/pilot_stream.py`; T0032/T0036 valid identities are unchanged.

**Rights gap:** T0036 retained provider-level summaries/URLs but no archived item-specific statements or page digests. T0016 has item-specific assessments for eight historical families but no archived page bytes; the eight new families have only generic summaries. This is marked **blocked**, not invented or retrospectively archived. A separate reviewed acquisition/rights follow-up is required.

## 3. Standalone adapter

`tools/pilot_stream_training.py` provides a read-only, bounded adapter:

- one full stream verification plus a small train/validation byte-offset index; test shards are never indexed;
- manifest, logical, source-registry, document-metadata and tokenizer identity validation;
- actual tokenizer artifact binding by reconstructing the ByteLevel table and requiring exact dataset/manifest table equality;
- deterministic epoch order (`random.Random(seed + epoch)`) and step/batch/resume identity;
- canonical block validation, document isolation and legacy-compatible offset-1/2 labels/control masks;
- one-block/one-batch materialization with explicit index/resident memory accounting;
- train/validation-only targets, per-family/language content bytes, EOS-aware lockstep NLL/BPB with caller-supplied NLL and no invention;
- test audit counts only, never test blocks or targets.

`tools/experiment.py` was read for collate/batch interfaces but not edited; no CLI integration exists.

## 4. Synthetic qualification

Tiny synthetic fixture manifest `84476d21d87f41b29669c5cf37ac6263bab0730d158e7447118cd36098c2f791` (T12/V264):

| Check | Value |
|---|---:|
| Train / validation / test blocks | 2 / 1 / 1 |
| Label/mask blocks checked | 3 |
| Validation targets | 4 |
| Constant-NLL BPB | 0.721347520444482 |
| Artifact binding matches | True |
| Test blocks exposed | False |

The constant-NLL BPB is arithmetic only; no model NLL is invented and no model/test metric is produced.

## 5. Real preflight status

**Blocked.** The read-only T0036 integrity check passes, but the adapter was not opened on the real corpus and no real block/target preflight ran because the item-specific rights gate is not clear. The real corpus remains private and not training input.

## 6. Tests and hosted CI

- Local **56/56** tests: stream 14, adapter 7, pipeline 4, corpus 6, v2 verifier 19, v2 producer 6.
- Hosted CPU: implementation run [46247360005](https://github.com/jtrefon/splot-lm/actions/runs/46247360005) **success**; evidence run [46247603647](https://github.com/jtrefon/splot-lm/actions/runs/46247603647) **success**.
- Full local `ci_cpu.py` is not runnable because torch is absent; hosted CPU is the complete CPU gate.

## 7. Limitations and disclosures

- Real-corpus training adapter preflight is blocked on archived item-specific rights evidence; synthetic qualification is not training approval.
- Private corpus/tokenizer/token IDs/test content are not published; only hashes, counts, URLs, rights metadata and sanitized summaries are present.
- Complete private bytes include incidental inspection files; peak RSS is T0036 build evidence, not a T0038 re-measurement.
- The adapter remains read-only and CLI-disconnected; no model training, optimizer, checkpoint or test evaluation.
- No merge, closure or next-task launch; no shared roadmap/state or history edit.

## 8. Handover

Evidence: provenance hashes/bytes/rights gap, tokenizer artifact binding, read-only real integrity, synthetic adapter qualification, adapter contract, driver contract, negative cases, tests, environment, metrics, execution log and exact source diff.

Validator:

```bash
python3 tools/rep/validate_result.py experiments/results/T0038/attempt-001 \
  --task T0038 --source ab96ec91ac6810cfb9995510b6a1b09987e2b99e \
  --checks environment,provenance,adapter,synthetic,real_preflight,handover
```

Output: STRUCTURALLY VALID: blocked (not scientific acceptance). No merge, closure or next-task launch.
