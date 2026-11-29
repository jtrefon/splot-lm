# T0040 attempt-001 — item rights archive, adapter hardening and real gate

Task T0040 (ANA+IMP), issue #140, parents #135/#129/#8/#134. Instruction/base `6a59faf5b03ee065cf27d4674b7dcff6d06d92f7`; tested implementation `5ea541bfccaeca3de87b7e9e098d0261e9a14e60`; branch `feat/T0040-rights-attempt-001`; draft PR #143.

**Outcome:** **blocked on the item-specific rights gate; synthetic adapter hardening and read-only provenance qualification passed.** Eight Standard Ebooks item pages are archived with current rights statements; all eight Wolne Lektury sources remain blocked. The real-corpus adapter preflight was not run. No corpus text was acquired, no model training/test metric occurred and the frozen corpus/tokenizer were not changed.

## 1. Preflight and bounds

- Main `6a59faf5b03ee065cf27d4674b7dcff6d06d92f7`; clean checkout; zero open integration PRs before branch creation.
- Local macOS 27.2.1 arm64 Apple M4, CPU only; stdlib CPython 3.15.2; existing `/usr/bin/python3` CPython 3.9.6 + `tokenizers==0.22.2`; torch absent.
- Official HTTPS Standard Ebooks/Wolne Lektury item/reference pages only. No install, GPU, training, test evaluation, corpus part download or private transfer.

## 2. Current rights assessment

| Item | Value |
|---|---:|
| Official item-page requests | 16 |
| Official reference requests | 7 / 8 |
| Combined response bytes | 1,625,024 / 3,145,728 |
| Complete private bytes | 130,585,025 / 134,217,728 |
| Archived item-specific statements | 8 / 16 |
| Blocked sources | 8 / 16 |
| Rights gate | **blocked** |

- Eight Standard Ebooks item pages archive the current U.S./other-territory public-domain/copyright warning; this is a US/EU-scoped current assessment, not legal advice.
- All eight Wolne Lektury sources are blocked. Four item pages exceeded the 128 KiB per-response cap; the four smaller pages contained only navigation/illustration-credit uses of “domena publiczna,” not an explicit item-specific text/license statement.
- Official volume references for Lalka, Chłopi and Stara baśń lacked an explicit item-specific text statement. The Quo vadis author/HTML pages were oversize; the license reference returned 404.
- A Wolne Lektury book API response included a short preview fragment. It was excluded, its page bytes deleted and it was not used as rights evidence. No corpus parts were downloaded.
- No claim is made that T0036 archived these pages; this is a separate current assessment.

## 3. Adapter hardening

`tools/pilot_stream_training.py` now enforces:

- tokenizer artifact regular-file <=4 MiB, BPE model, ByteLevel pre-tokenizer/decoder on the real path, exact special-ID mapping and complete alphabet;
- explicit expected artifact SHA-256 for the real path;
- per-block original line SHA-256 checked on every read to detect post-open canonical/structural mutation;
- batch cap 64 with bounded allocation and index/digest memory accounting;
- strict resume manifest/split/seed/batch/step/block-count types and identity;
- train/validation-only block/target access; test counts audit only.

No `experiment.py` change or CLI integration. T0032/T0036 identities are unchanged.

## 4. Synthetic qualification

Tiny T12/V264 fixture `84476d21d87f41b29669c5cf37ac6263bab0730d158e7447118cd36098c2f791`: 3 label/mask blocks, 4 validation targets, constant-NLL arithmetic BPB `0.721347520444482`, artifact binding true, test blocks/targets not exposed. No model NLL or test metric.

## 5. Real read-only integrity and gate

- T0036 manifest `9a77fb287951d852ea037cf47fecc04aa7f9ab0c52f0adddd2c6deb07f02daa3` reloads and audits: train 758,880 NTP, validation 40,458 NTP, 94 test blocks audited/0 exposed; counts match.
- Adapter real preflight **not run** because the rights gate is blocked; no real block/target access. This is not training approval.

## 6. Recovery drill (#134)

Fresh-process repo-only drill passed: main `6a59faf5b03ee065cf27d4674b7dcff6d06d92f7`, T0025 failure/disposition found, next task row T0041, read-only, no artifact transfer/deletion.

## 7. Tests and hosted CI

- Local **65/65** tests: stream 14, adapter 10, pipeline 4, rights 6, corpus 6, v2 19+6.
- Hosted CPU: implementation run [46257918274](https://github.com/jtrefon/splot-lm/actions/runs/46257918274) **success**; evidence run [46258242057](https://github.com/jtrefon/splot-lm/actions/runs/46258242057) **success**.
- Full local `ci_cpu.py` is not runnable because torch is absent; hosted CPU is the complete gate.

## 8. Limitations and disclosures

- Rights gate blocked for all eight Wolne Lektury sources; real adapter preflight and training remain blocked.
- The API preview fragment was a procedural deviation: excluded/deleted, not used, not published.
- Private rights pages/tokenizer/corpus are local-only; only hashes, byte counts, URLs and short rights statements are published.
- Recovery drill is a bounded repository check, not a full #134 backup/recovery implementation.
- No merge, closure, training or next-task launch; no shared roadmap/state or history edit.

## 9. Handover

Validator:

```bash
python3 tools/rep/validate_result.py experiments/results/T0040/attempt-001 \
  --task T0040 --source 5ea541bfccaeca3de87b7e9e098d0261e9a14e60 \
  --checks environment,rights,adapter,real_preflight,handover
```

Output: STRUCTURALLY VALID: blocked (not scientific acceptance). PR #143 and issue #140 carry the handover. No merge or closure.
