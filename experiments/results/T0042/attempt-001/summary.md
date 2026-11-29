# T0042 attempt-001 — edition rights reconciliation and real adapter preflight

Task T0042 (ANA+IMP), issue #145, parents #140/#135/#129/#8/#134. Instruction/base `0063ace5570439fd95f783f4cdbf76ee3822e156`; tested implementation `fce7d1c1eb8b86cb39dd309dd2486e3569e7d254`; branch `feat/T0042-edition-rights-attempt-001`; draft PR #148.

**Outcome:** **passed**. All 16 edition/territory assessments cleared using current official metadata evidence; the hardened adapter ran a read-only real preflight on the exact T0036 corpus with no test access, model loss or training. The T0036 corpus/tokenizer were not changed.

## 1. Preflight and bounds

- Main `0063ace5570439fd95f783f4cdbf76ee3822e156`; clean checkout; zero open integration PRs before branch creation.
- Local macOS 27.2.1 arm64 Apple M4, CPU only; stdlib CPython 3.15.2; existing `/usr/bin/python3` CPython 3.9.6 + `tokenizers==0.22.2`; torch absent.
- No corpus text acquisition, preview API, install, GPU, training, test evaluation, private deletion or transfer.

## 2. Metadata and edition rights

| Item | Value |
|---|---:|
| New official metadata requests | 3 / 12 |
| Combined response bytes | 58,712 / 1,572,864 |
| Complete private bytes | 130,636,891 / 134,217,728 |
| Cleared / blocked works | 16 / 0 |
| Rights gate | **passed** |

Endpoints: official `https://wolnelektury.pl/info/zasady-wykorzystania/` policy (38,608 B, SHA-256 `d38b5fa6…dd9fb`) and official Wikidata SPARQL author metadata. Redirects are rejected; requests/responses/aggregate/private bytes are capped before writes; no preview or corpus endpoint was used.

- **Eight English works:** T0040 item statements retained + authoritative author death + Standard Ebooks CC0/public-domain statement. US warning remains a separate caveat from the EU/Spain assessment.
- **Eight Polish works:** provider policy + authoritative author death + frozen XML edition metadata (title, author, edition date, publisher, editors/technical editors, language, genre). Translators are empty (original Polish); annotations/motifs are excluded. Underlying work and edition-specific contributions are distinguished.
- All 16 have a current dated assessment with life+70 territory basis; this is not a legal opinion, redistribution approval or retroactive T0036 archive.

A first Wikidata metadata write collided page/meta filenames and overwrote the raw query with metadata. The collision metadata is preserved, the client naming was fixed, and one corrective metadata request was made. Total requests 3/12; no endpoint retry loop.

## 3. Adapter hardening

- Artifact required whenever an artifact hash is required; explicit expected SHA-256 on the real path.
- BPE/ByteLevel artifact <=4 MiB, exact special IDs and complete alphabet.
- Index construction pinned to verified shard SHA-256/byte count; per-block line SHA-256 checked on every read.
- Batch cap 64, bounded index/digest memory accounting, strict resume identity/types, held-test refusal.
- No `experiment.py` change or CLI integration; T0032/T0036 identities unchanged.

Synthetic T12/V264: 3 label/mask blocks, 4 targets, constant-NLL arithmetic BPB `0.721347520444482`, 0 test exposure.

## 4. Real read-only preflight

Manifest **`9a77fb287951d852ea037cf47fecc04aa7f9ab0c52f0adddd2c6deb07f02daa3`**:

| Split | Blocks | Valid tokens | Content tokens | NTP labels |
|---|---:|---:|---:|---:|
| train | 1767 | 771,065 | 746,695 | 758,880 |
| validation | 95 | 41,063 | 39,853 | 40,458 |

- Test: 94 blocks audited, 0 exposed; no test targets.
- Tokenizer binding: artifact SHA `c56f7e2781f4a74937a75fbf3103c4dbbe01117b6d272c7b2857ae82b3d2e85c`, table SHA `936a8e5c814e35be7fe1ac6898f23ff32f5d3454f80a78489bc19fbf06daa8d1`, V16384, matches dataset.
- Epoch orders are permutations; resume identity validated; 221 train / 12 validation batches at batch size 8.
- Peak RSS **70,172,672 B**; total local preflight 2.356 s.
- No model loss, optimizer, checkpoint, test metric or training.

## 5. Recovery drill (#134)

Fresh-process repo-only drill: main `0063ace`, T0025 failure/disposition found, next task T0041, read-only, no transfer/deletion.

## 6. Tests and hosted CI

- Local **72/72** tests: stream 14, adapter 12, pipeline 4, T0040 rights 6, edition rights 5, corpus 6, v2 19+6.
- Hosted CPU: implementation run [46261474400](https://github.com/jtrefon/splot-lm/actions/runs/46261474400) **success**; evidence run [46261938083](https://github.com/jtrefon/splot-lm/actions/runs/46261938083) **success**.
- Full local `ci_cpu.py` is not runnable because torch is absent; hosted CPU is the complete gate.

## 7. Limitations and disclosures

- Current assessment only; not legal advice, redistribution approval or retroactive T0036 archive.
- English T0040 warnings are US-oriented; EU/Spain assessment uses authoritative death/provider evidence and keeps the US caveat separate.
- Polish assessment relies on the provider policy covering public-domain works plus item/edition metadata and authoritative author death; unresolved edition/rights would remain blocked.
- The first Wikidata metadata write collision and single corrective metadata request are disclosed; first response hash/bytes are preserved.
- Private metadata/corpus/tokenizer remain local-only. No merge, closure, training or next-task launch.

## 8. Handover

Validator:

```bash
python3 tools/rep/validate_result.py experiments/results/T0042/attempt-001 \
  --task T0042 --source fce7d1c1eb8b86cb39dd309dd2486e3569e7d254 \
  --checks environment,rights,adapter,real_preflight,handover
```

Output: STRUCTURALLY VALID: passed (not scientific acceptance). PR #148 and issue #145 carry the handover.
