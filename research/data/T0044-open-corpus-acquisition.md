# T0044 open-corpus acquisition record — PPC sample

Scope: bounded, real, openly licensed Polish parliamentary text for the C0005
Apple Silicon pilot. This record contains metadata only; no corpus text is
published. Raw archives and extracted text remain in private scratch.

## Provider and rights

- Provider: <https://clip.ipipan.waw.pl/PPC> — Polish Parliamentary Corpus
  (Korpus Dyskursu Parlamentarnego), Institute of Computer Science, Polish
  Academy of Sciences (IPI PAN).
- Provider licence statement (retrieved 2026-11-29): parliamentary data is
  **public domain**; corpus annotations are **CC BY (attribution)**.
- Basis used here: Polish official records and statements of the Sejm and Senat
  are official documents outside copyright protection (Polish Copyright Act
  art. 4); the provider independently states public domain for the parliamentary
  data. Only the parliamentary text layer is used; no annotation layer is
  redistributed.
- Attribution: "Polish Parliamentary Corpus, Institute of Computer Science,
  Polish Academy of Sciences (IPI PAN)."
- Excluded: XML annotation layers, third-party attachments, private or sensitive
  identifiers, and all raw text from publication.

## Selected archive

| Field | Value |
| --- | --- |
| URL | `https://clip.ipipan.waw.pl/PPC?action=AttachFile&do=get&target=ppc-sample.zip` |
| Retrieved | 2026-11-29 |
| Bytes | 40,555,062 (≤128 MiB cap) |
| SHA-256 | `30deade4f9e6235d648c0eba46a7b0513540c61661a125e1834781ce214207da` |
| Format | ZIP of TEI XML, 154 entries, 130,668,952 B uncompressed (≤512 MiB) |
| Safety | no absolute paths, traversal or symlinks; provider-host redirects only |

All official term-level TEI ZIPs were probed and rejected **before download** as
above the 128 MiB acquisition cap (1.5–5.3 GB). The provider sample was selected
and recorded before text inspection.

## Extraction

- Version `ppc-utterance-orth-v1`: orthographic word forms from `mtas_tei.xml`,
  grouped by official utterance IDs; stenographer notes and comments excluded;
  a sensitive-identifier filter (e-mail/URL/long digit runs) removes matching
  utterances.
- Utterance-only, no annotation redistribution, no raw text in the repository.

## Split and counts

Deterministic `sha256(document id)` 80/10/10 assignment by sitting/session group;
14 source documents, 384 blocks, no family crosses splits. One validation
document contributed two blocks sharing a 13-word shingle with train; those
blocks were excluded before the dataset was frozen, so the unchanged n-gram audit
passes: train 0.022 %, validation 0.093 % (threshold 0.1 %), test 0.000 %.

| Split | Blocks | Content tokens | Notes |
| --- | --- | --- | --- |
| train | 263 | 131,707 | target 500k–800k not reachable from this sample |
| validation | 66 | 33,559 | within 25k–40k band |
| test | 52 | 26,081 | audit only; never evaluated |

Half of the working target was not available from the official 39 MB sample;
actual counts are preserved and the run proceeds under the ≥100k train /
≥5k validation floor. The shortfall is recorded as a measured limitation, not
filled with synthetic text.

- Manifest: `2491cef3c22a7bc407d767b80991c39648aceb305b8b61845d7dface7f77a1fa`
- Tokenizer: ByteLevel BPE trained on train split only, V=7,211,
  artifact SHA-256 `786a2d850e7517386eef334590bee07644e0abe020b907a37bfe02f522a05997`,
  complete 256-byte alphabet, special IDs 0–7.
- Provenance record SHA-256 `0c57bdd937e4c3badda4c8a2d789ddc69deb658d699e5dc81b99c2c95762f8d7`
  (private; metadata fields mirrored in `source-registry-T0044.json`).

## Limitations

- One official sample, Polish parliamentary domain only; no broad Polish or
  general language-quality claim.
- Several source documents are short excerpts; the corpus is not a term-level
  PPC release.
- No test-split metric is produced or reported.

**Coordinator C0006:** [T0044 disposition](../evaluation/T0044-disposition.md). Sample shortfall 368,293 relative to 500k floor target (26.34% of target achieved, not half). Source count 14, final blocks 381 (263+66+52); original stated 384 pre-exclusion and 2 removed do not reconcile (one further difference requires recovery). The archive URL in JSON is landing page, direct link here; reproducible extraction/build driver and exact raw-source mapping outstanding. Do not claim complete independent reconstruction.
