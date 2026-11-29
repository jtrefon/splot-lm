# T0036 provenance closure and T0038 acquired disposition

2026-11-29 | T0038 / #135 | Read-only recovery, no new download | **Real training preflight blocked on rights evidence**

This document closes the reproducible-driver and byte-accounting gaps identified in the T0036 disposition. It does not retroactively authorize acquisition, rights clearance or training. The T0036 registry remains frozen; this is a separate acquired disposition.

## 1. Published deterministic drivers

`tools/pilot_stream_pipeline.py` is the sanitized driver recovered from the private T0036 scripts. It takes explicit registry/private-root arguments and contains no private paths, corpus text or test content.

```bash
# One frozen source; future acquisition only. --archive-rights also stores the
# item-page bytes/hash required by the provenance gate.
python3 tools/pilot_stream_pipeline.py acquire-source \
  --registry research/data/source-registry-T0036.json \
  --private-root <private-root> --candidate-id <candidate-id> [--archive-rights]

# Train-only 4 MiB proportional sample; deterministic paragraph order.
python3 tools/pilot_stream_pipeline.py fit-tokenizer \
  --registry research/data/source-registry-T0036.json \
  --private-root <private-root> --vocab-size 16384 --sample-bytes 4194304

# Deterministic prefix segment selection and stream-v1 build.
python3 tools/pilot_stream_pipeline.py build-corpus \
  --registry research/data/source-registry-T0036.json \
  --private-root <private-root> --sequence-length 512

# Read-only hash/byte/rights reconciliation against T0036 evidence.
python3 tools/pilot_stream_pipeline.py verify-provenance \
  --private-root <private-root> \
  --evidence experiments/results/T0036/attempt-001 --out <provenance.json>
```

Extraction, normalization, dedup and chunking remain in `tools/pilot_stream_corpus.py`; the exact source/part allowlists, revisions, rights URLs and cap policy remain in `research/data/source-registry-T0036.json`. Selective prefix sampling and 13-word-gram overlap are implemented in the pipeline/build path.

## 2. Recovered private state

The T0036 private tree was still present and was verified read-only:

| Item | Value |
|---|---:|
| Files | 444 |
| Parts | 17,544,992 B |
| Raw | 17,526,608 B |
| Content | 14,523,377 B |
| Metadata | 171,057 B |
| Tokenizer directory | 1,382,369 B |
| Corpus directory | 77,003,189 B |
| Incidental inspection files (`quo-vadis.xml`, `time-machine-ch1.xhtml`) | 1,510,574 B |
| **Complete private total** | **129,662,166 B** |
| Available cap | 134,217,728 B (128 MiB) |
| Within cap | **true** (4,555,562 B headroom) |

The complete total includes parts, raw/content snapshots, tokenizer artifact/table/summary, corpus output, metadata, build summaries and incidental files. T0036's earlier 127,494,088 B was a conservative subset before incidental files. The reported T0036 peak RSS was 380,796,928 B; T0038 did not re-measure a private build peak.

## 3. Hash reconciliation

Read-only verification against `experiments/results/T0036/attempt-001/`:

- 16/16 source raw/content files matched published sizes and SHA-256;
- 343/343 part files matched published sizes and SHA-256;
- tokenizer artifact matched 1,163,263 B and SHA-256 `c56f7e27…b3d2e85c`;
- token-byte table matched SHA-256 `936a8e5c…06daa8d1`;
- corpus manifest matched `9a77fb28…02daa3`;
- real corpus reloaded and independently audited: counts match, train 758,880 NTP labels, validation 40,458, test 94 blocks audited/0 exposed, no blocks/targets returned by this check;
- **0 hash failures**.

The T0038 adapter tests also found that the current primary stream verifier computed the logical shard hash but did not compare it to the manifest. `tools/pilot_stream.py` now performs that comparison and a dedicated tamper test covers it. T0036/T0032 valid identities remain unchanged.

## 4. Rights-evidence gap

The T0036 private metadata retained provider-level rights summaries and item URLs, but **no archived item-specific rights statements or page digests**. T0016 evidence contains item-specific rights assessments for the eight historical families, but not archived page bytes/digests; the eight new families have only generic provider summaries.

Therefore:

- `rights_archived_for`: **0/16** in the recovered T0036 private tree;
- rights gate: **blocked**;
- no rights statement was invented, reconstructed or retrospectively labelled as original;
- a separately reviewed acquisition/rights follow-up is required to archive each item-specific statement, territory assessment and hash;
- the real-corpus training adapter preflight was **not run**. The read-only integrity check above is provenance validation, not a training preflight or training approval.

## 5. Acquired disposition

- T0036 registry remains frozen and is not amended by T0038.
- Recovered code is published as drivers/adapters; private source files, token IDs, tokenizer artifact, test content and private paths remain local-only.
- No new network acquisition, package installation, GPU/model training, test evaluation or private transfer was performed in T0038.
- Synthetic adapter qualification and real read-only integrity are complete; real training remains gated on item-specific rights evidence and coordinator review.

## 6. Reproduction notes

- Tokenizer runtime used by T0036: existing `/usr/bin/python3` CPython 3.9.6 with `tokenizers==0.22.2`; no install.
- T0036 tokenizer sample: 4,194,301 B / 18,457 paragraphs; V=16,384; 60,443 paragraph round-trips.
- T0036 corpus: 16 author-disjoint families, 1,956 blocks, 852,750 valid / 826,300 content tokens.
- T0038 synthetic tests cover identity binding, bounded batches, epoch/resume order, legacy labels/masks, target lockstep/BPB, tamper/truncation, invalid tokenizer, unknown split and test exclusion.

## 7. T0040 current rights assessment

T0040 prospectively retrieved official item-specific rights/edition pages. This is a **current assessment only**, not evidence that T0036 archived these statements and not a legal opinion or redistribution approval.

| Item | Value |
|---|---:|
| Official item-page requests | 16 |
| Official reference requests | 7 of 8 allowed |
| Combined response bytes | 1,625,024 B of 3 MiB |
| Complete private bytes after pages | 130,584,237 B of 128 MiB |
| Archived item-specific statements | 8 / 16 |
| Blocked sources | 8 / 16 |
| Rights gate | **blocked** |

- Eight Standard Ebooks item pages archive the U.S./other-territory public-domain/copyright warning; the current assessment is US/EU-scoped and not legal advice.
- All eight Wolne Lektury sources remain blocked: four item pages exceeded the 128 KiB per-response cap, and the four smaller item pages contained only navigation/illustration-credit uses of “domena publiczna,” not an explicit item-specific text/license statement.
- Official volume pages for Lalka, Chłopi and Stara baśń were retrieved; they lack an explicit item-specific text statement and are recorded as blocked references. The Quo vadis author/HTML pages were oversize; the license reference returned 404.
- A Wolne Lektury book API response included a short preview fragment. It was excluded, its page bytes were deleted, and it was not used as rights evidence. No corpus parts were downloaded.
- Because the rights gate is blocked, the real-corpus adapter preflight was not run. The private corpus/tokenizer remain unchanged and not training input.

This record does not retroactively amend T0036 or imply that T0036 held these pages. A separate reviewed follow-up must decide whether to archive adequate Wolne Lektury item-specific statements or replace sources.

## 8. T0042 edition-specific reconciliation

T0042 replaced the blocked T0040 Polish item-page approach with a metadata-only evidence chain:

- Official provider policy: `https://wolnelektury.pl/info/zasady-wykorzystania/` (38,608 B, SHA-256 `d38b5fa6…dd9fb`), stating that Wolne Lektury hosts public-domain works or free-licensed works.
- One official Wikidata SPARQL author query for 15 name literals; 27 candidate entities were disambiguated by expected surname/death year from the frozen candidate metadata (e.g., Q144439 Prus 1912; Q121180 Reymont 1925; Q366040 Żeromski 1925; Q41502 Sienkiewicz 1916; Q254524 Kraszewski 1887; English authors by their known death years).
- Frozen XML metadata supplied title, author, edition date, publisher, editors/technical editors, language, genre and annotation exclusions. Translators are empty (original Polish). Underlying text and edition-specific contributions are recorded separately.
- All **16/16** works cleared the current assessment: eight English T0040 item statements plus authoritative author death and Standard Ebooks CC0/public-domain statement; eight Polish policy + authoritative author death + edition metadata. US caveats remain distinct from EU/Spain assessments; this is not a legal opinion or redistribution approval.

The first Wikidata metadata write collided page/meta filenames and overwrote the raw query with its metadata. The collision metadata is preserved (`wikidata-authors.meta-collision.json`), the client naming was fixed, and one corrective metadata request was made. Total new requests: **3/12**; combined response **58,712 B / 1.5 MiB**; complete private **130,636,891 B / 128 MiB**. No preview API, corpus text, deletion, transfer or training was used.

Because all 16 edition/territory assessments and private hashes cleared, T0042 ran the real read-only adapter preflight: manifest `9a77fb28…02daa3`, 1767 train/95 validation blocks, 758,880/40,458 NTP, 94 test blocks audit only/0 exposed, tokenizer identity bound, epoch/resume order verified, 70,156,288 B peak RSS. No model loss or training.

**Coordinator C0004 disposition:** [T0042 review](../evaluation/T0042-disposition.md) supersedes the reported rights clearance for authorization purposes. Technical read-only preflight accepted; territorial/edition rights and procedural gaps remain. No expanded-corpus training, transfer or redistribution approval.
