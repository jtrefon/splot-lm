# T0046 — reproducible PPC expansion (2005–2007 term)

Metadata only; no corpus text is published. Raw archive and extracted text stay
in private scratch.

## Recovery and reproduction

The sanitized driver is `tools/ppc_corpus.py` with `tools/test_ppc_corpus.py`.
Running it on the T0044 sample reproduces the frozen T0044 identity exactly:

- archive `30deade4…207da`, extraction `ppc-utterance-orth-v1`
- manifest `2491cef3c22a7bc407d767b80991c39648aceb305b8b61845d7dface7f77a1fa`
- tokenizer artifact `786a2d85…`, table `b16a619f…`, V=7,211
- train 263 / validation 66 / test 52 blocks; 131,707 / 33,559 / 26,081 content
  tokens; the same two validation exclusions.

T0044 discrepancy reconciled: 384 initially selected blocks − 2 near-duplicate
validation blocks = 382 segments; the producer legally co-packed one small test
pair, producing 381 blocks (263 + 66 + 52). The recovered driver reproduces that
packing.

## New archive

| Field | Value |
| --- | --- |
| URL | `https://kdp.ipipan.waw.pl/static/ppcdump-tei/2005-2007-tei.zip` |
| Bytes | 1,500,327,515 (≤2 GiB) |
| SHA-256 | `578892db577bd6f258b34a415b24b3ca05a1625df0d8ebcaf0873987525a800a` |
| Retrieved | 2026-11-29 (UTC) |
| Index | 87,810 entries, 1,849,960,337 B uncompressed (≤8 GiB), safe paths |
| Layout | TEI `text_structure.xml` with official `<u who=…>` utterance text; no `doc.json`/`mtas_tei` |

Rights: parliamentary data public domain, annotations CC BY; provider page
34,923 B SHA-256 `f8ba3beb…`. Only the text layer is used.

## Deterministic selection

Pools are ordered by `sha256(document id)` **before** tokenizer fitting:

- train: Sejm plenary parts ≥800 KiB XML, until 6 MiB XML;
- validation/test: committee sittings 20–700 KiB XML, until 400/500 KiB XML.

Selected 19 sources (7 plenary + 12 committee). Five test documents were dropped
whole to respect the 50k test cap; no partial-document truncation.

## Frozen corpus `ppc-2005-2007-v1`

Manifest `314eacee0a1bce50ce042ceaa9b7fab6d1fb02b58c7c32c9c6264226f8636a48`.

| Split | Blocks | Content tokens | Valid tokens | Notes |
| --- | --- | --- | --- | --- |
| train | 2,051 | 897,910 | 902,040 | target 800k–950k |
| validation | 76 | 33,894 | 34,046 | ≤50k |
| test | 99 | 44,589 | 44,789 | audit only |

- Train-only ByteLevel BPE, V=16,384, complete byte alphabet, artifact
  `1c7f0abc…`.
- 13-word cross-split overlap 0 in every split; no validation exclusions.
- 2,241 segments, 51,394,412 B dataset (≤128 MiB), ≤1.6M positions.
- Sensitive identifiers filtered; 2,206 stenographer/comment utterances excluded.

## Matched dense control

At actual V=16,384 and the actual packed document lengths (902,040 tokens, mean
1,212), SPLOT forward MACs are 39,638,445,049,835,520. The pre-declared dense
`512×6, q8kv2, ffn2176` matches at **1.021×** (within 5%); `q8kv4/ffn2432` is
1.108× and was rejected before any outcome.

**Coordinator C0007:** [T0046 disposition](../evaluation/T0046-disposition.md). Exact sample reproduction accepted as reported, new corpus counts accepted within observed scope. MAC ratio is provisional: published absolute totals appear inconsistent with per-block T512 context and 338237 actual trained labels, and the described calculation uses 902040 total corpus valid tokens and mean document length 1212 rather than exact trained block segments. No compute-matched claim until independently recalculated. Train plenary vs held committee is domain shift, not IID generalization. First build cap failure and timeout evaluation recovery retained.
