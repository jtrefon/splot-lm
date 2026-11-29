# T0046 attempt-001 — reproducible PPC expansion and matched Apple MPS learning

Task T0046 (IMP+VAL), issue #156, C0006. Main **afd1c6d** with clean checkout and
zero open PRs at start. Tested implementation
**7838ad11c747af67139c8ea3ebfbc3c95f6def2e**. Overall: **passed**.

## Checks

| Check | Status | Evidence |
|---|---|---|
| environment | passed | `environment.json`, `execution.log` |
| reproducibility | passed | `reproducibility.json`, `execution.log` |
| corpus | passed | `corpus.json`, `source-refs.json` |
| stream_cli | passed | `test-output.txt`, `implementation.files.json` |
| mps_preflight | passed | `mps-preflight.json` |
| matched_learning | passed | `matched-learning.json`, `metrics.jsonl` |
| handover | passed | `summary.md`, `source-diff.patch`, `privacy-check.json` |

## Reproducibility

The recovered sanitized driver reproduces the frozen T0044 identity **exactly**:
manifest `2491cef3…a1f`, tokenizer `786a2d85…` / table `b16a619f…`, counts
263/66/52 and the same two validation exclusions. The 384 → 381 block
discrepancy is explained by 2 near-duplicate exclusions and one legal co-pack of
two small test segments (382 segments → 381 blocks). T0044's checkpoint
(`d719f2a5…`, 263 steps, commit `56f644e`) is recovered read-only.

## Corpus `ppc-2005-2007-v1`

One new official term archive within the 2 GiB cap: 1,500,327,515 B, SHA-256
`578892db…a800a`, 87,810 entries / 1,849,960,337 B uncompressed. Public-domain
text, CC BY annotations; utterance text only; sensitive identifiers filtered.

| Split | Blocks | Content tokens | Valid tokens |
|---|---|---|---|
| train | 2,051 | **897,910** | 902,040 |
| validation | 76 | 33,894 | 34,046 |
| test | 99 | 44,589 | 44,789 (audit only) |

Manifest `314eacee…6a48`; V=16,384 train-only BPE; 19 sources; 51,394,412 B;
13-gram cross-split overlap 0; target band 800k–950k met. Five test documents
were dropped whole for the 50k cap; no partial documents or synthetic padding.

## Matched MPS learning

Same corpus/tokenizer/V, seed 42, A0 R2 T512 B1, Muon hybrid lr 0.003, same
order and labels, 768 updates each (≤1,024 max), one fresh run per arm.
Pre-declared dense `512×6 q8kv2 ffn2176` matches SPLOT forward MACs at 1.021×.

| Arm | Params | Initial NLL / BPB | Final NLL / BPB | s/update | Peak MPS driver |
|---|---|---|---|---|---|
| SPLOT w384×8 chunk64 | 36,763,620 | 9.7783 / 2.8093 | **6.4504 / 1.8561** | 4.622 | 6.92 GB |
| Dense w512×6 ffn2176 | 32,381,440 | 9.7826 / 2.8105 | **6.6541 / 1.9147** | 0.305 | 1.44 GB |

Descriptive only: one seed, one domain, one device, no significance, equivalence,
causal-superiority or device-ranking claim. SPLOT completed 768 durable updates
before the 3,600 s per-run cap; its final validation was recovered from the
authoritative checkpoint with zero optimizer steps in 88.31 s.

## Limitations

- Single seed and one Polish parliamentary corpus; no generalization claim.
- SPLOT hit the per-run wall-clock cap at 768 updates; both arms use the same
  768 updates, but no convergence or sustained-training claim.
- SPLOT final validation is checkpoint-recovered after the cap; the checkpoint
  hash, config digest and training commit are pinned in the recovery tool.
- Dense is a NTP-only control; no recurrence, MTP, QAT or FP8 path.
- Analytical MACs only; no backward, padding or hardware-FLOPs claim.

## Handover

Evidence is flat and hashed in `result.json`; raw archive, extracted text,
tokenizer and checkpoints remain local-only private scratch. No raw text,
weights, test metric, merge or next task.
