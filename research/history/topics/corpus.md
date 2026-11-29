# Corpus and tokenizer

- T0004/T0008/T0010/T0013–T0016 established source registry, BPE and actual small EN/PL literary snapshot. [T0016](../../../experiments/results/T0016/attempt-001/summary.md) 8 families, V16384, 56,201 selected content tokens. T0017/T0027/T0035 learning on this snapshot, no generalization.
- [T0028](../../evaluation/T0028-acceptance.md) synthetic byte coverage; [T0030](../../evaluation/T0030-acceptance.md) hardened v2; [T0032](../../evaluation/T0032-acceptance.md) synthetic stream scale; [T0034](../../evaluation/T0034-disposition.md) reader/auditor accepted, producer caps too late. [T0036 disposition](../../evaluation/T0036-disposition.md) preallocation fixed; expanded private literary corpus reported 16 author-disjoint families, 746,695 train content tokens, audit/test nonexposure. Provenance driver/rights/archive and training adapter not qualified; T0038 first, no new acquisition by default. No silent test evaluation or corpus transfer.

- [T0038](../../evaluation/T0038-disposition.md): recovered construction driver, private 444 files / 129,662,166 B within cap, all hashes reported verified; standalone synthetic adapter qualified but 0/16 rights archives; real adapter preflight not run. T0040 current rights assessment, T0041 synthetic-only CLI. No new text acquisition or training.

- [T0040](../../evaluation/T0040-disposition.md): 8/16 current rights statements, Polish item pages oversized or ambiguous. No retroactive archive or real preflight. T0042 change premise: frozen edition metadata plus authoritative provider/license/author evidence; no repeated full pages or preview APIs. [T0041](../../evaluation/T0041-acceptance.md) synthetic stream CLI, no expanded-corpus approval.

- [T0042](../../evaluation/T0042-disposition.md): 16 current assessments reported cleared, technical real preflight passed; territorial and modern-edition rationale incomplete (Spanish transitional term, H.G. Wells and applicable shorter-term rule); corrective metadata refetch not separately authorized. Preserve technical evidence, no expanded training. T0044 addresses gaps; no reacquisition.

- C0005 owner changes premise: [open corpus strategy](../../data/open-corpus-strategy.md), prefer public-domain PPC primary provider, no repeated marginal literary rights research. New independently pinned corpus; do not mutate T0036 or assume data license is code/weight license.

- [T0044](../../evaluation/T0044-disposition.md): official PPC sample 40,555,062 B, 14 source documents, V7211, 131707 train content, 33559 val, 26081 test audit only; target shortfall 368293. Real stream MPS; builder not in reviewed code, validation 13-gram overlap 0.093%, within declared threshold not zero. T0046 reproducible larger independent PPC, no test metric or mutation.

- [T0046](../../evaluation/T0046-disposition.md): T0044 exact manifest/tokenizer reproduced, 384 initial −2 validation exclusions −1 co-pack=381. New term archive 1.500GB, 897910 train content, V16384, 19 sources, zero reported 13-gram overlap. Plenary train vs committee validation/test; no test metric. Exact Linux reproduction before CUDA comparison.

- [T0047](../../evaluation/T0047-disposition.md): independent Linux exact T0046 archive, manifest, tokenizer, table and counts reproduced; rights evidence identical, provenance differs by run metadata. [Bilingual blueprint](../../data/bilingual-pretraining-blueprint.md) owner-approved C0008, 12 domains 500M–1B reservoir, T0049 real 10–50M first acquisition, T0050 scalable stream, no pilot-v1 cap changes.
