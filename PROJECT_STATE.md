# Project state / Stan projektu
Snapshot 2026-11-29; reconciled against main `e3bbf4188813e3acf65ddffd8da31f00b15038c2` and T0036/T0037 consolidated review. Live main/PRs/issues and accepted evidence win. [AGENTS](AGENTS.md) · [RCP](RESEARCH_COORDINATION.md) · [REP](EXECUTION.md) · [history](research/history/README.md) · [evidence](experiments/results/INDEX.md) · [tasks](experiments/tasks/README.md). Historical details moved to linked topic maps and immutable Git history.

## Scientific frontier
[Charter](research/CHARTER.md) / [PL](research/CHARTER.pl.md): achieve more through better architecture, not greater scale. v0.2 trainable recurrent hybrid GDN/GQA sparse MoE, native MTP exact D1/D2, fixed R1–4; Nano 43,055,076 and Mini 146,987,784 at V32768 (Mini inventory only). RTX4090 cu128 native selected FP8, Muon/AdamW, exact resume, contiguous T4096; scan default, FP32-only chunk64 opt-in. No production or superiority claim, no public weights.
- [Precision history](research/history/topics/precision.md): T0017 real pilot feasible with procedural deviations; T0020 reuse-disabled FP8 slower; native FP8 retained. [T0037](research/evaluation/T0037-disposition.md) opt-in W4A32 expert prototype partial (96 tensors, 10,627,991 B selected packed), decoder and procedural gates open. No QAT learning or native INT4.
- [GDN and learning history](research/history/topics/gdn-learning.md): T0025 BF16 and T0031 selective islands rejected; T0033 FP32 chunk64 complete synthetic updates 5.74x/10.59x vs scan at T512/T2048. T0035 real T0016 3 paired seeds S/K/C NLL 7.367579/7.375067/7.497519, summed update 125.305/24.571/5.117s. No equivalence/generalization or frontier win.
- [Corpus history](research/history/topics/corpus.md): T0016 V16384 small actual literary corpus; T0036 producer preallocation fixed, same synthetic identity. Expanded private 16-family author-disjoint corpus 746,695 train content tokens, 1,956 total blocks; private hashes reported, provenance and adapter pending, not training input. Test never exposed to trainer; no test model metric. No transfer authorization.
- [Inference/locality](research/history/topics/inference.md): T0018 exact D0/D1/D2 observability accepted; trained-checkpoint inference and expert residency measurements outstanding.

## Active gates and assignments
| Machine | Task | Next |
|---|---|---|
| Mac M4 | [T0038 #135](https://github.com/jtrefon/splot-lm/issues/135) | Provenance closure and stream adapter, synthetic/readonly qualification |
| Linux RTX4090 | [T0039 #136](https://github.com/jtrefon/splot-lm/issues/136) | Strict W4A32 decoding, atomic wrapping, PTQ/from-start/late schedule and synthetic requalification |
T0001–T0035 reviewed; T0034 producer gate corrected via T0036. T0036/#129 and T0037/#130 partial and remain open pending continuation. #134 history baseline and mechanical checks included in consolidated review; broader recovery/backup and enforcement extensions remain tracked. No new local launch until merged specs, exact-head CI, zero live open integration PRs and named owner authorization.

## Continuity and next research
[Cycle index](research/history/INDEX.md) · [lessons](research/history/lessons.md) · [decisions](research/decisions/README.md) · [hypotheses](research/hypotheses/README.md) · [roadmap](ROADMAP.md) · [backlog](research/BACKLOG.md). #85 architecture gate, #86 conditional memory, #87 topology, #6 residency, #2 MTP, #7/#126/#42 precision/optimizer, #8 data, #10 evaluation, #11 publication, #43 separate CUDA13. Credible optimized dense controls and preregistered quality-cost criteria required before larger runs. No new architecture adoption, test evaluation, data/weights release, institutional affiliation or novelty claim.
