# T0060 attempt-001 — fresh rights-qualified 9M multi-seed matched learning

**Task:** T0060 IMP+VAL, attempt 001; issue #192; merged C0013.
**Instruction commit:** `8cc4539b0edd8ae92a979bf7b34641d099b48fca`.
**Tested/source commit:** `51e7e8b811616e7eb34484d5bd4fb82fcdff84e0`.
**Branch:** `research/T0060-fresh-9m-specialization-attempt-001`.
**Outcome:** **passed** — new eligible cohort, new train-only BPE16k, three fresh matched 9M pairs, exact continuation qualification, corrected load-preserving controls and cross-seed alignment. This is a separate cohort, **not T0056 replication**.

## Cohort and gates

- T0058/T0056 retained 11,237 documents; the independently verified eligible subset is **10,977** documents and **9,544,139** train content targets.
- **260** documents excluded (252 Wolne Lektury, 5 USGS, 3 NASA) because current evidence bytes do not independently match archived license pins. No substitution, relabeling or repetition.
- New train-only **BPE16k** artifact `4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc`; full UTF-8 byte roundtrip and zero UNK on all 10,977 documents (11,842,818 tokens). No production freeze.
- Train PL byte fraction **0.4414** (35–65% gate). Six shared train/validation domains; validation PL/EN bytes 1,023,485/2,997,285. Education is validation-only.
- New stream manifest `5c49109c694b558db75b2ed6509cf971f502afe5f4d87af69ec1cc90e9c0bdef`; 22,005 train blocks / 3,532 validation blocks / 3,230 sealed test blocks. Exact/normalized/near duplicate and cross-split component gates were enforced by the bridge; test was never evaluated.

## Matched 9M pairs

| Seed | SPLOT BPB | Dense BPB | SPLOT−Dense | Group-cluster 95% CI | Panel BPB | Final control ΔBPB |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1.516443 | 1.624750 | -0.108307 | [-0.120136, -0.100030] | 1.769651 | 0.120273 |
| 43 | 1.522661 | 1.725820 | -0.203159 | [-0.237942, -0.183562] | 1.789841 | 0.097327 |
| 44 | 1.539749 | 1.633467 | -0.093718 | [-0.099616, -0.088650] | 1.823851 | 0.116859 |

- Steps / unique content targets: seed42 2,495 / 9,008,961; seed43 2,492 / 9,008,781; seed44 2,494 / 9,009,325. All within 9.000–9.010M, no repeated blocks.
- Paired order hashes equal; indexed ideal forward MAC mismatch **0.0706%** (within 0.2%).
- Multi-seed SPLOT BPB 1.526284 ± 0.012068; dense 1.661346 ± 0.056006; paired delta -0.135061 (range -0.203159 to -0.093718).
- **No quality-cost superiority claim.** Equal labels and equal MACs, but SPLOT uses ~5.31× update time and ~3.13× reconstructed full wall. Dense seed43 is a high-variance outlier.

## Fixed eligible panel

160 blocks / 7 domains / **93 groups** / 99 components / 7 sources. Six domains are shared with training; education is validation-only. Source is nested in domain/language cells, so source, domain and language effects are not separable.

| Seed | Initial | 1M | 5M | 9M | Final |
|---:|---:|---:|---:|---:|---:|
| 42 | 4.101966 | 2.768322 | 1.957921 | 1.769985 | 1.769651 |
| 43 | 4.092537 | 2.682980 | 2.046795 | 1.786061 | 1.789841 |
| 44 | 4.088395 | 2.732263 | 2.028771 | 1.825832 | 1.823851 |

## Corrected intervention controls

- Identity draw `-1` is **bit-exact** against baseline at every checkpoint and seed (`identity_exact_all_checkpoints = true`).
- Group-stratified load-preserving route reassignment with **3 deterministic draws**, normalized original weights, shared expert unchanged, no parameter updates.
- Actual invariants: assignments = 2×tokens; per-expert counts equal; top-k multiset equal; weights moved exactly and normalized; routed compute equal by construction.
- Group strata permute all valid panel tokens; group+position permutes 171,200/472,704 (36.2%); group+segment+position permutes 152,720/472,704 (32.3%). All singleton/infeasible strata are reported, not hidden.
- Final control mean ΔBPB: seed42 0.120273, seed43 0.097327, seed44 0.116859. These are positive descriptive deltas, not semantic causality.
- Single-pool/pass seed42 final mean ΔBPB: core.0 0.015196, core.1 0.010630, core.2 0.009809, core.3 0.027991; downstream re-routing is measured by signature L1.
- Final gradient participation: **32/32** expert slots active in every seed; parameters unchanged after backward.

## Routing instrumentation

- Content-target mask, segment-level domain/language/source/group, 2×N assignment invariant.
- Final checkpoint: 768 rows per seed, 80 segment cells, 8 physical pool/pass aggregates; **0 globally dead experts**; 17/18/23 cells with at least one absent expert (19/19/25 cell absences) for seeds 42/43/44.
- Known-route CPU fixtures: 3/3 passed.

## Exact continuation

Four fresh-load continuations from the 9M checkpoint to final passed for seed42/43/44 SPLOT and seed42 dense: model, optimizer, RNG, prefix history/order, order labels and parameter digest all exact.
The pre-run `t52.resume_check` used grouped dispatch; the actual reference-dispatch path was separately qualified after training, as noted in `integrity-resume.json`. The first seed42 SPLOT comparison reused optimizer tensors in place and was discarded; both replays were rerun from fresh loads.

## Cross-seed alignment

- Fixed held routing signature; 8 physical pool/pass signatures per seed; best vs second-best over 8! arrangements.
- Mean best correlation: seed43 0.991427, seed44 0.990613; mean identity correlation 0.943198/0.947205.
- All pool/pass gaps are below 0.001, so expert identity across seeds is **ambiguous**; no aligned-semantics claim.

## Validation

```bash
python3 tools/rep/validate_result.py experiments/results/T0060/attempt-001 \
  --task T0060 --source 51e7e8b811616e7eb34484d5bd4fb82fcdff84e0 \
  --checks environment,source_registry,corpus,integrity_resume,routing_instrumentation,checkpoint_probes,causal_ablation,matched_learning,cost,handover
```

Clean CPU CI: **63 scripts / 68 REP reports**, exit 0.

## Limits

- Three seeds, one fresh cohort; no T0056 replication.
- Full wall was reconstructed from measured components because the frozen trainer did not instrument pre/post validation and final-checkpoint write.
- Panel 160 blocks / 93 groups; seven domains, only six shared; not representative of the full corpus.
- Source/domain/language confounded; per-source effects descriptive.
- Load-preserving reassignment is not a semantic expert swap; positive deltas do not prove specialization.
- T0056 saved checkpoints were not re-run here; T0058 remains the separate authoritative diagnostic.
- No test metric, 100M training, architecture/default change, production tokenizer freeze, merge or automatic next task.

## Proposed next action

Human review of the fresh cohort and corrected controls. Do not merge or launch another experiment automatically. Any T0056 comparison must remain explicitly separate.
