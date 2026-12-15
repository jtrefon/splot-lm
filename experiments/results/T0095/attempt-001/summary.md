# T0095 attempt-001 — 2B-token mature SPLOT reference

Task: #320 / T0095, DATA+IMP+EXP+VAL. Source `e0d68a904aff584e4498870281986f27c13c1ae7`; task `db05c1b07ba7ef0f1e67f0bf7808fd77d8279209`.

## Outcome

Overall REP status: **passed**. One fresh seed-42 Nano R2 native A2 I0 reference
(36,763,620 parameters, V16k) ran the frozen compact plan to
**2,000,000,000 content targets** with
**2,004,714,898 NTP** and
**1,996,839,381 A2 labels**.

## Learning trajectory

| Milestone | Content targets | Pooled content BPB | Dev correct | Held correct |
|---|---:|---:|---:|---:|
| 000M | 0 | 4.226769441 | 8/24 | 5/24 |
| 0100M | 100009359 | 1.400665740 | 0/24 | 0/24 |
| 0250M | 250003294 | 1.302534758 | 14/24 | 7/24 |
| 0500M | 500009519 | 1.243607580 | 13/24 | 10/24 |
| 1000M | 1000012028 | 1.190467628 | 9/24 | 6/24 |
| 1500M | 1500008798 | 1.159172601 | 11/24 | 7/24 |
| 2000M | 2000000000 | 1.145231012 | 9/24 | 10/24 |

Validation is pooled over 2 held streams (PL/EN x domain) with exact
UTF-8 byte denominators. The authored panels are synthetic probes, not a
general capability or sealed-test claim.

## Corpus

Unique packed train content: 2,002,030,713
tokens across 2 streams; 2B exposures therefore imply a
repetition ratio of 0.9990x (about
1 epoch(s)). Raw acquisition: 6.043 GB text from
10 lawful sources. FineWeb-2 Polish and FineWeb-Edu/FineMath
(ODC-By 1.0), Polish Wikipedia (CC BY-SA/GFDL), pinned permissive code
(PSF/MIT/Apache/BSD) and Apache-2.0 Polish dialogue supplement the existing
qualified T0087/T0092 stream. Research-use-only terms are accepted for this
private research instrument; no raw text, derived stream or checkpoint is
published.

## Expert utilization and maturity

The final physical-expert update audit and per-domain/pass routing loads are in
`expert-coverage.json`. The run records physical expert load, entropy, dead
flags, top-k and no-drop all-resident capacity. It does **not** assign semantic
expert labels or force routing. Maturity diagnostics are descriptive: the
learning curve, capability panels and routing are reported, and a negative
maturity outcome is not evidence that the architecture is unsound.

## Cost and safety

- Wall 419700.0 s; training 309032.7 s; evaluation
  4238.6 s; training throughput
  6471.8 content targets/s.
- Peak reserved 7,153,385,472 bytes; peak RSS
  7,322,996 KiB.
- Independent supervisor: completed, reason
  None; caps
  {"max_gpu_used_mib": 22000, "max_rss_kb": 12582912, "min_disk_kb": 20971520, "min_free_kb": 4194304}.
- No arbitrary timebox, early quality stop, cross-host transfer or unrelated
  process termination. No sealed test and no public weights.

## Checks

| Check | Status |
|---|---|
| data_identity | passed |
| source_rights | passed |
| actual_trainer_preflight | passed |
| eval_oracle | passed |
| committed_resume | passed |
| trajectory_evaluation | passed |
| expert_coverage | passed |
| actual_1b | passed |
| actual_2b | passed |
| cost_accounting | passed |
| resource_safety | passed |
| privacy | passed |
| regression | passed |

## Evidence and boundaries

- REP: `experiments/results/T0095/attempt-001/`
- Plan `0255c9ab7d3825daf221dbfae53cecf479a146344ef4ba3f07c78428678bc251`; config `45aa6b694105d012a9f8904c791eafa7abd7a9eb376a0f5c4f0439b7fe606f94`;
  tokenizer `4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc`.
- Validator output and hosted CI are recorded in `tests.txt`; this is a
  structurally valid report whether the overall status is passed or failed.
- One seed; no architecture adoption, no default change, no merge.
