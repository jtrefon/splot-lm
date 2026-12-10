# T0090 attempt-011 — three-seed independent CUDA confirmation

Task: #85 / T0090/011, IMP+EXP+VAL. Task commit `5cd8a5bd78e710d5555d302ee77792225d33c509`. Fresh paired seeds 43/44/45; exploratory seed42 is excluded from primary confirmation.

## Outcome

Overall REP status: **failed**. The nine fresh I0/M0/C0 trajectories completed the frozen 100M schedule. Scientific gate outcomes are reported per seed and at seed level; no gate was relaxed and no arm/seed was substituted.

## Arms

| Seed | Arm | Final content BPB | Wall s | Training-only s | Peak reserved B |
|---:|---|---:|---:|---:|---:|
| 43 | I0 | 1.446150 | 15960 | 14027 | 6977224704 |
| 43 | M0 | 1.444262 | 23006 | 20017 | 7017070592 |
| 43 | C0 | 1.448433 | 15988 | 14044 | 7029653504 |
| 44 | I0 | 1.448478 | 16384 | 14399 | 6991904768 |
| 44 | M0 | 1.441978 | 23185 | 20202 | 7035944960 |
| 44 | C0 | 1.441084 | 15915 | 13960 | 7035944960 |
| 45 | I0 | 1.447922 | 15873 | 13954 | 6977224704 |
| 45 | M0 | 1.445775 | 22921 | 19942 | 7050625024 |
| 45 | C0 | 1.445226 | 15890 | 13970 | 7040139264 |

Each arm completed exactly 6,252 updates / 100,000,000 content targets / 100,008,817 NTP / 99,808,664 A2 labels with the frozen final cursor.

## Primary three-seed confirmation

| Contrast | Seed 43 | Seed 44 | Seed 45 | Mean | Sample SD | Two-sided 95% t | One-sided 97.5% upper | Pass |
|---|---:|---:|---:|---:|---:|---|---:|---|
| M0 − I0 | -0.001887 | -0.006500 | -0.002146 | -0.003511 | 0.002591 | [-0.009948, 0.002926] | 0.002926 | False |
| M0 − C0 | -0.004170 | 0.000894 | 0.000549 | -0.000909 | 0.002829 | [-0.007938, 0.006120] | 0.006120 | False |

Per-seed conditional group-bootstrap intervals (10,000 resamples on the same 2,057 frozen validation groups; conditional on the fixed seed, not seed-population inference):

| Seed | M0 − I0 | M0 − C0 |
|---:|---|---|
| 43 | −0.001887 [−0.003126, −0.000380] | −0.004170 [−0.007683, −0.001278] |
| 44 | −0.006500 [−0.007954, −0.005318] | +0.000894 [−0.001589, +0.003860] |
| 45 | −0.002146 [−0.003653, +0.000143] | +0.000549 [−0.000652, +0.001667] |

Signs: M0 − I0 is negative/negative/negative (exact two-sided sign p=0.25); M0 − C0 is negative/positive/positive (exact two-sided sign p=1.0). The sign test is n=3 and underpowered.

Predeclared rule: mean seeded contrast <= −0.01 BPB AND one-sided 97.5% Bonferroni Student-t upper bound < 0 (df=2) for **both** contrasts. Result: **False**. The normal approximation is exploratory and underpowered (n=3); groups are never pooled as independent seeds.

## Original and late gates per seed

| Seed | Original gate | 25M M0−I0 | 50M M0−I0 | 100M M0−I0 | 100M M0−C0 | Late gate |
|---:|---|---:|---:|---:|---:|---|
| 43 | True | -0.012236 | -0.016327 | -0.001887 | -0.004170 | False |
| 44 | False | 0.019427 | -0.003817 | -0.006500 | 0.000894 | False |
| 45 | False | 0.012301 | 0.002840 | -0.002146 | 0.000549 | False |

## Capability at every milestone

| Seed | Milestone | M0 dev correct | Lost vs I0 | New failure cells | Long probe M0−I0 | Guard |
|---:|---|---:|---:|---|---:|---|
| 43 | 025M | 0 | 0 | 0 | -0.013273943620119022 | True |
| 43 | 050M | 1 | 0 | 0 | -0.01640017928076487 | True |
| 43 | 100M | 22 | 0 | 0 | -0.002373127575547196 | True |
| 44 | 025M | 0 | 2 | 1 | 0.020718194147386182 | False |
| 44 | 050M | 13 | 0 | 0 | -0.0026937357567755615 | True |
| 44 | 100M | 4 | 1 | 1 | -0.006817058395292008 | False |
| 45 | 025M | 3 | 8 | 5 | 0.012832347004773759 | False |
| 45 | 050M | 22 | 0 | 0 | 0.0016258094592893624 | True |
| 45 | 100M | 5 | 8 | 5 | -0.002350158282379722 | False |

All seeds/all milestones guard: **False**. Final-100M-only outcome for comparability: **False**. Held-authored panel is reported separately; the sealed corpus test was not read. The 24-case panels do not support a general capability claim.

## Cost and resources

- Total committed: 56,268 updates across 9 arms; 900,000,000 content targets.
- Observed wall total: 165122 s; training-only total: 144513 s; evaluation total: 13501 s.
- Per-seed full/partial M0-vs-I0 cost ratios:
  - seed 43: full 1.435×, partial 1.384×.
  - seed 44: full 1.485×, partial 1.392×.
  - seed 45: full 1.478×, partial 1.414×.

## Qualification

Actual CUDA preflight passed for every seed: frozen schedule oracle revalidated on identical pins, exact per-seed common initialization, strict fresh-process 2+2 vs 4 resume for model/base optimizer/sparse moments/RNG/cursor, cache/pad/EOS/document reset, stale rejection, poison recovery, evaluation path and three paired full/partial cost repeats. All nine arms ran under independent owned-group supervisors with live host/GPU/disk telemetry and finite caps.

## Limitations and boundaries

- Three fixed seeds are an exploratory confirmation under a normal approximation; this is not population inference.
- C0 is physical-capacity matched, not compute matched.
- The 24-case dev and 24-case held-authored probes are small frozen panels; no general capability claim follows.
- The held-authored panel is not the sealed corpus test.
- No default adoption, prior-arm reuse, sealed scoring or automatic next task follows.

## Procedural incident

The first supervised launch at 2026-12-08T10:47:16Z used a zsh loop that passed "43 I0" as a single word. The trainer itself received the correct per-seed config, but the supervisor output and status paths contained a space, so supervisor progress tracking was invalid. No training update or history row had been written; the arm was still in the 0M checkpoint/evaluation phase. The owned process group was stopped, the partial 0M artifacts, bad launcher and supervisor telemetry were preserved locally under misconfigured-start/, and the launcher was fixed to parse explicit SEED:ARM pairs and validate two arguments. The clean restart began at 2026-12-08T10:48:35Z. No data, seed, gate, schedule, source pin or scientific criterion changed.
