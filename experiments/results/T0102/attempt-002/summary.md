# T0102/001 — exact recurrent cache catch-up feasibility

Status: **blocked** (structural REP status; not scientific acceptance).

## Question and answer

R2 can be deferred during shallow-token decisions and restored exactly before a later full-depth decision, but the state dependency is causal within the document: a deferred span must be caught up from the last committed C2/Q2 state before the next full-depth decision. The R2 work is delayed, not avoided. Only a terminal tail that is never flushed avoids R2 work; flushing pays it and restores the complete state.

## State contract

The public `RecurrentCache` API requires matching owner, rows, loops, readouts, algorithm and the complete P/C1/C2/Q1/Q2 key layout. A loops=1 cache cannot be resumed at loops=2, and no public method accepts saved R1 hiddens for catch-up. The exact path is therefore a task-local prototype; core code and defaults are unchanged.

## Fixtures

- Deterministic tiny-model cases: 7; all pass: True.
- Masks: none, one exit, consecutive 2/4/8 exits, alternating, terminal pending, and document boundary reset.
- At every full-depth call, logits and C2/Q2 state match both incremental control and independent full-prefix recomputation within 1e-5; discrete routes match exactly.
- Rejection cases (position/order, document change, poisoned pending activation, non-contiguous pending, owner/layout, loops) reject before mutation.

## Limited actual panel

| Arm | Exits | Full calls | Catch-up | Flush | BPB | Parity |
|---|---:|---:|---:|---:|---:|---|
| always_r2 | 0 | 256 | 0 | 0 | 1.535082 | True |
| alternating | 128 | 128 | 128 | 0 | 1.541608 | True |
| burst4 | 208 | 48 | 208 | 16 | 1.537851 | True |
| entropy50 | 138 | 118 | 138 | 31 | 1.540365 | True |

The 16-family panel is descriptive; no noninferiority or quality claim is made. Shallow choices use R1 logits; full choices use R2. Argmax differences between R1 and R2 at shallow positions are reported separately in `actual.json`.

## Work accounting

| Arm | C2 positions | R2 logits | Ratio vs always-R2 | Flush | Discarded |
|---|---:|---:|---:|---:|---:|
| always_r2 | 256 | 256 | 1.0 | 0 | 0 |
| alternating | 256 | 128 | 1.0 | 0 | 0 |
| burst4 | 256 | 64 | 1.0 | 16 | 0 |
| entropy50 | 256 | 149 | 1.0 | 31 | 0 |

Catch-up positions are counted as forwarded R2 positions. `true_r2_work_avoided` is nonzero only for unflushed terminal tails; the table's flush column shows the cost of completing the state.

## Paired cost

| Path | Median (s) | Amortized ms/decision |
|---|---:|---:|
| always_r2 | 0.139615 | 8.726 |
| deferred_incremental | 0.147962 | 9.248 |
| deferred_recompute | 1.007749 | 62.984 |

No latency claim: the timing is a bounded CPU screen on four families with one warmup and five paired alternating-order runs.

## Router margin

Corrected top-two margin is nonnegative at all 256 limited positions; the flawed fixed-column margin is negative at 157 positions. The prior T0101 gate is unchanged.

## Resource safety

- Supervisor: complete; samples: 23; min memory level: 65; max child RSS: 1160806400; max MPS driver: 0; disk floor: 108050763776.
- CPU only; no training, default change, checkpoint publication or Linux dependency.

## Limitations

- One partial 147M checkpoint, one seed, 16 prose families; descriptive only.
- The exact catch-up path is a task-local prototype, not a public API.
- No adaptive deployment, generation trajectory or latency claim.
- Catch-up of an interior span does not reduce total R2 work.

Full thresholds, per-position parity, rejection messages, work counters and timing spreads are in the JSON evidence.
