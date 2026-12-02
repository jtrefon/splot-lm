# Conditional causal n-gram memory reference (T0074 / #86)

Status: **design and address-reference prototype only**. No learned memory,
model change, training result or performance claim. Extends the reviewed
architecture-review Candidate A and T0026 §9; it does not duplicate a new
mechanism. All table geometry below is proposed, not adopted.

## 1. Causal address contract

- Token identity is the actual tokenizer ID (`vocab_size` and
  `tokenizer_sha256` are explicit). No text normalization or case/diacritic
  folding is implicit.
- Orders are bigram and trigram. Each order has independent head seeds; a
  head's row index is a deterministic BLAKE2b digest over
  `(order, head, seed, token IDs)` modulo `rows_per_head`.
- For prediction after position `p`, only the valid contiguous same-document
  prefix ending at `p` is used. No future token is read.
- `BOS` is an explicit start sentinel only at document position 0. `EOS`, other
  control IDs, padding, document gaps and invalid positions produce a **missing**
  address (`None`), never row 0.
- A document change resets address state; positions must restart at 0. Chunks
  may resume from an exported state only when tokenizer/config identity and the
  next position match.
- No table is materialized by the oracle. It reports row addresses, collisions
  and parameter/storage requirements only.

## 2. Learned module design (proposed, not implemented)

One optional early insertion after the first prelude block (or after the
prelude); the exact placement remains a separate ablation.

```text
rows = for order in {2,3}, head in 1..H: table[order,head][hash(...)]
e_t  = concat(rows)                      # K = 2*H*row_dim
u_t  = W_up e_t                          # d <- K
v_t  = W_down activation(u_t)            # K <- d (or a smaller gate width)
g_t  = sigmoid(W_gate [h_t ; u_t])       # FP32 sensitive gate
z'_t = z_t + g_t * v_t
```

- `A0`: no memory lookup.
- `A1`: one early lookup/projection; gate/output injected once.
- `A2`: retrieve once and re-gate the same immutable vector at each logical
  pass; the context-dependent gate/output is recomputed for each changed hidden
  state. The retrieved vector and projection may be shared across passes; the
  gate/output may not.
- Table rows are shared physical storage across recurrent depth. Logical
  recurrent state, KV and GDN state remain separate.
- Gate initialization must not be a dead double-zero product: use a small
  nonzero gain or one zero-initialized branch with a live bias.
- Table rows use a separate sparse/lazy optimizer contract; absent rows receive
  no update and no optimizer drift. Dense AdamW is the reference. Exact resume
  must bind row IDs, moments and touched-row sets. The dense projections/gate
  follow the existing FP32-sensitive/optimizer qualification.
- Historical T0066 A0/A2 checkpoints are unchanged; no memory is added to them.

## 3. Exact Nano/Mini allocation accounting

Baseline dimensions are the actual repo configs: Nano `d=384`, GQA 6/2 heads,
GDN 6, dense 1024, expert 512, 8 experts top-2, V32768; Mini `d=768`, GQA 12/4,
GDN 12, dense 2048, expert 1024, 8 experts top-2, V32768. Baseline physical
parameters and analytical decode MACs at T=512, R=2, A2, one NTP readout are
from the existing `tools/accounting.py` (not a measured FLOP count).

| Scale | Baseline physical | NTP base | Dormant MTP aux | Decode MACs/token | Active unique min/max |
|---|---:|---:|---:|---:|---:|
| Nano | 43,055,076 | 42,907,236 | 147,840 | 41,416,704 | 28,751,460 / 33,470,052 |
| Mini | 146,987,784 | 146,397,192 | 590,592 | 134,793,216 | 89,774,088 / 108,648,456 |

Proposed table geometries (2 orders × 4 heads; row_dim 32; projections
`2*d*K` plus a `2*d+1` gate):

| Geometry | Rows/head | Table params | Projection+gate | Total added | FP32 bytes | INT8 table bytes | AdamW moments (table) |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 4,096 | 1,048,576 | 196,608 + 769 (Nano) / 393,216 + 1,537 (Mini) | 1,245,953 / 1,443,329 | 4,983,812 / 5,773,316 | 1,048,576 | 8,388,608 |
| M1 | 16,384 | 4,194,304 | same | 4,391,681 / 4,589,057 | 17,566,724 / 18,356,228 | 4,194,304 | 33,554,432 |
| M2 | 65,536 | 16,777,216 | same | 16,974,593 / 17,171,969 | 67,898,372 / 68,687,876 | 16,777,216 | 134,217,728 |

All table candidates add 8 row lookups/token (`2 orders × 4 heads`). At FP32
that is 1,024 logical row bytes/token; at INT8 it is 256 B/token. A conservative
independent cold 4 KiB-page cap is 32 KiB/token. These are logical/upper-bound
storage figures, not measured I/O.

### P1 — primary near-iso-parameter and near-iso-active control

Fund M0 by reducing routed expert width, keeping all 8 experts/pool and top-2.
Expert parameter reduction is `32·3·d·w`; active decode reduction is
`8·3·d·w`. Choose integer `w` to match total parameters, then report the small
residuals rather than claiming exactness.

| Scale | Expert width | Added M0 | Expert params removed | Net parameter delta | Net decode MAC delta |
|---|---:|---:|---:|---:|---:|
| Nano | 512 → 478 (w=34) | +1,245,953 | −1,253,376 | **−7,423 (−0.017%)** | **−115,967 (−0.280%)** |
| Mini | 1024 → 1004 (w=20) | +1,443,329 | −1,474,560 | **−31,231 (−0.021%)** | **+26,113 (+0.019%)** |

P1 is the primary capacity-allocation comparison because it is close on both
physical parameters and active decode MACs. It is not exact; the residuals and
the unquantified optimizer/storage overhead must remain in the result.

### A1 — incremental iso-active incremental-capacity control

Keep the baseline expert width and add M1; then reduce expert width by 22 to
offset the memory projection MACs. This makes active compute approximately
equal while memory adds storage:

| Scale | Expert width | Net parameter delta | Net decode MAC delta | Interpretation |
|---|---:|---:|---:|---|
| Nano | 512 → 490 | +3,580,673 (+8.31%) | −5,375 (−0.013%) | iso-active, extra resident capacity |
| Mini | 1024 → 1002 | +2,967,041 (+2.02%) | −10,751 (−0.008%) | iso-active, extra resident capacity |

### Complementary MoE-only controls

- `E1`: same expert-width reduction as A1, no memory. Same active compute;
  lower total parameters by the memory total (disclosed).
- `E0`: same expert-width reduction as P1, no memory. Same expert capacity and
  active expert compute; lower total parameters by M0.
- `S`: unchanged baseline.
- `S+M1`: memory added without expert reduction; isolates the full incremental
  cost rather than matched allocation.

No single pair is exactly iso-parameter, iso-active and iso-resident-byte.
Exact simultaneous matching is impossible for this table geometry because table
parameters scale with rows while active projection work scales with `d·K`; the
table is intentionally a parameter-heavy, active-cheap capacity. The primary P1
pair is therefore explicitly near-matched, with A1/E1 and P1/E0 complementary
controls. All parameter counts include projections and gate; optimizer state,
FP32/INT8 storage and logical row bytes are reported separately. No table
parameters are hidden outside the total.

## 4. Linux A/B learning design (future, not executed)

- Frozen train-only v4 manifest/tokenizer/order/seeds/target bytes; no validation
  or test lookup retrieval; no raw text transfer.
- Preregister table capacity/heads/gate initialization and placement. Fit table
  rows on train only; validation/test are evaluation-only.
- Arms: S baseline, P1 memory, E0 MoE-only capacity control, A1 memory and E1
  MoE-only active control. Same token stream, update count, optimizer grid and
  evaluation panel within each matched regime.
- Causal interventions: (i) exact lookup vs collision-matched shuffled address
  (same rows/parameter/compute, wrong causal key), (ii) zero residual vs live
  gate (same compute), (iii) document-reset on/off negative control (must fail
  or be excluded), (iv) prefix/future perturbation invariance.
- Report held BPB/NLL per domain and language, content-only and ordinary
  denominators, rare/common n-gram bins, local repetition and long-range
  diagnostics, route participation, table row coverage, collisions, per-row
  gradient participation, touched-row optimizer semantics, exact resume/rollback
  and full wall/resource cost.
- Gates: no quality claim from untrained or too-small row coverage; no
  throughput claim from table lookup alone; no adoption if P1 does not beat E0
  or if A1 does not beat E1 at the declared cost; collision-matched shuffled
  lookup must not match the real causal gain.
- Row capacity requires enough distinct n-grams; the historical 56k-token pilot
  is insufficient for large-table conclusions. No large corpus or training is
  authorized by this document.

## 5. Non-claims and unresolved decisions

No learned-memory benefit, novelty, quality, latency, bandwidth, energy or
hardware claim. The address oracle is a causal reference, not the module. Open:
placement after prelude vs first block, projection rank, gate parameterization,
table quantization, sparse optimizer details, row eviction/export, and whether
the table should be shared across passes (retrieval/projection yes; gate/output
no). External comparisons are limited to the already-reviewed repo sources;
no new literature/data acquisition.

## T0075 versioned correction (append-only; supersedes §3 arithmetic)

This correction preserves the original design text above. T0075 implements the
single-projection module actually tested: `u = W_mem e` with `W_mem: d×K`, a
scalar gate `sigmoid(W_gate [h;u] + b)` with `W_gate` shape `1×(d+K)`, and
`h + g*u`; there is no separate `W_down` returning `K`. K = 2 orders × H heads ×
row_dim. For 2 orders × 4 heads × 32 dims, K=256.

Corrected M0/M1/M2 totals (table + one `d×K` projection + `2d+1` gate):

| Geometry | Table params | Nano total | Mini total | Nano FP32 B | Mini FP32 B |
|---|---:|---:|---:|---:|---:|
| M0 (4,096 rows/head) | 1,048,576 | 1,147,649 | 1,246,721 | 4,590,596 | 4,986,884 |
| M1 (16,384) | 4,194,304 | 4,293,377 | 4,392,449 | 17,173,508 | 17,569,796 |
| M2 (65,536) | 16,777,216 | 16,876,289 | 16,975,361 | 67,505,156 | 67,901,444 |

R2 routing has **16** selected expert calls/token (4 pools × 2 passes × top-2),
not 8. The current `SparseFFN` ties the shared-expert width to the routed width;
P1 below assumes a future independent shared width and keeps it at baseline.
Without that code change, reducing routed width also removes shared parameters
and active work, so P1 is a proposed allocation, not a current-knob result.

Active memory work: retrieval rows have no MAC; `W_mem` is `d·K` once per token;
the gate is `(d+K)` and the residual elementwise add is `d` per gated pass. Under
A2/R2, projection occurs once and gate/output twice:

| Scale | Projection | Gate+add per pass | R2 memory MACs |
|---|---:|---:|---:|
| Nano | 98,304 | 1,024 | 100,352 |
| Mini | 196,608 | 1,792 | 200,192 |

Corrected P1 using M0 and routed-width reduction only (shared unchanged):

| Scale | Width | Params removed | Net params | Active expert removed | Net R2 MAC delta |
|---|---:|---:|---:|---:|---:|
| Nano | 512→481 (w=31) | 1,142,784 | +4,865 (+0.011%) | 571,392 | −471,040 (−1.14%) |
| Mini | 1024→1007 (w=17) | 1,253,376 | −6,655 (−0.005%) | 626,688 | −426,496 (−0.32%) |

A1 uses M1 and reduces width to offset memory gate/projection:

| Scale | Width | Net params | Net R2 MAC delta |
|---|---:|---:|---:|
| Nano | 512→506 (w=6) | +4,072,193 (+9.46%) | −10,240 |
| Mini | 1024→1018 (w=6) | +4,171,265 (+2.84%) | +89,600 |

The exact simultaneous iso-parameter/iso-active comparison remains impossible
for this table geometry. P1 is near-parameter with a disclosed active gap; A1 is
near-active with extra storage; E0/E1 are MoE-only controls. Repeated training
forward/backward, row optimizer bytes, row touches and shared-width assumptions
must be reported separately. No allocation number here is a measured cost.

## T0076 versioned correction (append-only; early injection and R2 accounting)

T0076 integrates one **early** injection after the prelude, not A2 objective
re-gating. Its active matrix work is `d·K + 2d` once per token (Nano 99,072,
Mini 198,144), plus separate elementwise sigmoid/scale/add. If a future design
re-gates at R2, the gate work is `d·K + 4d` (Nano 99,840, Mini 199,680); these
must not be conflated with native MTP A2 readouts. R2 routing remains **16**
selected expert calls/token (4 pools × 2 passes × top-2).

Corrected P1/A1 arithmetic with early injection and one `d×K` projection,
`2d+1` gate, and routed-width reduction only (independent shared width still a
future change):

| Regime | Scale | Width | Net params | Net active MACs |
|---|---|---:|---:|---:|
| P1 M0 | Nano | 512→481 (w=31) | +4,865 | −472,320 |
| P1 M0 | Mini | 1024→1007 (w=17) | −6,655 | −428,544 |
| A1 M1 | Nano | 512→506 (w=6) | +4,072,193 | −11,520 |
| A1 M1 | Mini | 1024→1018 (w=6) | +3,950,081 | −23,040 |

P1 is near-parameter with a disclosed active gap; A1 is near-active with extra
storage for Nano and lower parameters/active for Mini in this corrected
accounting. The earlier Mini A1 `+2.84% / +89,600` line in the T0075 append is
superseded by this disclosure; historical text remains preserved. Exact
simultaneous iso-parameter/iso-active remains impossible for this geometry.
