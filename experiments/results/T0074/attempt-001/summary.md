# T0074 attempt-001 — causal conditional n-gram reference and matched allocation

- **Task:** T0074 IMP+VAL, issue #228, #86/#85/D0041.
- **Instruction/main commit:** `82730a3` (zero open PRs at start).
- **Tested/source commit:** `34dbe314b8ad4ea81d4cc829ccb2bb6da7eacb01`.
- **Window:** 60-minute bounded engineering.
- **Outcome:** deterministic causal address reference and matched Nano/Mini
  allocation design delivered; **11/11 hosted CPU tests passed**. Live gate was
  blocked (**3.62 GiB available, abnormal pressure, 5.27 GiB swap**), so no local
  tests, torch, model, GPU/MPS, large corpus or actual table allocation occurred.

## 1. Causal address reference

`tools/t0074_ngram.py` is standard-library only:

- bigram and trigram heads with independent fixed seeds;
- deterministic BLAKE2b over explicit `(order, head, seed, token IDs)`; never
  Python's randomized `hash()`;
- only the valid contiguous same-document prefix ending at `p` is used; no
  future token is read;
- BOS is an explicit document-start sentinel only; EOS, other control IDs,
  padding, invalid positions and document gaps produce `None`, never row 0;
- document changes reset state and require position 0; chunks resume only with
  matching tokenizer/config identity and next position;
- multiple heads, per-order/head row addresses, collision/duplicate/row-use
  accounting, parameter and FP32/INT8 byte accounting;
- no table rows are allocated. Collision tracking is bounded; chunk length,
  heads, rows and tracked keys are capped;
- malformed token IDs, positions, documents, padding metadata and shapes fail
  closed.

Tests cover a hand-computed BLAKE2 row oracle, BOS/EOS, document isolation,
chunked 2+2 resume, document-boundary resume, future-token perturbation prefix
invariance, padding/invalid reset, malformed inputs, resume identity mismatch,
collision/duplicate accounting and cross-process determinism (`PYTHONHASHSEED`
varied).

## 2. Matched Nano/Mini allocation design

`research/implementation/conditional-ngram-reference.md` defines the proposed
trainable module: shared physical hashed tables, an aggregate lookup/projection,
a context gate and early residual injection; retrieval/projection may be shared
across recurrent passes but the gate/output is recomputed for changed hidden
states. Sparse row optimizer semantics are explicitly separate from dense
matrix updates.

Exact baseline accounting uses the actual repo dimensions and existing
`tools/accounting.py`:

| Scale | Physical | Decode MACs/token (T512 R2 A2) |
|---|---:|---:|
| Nano | 43,055,076 | 41,416,704 |
| Mini | 146,987,784 | 134,793,216 |

Three proposed table geometries (2 orders × 4 heads × 32 dims):

- **M0:** 4,096 rows/head; 1,048,576 table params; total added 1,245,953
  (Nano) / 1,443,329 (Mini); 4.98/5.77 MB FP32.
- **M1:** 16,384 rows/head; 4,194,304 table params; total added 4,391,681 /
  4,589,057; 17.57/18.36 MB FP32.
- **M2:** 65,536 rows/head; 16,777,216 table params; total added 16,974,593 /
  17,171,969; 67.90/68.69 MB FP32.

The primary **P1** comparison funds M0 by reducing routed expert width:
Nano width 512→478 gives **−0.017% parameters** and **−0.280% decode MACs**;
Mini 1024→1004 gives **−0.021% parameters** and **+0.019% decode MACs**. This is
a near-match, not an exact identity. **A1** adds M1 with width 22 lower
(+8.31%/+2.02% parameters, near-identical MACs) as an incremental-capacity
control; **E0/E1** are MoE-only controls. Exact simultaneous iso-parameter,
iso-active and iso-resident matching is impossible for this table geometry:
table parameters scale with rows while active projection work scales with `d·K`.
No table parameters are hidden outside the total; optimizer state, FP32/INT8
storage and logical row bytes are separate.

## 3. Future Linux experiment and causal interventions

The design preregisters S/P1/E0/A1/E1 arms with frozen train-only manifest,
tokenizer, order, seeds and target bytes; no validation lookup retrieval. Causal
controls include real lookup vs collision-matched shuffled address, live gate vs
zero residual, document-reset negative control and prefix/future perturbation.
Required reporting includes held BPB/NLL per domain/language with content-only
denominator, rare/common n-gram bins, row coverage, collisions, gradient
participation, route participation, exact resume/rollback and full cost.
No learning result or adoption is claimed.

## 4. Qualification and limits

- Hosted CPU CI `46833324302` at tested SHA: **11/11 T0074 tests passed** in
  0.085 s; full regression passed in 6m38s.
- No learned memory, table materialization, model, GPU/MPS, corpus or training.
- Allocation numbers are analytical planning estimates from repo dimensions,
  not measured FLOPs, memory or I/O.
- The address oracle is not the trainable module and does not establish quality,
  collision cost or row coverage on real data.
- No merge or next task.
