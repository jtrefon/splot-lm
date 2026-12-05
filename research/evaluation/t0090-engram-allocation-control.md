# T0090 attempt-004 — meaningful allocation control and trainer closure

Status: implementation and synthetic actual-shape readiness only. No new
real-corpus learning, quality result, CUDA run, sealed test, checkpoint
acquisition or default adoption follows. The original M0 preregistration and
prospective late-benefit supplement remain frozen and byte-identical.

## C0: memory-free allocation-matched control

C0 is an opt-in `SPLOTCapacityLM` with a dense residual adapter at the same
post-prelude placement as M0. It has no lookup, table, frozen filler or inert
padding. The exact parameter allocation over I0 is:

| Component | Shape | Parameters |
|---|---:|---:|
| `W1` | 384 x 543 | 208,512 |
| `W2` | 543 x 1011 | 548,973 |
| `W3` | 1011 x 384 | 388,224 |
| `bias1` | 543 | 543 |
| `bias2` | 1011 | 1,011 |
| RMSNorm weight | 384 | 384 |
| scalar residual gate | 2 | 2 |
| **Total** | | **1,147,649** |

- I0 36,763,620; C0 37,911,269; C0+R2 37,923,557.
- All C0 parameters are trainable and optimizer-updated; there is no frozen
  table or unused capacity.
- `W1/W2/W3` are in the Muon partition as `capacity_projection`; biases and the
  scalar gate are AdamW; the RMSNorm is AdamW.
- Residual path: `h = h + valid * sigmoid(gate_weight * mean(norm(W3(.)), -1)
  + gate_bias) * norm(W3(.))`, applied after the prelude before the recurrent
  core. Padding is masked to identity.
- Active linear work is 1,145,709 multiply-adds/token. M0's active linear work
  is 98,304 `W_mem` + 769 gate MACs plus lookups; C0 is therefore
  **capacity-matched, not compute-matched** (about 11.56x the M0 active linear
  MACs). The measured cost is reported separately and is not called matched
  FLOPs.
- C0 shares the exact common initialization of I0 by adding its module after
  the complete baseline tree. Default I0/M0 and R1/R2 router behavior remain
  unchanged; C0 is default-off.

## Trainer production contract

`src/splot/m0_training.py` now defines the actual accumulated-update contract:

- exactly `accumulation` microbatches for a full window, or an explicit shorter
  `final_window=True` window; no fake padding sample and no silent denominator;
- optimizer objective is the equal mean of the actual nonempty microbatches;
  every microbatch must contain at least one NTP target and, for A2, one
  offset-2 target;
- count-weighted NTP and offset-2 values, per-microbatch counts and actual
  objective terms are reported separately from the equal-mean optimizer loss;
- compact `(order, head, row)` reductions use deterministic sorted unique
  `index_add_`; CPU is the deterministic reduction reference and CUDA remains
  unqualified;
- base global norm is clipped at `1.0` with `error_if_nonfinite=True`; global
  norm, gradients, model parameters, base state and sparse state are checked
  before and after commit;
- no table gradient clip. The older universal coordinate `<= lr` claim is
  removed. A historical-moment counterexample has ratio `1.003525` at
  `lr=0.003`, implying an actual update magnitude above `lr`; measured update
  norms are reported instead;
- a fatal partial commit poisons the trainer. Checkpointing and further steps
  are refused until an explicit trusted `recover_from_checkpoint`; no device
  crash rollback is claimed;
- checkpoint schema `splot-m0-checkpoint-v4` includes CPU/Python, CUDA device
  list when available and MPS RNG when supported; validation of config,
  accumulation, cursor, policy, topology, sparse generation and device RNG
  happens before mutation. v3 is loadable only through explicit
  `allow_legacy_v3=True` migration, which reports missing device RNG.

## Measurement arms

- I0: default SPLOTLM.
- M0: actual conditional-memory model, shared R1 router.
- C0: exact +1,147,649-parameter memory-free dense residual control.
- M0+R2: preserved pass-specific router compatibility check (not a quality arm).
- Authored bilingual packed IDs, B1/T128 and T512, A2/A4 full windows and
  explicit partial final windows, native Muon/AdamW and sparse table AdamW.
- CPU exact resume; MPS replay/nondeterminism recorded separately. No CUDA or
  MLX execution claim.

## Prospective matched M0 study (frozen, not executed)

The future I0/M0/C0 study uses a common config, common initialization,
common seed schedule and the same `base_clip=1.0` / actual-microbatch mean
policy. It retains the full original 25M/50M/100M gates and the prospective
late-benefit supplement, with no early quality stop. It reports corrected
content BPB (nats / bytes x ln 2), PL/EN x domain, distant-context paired
probes, route diagnostics, actual active/physical/optimizer-updated counts and
CPU/MPS/CUDA measured cost separately. At least three independent confirmation
seeds are required for a claimed difference; uncertainty is reported and the
C0 control is not treated as a quality arm by construction.

The current qualified ordered corpus and actual CUDA M0 study require a
separate reviewed task/device launch. No Linux result is a dependency here.
C0 becomes a reusable control after merge.

Future Engram-specific hypotheses remain separate: canonical tokenizer address
compression without Polish loss, key/value or dot-product gating, layer
placement and short causal convolution, table-size/collision scaling, matched
memory-vs-expert allocation, quantized table formats and deterministic
prefetch/residency. TALA/Floodgates remain retained candidates.

## Preserved frozen documents

- `research/evaluation/t0090-m0-preregistration.md`
  sha256 `6d6fdb606747cd32197e4ed90e90bb9ef9b20e24c43135a26b23e29896e2601d`
- `research/evaluation/t0090-m0-late-benefit-supplement.md`
  sha256 `cfdd91f257afeb1dcc0f1530d45af5f229925a8bbafbd7fdbd9dddfe5f253dca`

Both remain byte-identical. No learned quality or adoption claim is made.
