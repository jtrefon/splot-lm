# T0088 preregistration — corrected stable mixer at actual Nano scale

Status: design only. No corpus training, sealed-test evaluation, checkpoint
transfer or default adoption is authorized. Margins remain unfilled until a
separately reviewed future amendment.

## Corrected candidate

The candidate is the KDA+ stable delta-rule mixer with:

- `g = -exp(log_A) * softplus(f(x) + dt_bias)` under FP32, with positive
  `exp(log_A)` rate;
- channel-wise erase/write gates and symmetric erase;
- decay-regulated residual write with prospectively defined zero derivative at
  `sqrt(0)` endpoints;
- log-domain causal decay ratios for the chunk path, with no gamma division or
  structural clamp approximation;
- the actual SPLOT Nano shape: V16k, width 384, 8 layers, 6 Q heads / 2 KV
  heads, head dim 64, expert intermediate 512. The baseline is the verified
  36,763,620-parameter T0082 I0 shape; the stable candidate physical parameter
  count is measured from the actual config.

## Qualification before any future learning

- Independent FP64 scan/chunk oracle over strong decay (`g` near 0, -50,
  -100), long sequences, multiple chunks/tails, nonzero initial state,
  residual on/off, mixed packed documents and padding.
- Independent projection gradient checks for q/k/v/decay/erase/write/state and
  endpoint-safe gate gradients.
- Native A2 objective with balance, actual Muon/AdamW partition, explicit
  parameter grouping and finite optimizer state.
- Fresh-process 2+2 vs4 exact model/optimizer/RNG/cursor/data-order resume on
  the actual Nano shape.
- CPU/MPS phase and memory measurement with true backend attestation and no
  silent fallback.

## Future matched design

- I0 baseline versus corrected stable candidate.
- 25M/50M/100M designed scale bands (actual parameter counts, not names).
- One exploratory seed first; >=3 independent seeds for confirmation.
- Same qualified corpus, production tokenizer, manifest, held validation,
  order, exposure and cost boundary.
- Actual target overshoot, matched prefixes, full wall/device cost, state
  stability and capability probes.
- Fill quality, capability, long-range retrieval and stability margins before
  outcomes. No test split, no post-outcome selection, no automatic training.

## Current non-claims

The current T0088 evidence is synthetic/tiny-batch qualification only. It does
not establish learned quality, convergence, speed, superiority or global
stability with writes.
