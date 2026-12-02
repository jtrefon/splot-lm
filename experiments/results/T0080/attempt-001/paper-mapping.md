# T0080 paper mapping — GDN-2 and KDA+

Read: 2026-12-02. Exact versions used for implementation:

- **Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention**,
  Ali Hatamizadeh, Yejin Choi, Jan Kautz, arXiv:2605.22791v2,
  submitted 21 May 2026, revised 6 Nov 2026, NeurIPS 2026.
  <https://arxiv.org/abs/2605.22791v2>
- **KDA+: Understanding and Mitigating Recurrent State Instability**,
  Xichong Zhang et al., arXiv:2611.34051v3, submitted 25 Nov 2026,
  revised 30 Nov 2026.
  <https://arxiv.org/abs/2611.34051v3>

No code was copied. The implementation follows the equations and declared
constraints below, then maps them to SPLOT's existing state orientation.

## GDN-2

State `S_t ∈ R^{dk×dv}`, output `o_t = S_t^T q_t`.

- Erase/write gates: `e_t = b_t ⊙ k_t`, `z_t = w_t ⊙ v_t`,
  with `b_t ∈ [0,1]^{dk}`, `w_t ∈ [0,1]^{dv}`.
- Decay: `D_t = Diag(α_t)`, `α_t ∈ (0,1]^{dk}`.
- Gated Delta Rule-2 (Eq. 10):

  `S_t = (I - k_t e_t^T) D_t S_{t-1} + k_t z_t^T`.

- Gate parameterization (Eqs. 11–12):
  `b_t = σ(W_b x_t)`, `w_t = σ(W_w x_t)`,
  `g_t = -exp(a) ⊙ softplus(W_f x_t + δ)`, `α_t = exp(g_t)`.
  The paper computes the decay activation in FP32 before the kernel.
- KDA is recovered when `b_t = β_t 1_dk` and `w_t = β_t 1_dv`.
  Gated DeltaNet is recovered when decay is also scalar.
  These tied reductions are stated in Appendix A.5 and are tested at the
  operator level.

The erase operator `I - k_t (b_t ⊙ k_t)^T` is generally non-normal. The KDA+
paper's Theorem 3.1 gives its exact spectral norm:

`||A||_2 = (sqrt(μ²+γ²) + sqrt((2-μ)²+γ²)) / 2`,

with `μ = k^T(b⊙k)`, `γ = ||b⊙k - μk||_2`, for `||k||_2=1`.
Nonzero `γ` implies amplification `||A||_2 > 1`.

## KDA+ / stable delta rule

KDA+ keeps independent channel erase/write gates but makes erasure symmetric
and adds a decay-regulated residual write.

- `u_t = sqrt(b_t) ⊙ k_t`
- `z_t = w_t ⊙ v_t`
- `r_t = sqrt(1 - d_t²) ⊙ (k_t - u_t)`, `d_t = exp(g_t)`
- Symmetric erase: `A_t^sym = I - u_t u_t^T`.
- Stable delta update (Eq. 14):

  `S_t = A_t^sym D_t S_{t-1} + (u_t + r_t) z_t^T`.

- No-write transition bound (Proposition 4.1):
  `||A_t^sym||_2 ≤ 1`, `||M_t||_2 ≤ ||d_t||_∞ ≤ 1`,
  so without writes `||S_t||_F` is non-increasing.
- With writes, state growth is additive rather than a global boundedness
  guarantee; Section 4.2 gives the `O(sqrt(T))` bound under bounded values and
  zero initialization. This implementation does **not** claim global stability
  with arbitrary writes.
- KDA collapse: with `b_t = β_t 1_dk`, `w_t = sqrt(β_t) 1_dv`, and no residual
  path, the update is exactly KDA and, with scalar decay, the original GDN.
  The implementation exposes `residual=False` for this check.
- GDN-2 operator collapse: with `b_t = 1_dk` and no residual path, KDA+ equals
  GDN-2's symmetric special case; this is tested at the operator level. A full
  SPLOT model has a different write-gate parameterization, so full-model bitwise
  GDN-2 collapse is not claimed.

## Chunkwise form

The chunk implementation follows KDA+ Appendix A/4.3:

- cumulative decay `γ_i = exp(Σ_{j≤i} g_j)`;
- `E_i = γ_i ⊙ u_i`; `Ubar_i = u_i / γ_i`; `Rbar_i = r_i / γ_i`;
- `L = tril(E Ubar^T, -1)`; `J = tril(E Rbar^T, -1)`;
- `(I+L)[W U] = [E, (I-J)Z]`; `Δ = U - W S_in`;
- `S_out = Diag(γ_C) S_in + U_tail^T Δ + R_tail^T Z`;
- `O = Q_γ S_in + P_u Δ + P_r Z`.

`tools/test_t0080_reference.py` compares this chunk form against the tokenwise
KDA+ recurrence in FP64. The model's default execution is token scan; `chunk64`
is an opt-in reference implementation and is compared against scan in FP32.

## SPLOT mapping and deviations

- SPLOT state orientation already matches `state[head, key, value]` and
  `output = state^T q`; the mixer uses it unchanged.
- q, k and v use the existing short causal convolution and SiLU path. q and k
  are L2-normalized; q is scaled by `1/sqrt(head_dim)`, matching existing GDN.
- The log-decay uses a per-head rate `log_A` and a per-channel bias `dt_bias`,
  with a direct `f` projection. The paper uses a projection with a per-head
  broadcast rate and a per-channel bias; this is the same parameterization at
  the implemented head/channel granularity.
- Erase and write gates use independent linear projections and sigmoid; they
  are per key/value channel.
- SPLOT currently uses equal q/k/v head widths, so this candidate uses
  `dv = dk`. Grouped value heads are not implemented.
- The mixer has no short convolution on the gate/decay projections; the paper's
  block diagram applies the short convolution to q/k/v. This is a declared
  implementation choice, not a paper reproduction.
- The existing RMSNorm and SiLU output gate are kept; the paper's recurrent
  output normalization/output gate is therefore represented by the SPLOT block
  convention.
- The negative-eigenvalue erase variant `b∈[0,2]` is not implemented; all gates
  are constrained to `[0,1]` and invalid values fail closed.
- FP32 is the model execution precision; FP64 is used only for independent
  references and stability diagnostics. No mixed-precision or kernel-level
  performance claim is made.

## What is and is not claimed

- Implemented: mathematical references, gradients, chunk/token parity,
  stability diagnostics, an actual opt-in SPLOT candidate, packed document and
  cache behavior, A2 backward/update, and fresh-process 2+2 resume.
- Not claimed: trained quality, long-context learning, speedup, global
  stability with writes, or a 30M–100M+ result. Those require the separately
  reviewed future comparison in `t0080-preregistration.md`.
