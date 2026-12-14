# T0105/001 — partition-stable two-token verification

Status: **blocked** (structural REP status; not scientific acceptance).

Native MTP is retained regardless of this Mac screen outcome.

## Result

- Pinned cells: 34; T0104 failures 11; matched passes 11; unused-dev cells 12 (PL holdout partial: True).
- Untouched D2 D0038 failures reproduced in 21 cells; token/route exactness: 34/34.
- Sequential partition-consistent candidate: tokens 34/34 cells pass; snapshot alias failures 0.
- First divergence: {'first_key': "('C', 1, 0)", 'first_key_type': 'GDN', 'keys': {"('C', 1, 0)": {'max_abs': 5.0067901611328125e-06, 'max_norm': 0.040428850799798965}, "('C', 1, 1)": {'max_abs': 1.33514404296875e-05, 'max_norm': 0.09170784056186676}, "('C', 1, 2)": {'max_abs': 1.430511474609375e-05, 'max_norm': 0.08409986644983292}, "('C', 1, 3)": {'max_abs': 1.9073486328125e-05, 'max_norm': 0.10957087576389313}, "('C', 2, 0)": {'max_abs': 4.291534423828125e-06, 'max_norm': 0.036051224917173386}, "('C', 2, 1)": {'max_abs': 1.33514404296875e-05, 'max_norm': 0.07322345674037933}, "('C', 2, 2)": {'max_abs': 1.2636184692382812e-05, 'max_norm': 0.10178135335445404}, "('C', 2, 3)": {'max_abs': 1.9073486328125e-05, 'max_norm': 0.09502674639225006}, "('P', 0, 0)": {'max_abs': 9.5367431640625e-07, 'max_norm': 0.009524619206786156}, "('P', 0, 1)": {'max_abs': 9.5367431640625e-06, 'max_norm': 0.08224722743034363}, "('Q', 2, 0)": {'max_abs': 1.9073486328125e-05, 'max_norm': 0.162247896194458}, "('Q', 2, 1)": {'max_abs': 2.288818359375e-05, 'max_norm': 0.1534373164176941}}, 'logits_max_abs': 8.58306884765625e-06, 'max_abs': 2.288818359375e-05, 'max_norm': 0.162247896194458, 'role': 'verify2', 'tokens': 2}
- Timing measured: True; promotion gate False; no speed claim.

## Verification

- Supervisor: complete, 48 samples, min memory 34, max RSS 2239381504, disk 97636900864.
- CPU FP32; no training, default change, transfer or Linux dependency.

## Limitations

- T0099 partial exposure weights; scoped mechanism result.
- PL unused-dev holdout has one independent family; marked partial.
- No architecture rejection; native MTP retained.
- No cross-device extrapolation or automatic continuation.

