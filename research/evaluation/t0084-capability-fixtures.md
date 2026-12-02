# T0084 capability fixtures v2 — tokenized PL/EN probes

Status: implemented fixture/design qualification. This is a synthetic
diagnostic, not a natural-context capability score, contamination test,
production tokenizer, or learned-model result.

## Fixture set

`tools/t0084_capability.py generate --out DIR` writes:

- `tokenizer.json` — a frozen deterministic byte-BPE artifact;
- `capability-cases.jsonl` — 48 cases, 24 `dev` and 24 `held`;
- `capability-manifest.json` — counts, hashes, tokenizer identity, scoring
  rules, pair membership and limitations.

The 48 cases form 24 matched pair families across six tasks and both languages:

| Task | Pair roles | Manipulation |
|---|---|---|
| retrieval | `reset`, `control` | identical input tokens; reset uses distinct document IDs, control uses one continuous document |
| multi_hop | `near`, `far` | same two-hop support; filler inserted between support and question |
| distractor | `distractor`, `matched_neutral_value` | same support/filler/token distance; the competing distractor value becomes an unrelated opaque value |
| counterfactual | `factual`, `counterfactual` | same structure and choice set; switch state/value and answer change |
| context_distance | `near`, `far` | same support and question; filler count changes only the measured distance |
| copy_vs_retrieval | `copy`, `retrieval` | same answer/choices; copy controls for direct answer copying |

Held uses a different generator seed and disjoint content hashes. The answer
position is balanced over all four positions and is determined independently of
the answer string.

## Frozen tokenizer and distance

The tokenizer is the existing deterministic byte-BPE reference artifact
(`tools/bpe_reference.py`), requested vocabulary 320, trained only on the eight
declared synthetic documents listed in the manifest. Its artifact SHA-256 is
embedded in every case and in the manifest.

The tokenizer is a declared fixture, **not** the project production tokenizer.
A future trained-checkpoint run must use the checkpoint's own tokenizer identity;
the adapter fails closed unless the case and adapter tokenizer hashes match.

Distance is measured on the exact token sequence the model receives:

1. each document/question/choice segment is tokenized independently;
2. an explicit reserved boundary token is inserted between segments;
3. document IDs and position resets are derived from the declared document
   identities;
4. `support_to_query_distance_tokens` is the token-count difference between
   the end of the support segment and the start of the question segment;
5. the answer token span/count and every choice token count are recorded.

No character count, whitespace count, sentence count or other character proxy
is used. Cases above 512 tokens, or with a recomputed distance mismatch, are
rejected rather than truncated. `near` means at most 192 measured tokens in
this fixture family; `far` is above that.

## Forced choice and free generation

Forced choice scores each declared candidate on the full prompt:

- candidate tokens are appended after an explicit boundary token;
- EOS is part of the scored target;
- the ranking statistic is the arithmetic mean of candidate-token and EOS
  log-probabilities;
- ties use the lowest declared `choice_id`;
- chance is `1 / len(declared choices)` and chance-adjusted accuracy is
  `(accuracy - chance) / (1 - chance)`.

Free generation is a separate exact normalized-match report. It has no
invented chance baseline. Missing responses are reported with a reason and are
never scored as zero.

## Reset/control proof

The retrieval pair has identical token IDs but different document-ID masks.
`control` uses one continuous document ID; `reset` uses distinct support and
query document IDs, so position IDs reset at the boundary. This is checked from
the actual tokenized case, not from a metadata label.

The adapter additionally checks that changing a candidate token after the
boundary does not change prefix logits (within the documented finite-sequence
tolerance) and that factual/counterfactual prompts and answers differ while
their choice sets remain matched.

## Independent hand oracle

Tests cover:

- exact tokenizer round-trip/offset consistency and measured spans;
- support-before-question ordering and filler placement;
- near/far distance monotonicity and matched distractor distance;
- reset/control input-ID equality with different document IDs;
- choice-prefix avoidance and answer-position balance;
- forced-choice answer/foil/chance/tie behavior;
- free-generation normalization with no chance;
- truncation and recomputed-tokenization rejection.

## Limitations

- Synthetic fixtures only; no natural held context or contamination claim.
- No trained checkpoint result follows from the fixture itself.
- The reference tokenizer is not the project production tokenizer.
- The answer deliberately appears in the context for retrieval/copy tasks; the
  oracle field itself is never included in a prompt.
