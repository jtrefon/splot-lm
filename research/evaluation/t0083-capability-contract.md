# T0083 capability-probe adapter contract

Status: design only. No model, tokenizer, checkpoint, corpus or running evaluator
was changed. This contract is for future larger-data architecture comparisons
after a separately reviewed launch.

## Purpose

The capability probe is a bounded diagnostic, not a universal intelligence
score, contamination test, or replacement for held natural-language validation.
It tests synthetic retrieval, multi-hop association, distractor resistance,
counterfactual sensitivity, context distance, and copy-versus-retrieval
behavior in Polish and English.

## Fixture identity

The generator in `tools/t0083_capability.py` writes:

- `capability-cases.jsonl` — one canonical JSON object per case.
- `capability-manifest.json` — counts, generator seeds, split identity, limits,
  distance status, and limitations.

Every case carries:

- `schema = splot-t0083-capability-case-v1`
- stable `case_id` and `content_sha256`
- `task`, `language`, `split`, `generator_seed`
- `context`, `question`, `answer`, `foil`, `choices`
- `chance_accuracy`, `floor_accuracy`, `ceiling_accuracy`
- `counterfactual` with a changed perturbation, context, question, answer/foil
- `conditions`: `document_mode`, `causal_perturbation`, `copy_vs_retrieval`
- `distance`: design `bucket` plus `tokens = null` and
  `method = frozen_tokenizer_at_execution`
- `answer_oracle` with explicit normalization and accepted answers
- `natural_context = false`

Limits: at most 128 cases and 4 KiB per case. The current generator emits 48
cases (24 dev, 24 held) across six tasks, two languages, and disjoint generator
seeds. Dev and held content hashes must not overlap.

## Future checkpoint adapter

The future adapter supplies one response per case plus identity:

```json
{
  "schema": "splot-t0083-capability-response-v1",
  "case_id": "t0083-retrieval-en-dev-000-...",
  "response": "V...",
  "model_id": "...",
  "checkpoint_sha256": "<64 hex>",
  "tokenizer_sha256": "<64 hex>",
  "prompt_sha256": "<64 hex>",
  "decode": {"mode": "greedy", "max_new_tokens": 16},
  "token_distance": {
    "method": "frozen_tokenizer_at_execution",
    "tokens": null,
    "tokenizer_sha256": "<64 hex>"
  }
}
```

The adapter must fail closed on:

- unknown case IDs, duplicate responses, or a checkpoint/tokenizer hash mismatch;
- missing responses (report coverage and missing IDs; never score them as zero);
- token distance supplied as a character count or without the frozen tokenizer
  identity;
- answer text embedded in the prompt or response payload in a way that leaks the
  oracle;
- a test split; only `dev` and `held` synthetic fixtures are allowed.

## Scoring

`tools/t0083_capability.py` implements:

1. NFKC normalization, case folding, whitespace collapse, and stripping of
   outer punctuation.
2. Exact normalized match against the answer oracle's accepted answers.
3. Per-cell coverage, accuracy, mean chance accuracy, and chance-adjusted
   diagnostic `(accuracy - chance) / (1 - chance)`.
4. Cells for task, language, distance bucket, distance × language, document
   mode, causal perturbation, and copy-versus-retrieval.
5. Missing responses reported separately; unknown responses are invalid.

The scorer reports floor/ceiling and chance, but no universal IQ, significance,
or contamination claim. Synthetic correctness is a diagnostic of the declared
task construction.

## Distance rule

`distance.tokens` is deliberately `null` in the fixtures. A future execution
must run the exact frozen tokenizer and report token distance with its hash.
Character count, whitespace count, or sentence count must not be substituted
for token distance. The design `bucket` is only a cell label.

## Held natural contexts

Natural held contexts are not generated here. A future natural-context panel
must be separate, frozen, document-disjoint, and reported separately. Synthetic
fixtures cannot establish natural-context generalization or contamination.

## Integration boundary

- Read-only adapter: it reads cases and emits response records.
- No changes to the running T0082 evaluator, its runner, data or spec.
- No access to T0082 outcomes.
- No training, corpus acquisition, local model execution, MPS, or paid compute
  in this design task.
- No default adoption or ranking claim from synthetic probes alone.
