# T0084 read-only SPLOT adapter contract

Status: implemented and hosted-CPU qualified with an actual tiny SPLOT model.
No compatible trained local checkpoint was found, so no learned-capability
result is claimed.

## Scope

`tools/t0084_adapter.py` is a read-only executable adapter. It:

- loads the actual `splot.SPLOTLM` class and the existing checkpoint state-dict
  layout (`payload["model"]`, optional `payload["identity"]`/`history`);
- loads an explicit tokenizer artifact and validates its SHA-256;
- validates config/checkpoint/tokenizer/source-commit/prompt/split identities;
- validates document IDs, position resets and the valid mask before forward;
- scores every declared answer candidate on the full context;
- emits a sanitized JSON report and never writes the checkpoint.

It does not train, fine-tune, modify, acquire, transfer or publish checkpoint
tensors.

## Checkpoint and tokenizer identity

The CLI requires:

```
--checkpoint PATH --config PATH --tokenizer PATH
--source-commit 40-hex --split dev|held --model-id LABEL
--expected-checkpoint-sha256 --expected-config-sha256
--expected-tokenizer-sha256
```

The report records the actual checkpoint/config/tokenizer SHA-256, source
commit, model ID, parameter count and parameter digest, loops, device and
checkpoint kind. A checkpoint `identity` block, when present, must agree on
config SHA-256, source commit and tokenizer binding. The model and tokenizer
vocabularies must match; state-dict loading is strict.

Only `dev`/`held` synthetic splits are accepted. `test` is rejected.

## Mask and target rules

The prompt is built from:

- declared context documents with explicit document IDs;
- the question document;
- the declared choice document;
- segment-boundary tokens.

The adapter derives one `document_ids` value per token, resets `position_ids`
whenever the document changes, and asserts positions advance within a document.
The candidate is appended after an explicit boundary token and scored with EOS
as the final target. The target positions are exactly the candidate boundary,
each candidate token position, and the EOS position; no future token or answer
oracle is read.

## Candidate scoring

For candidate `c` with tokens `t_1..t_n`:

```
score(c) = (sum_i log p(t_i | prompt, t_<i) + log p(EOS | ...)) / (n + 1)
```

The selected choice is the highest mean log-probability; exact ties use the
lowest declared `choice_id`. The report includes both the content sum and the
EOS log-probability, so content and EOS are not conflated. A greedy diagnostic
is emitted separately and is not used for the forced-choice score.

`independent_oracle()` in the module recomputes candidate log-probabilities
directly from the model logits and `torch.log_softmax` without using the
adapter's ranking path. Tests compare the two.

## Qualification evidence

The hosted CPU tests construct a deterministic tiny actual `SPLOTLM` with the
same sparse/recurrent code path (2/4/2 topology, width 32, 8 experts), save it
in the real checkpoint format, load it through the adapter, and verify:

- finite deterministic candidate scores;
- independent direct-logits oracle agreement;
- multi-token mean normalization and full prefix-boundary scoring;
- reset/control document-ID masks;
- counterfactual prompt/answer separation;
- causal prefix invariance when a future token changes;
- token-distance monotonicity and truncation rejection;
- CLI reproducibility and explicit random-weight/learned separation.

This is **random-weight execution plumbing**, not a learned capability result.
The report sets `capability_claim=false` and `learned_capability_claim=false`
for that fixture.

## Local checkpoint availability

A read-only search of the local project/home locations found no
`checkpoint-final.pt`, `checkpoint-9000000.pt` or compatible SPLOT checkpoint
and no matching production tokenizer artifact. No checkpoint was acquired or
transferred. A future run must provide an existing verified checkpoint and its
tokenizer; the adapter will fail closed on identity or vocabulary mismatch.

## Group-level export contract

A future trained-checkpoint evaluation can export per-case group records for
the T0084 evidence v2 schema:

```json
{
  "kind": "group",
  "run_id": "<run label>",
  "group_id": "<case_id>",
  "component_id": "<pair_id or family_id>",
  "domain": "capability",
  "language": "pl|en",
  "source": "synthetic-t0084",
  "split": "validation",
  "support": <answer token count>,
  "covered_bytes": <answer UTF-8 bytes>,
  "content_nll_nats": <negative content log-probability>,
  "eos_count": 1,
  "eos_correct": <0|1>,
  "eos_nll_nats": <negative EOS log-probability>
}
```

The export must use the same frozen cases, tokenizer hash and checkpoint hash as
the report. It must not relabel a synthetic fixture as a held natural-context
panel. `support`, `covered_bytes` and `component_id` must remain identical
across paired arms and checkpoints, as required by the evidence v2 auditor.

## Report limitations

- No natural-context or contamination claim.
- No learned capability from a random-weight fixture.
- The fixture tokenizer is a reference byte-BPE, not a production tokenizer.
- CPU-only qualification; no MPS/CUDA/UMA claim.
- No checkpoint tensors, raw corpus or private path is published.
