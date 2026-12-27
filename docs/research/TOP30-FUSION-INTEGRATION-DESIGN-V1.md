# Top-30 F1/F2 end-to-end fusion integration design v1

**Status:** design decision record; implementation not yet wired. This document converts the current component prototype into a testable integration contract. It does not claim measured capability.

## 1. Current implementation boundary

The current HIE language model is `CompiledCandidateModel` in `src/agi_ai/architecture_modules.py`. Its public forward path is `forward(input_ids) -> byte_logits`; it embeds byte IDs, runs the selected core, normalizes, and projects to the 256-byte vocabulary.

The current `FactSlotRetriever` in `src/agi_ai/fact_slot_retriever.py` accepts Python string lists and returns:
- per-fact slot logits;
- one answerable/unknown route logit per example;
- raw cosine similarity scores.

The current `copy_value_span` gathers an exact half-open byte span from the original source. It is not called by model generation.

The existing F0/F1/F2 audit instantiates the language model and retriever separately, then adds their parameter counts. That is a component inventory, not a joint-forward or joint-training test.

## 2. Integration decision

Keep the existing byte language model as the autoregressive generator. Integrate the retriever as a side branch inside a dedicated F1/F2 wrapper or an optional HIE fusion path. Do not modify all 30 candidates at once.

Use the existing byte embedding table as the shared value representation. For each parsed fact slot:
1. Parse the original input byte sequence into key spans, value spans, query-key span, and answer-marker position.
2. Encode query/fact keys with the shared FactSlotRetriever encoder.
3. Compute slot logits and the answerable/unknown route logit.
4. Convert each fact value's byte IDs through the language model's existing embedding table and mean-pool them; this introduces no new trainable projection.
5. During training, use a softmax-weighted sum of value representations. Add that context to the hidden state at the answer marker before the existing output projection.
6. During inference, select a slot only after route confidence passes the calibrated threshold. F2 copies the selected original value bytes using the recorded source span. F1 uses ordinary autoregressive generation.

This preserves gradient flow through the key encoder, slot scores, and value mixture during training. The deterministic parser and byte-span gather are data operations, not trainable modules.

## 3. Input and parser contract

The first integration target is the existing canonical byte prompt format:
`F:key=value;key=value;Q=query_key <A>`

The parser must return, per batch row:
- `fact_key_bytes: list[bytes]`;
- `fact_value_spans: list[tuple[int, int]]` into the exact original prompt bytes;
- `query_key_bytes: bytes`;
- `answer_marker_position: int`;
- `answerable: bool` only when deriving training labels from the dataset record, never from model-visible inference metadata.

Reject malformed prompts, duplicate fact keys, empty keys/values, missing query separators, out-of-range spans, and examples that exceed context. Add a separately tested alternate-format parser only after canonical format passes.

For batched training, keep a parallel metadata object produced by the dataset collator. Do not infer target labels from the prompt parser. The model must not receive target values, target indices, answerability labels, or held-out split labels in inference mode.

## 4. Training objective

Use a joint objective with explicit components:
- `L_lm`: ordinary next-byte cross-entropy over the target answer bytes.
- `L_slot`: cross-entropy over the correct fact-slot index for answerable examples.
- `L_unknown`: binary cross-entropy for the answerable/unknown route.
- Optional `L_consistency`: only add after the first three losses are stable; it should align the retrieved value representation with the teacher-forced answer representation without exposing target bytes at inference.

Initial experiment weights:
- `lambda_lm = 1.0`
- `lambda_slot = 0.5`
- `lambda_unknown = 0.25`
- `lambda_consistency = 0.0` for v1

These are starting hyperparameters, not established optima. Run a small ablation over slot/unknown loss weights after the base joint path is correct.

For unknown examples, mask `L_slot` and train `L_unknown`; do not invent a dummy fact slot target. For answerable examples, train all three primary losses.

## 5. F1 and F2 inference behavior

### F1
- Predict answerability using the learned route head.
- If answerable, select the highest-scoring fact slot and allow the LM to generate the answer autoregressively.
- If unknown, generate the protocol's unknown token/string.
- Report slot localization independently from generated exact match.

### F2
- Use the same learned route and slot selection as F1.
- Generate the slot marker/prefix through the language model.
- Once the selected slot is committed, copy the original value bytes from the validated source span.
- Keep copy operation outside the LM loss path; score the copied bytes against the target.
- If the route predicts unknown, abstain and do not copy.

Do not silently force the oracle slot during evaluation. Teacher-forced slot labels are allowed only in the training loss.

## 6. Parameter-budget invariant

The target remains 129,600 ±5%, i.e. 123,120–136,080 trainable parameters.

F0 is the width-92 HIE-005 baseline (132,848 parameters). F1/F2 use width-80 HIE-005 plus the 21,058-parameter FactSlotRetriever (126,978 total) in the current component estimate.

The proposed value-context path reuses the existing LM byte embedding and output head, so it adds no projection parameters. Before implementation is accepted, the joint wrapper's actual `sum(p.numel() for p in model.parameters() if p.requires_grad)` must equal the audited total. No uncounted trainable adapter, gate, or projection may be added.

## 7. Required tests before training

1. Parser unit tests: ASCII, multibyte UTF-8, duplicate keys, malformed separators, empty fields, truncated prompts, and context truncation.
2. Span parity: every extracted value span must reproduce the exact source bytes; duplicate values must still map to distinct fact slots.
3. Batch parity: mixed fact counts and padding must not allow padded slots to win.
4. Leakage test: target value, target slot, answerability label, and split metadata are absent from model inference inputs.
5. Gradient test: nonzero finite gradients reach the key embedding, bidirectional GRU, route MLP, and HIE language-model parameters.
6. Joint forward test: F1/F2 return the same [batch, sequence, 256] logits shape as F0.
7. Parameter test: exact joint count equals the budget audit and remains in band.
8. Generation test: no oracle slot; F1 uses autoregressive output; F2 copies only the model-selected slot.
9. Unknown test: false-accept and false-unknown are measured separately.
10. Regression: F0 output and parameter count remain unchanged when fusion is disabled.

## 8. Matched experiment protocol

Train F0, F1, and F2 with identical:
- data manifests and split hashes;
- seeds 17, 29, 43;
- optimizer, learning rate, batch size, and update count;
- tokenization/byte representation and context limit;
- evaluation examples and decoding policy.

Primary metrics:
- slot localization accuracy (answerable only);
- answerability AUROC and thresholded precision/recall;
- false-unknown rate;
- false-accept rate;
- value-byte copy exact match;
- generated answer exact match;
- joint exact match;
- latency per example and per generated byte.

Report per-seed values, mean, standard deviation, and paired F1/F2 minus F0 differences. Do not rank on a pooled score alone. Freeze the decision threshold on validation data; never tune it on OOD test data.

## 9. Promotion gates

- Gate A: parser and span tests pass.
- Gate B: joint forward, gradient, and exact parameter-count tests pass.
- Gate C: all three seeds complete with identical manifests.
- Gate D: F1/F2 show reproducible gains on their intended submetrics without unacceptable unknown false-accept regression.
- Gate E: validate on natural Chinese, English, code, and math examples before considering broader promotion.

Until Gate D, F1/F2 remain experimental variants. Until Gate E, no natural-language capability or general intelligence claim is warranted.
