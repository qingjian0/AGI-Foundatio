# Candidate C v5.3 Exposure-Matched Pilot Results

Date: 2026-12-11

## Provenance

- PR: [#41](https://github.com/qingjian0/AGI-Foundatio/pull/41), Draft.
- Branch: `research/candidate-c-v5-3-exposure-pilot`.
- Workflow: [48820415979](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48820415979).
- Tested workflow commit: `ecc9a7019daf187afae0ad31512f58b13c2ddbee`.
- All contract tests and Ruff passed.
- One 9,600-step CPU training cell completed successfully.
- Artifact: `candidate-c-v5-3-exposure-matched`, artifact ID `16542591627`.
- Checkpoint reload passed; trainable parameter count is exactly 129,600.

## Metrics

Configuration:
- Model seed 17; data seed 20261215.
- 128 training maps, each with four unique facts and one overwrite event.
- 96 OOD maps: 32 each at 2, 4, and 8 facts.
- Batch size 16; 9,600 optimizer steps; 153,600 query-example exposures.
- Mean expected exposure per training map: 1,200.
- Learning rate 0.001.

Optimization:
- First loss: 5.5791401863.
- Final loss: 0.0007468595.
- Last-100-step mean loss: 0.0008810419.

Training:
- Sequence EM: 128/128 = 100%.
- Updated-key: 64/64 = 100%.
- Untouched-key: 64/64 = 100%.
- ASCII: 63/63 = 100%.
- UTF-8: 65/65 = 100%.
- Every observed byte-length bucket (2–16 bytes) was 100%; bucket sizes ranged from 2 to 21.

OOD:
- Sequence EM: 0/96 = 0%.
- Updated-key: 0/48.
- Untouched-key: 0/48.
- ASCII: 0/51.
- UTF-8: 0/45.
- Every observed byte-length bucket (2–16 bytes) was 0%.

All six negative controls also scored 0/96:
- shuffled values;
- first slot;
- latest slot;
- query modulo slot;
- disabled retrieval;
- no-write.

## Interpretation

Increasing query-example exposure from 19,200 to 153,600 fixed the train-fit failure for this seed and dataset. It did not improve OOD sequence exact match at all.

This is strong evidence that insufficient exposure was a major cause of v5.2's poor training fit, but not the cause of the OOD failure. The model has memorized/fitted the finite set of training maps and does not transfer the learned operation to independently sampled maps.

The fact that all controls also score zero is consistent with OOD failure, not proof that the learned retriever is functioning. The current runner reports sequence EM but does not report whether the attention argmax selects the correct memory slot. That diagnostic must be added.

The training and OOD split also changes several correlated factors:
- map instances and final-map hashes are disjoint;
- key combinations differ;
- Value strings are independently generated;
- OOD fact counts include 2 and 8, while training uses only 4;
- update targets and slot orders are independently sampled.

Therefore this pilot cannot identify whether the transfer failure originates in key/query matching, value encoding/decoding, fact-count shift, update behavior, or a combination.

## Decision

**Exposure-only hypothesis: partially confirmed for train fitting, rejected as a sufficient explanation for OOD failure.**

v5.3 does not pass promotion. Do not promote or merge based on this pilot.

## Next diagnostic matrix

Run controlled tests that change one generalization dimension at a time:

1. Same four-fact structure and update pattern, but query keys restricted to keys observed in training; new maps and new values.
2. Same key vocabulary, but unseen key combinations; values sampled from a fixed training-value pool.
3. Same maps with slot-order permutations, measuring correct-slot selection separately from byte decoding.
4. Oracle-value decoder: bypass key/query retrieval and feed the correct stored Value vector to the autoregressive decoder.
5. One-slot end-to-end retrieval, then multi-slot single-byte retrieval, then multi-slot multi-byte retrieval.
6. Add attention top-1 slot accuracy, correct-slot score margin, byte-level accuracy, EOS accuracy, and first-token accuracy.
7. Evaluate 2/4/8 facts separately under matched training exposure; include all three fact counts in training for the next generalization test.

A diagnostic must preserve the exact 129,600 parameter count for the core model and report sample counts for every metric. A workflow green check remains execution status, not model-quality status.
