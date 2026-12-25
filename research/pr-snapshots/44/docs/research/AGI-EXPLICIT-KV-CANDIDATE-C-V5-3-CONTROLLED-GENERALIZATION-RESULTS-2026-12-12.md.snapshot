# Candidate C v5.3 Controlled Generalization Diagnostics

Date: 2026-12-12

## Provenance

- PR: [#42](https://github.com/qingjian0/AGI-Foundatio/pull/42), Draft.
- Branch: `research/candidate-c-v5-3-generalization-diagnostics`.
- Workflow: [48829422250](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48829422250).
- Tested commit: `9607f2c891c46637d433e3a5ae1a9673fcd3a769`.
- Job: `controlled-generalization`, completed successfully.
- Contract/diagnostic tests and Ruff passed; 9,600-step training and artifact upload completed.
- Artifact: `candidate-c-v5-3-controlled-generalization`, ID `16545369364`.
- Artifact SHA-256: `81cf7d104d61bdb952f543ee0c5fc02de2614035f27d953c7a246c4f2cab517c`.
- Checkpoint reload passed; model has exactly 129,600 parameters.

## Protocol

- Model seed 17; data seed 20261215.
- 9,600 optimizer steps; batch size 16; 128 four-fact training maps.
- 153,600 training query-example exposures; 1,200 mean exposures per training map.
- Training vocabulary: 411 distinct keys and 523 distinct values.
- Unseen key vocabulary available to diagnostics: 589 keys.
- Four evaluation conditions, 96 maps each, all with four initial facts and one overwrite event.
- Each condition balances 48 updated-key and 48 untouched-key queries.

## Results

| Condition | Sequence EM | Byte-token accuracy incl. EOS | Attention top-1 slot accuracy | Mean target-slot attention |
|---|---:|---:|---:|---:|
| Seen keys, new values | 0/96 (0%) | 4.36% | 24/96 (25.00%) | 0.2480 |
| Unseen keys, seen values | 0/96 (0%) | 2.91% | 29/96 (30.21%) | 0.2587 |
| Seen keys, seen values recombined | 0/96 (0%) | 4.31% | 28/96 (29.17%) | 0.2594 |
| Unseen keys, new values | 0/96 (0%) | 2.93% | 27/96 (28.13%) | 0.2580 |

All four conditions have zero exact matches. Target-slot attention is close to the 0.25 uniform-weight reference for four slots. Top-1 slot accuracy is also close to the 25% chance reference.

The same diagnostic run re-established 128/128 training exact match (100%), including 64/64 updated-key and 64/64 untouched-key queries. The checkpoint reload and parameter-count check passed.

## Interpretation

1. **Key/query addressing is not generalizing.** Even with keys drawn only from the training key vocabulary, the model distributes attention close to uniformly across four memory slots.
2. **Value novelty is not the sole explanation.** The seen-key/seen-value-recombined condition also scores 0/96, and all conditions have similarly weak addressing.
3. **The experiment does not yet isolate decoder capability.** Sequence EM conditioned on correct attention argmax is zero, but argmax correctness does not imply a one-hot attention distribution. A soft weighted mixture can still corrupt the retrieved value. This metric alone cannot establish an independent decoder failure.
4. **Training-map memorization remains the best description of the train/OOD gap.** The model fits its 128 training maps but does not transfer the lookup operation to controlled recombinations.

## Decision

**v5.3 fails the controlled generalization gate and is not promoted.** The primary measured failure is query-to-key slot selection under recombination, not merely unseen Value strings.

## Next experiment: oracle decomposition

Add a follow-up diagnostic with the same checkpoint and no additional training:

- Oracle-slot read: replace learned attention with a one-hot vector for the known correct slot, then run the existing value decoder.
- Learned-slot read: retain the current learned attention as the baseline.
- Oracle-value decoder: feed the exact stored value vector directly to the existing decoder, bypassing query/key addressing.
- Report sequence EM, byte accuracy, EOS accuracy, and per-condition sample counts for each mode.
- Add assertions that the oracle slot index maps to the actual memory slot after the overwrite event.
- Keep model parameters fixed at 129,600; oracle paths are evaluation-only and add no trainable parameters.

These controls distinguish a retrieval failure from a value representation/decoder failure without conflating top-1 attention with a hard retrieval.
