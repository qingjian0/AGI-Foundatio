# Retrieval mechanism ablation v1

## Decision from diagnostic v1

The corrected factorized diagnostic completed 7/7 jobs. EPI-005 had 31.83% OOD key localization, 0.00% OOD exact value copy, 0.00% joint exact match, and 39.23% byte accuracy. V2-024 had 28.90%, 0.0386%, 0.00%, and 38.60%, respectively. Both candidates fail exact-copy generalization; the next experiment must isolate the learning objective before expanding the architecture search.

Source: [factorized diagnostic results](RETRIEVAL-DIAGNOSTIC-RESULTS-V1.md).

## Experimental question

Does explicit supervision of (a) which fact contains the queried key and (b) which source value bytes must be copied improve OOD exact retrieval beyond ordinary autoregressive next-byte prediction?

## Fixed baseline

- Candidate: EPI-005 only for the first mechanism screen.
- Model initialization: same candidate configuration and parameterization across arms; initialization seed paired by arm.
- Data generator: reuse the corrected randomized-key, disjoint train/OOD value namespace generator from retrieval diagnostic v1.
- Seeds: 17, 29, 43.
- Factor grid: 4/8/12 facts × front/middle/end × 2/4/6 digit values.
- Per seed: 864 train and 864 OOD examples; 2,000 optimizer steps; batch size 8.
- Optimizer, learning rate, clipping, prompt format, evaluation decoder, and training sample order are held constant across arms.
- Report parameter count and any additional head parameters separately. Report training wall time and peak memory.

## Arms

| Arm | Objective | Purpose |
|---|---|---|
| M0 | Autoregressive byte/token loss only | Reproduce the diagnostic baseline |
| M1 | M0 + auxiliary key-position classification loss | Test whether explicit localization supervision helps |
| M2 | M0 + source-value copy supervision | Test whether explicit copying supervision helps |
| M3 | M0 + both auxiliary losses | Test whether localization and copying supervision are complementary |

The auxiliary heads must be trained from model representations available at the answer boundary. M1 predicts the target fact index. M2 predicts the target value sequence by attending/copying from the encoded fact-value spans; it must not receive the target value as an input feature. M3 combines the same M1 and M2 losses without changing either head's definition.

Loss weights must be explicit command-line parameters and fixed before the full seed sweep. First run a small gradient/shape smoke test and overfit a tiny fixed batch to verify that each auxiliary loss decreases. Do not tune weights on OOD data.

## Data and leakage invariants

1. Keys are randomly assigned independently of fact position.
2. Train and OOD target values come from disjoint halves of the same fixed-width numeric namespace.
3. The target key, fact ordering, and target position are generated independently.
4. The copy head receives encoded source facts and the query representation, never the gold target value.
5. OOD evaluation changes key-value assignments. Add a format-shift evaluation (separator/order/template variation) as a separate split; do not mix it into the primary OOD score.
6. Unit tests assert that changing the target value while holding the prompt fixed changes only the target labels, and that the copy head's inputs contain no target-value tokens.

## Primary and secondary metrics

Primary:
- OOD value exact-copy match.
- OOD joint exact match (correct position and exact value).

Secondary:
- OOD key localization accuracy.
- OOD byte accuracy.
- Train/OOD gaps for all metrics.
- Per-factor metrics for fact count, target position, and value length.
- Across-seed mean and population standard deviation.

Also report parameter overhead, steps/second, wall time, and peak memory. A gain in train metrics without an OOD gain does not count as progress.

## Execution gates

### Gate A — implementation correctness
- Unit tests prove no target-value leakage into the copy head.
- Loss tensors have finite values and gradients reach the intended model/head parameters.
- A tiny fixed-batch overfit test decreases M1/M2 losses independently.
- M0 reproduces the v1 baseline within expected seed variance.

### Gate B — pilot
- Run one seed and a reduced step count for all four arms.
- Confirm all outputs parse, metrics are independent, and no arm has a shape/NaN failure.
- Do not launch the full sweep if any invariant fails.

### Gate C — full sweep
- Run four arms × three seeds (12 jobs), with paired seeds and identical data hashes per seed.
- Aggregate only after all 12 reports pass schema and data-hash validation.

### Gate D — promotion
Promote a mechanism only if it improves OOD exact-copy and joint exact-match over M0 on at least two of three paired seeds, with a positive mean paired difference and no material regression on the other primary metric. Otherwise retain M0 and revise the mechanism rather than widening the architecture search.

## Interpretation boundary

This is a synthetic algorithmic retrieval task. Even a successful mechanism is not evidence of Chinese/English language competence, code/math ability, or general intelligence. After a mechanism passes this screen, validate it on separate natural-language retrieval and copy tasks before considering it in the approximately 0.1B pretraining design. No formal 0.1B model is trained by this experiment.
