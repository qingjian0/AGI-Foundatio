# Retrieval diagnostics and memory ablations — 2026-12-11

## Executive result

Candidate B repeatedly outperforms Candidate A on the synthetic compositional copy-lookup control, but the evidence does not establish correct key/value associative retrieval. A corrected factorized diagnostic shows that the earlier apparent near-perfect key-localization score was inflated by a target-key/position identity shortcut. With randomized keys, both tested architecture candidates have weak training localization and essentially zero exact value-copy OOD performance.

No final architecture is promoted by these results.

## 1. Parameter-matched compositional copy controls

- Workflow: [Run 48749640479](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640479)
- Artifact: `16503121378` (`copy-lookup-controls-v1`)
- Downloaded artifact SHA-256: `0adaae4c5df1bcf7d2bfec7216b493fc2d52fdec8813cf56657d2f48f1383813`
- Protocol: 4 candidates × 5 initialization seeds (17, 29, 43, 71, 101) × 3 symbol permutations (101, 202, 303); 8 examples per split; 500 steps; batch 4; learning rate 0.001; 129,600 trainable parameters.

| Candidate | Train Exact Match | OOD Exact Match |
|---|---:|---:|
| A | 100.00% | 49.17% |
| B | 100.00% | 88.33% |
| GRU | 35.83% | 0.00% |
| MLP | 100.00% | 52.50% |

B exceeds A by 39.17 percentage points and MLP by 35.83 points. B's OOD means by permutation are 92.50%, 87.50%, and 85.00%.

**Scope:** this is symbolic compositional copy lookup, not evidence of key/value association learning across independently generated maps.

## 2. Candidate B memory ablations

- Workflow: [Run 48749640473](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640473)
- Artifact: `16503585107` (`candidate-b-memory-ablations-v1`)
- Downloaded artifact SHA-256: `96eae6008c4cb19f15b7b7b7d6aff3e90f489622a195cb9a98a4721b10ebd439`
- Protocol: 7 variants × 5 seeds × 3 permutations = 105 cells; 8 examples per split; 500 steps; batch 4; learning rate 0.001.

| Variant | Train Exact Match | OOD Exact Match |
|---|---:|---:|
| Learned reader, capacity 256 | 100.00% | 88.33% |
| No-read, capacity 256 | 100.00% | 59.17% |
| Shuffled values, capacity 256 | 100.00% | 89.17% |
| Learned reader, capacity 1 | 100.00% | 90.83% |
| Learned reader, capacity 2 | 100.00% | 88.33% |
| Learned reader, capacity 3 | 100.00% | 88.33% |
| Learned reader, capacity 8 | 100.00% | 88.33% |

The learned-reader variant exceeds no-read by 29.17 points, but shuffled values do not reduce performance, and capacity 1 slightly exceeds capacity 256. This does not establish that correct key/value binding drives the copy-lookup result or that larger memory capacity helps.

## 3. Factorized retrieval diagnostic: protocol correction

### First pass — invalid localization shortcut

- Workflow: [Run 48741551971](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48741551971)
- Artifact: `16500637945` (`retrieval-diagnostic-summary`)
- The first generator used sequential keys derived directly from fact positions (for example, fact index 0 used key `0`, index 1 used key `1`). The query key therefore exposed the expected position. The reported near-100% localization metric was not a valid test of finding a randomized key among facts.

Do not use the first-pass localization score as retrieval evidence.

### Corrected pass — randomized keys and independent field parsing

- Workflow: [Run 48742053650](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48742053650)
- Artifact: `16503291338` (`retrieval-diagnostic-summary`)
- Downloaded artifact SHA-256: `052527079c0d75caefd0d417020a32aa9903cce332a38675ce1c9990e55f8974`
- 2 candidates × 3 seeds (17, 29, 43); 27 conditions; 32 examples per condition; 864 examples per split and candidate; 2,000 optimizer steps.
- Keys are now sampled independently from a 16-symbol alphabet. The query names the key, while the expected output reports the matching fact position and value.
- Position and value fields are parsed independently, so an error in one field does not automatically invalidate the other metric.

| Candidate | Train position localization | OOD position localization | Train value exact copy | OOD value exact copy | OOD joint exact match |
|---|---:|---:|---:|---:|---:|
| EPI-005 v1 | 54.75% | 31.83% | 13.35% | 0.00% | 0.00% |
| V2-024 v2 | 51.00% | 28.90% | 10.38% | 0.04% | 0.00% |

The corrected run is the relevant result. Both candidates show weak training localization and near-zero OOD value copying. The earlier high localization result is superseded by this corrected protocol.

### Interpretation limits

- The position metric is a behavioral output-position accuracy; it does not inspect internal attention weights or prove which memory slot was read.
- OOD values occupy a disjoint numeric namespace from training values. This intentionally tests copying unseen values, but combines retrieval with a value-distribution shift.
- The task is synthetic and short-context. It does not establish natural-language retrieval or general reasoning.

## 4. Required next diagnostic

Before architecture selection, use a balanced, randomized key/value retrieval benchmark with:

1. Random key labels and randomized fact order for every example.
2. Target positions sampled uniformly within each map, rather than fixed by a named condition.
3. Train/OOD maps separated by canonical map hash; report map-level metrics.
4. Both seen-value and unseen-value OOD splits, so retrieval failure can be separated from numeric/value-distribution shift.
5. A direct oracle check that resolves the query key to the corresponding value.
6. Independent metrics for query parsing, target-record localization, value-copy exact match, stop-token accuracy, and full exact match.
7. Counterfactual binding tests: hold keys and values constant while permuting key/value pairings, then verify that the answer follows the new binding.
8. Learned-reader, no-read, shuffled-value, and capacity controls under the same seeds and data.
9. Train-fit gate before interpreting OOD results.

A candidate should not pass the associative-retrieval gate based only on compositional copy performance or position-token accuracy.

## 5. Project status

These reports are experimental evidence, not a model release. The active calibration, multi-map, context-extrapolation, minimal-fit, and four-fact runs must be evaluated from their own artifacts before any revised architecture decision.
