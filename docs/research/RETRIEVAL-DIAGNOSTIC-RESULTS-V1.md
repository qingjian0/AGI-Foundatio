# Factorized retrieval diagnostic v1 — results

## Execution and validation

- Workflow: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48742053650
- Run conclusion: success; 7/7 jobs succeeded (six candidate/seed jobs plus aggregate).
- Aggregate artifact: `retrieval-diagnostic-summary` (artifact ID 16503291338).
- Six individual reports were present and accepted by the aggregator: EPI-005 and V2-024, seeds 17, 29, 43.
- Each report contains 864 train and 864 OOD examples across 27 factor cells, 2,000 optimizer steps, batch size 8, and 126,844 trainable parameters.
- Maximum observed prompt length: 117 bytes; context limit: 128 bytes.
- The aggregate validates candidate/catalog identity, unique expected seeds, all 27 cells, example counts, and context bounds. Its standard deviations use population SD (`statistics.pstdev`).

## Overall results

Values are means across the three seeds. SD is population standard deviation across seeds. Percentages are rounded to two decimals.

| Candidate | Split | Key localization | Value exact copy | Joint exact match | Byte accuracy |
|---|---|---:|---:|---:|---:|
| EPI-005 | Train | 54.75% (SD 3.27) | 13.35% (1.75) | 8.29% (2.00) | 55.67% (0.57) |
| EPI-005 | OOD | 31.83% (1.36) | 0.00% (0.00) | 0.00% (0.00) | 39.23% (0.17) |
| V2-024 | Train | 51.00% (3.65) | 10.38% (3.36) | 6.29% (1.99) | 53.86% (1.93) |
| V2-024 | OOD | 28.90% (0.88) | 0.04% (0.05) | 0.00% (0.00) | 38.60% (0.23) |

### Ranking

1. **EPI-005** — OOD key localization 31.83%; OOD byte accuracy 39.23%; OOD value exact match and joint exact match both 0%.
2. **V2-024** — OOD key localization 28.90%; OOD byte accuracy 38.60%; OOD value exact match 0.0386%; joint exact match 0%.

EPI-005 leads on all reported OOD aggregate metrics, although neither candidate demonstrates useful exact retrieval generalization in this protocol. The tiny V2-024 value-copy rate corresponds to roughly one exact-copy example across its three OOD reports and does not change the joint exact-match result.

## OOD factor analysis

Each entry is the unweighted mean of the nine factor-cell means belonging to that factor level (three seeds are already averaged in each cell). Percentages.

### EPI-005

| Factor | Level | Key localization | Value exact copy | Byte accuracy |
|---|---|---:|---:|---:|
| Facts | 4 | 32.52% | 0.00% | 41.35% |
| Facts | 8 | 29.63% | 0.00% | 40.99% |
| Facts | 12 | 33.33% | 0.00% | 40.02% |
| Position | Front | 26.50% | 0.00% | 39.99% |
| Position | Middle | 28.24% | 0.00% | 39.25% |
| Position | End | 40.74% | 0.00% | 43.12% |
| Value length | 2 | 30.09% | 0.00% | 49.70% |
| Value length | 4 | 31.94% | 0.00% | 39.27% |
| Value length | 6 | 33.45% | 0.00% | 33.39% |

### V2-024

| Factor | Level | Key localization | Value exact copy | Byte accuracy |
|---|---|---:|---:|---:|
| Facts | 4 | 29.86% | 0.00% | 40.50% |
| Facts | 8 | 24.88% | 0.00% | 39.58% |
| Facts | 12 | 31.94% | 0.12% | 40.48% |
| Position | Front | 36.00% | 0.12% | 41.40% |
| Position | Middle | 25.81% | 0.00% | 38.39% |
| Position | End | 24.88% | 0.00% | 40.76% |
| Value length | 2 | 28.36% | 0.12% | 48.79% |
| Value length | 4 | 30.32% | 0.00% | 39.57% |
| Value length | 6 | 28.01% | 0.00% | 32.20% |

## Findings

1. **OOD value copying is the dominant failure.** EPI-005 has zero exact-copy hits across 864 OOD examples per seed; V2-024 has only a single-digit fraction of one percent. Neither model produces a single OOD joint exact match.
2. **Longer values sharply reduce byte accuracy.** Both candidates fall from about 49% byte accuracy on two-digit values to about 32–33% on six-digit values in OOD.
3. **Position sensitivity differs by candidate.** EPI-005 performs best when the target fact is at the end; V2-024 performs best at the front. This indicates positional bias rather than robust key-based retrieval.
4. **Fact count is not the sole cause.** Performance is weak at all three fact counts; increasing facts produces no consistent monotonic collapse that explains the near-zero exact copying.
5. **The train/OOD gap is substantial.** EPI-005 localization drops 22.92 percentage points and byte accuracy 16.45 points. V2-024 localization drops 22.11 points and byte accuracy 15.25 points.

## Interpretation and next experiment

This is a deliberately narrow synthetic diagnostic, not a Chinese/English language benchmark, code/math evaluation, or general-intelligence measurement. It does not validate either architecture for foundation-model pretraining.

The next controlled experiment should keep the data split and candidate fixed while varying one mechanism at a time:
- baseline autoregressive token loss;
- auxiliary position/key-localization loss;
- explicit copy/pointer supervision or copy head;
- a combined localization-plus-copy objective.

Use the same seeds and report exact-copy and joint exact-match as primary metrics. Add an evaluation split that changes key-value assignments and another that changes surface formatting, so memorizing a fixed output template cannot masquerade as retrieval. Do not expand the 200-candidate search until a mechanism shows repeatable OOD gains.

## Scope statement

No formal 0.1B foundation model has been trained. The current evidence is limited to 126,844-parameter candidate-specific synthetic diagnostic runs.
