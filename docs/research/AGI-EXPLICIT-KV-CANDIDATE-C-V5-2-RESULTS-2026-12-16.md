# Candidate C v5.2 — measured compositional-key results (2026-12-16)

## Decision

**Promising synthetic associative-retrieval result; first compositional gate not passed.** Retain Candidate C v5.2 as the leading memory-mechanism research candidate for the next controlled experiment. Do not select it as the AGI-100M base-model architecture from this result.

Workflow: `49776705741`  
Aggregate artifact: `17001450080`  
Branch commit: `ec340bf0ab777c8d5c8c2bcaf3d1fd629d3781ef`

## Protocol actually measured

- 10 model initialization seeds × 3 dataset seeds = 30 cells.
- 129,600 trainable parameters per cell, exactly matched to the experiment budget.
- 400 optimizer updates per cell.
- Two-byte compositional keys, held-out complete key pairs, 4/8/16/32/64-fact maps.
- 1,488 training queries and 496 OOD queries per cell.
- Train/OOD complete key-pair, schedule, map and write-history disjointness checks.
- Per-map metrics are retained; independent maps, not repeated queries, are the uncertainty unit.

## Aggregate results

| Fact count | Mean OOD exact match | 95% map-clustered interval |
|---:|---:|---:|
| 4 | 100.00% | 100.00–100.00% |
| 8 | 99.58% | 98.96–100.00% |
| 16 | 99.64% | 99.11–100.00% |
| 32 | 98.91% | 98.20–99.48% |
| 64 | 92.28% | 90.64–93.72% |

Across all cells, mean OOD learned exact match was 95.66%. Matched controls were 0.04% for shuffled values and 4.03% for latest-slot. The learned reader beat both controls on all 20 OOD maps in the inspected representative cell; aggregate paired margins were also well above the required 50 percentage points.

All 30 cells passed the 100% training-fit gate. The aggregate report also confirms exact parameter budgets and disjoint split integrity.

## Why the workflow status is failed

The gate is deliberately cell-wise, not just based on the pooled mean:

- 7 of 30 cells failed the 64-fact per-cell 90% threshold.
- 2 of 30 cells failed the 8-fact per-cell 95% threshold.
- The weakest observed 64-fact cell was 83.98%.
- The weakest observed 8-fact cell was 93.75%.
- The query-type subgroup minimum across the 29 downloaded per-cell reports was 90.35%; query-type aggregation is not the dominant failure.

This is a long-context stability problem hidden by the strong pooled mean. Do not weaken the gates to turn the workflow green.

## Interpretation boundary

This is a synthetic, byte-level, two-component-key retrieval task. It demonstrates that this small recurrent memory candidate can learn strong content-sensitive retrieval on the tested task distribution, including unseen complete key pairs composed from seen byte components.

It does **not** establish natural-language retrieval, semantic memory, planning, general reasoning, or AGI. The 129,600-parameter candidate is a controlled memory-module experiment, not the approximately 97.632M-parameter AGI-100M base model.

The writer still uses exact encoded-key equality for overwrite-slot replacement. The experiment therefore does not establish fully learned key matching for arbitrary noisy or semantically equivalent keys.

## Next experiment: v5.2.1 long-context robustness

1. Preserve the v5.2 task, data split rules, exact 129,600-parameter budget and strict cell-wise gates.
2. Re-run the failing seed/data-seed cells with optimizer budgets 600 and 800; keep the 400-step checkpoints as paired controls.
3. Include at least two fresh dataset seeds to test whether improvements transfer beyond the current three seed family.
4. Report every cell's 64-fact and 8-fact scores, query-type subgroups, per-map bootstrap intervals and train-fit.
5. Add a capacity/interference sweep with 64/96/128 facts only after the 64-fact gate is stable.
6. Keep noisy-key, partial-key and natural-language retrieval as separate future protocols; do not mix them into the current score.

Advancement requires all per-cell gates to pass without reducing the held-out split difficulty or changing the parameter budget.
