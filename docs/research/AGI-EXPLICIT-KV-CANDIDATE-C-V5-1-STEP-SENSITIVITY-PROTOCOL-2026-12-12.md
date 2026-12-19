# Candidate C v5.1 Training-Step Sensitivity Protocol

Date: 2026-12-12

## Question

Is 1,200 optimizer updates necessary for Candidate C v5.1 to fit the randomized-schedule training split and generalize to held-out schedules, or can a smaller training budget achieve the same result?

## Important unit clarification

In `scripts/run_explicit_kv_overwrite_v5_1.py`, one optimizer update is performed only after iterating over every training map group. The pilot has 96 training maps and 1,440 queries. Therefore:

- one optimizer update processes all 96 map groups and all 1,440 queries;
- 1,200 optimizer updates correspond to 1,200 full-dataset passes;
- nominal query exposures per run are 1,440 × steps;
- at 1,200 updates, this is 1,728,000 query exposures.

The experiment must call this unit an optimizer update / full-dataset pass, not a mini-batch step. Comparisons to other trainers must match exposure and objective semantics.

## First-stage paired matrix

Use the same model initialization seeds and dataset seeds at every step count:

- Model seeds: 17, 29, 43, 71, 101.
- Dataset seeds: 20261214, 20261215.
- Optimizer updates: 100, 200, 400, 600, 800, 1,200, 2,400.
- Total: 5 × 2 × 7 = 70 independent training runs.
- Every run starts from a fresh initialization; no checkpoint is continued from another cell.
- The same seed pair at different step counts must reproduce the same initialization and generated train/OOD splits.

This is a first-stage sensitivity screen, not a final estimate across the full 10 × 3 replication grid.

## Fixed protocol

Keep constant across all cells:

- 129,600 trainable parameters;
- v5.1 randomized schedule generator and full-signature train/OOD split;
- fact counts 4, 8, 16, 32;
- 8 signatures per cell and 1 replica per signature;
- AdamW, learning rate 0.001;
- same loss aggregation, clipping, controls, and evaluation implementation;
- same CPU deterministic-algorithm setting.

The only manipulated variable is the number of optimizer updates.

## Metrics

For every cell, preserve the full JSON report and checkpoint. Aggregate:

1. Train exact match and train loss.
2. OOD learned exact match and map-macro exact match.
3. OOD latest-slot control and paired learned-minus-latest-slot difference.
4. OOD performance by fact count, updated/untouched query type, target position, and schedule signature.
5. Train/OOD signature, map-hash, and history-hash disjointness.
6. Runtime and nominal query exposures.
7. Parameter count and checkpoint round-trip validity.

Do not fail or discard a cell merely because a short training budget misses the train-fit gate. A failed fit gate is a measured outcome in this experiment.

## Decision rule

Select the smallest update count for which:

- all 10 paired cells pass the 100% train exact-match gate;
- OOD learned performance is statistically indistinguishable from the best longer-budget cell within a preregistered 2 percentage-point non-inferiority margin;
- learned retrieval retains a positive paired advantage over latest-slot control;
- no fact-count or query-type subgroup shows a material collapse;
- all structural, split-disjointness, finite-metric, and checkpoint checks pass.

If no step count meets these conditions, expand the seed/data matrix and investigate optimization stability rather than selecting the best mean alone.

## Interpretation boundary

This measures training-budget sensitivity on the synthetic byte-symbol v5.1 protocol only. It does not establish natural-language memory, general reasoning, or AGI. Do not pool these results with v4/v5 because their data protocols differ.


## Zero-update initialization baseline (added 2026-12-12)

A separate paired baseline workflow evaluates the exact same model/data seed cells before any optimizer update:

- Model seeds: 17, 29, 43, 71, 101.
- Dataset seeds: 20261214, 20261215.
- Total: 10 zero-update evaluations.
- The model is initialized with the same model seed and evaluated on the same deterministic v5.1 split.
- It reports train and OOD metrics for the same read controls and validates split hashes and checkpoint parameter count.
- This baseline is separate from the 70 trained cells; it does not alter or restart the active sensitivity matrix.

## Metric interpretation caveat

The current runner's `by_updated_target_insertion_position` table is keyed by the query key's insertion index for updated-key queries; it is not a per-write-target-slot accuracy table. The separate `update_target_position_exposure` field records the exposure distribution of updated key slots. Do not interpret the former as accuracy by write-target slot. A dedicated per-update-target accuracy breakdown is deferred to a later runner revision to avoid mutating the active matrix's code revision.


## Adaptive second-stage refinement

After the 70-cell screen completes:

- If 200 updates passes the train-fit gate and remains within the OOD non-inferiority margin across all 10 paired cells, refine the 100–200 interval with 125, 150, and 175 updates.
- If 200 updates is unstable but 400 updates is stable, refine the 200–400 interval with 250, 300, and 350 updates.
- If 400 updates is still unstable, do not assume a larger budget alone is the answer; inspect per-seed losses, gradient/optimization behavior, and data-seed effects before expanding the step grid.
- If the threshold is seed-dependent, report the distribution of the minimum successful budget rather than a single universal number.

## Confirmation split

The first-stage matrix is a budget-selection screen. After choosing a candidate minimum budget, run a confirmation matrix on previously unused model seeds and dataset seeds. Keep the 1,200-update baseline in the confirmation set as a paired reference. The final budget decision must be based on the confirmation matrix, not on the best observed discovery-set mean.

Report every model-seed × dataset-seed cell, the paired differences against 1,200 updates and the zero-update baseline, median/mean/range, and hierarchical uncertainty intervals. With only five model seeds in the discovery screen, intervals are exploratory; do not overstate their precision.
