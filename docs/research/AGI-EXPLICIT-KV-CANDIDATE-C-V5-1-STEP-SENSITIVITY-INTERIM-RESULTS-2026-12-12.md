# Candidate C v5.1 Optimizer-Step Sensitivity — Interim Results

Date: 2026-12-12

## Scope

This is an interim execution note for the paired 70-cell step-sensitivity matrix (5 model seeds × 2 dataset seeds × 7 optimizer-update budgets). It is not the final analysis and must not be used to select the production training budget.

## Verified completed cells

The first four completed cells all use model seed 17:

| Model seed | Dataset seed | Optimizer updates | Train exact | OOD learned exact | OOD latest-slot exact |
|---:|---:|---:|---:|---:|---:|
| 17 | 20261214 | 100 | 6.5972% | 5.0000% | 2.2917% |
| 17 | 20261215 | 100 | 5.7639% | 4.1667% | 1.6667% |
| 17 | 20261214 | 200 | 100% | 100% | 6.6667% |
| 17 | 20261215 | 200 | 100% | 100% | 6.6667% |

The values above were read from the completed GitHub Actions job logs. Each of the four cells passed its workflow structural/checkpoint assertions and uploaded its own report/checkpoint artifact. The parameter budget reported by each job is exactly 129,600.

## Early interpretation

- At 100 updates, model seed 17 did not fit the training set on either dataset seed; OOD exact match was also low.
- At 200 updates, the same model initialization reached 100% train and OOD exact match on both dataset seeds.
- Latest-slot control remained at 6.67% OOD in the two 200-update cells, so the learned read path substantially outperformed this specific positional baseline in these cells.
- This sharp transition suggests a learning threshold between 100 and 200 updates for model seed 17 under these two dataset seeds.

## Limits

- Only one model initialization seed is represented.
- The 200-update result is replicated across two dataset seeds, not across independent model seeds.
- Per-fact-count and per-signature metrics have not yet been audited from the uploaded JSON artifacts.
- The zero-update initialization baseline is a separate queued 10-cell workflow.
- The remaining 66 trained cells are not yet complete.
- No training budget is selected from these interim observations.

## Current execution

- Trained matrix run: 48830116914; 70 total jobs.
- At the time of this note, 4 jobs had completed successfully; the remaining cells were running or queued.
- Zero-update baseline run: 48831040231; 10 total jobs, queued at the time of this note.

Final selection requires the full paired matrix, per-fact-count subgroup checks, between-seed variability, checkpoint audits, and comparison against the zero-update baseline.
