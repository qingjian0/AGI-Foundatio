# Retrieval Experiment Audit — 2026-12-11

This note records three completed CPU experiment artifacts. All compared variants use 129,600 trainable parameters. These are narrow synthetic retrieval diagnostics, not language-model pretraining results.

## Artifacts

| Run | Artifact | Protocol |
|---|---:|---|
| [48749640327](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640327) | 16504503263 | Minimal fixed-map two-fact fit v2 |
| [48749640393](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640393) | 16504756505 | Meta-associative four-fact retrieval v1 |
| [48749640441](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640441) | 16504836384 | Shared-map target-weighted calibration v5 |

## Results

### 1. Minimal fixed-map fit diagnostic

- 15 cells; 2,400 optimizer steps per cell.
- Recurrent-A, Memory-B, and Memory-B-No-Read each passed the fit gate in 5/5 cells.
- Mean training exact match: 100% for all three variants.
- The task contains one fixed two-fact map, four train examples, and two unique queries.
- Interpretation: all variants can fit this small fixed map. This is a fit control only; it does not establish map-level meta-generalization or a memory-read advantage.

### 2. Four-fact meta-associative retrieval

- 64 training maps / 256 training examples; 16 held-out maps / 64 OOD examples.
- Random fact-value baseline: 25%.
- 2,400 optimizer steps per cell; 5 seeds per variant.
- Mean train exact match / OOD exact match:
  - Recurrent-A: 3.52% / 2.19%.
  - Memory-B: 6.64% / 6.56%.
  - Memory-B-No-Read: 6.25% / 7.19%.
- All variants are far below the 25% random baseline on OOD.
- Interpretation: the experiment does not demonstrate useful meta-associative retrieval. Memory-B is not established as superior; No-Read is slightly higher on OOD mean in this run, while all variants fail to learn the task.

### 3. Shared-map target-weighted calibration

- 9 cells total; 4,800 optimizer steps per cell.
- 7 unique training maps and 24 training examples per cell.
- All variants passed the training fit gate in 0/3 cells.
- Mean training exact match / OOD-16 map-macro / OOD-24 map-macro:
  - Recurrent-A: 6.94% / 3.65% / 2.08%.
  - Memory-B-cap256: 12.50% / 6.25% / 4.69%.
  - Memory-B-No-Read: 13.89% / 4.17% / 4.69%.
- Interpretation: because no variant passed the training fit gate, OOD scores are diagnostic only and cannot support a generalization claim.

## Decision

1. Keep the three variants as research baselines; do not promote Memory-B to the foundation architecture.
2. Treat fixed-map fit as a control, not as evidence of general retrieval ability.
3. Before another broad OOD sweep, add staged diagnostics that isolate optimization, output decoding, map representation, and query conditioning; require a training-fit gate before interpreting OOD.
4. Keep all claims scoped to these synthetic byte-level retrieval tasks. No result here establishes language modeling, reasoning, long-context competence, or AGI capability.

## Data and training status boundary

These experiments are separate from the 97.632M-parameter language-model training target. They do not constitute a foundation-model checkpoint or a pretraining run. The acquired-corpus curation workflow remains independently pending its deduplication/scoring/split step and has not yet published a candidate artifact.
