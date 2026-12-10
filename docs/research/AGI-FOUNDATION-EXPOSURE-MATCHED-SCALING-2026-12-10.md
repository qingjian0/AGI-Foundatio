# Associative retrieval exposure-matched scaling (2026-12-10)

## Protocol

Workflow: [48574774631](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48574774631)

- Variants: `recurrent-a` and `memory-b-cap256`
- Trainable parameters: 129,600 per variant
- Seeds: 17, 29
- Permutation seeds: 101, 202
- Batch size: 4
- Learning rate: 0.001
- Training-set sizes: 2, 4, 8, 16 examples
- Steps: 1,200 / 2,400 / 4,800 / 9,600 respectively
- Expected sample draws per training example: 2,400 at every size
- Evaluation: 32 examples per OOD fact-count setting; 16 and 24 facts
- Each size has 8 cells total: 2 variants × 2 seeds × 2 permutations.

This exposure-matched protocol controls expected per-example presentations while increasing the number of training examples. It is a small CPU synthetic diagnostic, not a language-model pretraining result.

## Aggregated results

Exact-match rates are means across the four runs for each variant and training-set size.

| Train examples | Variant | Train exact | OOD-16 exact | OOD-24 exact | Train-fit cells |
|---:|---|---:|---:|---:|---:|
| 2 | recurrent-a | 100.00% | 0.00% | 0.78% | 4/4 |
| 2 | memory-b-cap256 | 100.00% | 0.78% | 3.91% | 4/4 |
| 4 | recurrent-a | 62.50% | 1.56% | 1.56% | 2/4 |
| 4 | memory-b-cap256 | 100.00% | 4.69% | 0.00% | 4/4 |
| 8 | recurrent-a | 37.50% | 1.56% | 1.56% | 1/4 |
| 8 | memory-b-cap256 | 96.88% | 2.34% | 0.78% | 3/4 |
| 16 | recurrent-a | 34.38% | 2.34% | 2.34% | 1/4 |
| 16 | memory-b-cap256 | 39.06% | 2.34% | 3.91% | 0/4 |

Train-fit gate totals across both variants:
- 2 examples: 8/8 cells
- 4 examples: 6/8 cells
- 8 examples: 4/8 cells
- 16 examples: 1/8 cells

Mean CPU elapsed seconds per cell:

| Train examples | recurrent-a | memory-b-cap256 |
|---:|---:|---:|
| 2 | 34.71 | 97.11 |
| 4 | 102.61 | 288.26 |
| 8 | 152.19 | 440.62 |
| 16 | 321.33 | 942.45 |

## Interpretation

1. Both variants can memorize the smallest 2-example training set under this recipe.
2. `memory-b-cap256` fits 4-example training sets in all four cells and 8-example sets in three of four cells, but falls to 39.06% mean train exact match at 16 examples.
3. OOD exact match remains very low (0–4.69%) for both variants at every training-set size. Training-set memorization does not transfer to 16- or 24-fact contexts.
4. The memory variant is substantially slower on CPU in this diagnostic, with mean elapsed time roughly 2.8–3.0× recurrent-a depending on the cell.
5. The results do not establish that larger datasets intrinsically hurt generalization. They show that this fixed architecture/optimizer/step recipe did not maintain train fit as the set grew, despite matched expected sample exposures.

## Decision

- Neither variant is selected as a generally capable retrieval architecture.
- Do not use these synthetic results as evidence of AGI or language-model capability.
- Keep this as a negative diagnostic and return priority to the separate AGI-100M base-model track: corpus governance, category correction, tokenizer comparison, and a measured GPU pretraining pilot.
- Any follow-up retrieval work should first isolate optimization difficulty from capacity and task-generation effects, with an explicit symbolic-oracle control and train-fit gate.
