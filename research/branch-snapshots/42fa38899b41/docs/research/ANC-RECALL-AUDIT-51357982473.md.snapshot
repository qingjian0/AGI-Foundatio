# Delayed associative recall audit — 2026-12-23

[Run 51357982473](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473) · PR #117 · 7ed9af2ded972b0bdd3763e32280e5e466c09440 · scripts/anc_retention_recall.py

Recomputed from nine job logs. Each of 36 runs trained a 36,690 parameter ScalableANC for 3,000 AdamW steps, batch 16, final-position CE. Each cell scores 256 queries. Percentages below give equal weight to 15 cells and then three seeds. Baseline consumed 1,072,000 input positions per run vs 2,512,000 for each other schedule. Only progressive and matched-mixture share the training examples in different orders. Fixed describes initialization (32,32), not frozen retention.

| Schedule | Mode | Seed 17 | Seed 29 | Seed 43 | Mean |
|---|---|---:|---:|---:|---:|
| baseline | default | 15.49 | 37.37 | 38.39 | 30.42 |
| baseline | fixed | 19.92 | 62.81 | 44.87 | 42.53 |
| baseline | multiscale | 19.51 | 64.27 | 27.34 | 37.04 |
| baseline | split | 19.04 | 51.30 | 44.17 | 38.17 |
| progressive | default | 15.89 | 46.72 | 43.67 | 35.43 |
| progressive | fixed | 20.31 | 67.60 | 20.39 | 36.10 |
| progressive | multiscale | 20.42 | 58.57 | 20.00 | 32.99 |
| progressive | split | 19.53 | 49.87 | 19.61 | 29.67 |
| matched-mixture | default | 13.88 | 26.77 | 19.14 | 19.93 |
| matched-mixture | fixed | 54.48 | 60.49 | 18.96 | 44.64 |
| matched-mixture | multiscale | 44.69 | 53.91 | 19.84 | 39.48 |
| matched-mixture | split | 40.68 | 36.90 | 36.43 | 38.00 |

## Interpretation and decision

Fixed leads on mean in matched-mixture but loses to Split on seed 43. At four facts, seed 43 Fixed is already weak with zero filler. Zero filler still includes intervening pairs for early keys. A pure long-delay failure cannot explain the pattern. Split changes bank normalization, erasure and query routing together. Its advantage cannot be attributed to routing alone.

A query-blind uniformly sampled stored value matches with probability 1/n + (1-1/n)/32 because values are sampled with replacement. This gives 27.34%, 15.23%, 9.18% at 4, 8, 16 facts (macro 17.25%). This is an analytical comparator, not a measured control or an upper bound on shortcuts. Keys, values and fillers use disjoint alphabets. Seed influences initialization, schedule, examples and evaluation together. No promotion.

## Next experiment (proposed, unexecuted)

Freeze independent evaluation maps. Cross initialization 17/29/43 with data seeds 17/29/43 holding order fixed, then vary only order. Pair Fixed and Split with the same examples. Include a memory-disabled arm, query swaps on the same map with distinct target values, and most-frequent-value copying. Report by queried slot, delay and fact count. Log checkpoints, loss, gradient norm and retention distributions every 250 steps. Use new seeds for confirmation and report paired differences by seed. Keep 512/1024 delay extrapolation separate. No transfer claim to natural text or 100M ANC-Omega.

## Exact hits out of 256

Within each column the filler lengths are 0, 8, 32, 128, 256 in order.

| Job | Seed | Mode | 4 facts | 8 facts | 16 facts |
|---|---:|---|---|---|---|
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670444850) | 29 | default | 162, 151, 159, 145, 145 | 92, 88, 98, 82, 82 | 43, 50, 46, 53, 39 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670444850) | 29 | fixed | 231, 225, 225, 220, 201 | 169, 183, 171, 163, 152 | 104, 98, 92, 93, 85 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670444850) | 29 | multiscale | 231, 221, 231, 227, 228 | 166, 178, 180, 156, 166 | 103, 107, 87, 94, 93 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670444850) | 29 | split | 203, 199, 193, 203, 191 | 128, 130, 125, 122, 121 | 76, 72, 83, 67, 57 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445392) | 17 | default | 58, 59, 63, 55, 56 | 28, 49, 35, 43, 34 | 27, 27, 18, 32, 26 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445392) | 17 | fixed | 74, 70, 83, 71, 66 | 42, 53, 39, 57, 53 | 26, 38, 31, 33, 44 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445392) | 17 | multiscale | 76, 74, 86, 68, 76 | 46, 56, 51, 48, 48 | 31, 26, 32, 31, 35 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445392) | 17 | split | 69, 81, 81, 65, 70 | 32, 53, 46, 45, 42 | 35, 41, 26, 30, 34 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445429) | 17 | default | 70, 71, 68, 51, 49 | 35, 46, 40, 37, 21 | 19, 23, 24, 20, 21 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445429) | 17 | fixed | 82, 70, 87, 62, 67 | 41, 66, 50, 47, 38 | 25, 35, 30, 29, 36 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445429) | 17 | multiscale | 73, 81, 73, 64, 71 | 37, 60, 54, 44, 39 | 27, 33, 27, 29, 37 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445429) | 17 | split | 74, 81, 79, 65, 44 | 36, 37, 49, 52, 49 | 25, 34, 32, 36, 38 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445534) | 43 | default | 83, 59, 77, 69, 80 | 42, 52, 53, 43, 38 | 28, 33, 34, 27, 17 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445534) | 43 | fixed | 76, 70, 74, 66, 79 | 45, 48, 46, 42, 44 | 33, 24, 28, 26, 27 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445534) | 43 | multiscale | 76, 55, 61, 73, 70 | 45, 60, 55, 44, 56 | 39, 31, 46, 29, 22 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445534) | 43 | split | 143, 163, 153, 134, 153 | 83, 83, 88, 68, 76 | 57, 51, 51, 50, 46 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445561) | 29 | default | 175, 185, 183, 184, 185 | 107, 117, 109, 119, 123 | 58, 61, 67, 66, 55 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445561) | 29 | fixed | 232, 227, 230, 238, 236 | 172, 181, 178, 178, 185 | 95, 116, 105, 114, 109 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445561) | 29 | multiscale | 211, 206, 221, 216, 213 | 146, 155, 162, 140, 142 | 93, 90, 78, 94, 82 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445561) | 29 | split | 184, 188, 182, 197, 186 | 127, 114, 133, 124, 135 | 70, 84, 61, 68, 62 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445592) | 43 | default | 166, 163, 155, 158, 140 | 90, 85, 82, 80, 80 | 57, 42, 71, 57, 48 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445592) | 43 | fixed | 182, 171, 181, 168, 151 | 120, 93, 127, 95, 105 | 69, 70, 57, 69, 65 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445592) | 43 | multiscale | 122, 112, 119, 106, 95 | 67, 64, 70, 60, 56 | 42, 34, 42, 30, 31 |
| [baseline](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445592) | 43 | split | 183, 185, 176, 174, 151 | 120, 111, 102, 99, 96 | 60, 61, 63, 59, 56 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445610) | 29 | default | 113, 106, 112, 115, 111 | 63, 58, 52, 60, 56 | 38, 46, 25, 36, 37 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445610) | 29 | fixed | 216, 217, 224, 222, 220 | 145, 162, 154, 158, 152 | 87, 88, 90, 109, 79 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445610) | 29 | multiscale | 207, 203, 211, 206, 202 | 130, 127, 128, 140, 145 | 78, 73, 71, 78, 71 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445610) | 29 | split | 145, 145, 145, 144, 147 | 93, 79, 79, 83, 90 | 58, 54, 41, 61, 53 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445640) | 17 | default | 45, 58, 55, 48, 54 | 31, 35, 40, 30, 35 | 24, 26, 18, 16, 18 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445640) | 17 | fixed | 185, 199, 186, 195, 194 | 147, 147, 138, 128, 141 | 82, 80, 92, 85, 93 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445640) | 17 | multiscale | 171, 173, 172, 162, 177 | 109, 113, 115, 98, 110 | 55, 62, 55, 71, 73 |
| [matched-mixture](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445640) | 17 | split | 168, 159, 162, 170, 168 | 96, 99, 100, 92, 85 | 42, 51, 52, 56, 62 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445675) | 43 | default | 166, 157, 181, 157, 167 | 121, 98, 106, 106, 104 | 66, 66, 62, 59, 61 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445675) | 43 | fixed | 84, 66, 88, 66, 68 | 56, 54, 53, 42, 46 | 39, 27, 40, 33, 21 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445675) | 43 | multiscale | 67, 61, 75, 71, 69 | 50, 57, 60, 40, 48 | 41, 41, 34, 28, 26 |
| [progressive](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51357982473/job/158670445675) | 43 | split | 80, 73, 70, 63, 67 | 50, 55, 52, 49, 46 | 34, 32, 26, 33, 23 |
