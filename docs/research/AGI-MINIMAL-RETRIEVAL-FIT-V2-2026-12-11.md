# Minimal Fixed-Map Retrieval Fit — v2 Results — 2026-12-11

## Result

The full-batch two-fact diagnostic now fits its entire tiny training set in every tested model/seed cell.

- Workflow: [Run 48725392163](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48725392163)
- Commit: `9c249b91fb1feb0807518cfa447d94fa476e49cd`
- Artifact: `16494352476`
- Artifact SHA-256: `5fa5b4803a2ff7eab54a18452dcddac8948b575824da27d2b9761e0a612aba2f`
- 31 files: 15 JSON reports, 15 PyTorch checkpoints, one summary.
- All 15 checkpoints load successfully with `torch.load(..., weights_only=True)`.

## Protocol

- One fixed mapping: `K00 -> A`, `K01 -> Z`.
- Both keys queried under both fact orders: four distinct prompt/target examples.
- Full-batch training: all four examples on every optimizer step.
- 2,400 steps, AdamW, learning rate 0.001.
- Three 129,600-parameter variants: Recurrent A, Memory B (learned read), Memory B No-Read.
- Five seeds per variant: 17, 29, 43, 71, 101.
- Total: 15 model/seed cells.

## Results

| Variant | Exact-match cells | Training exact match | Mean final answer loss | Mean runtime/cell |
|---|---:|---:|---:|---:|
| Recurrent A | 5/5 | 20/20 examples | 100% | 0.0000229 | 81.7 s |
| Memory B | 5/5 | 20/20 examples | 100% | 0.000608 | 221.1 s |
| Memory B No-Read | 5/5 | 20/20 examples | 100% | 0.000155 | 78.9 s |

All 15 cells reached 100% greedy exact match on the four training prompts. Every key/order prompt was answered correctly.

## Interpretation

This resolves the narrowest optimization question: the models and training loop can memorize a fixed two-entry key/value map when every example is presented in every step. The earlier 1,200-step cycled-batch pilot was not a reliable test of this condition.

It does **not** establish associative retrieval generalization:
- Only one mapping table was used.
- Only two keys and two values were present.
- The evaluation set was the same four prompts used for training.
- No held-out key/value assignment, new map, or larger fact set was tested.

The learned Memory B variant was about 2.7× slower than Recurrent A and about 2.8× slower than No-Read on this tiny full-batch task, without an accuracy advantage. This is not evidence that the memory read path is useful.

## Next experiment

The next benchmark is `meta-associative-retrieval-four-fact-v1`: train on 64 randomly assigned four-fact maps and evaluate on 16 disjoint maps, querying all four keys per map. This changes the question from fixed-map memorization to whether the model can apply the key/value lookup procedure to unseen assignments. It compares the same three parameter-matched variants across five seeds.

A positive result requires high exact-match accuracy on held-out maps, not merely training-set fit.
