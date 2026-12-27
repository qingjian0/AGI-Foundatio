# Candidate B checkpoint through the native capability evaluator

> 来自 [PR #55](https://github.com/qingjian0/AGI-Foundatio/pull/55) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

**Date:** 2026-12-19  
**Evidence class:** cross-task evaluation of one archived synthetic mechanism checkpoint  
**Evaluator:** PR #55, workflow run [50503598543](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50503598543)  
**Checkpoint source:** Candidate B memory-ablation workflow [50474044719](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044719), artifact `candidate-b-memory-ablations-v1`

## Checkpoint provenance

| Field | Value |
|---|---|
| Model | Foundation B, 129,600 trainable parameters |
| Variant | `learned-cap8` |
| Seed / permutation | 17 / 101 |
| Training task | Synthetic copy lookup |
| Updates | 500 |
| Train examples per split | 8 |
| Original train exact match | 8/8 (100%) |
| Original OOD exact match | 5/8 (62.5%) |
| Checkpoint SHA-256 | `a4186d618c13e425cb194fe39dffce127dba5db11d191f951f6c7a8542956bc9` |

The source artifact's summary reports 88.33% mean OOD exact match for the `learned-cap8` variant across 15 seed/permutation cells. The selected cell's 62.5% result shows why single-checkpoint results must remain separate from multi-seed summaries.

## Shared evaluator result

The evaluator strictly loaded the archived checkpoint into the current Foundation B implementation. All results below use synthetic prompts.

| Evaluation slice | Exact match |
|---|---:|
| Benchmark base split | 0/40 (0%) |
| Held-out split | 0/40 (0%) |
| Long-context retrieval, 256 bytes | 0/3 (0%) |
| Long-context retrieval, 512 bytes | 0/3 (0%) |
| Long-context retrieval, 1,024 bytes | 0/3 (0%) |
| Long-context retrieval, 2,048 bytes | 0/3 (0%) |
| **Long-context total** | **0/12 (0%)** |

Each base and held-out split contains eight examples from each of five task families: causal intervention, compositional rules, delayed retrieval, grid planning, and selective unknown. The long-context set has one example at each of three evidence positions per context length.

The checkpoint was trained on a narrow copy-lookup task, not the evaluator's exact task-suite examples. The report therefore calls the first split the benchmark's base split and does not presume it was seen during model training. The checkpoint does not record a training context length, so every long-context row is labeled `training_context_unknown`, not as a verified context extrapolation.

## Interpretation

This result demonstrates that the shared evaluator can load an existing trained checkpoint from a separate research branch and produce a hash-pinned report. It also records a negative transfer result for this checkpoint under the evaluator's prompt and task distributions.

It does not compare 100M language-model families, measure natural-language understanding, or establish that every Candidate B seed fails. The original copy-lookup result and this cross-task diagnostic answer different questions. The token ECE values near 0.008 are not evidence of useful calibration when sequence exact match is zero and the long-context cells contain one example each.

## Artifacts and code

- [Evaluator workflow report](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50503598543)
- [Source memory-ablation results](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044719)
- [Evaluator implementation](https://github.com/qingjian0/AGI-Foundatio/blob/feat/native-model-capability-evaluator-v1/scripts/evaluate_native_model_capabilities.py)
- [Evaluator usage and scope](NATIVE-MODEL-CAPABILITY-EVALUATOR-V1.md)
