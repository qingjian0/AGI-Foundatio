# Associative Retrieval 4,800-Step Calibration and v4 Runtime Check (2026-12-11)

## Scope

This note records two completed artifact-level checks. Both are small synthetic associative-retrieval diagnostics using 129,600-parameter models; neither is an AGI-100M language-model pretraining result.

## 4,800-step fit calibration

Workflow run: [48699590604](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48699590604)  
Artifact: `associative-retrieval-fit-calibration-4800`  
Protocol: 3 variants × 3 seeds, permutation 101, 24 training examples per cell, 64 OOD maps at each of lengths 16 and 24.

| Variant | Cells | Fit-gate passes | Mean train exact | Mean OOD-16 map macro | Mean OOD-24 map macro | Median cell elapsed |
|---|---:|---:|---:|---:|---:|---:|
| recurrent-a | 3 | 0 | 8.33% | 2.08% | 2.08% | 161.01 s |
| memory-b-cap256 | 3 | 0 | 20.83% | 4.69% | 2.60% | 460.56 s |
| memory-b-no-read | 3 | 0 | 19.44% | 3.13% | 2.60% | 156.13 s |
| **Total** | **9** | **0** | — | — | — | — |

The fit gate requires exact memorization of the training set. No cell passed. With 32 possible target symbols, the nominal uniform-guess baseline is 3.125%; OOD scores are close to this level. OOD results therefore do not establish generalization.

The cap256 model has the highest mean training exact match, but 20.83% is still far from fitting the 24 training examples. Its median cell runtime is about 2.95× recurrent-a, so the accuracy difference does not justify selecting it as a mature architecture.

## Shared-map v4 evaluator equivalence and runtime

Compared artifacts:
- Baseline run: [48694805190](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48694805190), 30 cells.
- Cached-query evaluator run: [48699436518](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48699436518), 30 cells.

All 30 cell identities matched. The following fields matched exactly for every cell: train exact match, OOD-16/24 query exact match, OOD map-macro means, and map-bootstrap 95% CI bounds.

| Measurement | Baseline | Cached-query version |
|---|---:|---:|
| Sum of reported cell elapsed times | 1,602.54 s | 2,634.49 s |
| Median cell elapsed | 67.96 s | 115.34 s |
| Mean cell elapsed | 53.42 s | 87.82 s |

The second run's reported elapsed time is 64.4% higher in aggregate. This is not a controlled microbenchmark: elapsed time includes training and evaluation, and the runs occurred at different times on hosted runners. It is therefore not valid to attribute the entire difference to the evaluator change. The result does, however, mean that a speedup has **not** been demonstrated.

The cached-query implementation replaces repeated summary evaluation with per-query cached metrics. The current `evaluate()` implementation itself loops over examples, so the reduction in evaluator calls may not translate into a large speedup. A future performance claim requires phase-level timing (training vs evaluation), same-runner repeated measurements, and an output-equivalence test.

## Decision

1. Do not select an associative-retrieval architecture from these experiments.
2. Do not interpret the OOD scores as learned retrieval or generalization.
3. Keep the cached-query evaluator for its exact metric equivalence, but do not claim it is faster.
4. Diagnose the task/model learning failure before expanding architecture search.
5. Keep AGI-100M language-model pretraining separate: no full 97.632M-parameter pretraining run or validated pretraining checkpoint is established by these artifacts.
