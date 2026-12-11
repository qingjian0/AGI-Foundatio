# Associative Retrieval 4,800-Step Calibration and v4 Runtime Check (2026-12-11)

## Scope

This note records completed artifact-level checks. These are small synthetic associative-retrieval diagnostics using 129,600-parameter models; none is an AGI-100M language-model pretraining result.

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

## Target-weighted 4,800-step follow-up

Workflow run: [48706341016](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48706341016)  
Artifact: `associative-retrieval-target-weighted-4800` (artifact ID `16485711819`, 4,394,971 bytes).  
Protocol: 3 variants × 3 seeds (17, 29, 43), permutation 101, 4,800 optimizer steps per cell, 24 training examples per cell. The follow-up uses target-weighted OOD aggregation.

| Variant | Cells | Fit-gate passes | Mean train exact | Mean OOD-16 map macro | Mean OOD-24 map macro | Median cell elapsed |
|---|---:|---:|---:|---:|---:|---:|
| recurrent-a | 3 | 0 | 6.94% | 3.65% | 2.08% | 153.90 s |
| memory-b-cap256 | 3 | 0 | 12.50% | 6.25% | 4.69% | 458.00 s |
| memory-b-no-read | 3 | 0 | 13.89% | 4.17% | 4.69% | 159.14 s |
| **Total** | **9** | **0** | — | — | — | — |

All nine cells again failed the exact-train-fit gate. OOD scores remain near the 3.125% uniform baseline for 32 target symbols. The no-read variant has the highest mean training exact match in this follow-up, while cap256 has the highest OOD-16 mean; neither result is meaningful evidence of retrieval because no model memorized the training set. Cap256 also remains roughly three times slower than recurrent-a and no-read.

The target-weighted rerun therefore reinforces the same decision: do not promote an architecture, and investigate the training/evaluation path and optimization dynamics before spending more compute on architecture sweeps.

## Minimal fixed-map fit diagnostic after import-path repair

Workflow runs:
- [48718678287](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48718678287), artifact ID `16489587816` (2,886,901 bytes).
- [48718702133](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48718702133), artifact ID `16489296498` (2,882,123 bytes).

Both runs passed task-construction tests, Ruff, training, and artifact upload. Each run used three 129,600-parameter variants, two seeds (17 and 29), 1,200 optimizer steps, and the same fixed map with two facts, two queries, and two fact orders (four distinct training prompts). The two artifacts produced the same categorical result:

| Variant | Seed 17 train exact | Seed 29 train exact | Fit-gate passes |
|---|---:|---:|---:|
| recurrent-a | 50% (2/4) | 50% (2/4) | 0/2 |
| memory-b | 50% (2/4) | 50% (2/4) | 0/2 |
| memory-no-read | 100% (4/4) | 0% (0/4) | 1/2 |
| **Total** | — | — | **1/6** |

Mean train exact match was 50% across the six cells. The memory-no-read seed-17 cell reduced answer loss from about 5.40 to 0.002–0.004 and reached exact fit; its seed-29 counterpart did not fit. The other four cells each reached 50% exact match. Runtime was approximately 20–22 seconds per memory-no-read cell, 22–25 seconds per recurrent-a cell, and 61–62 seconds per memory-b cell.

This is evidence that the tiny fixed training set is learnable in at least one initialization, but the one-of-two seed success and zero performance in the other seed show poor optimization stability. It does not establish associative retrieval: there is no OOD evaluation in this protocol, and the no-read control itself can fit one seed. Treat this as a training-path diagnostic, not an architecture win. The two independent workflow artifacts agree on the pass/fail pattern; small loss/runtime differences are expected from separate executions.

The import-path issue that caused the two preceding failed workflow runs was fixed by running the script as a module (`python -m scripts.run_minimal_retrieval_fit`). Both repaired runs completed successfully.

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
