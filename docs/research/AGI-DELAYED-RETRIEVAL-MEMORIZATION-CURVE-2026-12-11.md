# Delayed-retrieval nested memorization curve — 2026-12-11

## Experiment

- Workflow: [Run 48747494048](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48747494048)
- Artifact: `16502123302` (`delayed-retrieval-memorization-curve`)
- Artifact ZIP SHA-256: `3c7bd4657b2af3a8cb0fa34138d18b5846f3b3c4ea330a4c0cbaedaf9ba43b96`
- Protocol: `synthetic-delayed-retrieval-nested-memorization-v1`
- Candidates A/B: 129,600 trainable parameters each.
- Seeds: 17, 29, 43; three cells per candidate/sample-size condition.
- Training examples per task: 1, 2, 4, 8; fixed OOD examples per task: 8.
- Optimizer: 100 steps, batch size 4, learning rate 0.0003.
- Artifact contents: 24 per-cell JSON reports and 24 checkpoints.

## Results

All 24 cells scored 0% greedy Exact Match on both train and OOD.

| Candidate | Train examples/task | Train Exact Match | OOD Exact Match | Train teacher-forced byte accuracy | OOD teacher-forced byte accuracy |
|---|---:|---:|---:|---:|---:|
| A | 1 | 0% | 0% | 28.57% | 4.17% |
| A | 2 | 0% | 0% | 30.95% | 8.33% |
| A | 4 | 0% | 0% | 11.90% | 7.14% |
| A | 8 | 0% | 0% | 7.14% | 1.79% |
| B | 1 | 0% | 0% | 38.10% | 8.33% |
| B | 2 | 0% | 0% | 30.95% | 8.33% |
| B | 4 | 0% | 0% | 16.67% | 10.12% |
| B | 8 | 0% | 0% | 16.67% | 8.93% |

Teacher-forced byte accuracy measures partial token prediction, not exact retrieval. No condition passed the training fit gate. Three seeds per condition are insufficient for a robust architecture ranking.

## Interpretation

Increasing the per-task sample count from one to eight did not produce any exact training fit. Candidate B's partial byte accuracy is not evidence of successful retrieval. The result does not isolate a single cause; prompt encoding, target alignment, optimization, recurrent state propagation, memory read/write, and stop-token behavior need separate probes.

Do not scale model size or corpus volume as the next response to this failure. First establish that the model can fit a tiny controlled retrieval task.

## Checkpoint serialization fix

Commit `88b6dc73ff37b7ce145766eada9b4be3d36ec2ed` converts `Path` values in argparse configuration to strings before saving `scripts/train_task_model.py` checkpoints. A regression test was added to `tests/test_task_training.py` using `torch.load(..., weights_only=True)`.

Post-fix Candidate A and B diagnostic artifacts from Run `48749640364` were downloaded and both checkpoints successfully loaded with `weights_only=True`:
- Candidate A Artifact `16503415102`, ZIP SHA-256 `d3dc18401efda4085562de75ea53308b20473d3c79abc8c3fc66bd51f3f3dcb1`.
- Candidate B Artifact `16502134317`, ZIP SHA-256 `61647cbb9303aa476e0a1cddf9ba045eb035c5beb7680cfcbf0e261b222888a4`.

Both diagnostic cells still scored 0% train and OOD Exact Match. The serialization fix addresses checkpoint portability; it does not improve retrieval performance.

## Post-serialization matched five-seed pilot

- Workflow: [Run 48749640364](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640364)
- Artifact: `16503092509`, ZIP SHA-256 `c5b5ddc8341152e0c35558eb50f5c3a937b65ac061ba5cc6b9ce867284ddb762`.
- The artifact contains 10 per-seed checkpoints (A/B × seeds 17, 29, 43, 71, 101) and 10 reports.
- All 10 checkpoints loaded successfully with `torch.load(..., weights_only=True)`.
- All 10 cells still scored 0% train Exact Match and 0% OOD Exact Match (8 train and 8 OOD examples per cell).

This confirms the serialization fix works across both candidates and all five seeds in this pilot. It does not change the retrieval result: neither candidate fits the delayed-retrieval task under this training configuration.

## Next gate

1. Confirm the regression test passes in CI.
2. Finish the current matched experiment workflow and review all post-fix artifacts.
3. Create a one-byte key/value lookup probe with separate key-localization, value-copy, and stop-token metrics.
4. Require reproducible train Exact Match before interpreting OOD scores.
