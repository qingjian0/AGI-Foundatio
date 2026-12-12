# Replication and checkpoint diagnostics — 2026-12-11

## Summary

This report records newly completed replications and the checkpoint serialization repair on the research branch. These are small synthetic diagnostics; none establishes general associative retrieval or general intelligence.

## Parameter-matched copy-lookup controls

- Workflow: [Run 48749640479](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640479)
- Artifact: `16503121378` (`copy-lookup-controls-v1.zip`)
- Downloaded artifact SHA-256: `0adaae4c5df1bcf7d2bfec7216b493fc2d52fdec8813cf56657d2f48f1383813`
- Protocol: 4 candidates × 5 seeds × 3 permutations = 60 cells; 129,600 trainable parameters per candidate; 8 examples per split; 500 optimizer steps.
- All 60 checkpoints loaded with `torch.load(..., weights_only=True)`.

| Candidate | Train Exact Match | Held-out composition Exact Match |
|---|---:|---:|
| A | 100.00% | 49.17% |
| B | 100.00% | 88.33% |
| GRU control | 35.83% | 0.00% |
| MLP control | 100.00% | 52.50% |

B exceeds A by 39.16 percentage points and MLP by 35.83 points on this protocol. This task tests prefix/symbol-pair copy composition. It does not test retrieval of a value bound to a hidden key.

## Candidate B memory ablations

- Workflow: [Run 48749640473](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640473)
- Artifact: `16503585107` (`candidate-b-memory-ablations-v1.zip`)
- Downloaded artifact SHA-256: `96eae6008c4cb19f15b7b7b7d6aff3e90f489622a195cb9a98a4721b10ebd439`
- Protocol: 7 variants × 5 seeds × 3 permutations = 105 cells; all variants passed the 100% train-fit gate.
- All 105 checkpoints loaded with `torch.load(..., weights_only=True)`.

| Variant | Train Exact Match | OOD Exact Match |
|---|---:|---:|
| Learned reader, cap 256 | 100.00% | 88.33% |
| No-read, cap 256 | 100.00% | 59.17% |
| Shuffled values, cap 256 | 100.00% | 89.17% |
| Learned reader, cap 1 | 100.00% | 90.83% |
| Learned reader, cap 2 | 100.00% | 88.33% |
| Learned reader, cap 3 | 100.00% | 88.33% |
| Learned reader, cap 8 | 100.00% | 88.33% |

The learned-reader variant is 29.16 percentage points above no-read, but shuffled values are 0.84 points above the learned reader. Capacity 1 is the strongest listed condition; increasing capacity does not improve this score. Therefore these ablations do not establish correct key/value binding or a benefit from larger memory capacity.

## Nested memorization curve

- Workflow: [Run 48747494048](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48747494048)
- Artifact: `16502123302` (`delayed-retrieval-memorization-curve.zip`)
- Artifact SHA-256: `3c7bd4657b2af3a8cb0fa34138d18b5846f3b3c4ea330a4c0cbaedaf9ba43b96`
- Protocol: A/B × 1/2/4/8 examples per task × 3 seeds = 24 cells.
- Training Exact Match and OOD Exact Match were both 0% in every cell.
- The 24 checkpoints from this pre-fix run all contained `pathlib.PosixPath` in the config and failed `weights_only=True` loading.

This rules out the explanation that the current failure is only due to having too many training examples: the one-example condition also failed exact fit. It does not rule out prompt/target construction, optimization, or task difficulty as causes.

## Checkpoint serialization repair

- Commit: `88b6dc73ff37b7ce145766eada9b4be3d36ec2ed`
- The trainer now builds checkpoint payloads with `Path` configuration values converted to strings.
- A newly produced long-context Candidate A checkpoint from the same commit was downloaded and loaded successfully using `weights_only=True`.
- Regression test: `tests/test_task_training.py::test_checkpoint_payload_is_loadable_with_weights_only`.
- Dedicated workflow: [Run 48750310001](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48750310001), Success (pytest and Ruff both passed).

## Decision

1. Keep Candidate B as the leading copy-composition candidate only; do not promote it as an associative-retrieval architecture.
2. Do not interpret the memory ablation gap as proof that the reader follows correct key/value bindings; the shuffled-value control prevents that conclusion.
3. The next retrieval experiments must separately test whether the model can fit one fixed key/value mapping, whether it can use the key to select a value, and whether that rule transfers to entirely unseen maps.
4. Keep both chance baselines explicit: uniform over the value alphabet and uniform over values present in a map.

## Five-seed delayed-retrieval replication after checkpoint repair

- Workflow: [Run 48749640364](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640364)
- Artifact: `16503092509` (`cognitive-task-v0-five-seed-pilot.zip`)
- Downloaded artifact SHA-256: `c5b5ddc8341152e0c35558eb50f5c3a937b65ac061ba5cc6b9ce867284ddb762`
- Protocol: Candidate A/B × five seeds (17, 29, 43, 71, 101), eight training and eight OOD examples, 100 steps.
- Both candidates had 0% training Exact Match and 0% OOD Exact Match across all five seeds.
- Mean teacher-forced target-byte accuracy: A 11.07% train / 4.64% OOD; B 13.57% train / 7.50% OOD.
- All 10 checkpoints loaded successfully with `weights_only=True`.

This is a post-fix replication of the task failure, not a success result. The serialization repair is validated, while delayed retrieval remains unlearned under this training setup.

## Synthetic benchmark contamination screen: exact + near overlap

- Workflow: [Run 48747494033](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48747494033)
- Artifact: `16502419658` (`agi-100m-synthetic-contamination-screen.zip`)
- Downloaded artifact SHA-256: `dcc7d6a340ec958dbd6f4d5e82da2b82f5b6f71825b9567e57fac28e2a1a2341`
- Corpus: 1,507,332 training documents; SHA-256 `6df4094d2bd16f8adb948ddbca2d33a6b58f75d08d031c4746d7ecb64278c672`.
- Project benchmark: 2,711 unique task/split/prompt records; SHA-256 `14154d272c64adf42c74c6fea84525605d6e1864de9c08c83a8c66308497a50a`.
- Exact normalized SHA-256 matches: 0.
- Per-document 8-token/character-shingle containment matches at threshold 0.8: 0.
- Scanner tests and Ruff passed; both full scans completed successfully.

**Scope:** this checks only the project's deterministic synthetic benchmark prompts. It is not a scan of external public benchmark suites. The shingle method can miss paraphrases, semantic leakage, embedded partial matches for short queries, and other forms of contamination. Report as "no matches detected under these two screening methods", not as proof that the corpus is uncontaminated.
