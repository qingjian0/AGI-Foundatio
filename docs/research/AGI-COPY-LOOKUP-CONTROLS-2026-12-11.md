# Copy-Lookup Controls and Memory Ablations (2026-12-11)

## Executive result

Three successful GitHub Actions artifacts were downloaded and audited:

| Experiment | Workflow run | Artifact ID | Reports | Checkpoints | ZIP SHA-256 |
|---|---:|---:|---:|---:|---|
| Delayed-retrieval five-seed pilot | [48706271455](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48706271455) | 16484211239 | 10 | 10 | `d26fba6318ece36bf472bf9617875dc3eeef3ca99dd81abbcaeddd86e2078efb` |
| Parameter-matched copy controls | [48706271435](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48706271435) | 16483248093 | 60 | 60 | `fae4241b65f9025af5c37fe54dc44ca81d72e9a2ea50930011d9157a3abc735f` |
| Candidate B memory ablations | [48706271463](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48706271463) | 16483542673 | 105 | 105 | `769cfca4217bf6a66ade7a01cd153823bc138906b78e363a45c5b864be24b1ae` |

All 60 copy-control and 105 memory-ablation checkpoints were loaded successfully and had the expected report metadata. The delayed-retrieval artifact contains all 10 expected checkpoint files; the report JSONs were parsed. The local PyTorch safe-unpickler did not accept the older checkpoint serialization, so no checkpoint-load success is claimed for that first artifact.

## 1. Delayed retrieval remains unsolved

Protocol: candidates A and B, five seeds (17, 29, 43, 71, 101), eight training examples and eight OOD examples per seed, 100 optimizer steps, batch size four, learning rate 3e-4.

| Candidate | Train exact match | OOD exact match | Train teacher-forced byte accuracy | OOD teacher-forced byte accuracy |
|---|---:|---:|---:|---:|
| A | 0/40 (0%) | 0/40 (0%) | 14.64% | 9.29% |
| B | 0/40 (0%) | 0/40 (0%) | 13.57% | 7.50% |

Neither candidate produced a single exact answer in any of the ten seed/candidate cells. This is a negative result for the tested 100-step recipe, not proof that the architectures cannot learn delayed retrieval.

## 2. Parameter-matched compositional copy controls

Protocol: A, B, GRU, and MLP; each has 129,600 trainable parameters. Five initialization seeds crossed with three data permutations (15 cells per candidate); each cell uses eight train examples, eight OOD examples, 500 optimizer steps, batch size four, and learning rate 1e-3. Each candidate therefore has 120 train and 120 OOD query evaluations.

| Candidate | Train exact | OOD exact | OOD accuracy |
|---|---:|---:|---:|
| A | 120/120 | 59/120 | 49.17% |
| B | 120/120 | 106/120 | 88.33% |
| GRU | 43/120 | 0/120 | 0.00% |
| MLP | 120/120 | 63/120 | 52.50% |

The paired B-minus-A difference is +39.17 percentage points across the 15 matched seed/permutation cells (12 wins, two ties, one loss). A two-way exploratory bootstrap that resamples the five seeds and three permutations gives a 95% interval of approximately +10 to +65 points. B also exceeds MLP by 35.83 points (13 wins, two ties, no losses; exploratory two-way bootstrap interval +20 to +47.5 points).

**Important protocol interpretation:** the generator uses symbols A-H and prefixes P/Q. Each prompt is literally `P<symbol>|` or `Q<symbol>|`, and the target is that same symbol. The symbol to copy is already visible in the prompt. Training sees each symbol with one prefix; OOD switches the prefix for that symbol. This is a held-out prefix/symbol-pair copy-generalization control, not hidden key/value associative retrieval. Uniform guessing among eight symbols is 12.5%, but the more informative baseline is a model that learns the copy transformation.

Result: B performs substantially better on this particular prefix-invariant copying control than A, GRU, and MLP. It does not establish general reasoning or associative memory.

## 3. Candidate B memory ablations

Protocol: seven B variants, the same five seeds × three permutations (15 cells per variant), eight train and eight OOD examples per cell, 500 steps, batch size four, learning rate 1e-3. All variants retain the 129,600 trainable-parameter budget.

| Variant | Train exact | OOD exact | OOD accuracy |
|---|---:|---:|---:|
| Learned reader, capacity 256 | 120/120 | 106/120 | 88.33% |
| No memory read, capacity 256 | 120/120 | 71/120 | 59.17% |
| Shuffled memory values, capacity 256 | 120/120 | 107/120 | 89.17% |
| Learned reader, capacity 1 | 120/120 | 109/120 | 90.83% |
| Learned reader, capacity 2 | 120/120 | 106/120 | 88.33% |
| Learned reader, capacity 3 | 120/120 | 106/120 | 88.33% |
| Learned reader, capacity 8 | 120/120 | 106/120 | 88.33% |

Paired comparisons across the 15 shared seed/permutation cells:

- Learned-cap256 minus no-read-cap256: +29.17 points; 14 wins, no ties, one loss; exploratory two-way bootstrap 95% interval +10 to +45 points.
- Learned-cap256 minus shuffled-values-cap256: -0.83 points; zero wins, 14 ties, one loss; exploratory two-way bootstrap interval -3.33 to 0 points.
- Learned-cap1 minus learned-cap256: +2.50 points; two wins and 13 ties; exploratory two-way bootstrap interval 0 to +10 points.

The no-read comparison suggests that enabling the memory-read pathway helps this small copy task. However, shuffled values perform essentially identically to correctly aligned values. Capacity one also matches or slightly exceeds larger capacities. Consequently, the result does **not** show that the model uses correct key/value bindings or that a larger associative store improves retrieval. The task itself is not an associative lookup benchmark.

The bootstrap intervals are exploratory: there are only five initialization seeds and three permutations, and the 15 cells are a crossed design rather than 15 unrelated data-generating populations.

## 4. Decision and next experiment

1. Keep the copy task as a low-level copying/generalization control, not as evidence for associative retrieval.
2. Do not rank the architectures as general-purpose models from these results.
3. Redesign the associative task so the queried value is not present in the query string: provide a map of independently randomized key/value facts, then query a key and require its mapped value.
4. Use multiple queries per shared training map, entirely new OOD maps, several independent permutation seeds, and map-level uncertainty.
5. Retain learned-reader, shuffled-value, and no-read controls. A memory-binding claim requires learned alignment to beat both controls on the same held-out maps.
6. Require 100% training exact match before interpreting OOD architecture differences. Report answer-byte accuracy and free-running exact match separately.

These experiments are narrow synthetic diagnostics. They do not establish AGI, broad reasoning, or real-world transfer.


## 5. Additional retrieval diagnostics

The same matched-cognitive workflow also produced a staged retrieval curriculum artifact (Run [48706271455](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48706271455), Artifact 16484183799). It covers three seeds, eight train and eight OOD queries per cell, 250 optimizer steps, batch size two, and the same 129,600-parameter budget.

| Candidate | Curriculum stage | Train teacher-forced byte accuracy | OOD teacher-forced byte accuracy | Train/OOD exact match |
|---|---|---:|---:|---:|
| A | Single fact | 28.57% | 20.24% | 0% / 0% |
| A | Target + 2 distractors | 24.40% | 15.48% | 0% / 0% |
| A | Target + 8 distractors, randomized target position | 13.69% | 11.31% | 0% / 0% |
| A | 9 fully shuffled facts | 10.71% | 10.12% | 0% / 0% |
| B | Single fact | 14.29% | 7.74% | 0% / 0% |
| B | Target + 2 distractors | 4.76% | 2.98% | 0% / 0% |
| B | Target + 8 distractors, randomized target position | 13.10% | 13.69% | 0% / 0% |
| B | 9 fully shuffled facts | 16.07% | 7.14% | 0% / 0% |

All 24 candidate/stage/seed cells fail exact-match training. Increasing distractor count and randomizing fact order does not reveal a stage at which either model learns the retrieval operation under this 250-step recipe.

The one-example long-context overfit artifacts (same workflow) also fail exact match for both candidates. Candidate A reaches 1/7 teacher-forced target bytes on train and 1/7 on OOD; B reaches 6/7 on train but only 2/7 on OOD. A separate seed-17 delayed-retrieval diagnostic gives both candidates 0/8 exact match on train and OOD; both have 12/56 train bytes and 3/56 OOD bytes correct. These are small diagnostic samples, but they reinforce the main result: byte-level partial fitting is not yet translating into exact retrieval.

