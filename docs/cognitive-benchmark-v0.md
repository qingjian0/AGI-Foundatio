# Cognitive benchmark V0

**Status (2026-12-10):** deterministic synthetic task generators, a prompt-only symbolic oracle, and task-conditioned model experiments are implemented. Oracle validity is verified across three seeds; current neural-candidate retrieval results are negative. This remains a narrow synthetic task suite, not an AGI evaluation.

## Protocol

Every example is a UTF-8 prompt/completion pair. The visible delimiters are part of the input text, not special learned tokens:

- `<FACTS>`: supplied observations or facts
- `<RULE>`: rule or mechanism
- `<SCM>`: structural causal model
- `<INTERVENTION>`: explicit intervention
- `<GRID>` / `<GOAL>`: environment and objective
- `<QUERY>`: requested operation
- `<CONFIDENCE>`: answer-or-abstain instruction
- `<ANSWER>`: completion boundary

The model still consumes UTF-8 bytes. No extra tokenizer, embedding table, or learned task head is introduced. Each record stores task name, split, prompt, target, and non-sensitive generator metadata as JSONL.

## Task families

| Task | Operational test | OOD shift in V0 |
|---|---|---|
| Delayed retrieval | Retrieve one key/value after eight distractor facts | Unseen key/value identifiers |
| Compositional rules | Evaluate a Boolean expression from facts | Hold out XOR composed with AND |
| Causal intervention | Predict unit-level outcome under do(X), holding exogenous U fixed | Intervention value differs from observed X |
| Grid planning | Produce a shortest path to a goal | Swap grid aspect ratio |
| Selective unknown | Answer supported facts and abstain on absent attributes | Unseen entity identifiers and missing attribute queries |

## Critical limitations and required next revisions

1. These generators are intentionally small and deterministic. They test narrow competencies, not general intelligence.
2. The first retrieval task tests distractor robustness, not unbounded long-term memory or memory consolidation.
3. The causal task supplies the structural equation and exogenous variable. It tests intervention semantics, not causal discovery or identifiability from observational data.
4. Grid maps have no obstacles. This tests coordinate planning only; it does not establish search under partial observability or dynamic constraints.
5. The Boolean OOD split holds out one expression family, but only one expression family is insufficient to establish broad compositional generalization.
6. A task-conditioned supervised trainer and exact-match evaluator now exist. The current A/B results are diagnostic failures, not evidence of capability; retain exact match as the primary metric and teacher-forced byte accuracy only as a secondary diagnostic.

## Experimental contract before architecture selection

- Keep Candidate A and B at exactly 129,600 trainable scalars.
- Use identical prompt/target examples, data order, token budget, optimizer-search budget, and at least five seeds.
- Report exact train/eval split hashes and generator version.
- Report exact-match accuracy per task, macro average, NLL, Brier score and calibration for abstention where applicable.
- Report parameter count, training tokens, optimizer steps, estimated FLOPs, wall time, peak memory, and inference latency.
- Compare parameter-matched GRU and MLP baselines; include simple symbolic/oracle solvers as task-valid upper bounds.
- Run ablations: Candidate B without memory read, with shuffled memory, and with reduced memory capacity; Candidate A with recurrent low-rank factors ablated or rank varied while preserving the total parameter budget.
- Publish per-seed scores and confidence intervals. No aggregate score may hide a failed task family.

The suite is a first executable scaffold. Add mechanism-discovery, counterfactual-with-hidden-state, obstacle-rich planning, multi-hop rule chaining, interference, and mechanism-shift tasks before treating it as a serious AGI evaluation.


## Measured V0 status (2026-12-10)

### Oracle validity

The prompt-only symbolic oracle passed three independent seeds (17, 29, 43), each with 128 examples per task on both train and OOD splits. All five task families scored 100% exact match on both splits for all three seeds. This validates the current synthetic generator/target/scorer contract; it is an algorithmic upper bound, not a learned-model score.

- Oracle workflow: [48466395072](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466395072)
- Foundation validation and Ruff: [48466297292](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466297292)

### Neural candidate retrieval results

The five-seed delayed-retrieval pilot (seeds 17, 29, 43, 71, 101; 100 steps; batch 4; eight train and eight OOD examples) produced 0% free-running exact match for both A and B on both splits. Mean teacher-forced byte accuracy was A 14.64% train / 9.29% OOD and B 13.57% / 7.50%. In corrected Run #82, mean CPU time was 15.97 seconds/seed for A and 51.80 seconds/seed for B.

The four-stage curriculum used seeds 17/29/43, eight train and eight OOD examples per seed, 250 steps, batch 2, learning rate 1e-3, and a maximum of eight generated bytes. Both candidates had exactly 129,600 trainable parameters. All 24 candidate × stage × seed reports had 0% train and OOD free-running exact match.

| Stage | Candidate | Train byte accuracy | OOD byte accuracy | Mean seconds/seed |
|---|---|---:|---:|---:|
| One fact per prompt | A | 24.40% | 5.36% | 6.05 |
| One fact per prompt | B | 13.10% | 7.74% | 16.41 |
| Two distractors | A | 23.81% | 16.07% | 8.38 |
| Two distractors | B | 13.69% | 7.14% | 23.82 |
| Eight distractors, randomized target position | A | 14.29% | 6.55% | 15.67 |
| Eight distractors, randomized target position | B | 8.33% | 5.95% | 48.99 |
| Eight shuffled facts | A | 15.48% | 7.74% | 15.93 |
| Eight shuffled facts | B | 16.07% | 7.14% | 48.87 |

“Teacher-forced byte accuracy” measures individual next-byte predictions and must not be interpreted as successful retrieval. In this curriculum, even teacher-forced exact match was 0 for every candidate/stage/seed. “One fact per prompt” means each prompt contains one key/value fact; the training split still contains eight independent examples.

- Five-seed and curriculum artifacts: [workflow 48465994016](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48465994016). The matched-seed and staged-curriculum jobs completed successfully; the workflow's separate memorization-curve job was still running at the time of inspection.
- Corrected rerun [workflow 48466395072](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466395072) completed with all 12 jobs successful. It also reran the nested 1/2/4/8-example curve: all 24 reports had 0% train/OOD free-running and teacher-forced exact match.

### Decision and next experiment gate

Neither A nor B is selected. The tested training budgets do not fit even the eight-example retrieval set. Candidate B is roughly 3× slower on the measured CPU runner and has not shown a consistent exact-match advantage. Next compare parameter-matched GRU/MLP baselines and isolate B's memory contribution (read ablation, shuffled memory, and capacity sweep) under identical data, seeds, optimizer steps, and decode limits. Keep all per-seed reports and checkpoints; do not promote an architecture based on partial-byte accuracy.


### Latest nested memorization-curve metrics (Run #82)

| Candidate | Train examples | Train byte accuracy | OOD byte accuracy | Mean seconds/seed |
|---|---:|---:|---:|---:|
| A | 1 | 28.57% | 4.17% | 11.42 |
| A | 2 | 30.95% | 8.33% | 11.21 |
| A | 4 | 11.90% | 7.14% | 11.10 |
| A | 8 | 7.14% | 1.79% | 11.37 |
| B | 1 | 38.10% | 8.33% | 39.55 |
| B | 2 | 30.95% | 8.33% | 40.17 |
| B | 4 | 16.67% | 10.12% | 40.93 |
| B | 8 | 16.67% | 8.93% | 42.24 |

The corrected curve contained 24 reports and 24 checkpoints. Every candidate/size/seed combination had 0% train/OOD free-running exact match and 0% teacher-forced exact match. Candidate B averaged about 3.6× Candidate A's CPU time.


### Vocabulary-matched compositional copy result (Run #89)

The V3 copy/lookup task uses three-byte prompts (prefix, target symbol, separator). Train and OOD share all eight target symbols and both prefix bytes; OOD holds out only prefix/symbol pairings. The prompt-only Oracle solved all 48 examples.

| Candidate | Seed 17 OOD | Seed 29 OOD | Seed 43 OOD | Aggregate OOD exact match | Train exact match |
|---|---:|---:|---:|---:|---:|
| A | 3/8 | 1/8 | 3/8 | 7/24 (29.17%) | 24/24 (100%) |
| B | 6/8 | 8/8 | 6/8 | 20/24 (83.33%) | 24/24 (100%) |

Both candidates have 129,600 parameters; protocol is 500 steps, batch 4, learning rate 1e-3, and three seeds. Mean CPU time was A 2.18 seconds/seed and B 4.10 seconds/seed (~1.88×). Candidate B's external-memory design shows a promising advantage on this specific compositional split, but the evidence is limited to eight symbols and three seeds. Next expand symbol permutations, add more seeds, and compare against a parameter-matched GRU/MLP before drawing an architectural conclusion.

- Workflow: [48473705600](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48473705600)
- Artifact: `copy-lookup-sanity-v3` (6 per-seed JSON reports, 6 checkpoints, 1 summary).
- Foundation validation: [48473851831](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48473851831).


### Twelve-seed replication of compositional copy V3

The expanded replication used 12 initialization/data permutations (11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61), retaining the same three-byte prompt, shared target vocabulary, held-out prefix/symbol pairings, 500 steps, batch 4, and 1e-3 learning rate.

| Candidate | Train exact match | OOD exact match | Mean seconds/seed |
|---|---:|---:|---:|
| A | 96/96 (100%) | 37/96 (38.54%) | 1.40 |
| B | 96/96 (100%) | 83/96 (86.46%) | 2.26 |

Candidate B exceeded A in all 12 paired seed splits. Mean paired OOD-accuracy difference was 47.92 percentage points; a paired t interval across the 12 seed-level differences was approximately 31.4–64.4 points (95%). Candidate B took about 1.61× as long on this CPU runner. This strengthens the V3 result but remains a small synthetic benchmark with eight symbols and one held-out pairing scheme.

- Workflow: [48475089627](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48475089627)
- Artifact: `copy-lookup-v3-twelve-seed-replication` (24 JSON reports, 24 checkpoints, one summary).


## Parameter-matched control comparison queued

The next comparison adds two exact-budget controls to the vocabulary-matched compositional copy task:

- Sparse GRU: 127 hidden units, 448 fixed-zero recurrent weights, exactly 129,600 trainable parameters.
- Causal MLP: three-byte context window, tied 64-dimensional byte embeddings, 440-unit hidden layer, exactly 129,600 trainable parameters.

Protocol: A/B/GRU/MLP; five initialization seeds × three data permutations; eight train and eight OOD examples; 500 steps; batch 4; LR 1e-3; identical decode cap. The GRU sparsity constraint and MLP context window are part of the model definitions and will be reported alongside scores.


### Five-seed parameter-matched control comparison

The dedicated control workflows completed on the same commit. Each model had exactly 129,600 trainable parameters and used five initialization seeds × three data permutations, eight train and eight OOD examples per cell, 500 steps, batch 4, and LR 1e-3. Both independent artifacts contained 60 reports and reproduced the same metrics.

| Model | Train exact | OOD exact | Mean seconds/cell |
|---|---:|---:|---:|
| Candidate A | 120/120 (100%) | 59/120 (49.17%) | 1.74 |
| Candidate B | 120/120 (100%) | 106/120 (88.33%) | 2.84 |
| Sparse GRU | 43/120 (35.83%) | 0/120 (0%) | 2.84 |
| Causal MLP | 120/120 (100%) | 63/120 (52.50%) | 2.76 |

B exceeded A by 39.17 percentage points over 15 matched seed/permutation cells (12 wins, 2 ties, 1 loss), and exceeded MLP by 35.83 points (13 wins, 2 ties, 0 losses). B was approximately 1.64× slower than A. GRU did not fit the training split (35.83% aggregate train exact match), so its 0% OOD score is not a valid generalization comparison. A/B/MLP passed the 100% train-fit gate. These results apply only to the narrow synthetic copy/lookup task.

- Push workflow: [48479131168](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48479131168), artifact 16369825575.
- PR workflow: [48479136196](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48479136196), artifact 16370025787.



### Memory ablation interpretation and next benchmark

The seven-variant, 105-cell study was independently reproduced by push and PR workflows. All cells used 129,600 trainable parameters and passed the 100% train exact-match gate. Learned read at capacity 256 achieved 88.33% OOD; disabling read fell to 59.17% (14/15 paired cells lower). However, rotating the value bank while preserving slot keys scored 89.17%, effectively identical to learned read. Capacity 1 scored 90.83%, while capacities 2/3/8/256 were nearly identical.

This establishes a contribution from the prior-state read path on the narrow prompt, but it does not validate precise content-addressed retrieval: shuffled key/value alignment did not hurt. The 3-byte prompt is too short to test memory capacity or long-context retrieval. The next benchmark must use multiple key/value facts, query an earlier association, and train on short contexts while evaluating longer contexts. Add no-read, shuffled-slot, zero-memory, and capacity controls, with a strict train-fit gate.
