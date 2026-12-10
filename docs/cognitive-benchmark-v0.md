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

The five-seed delayed-retrieval pilot (seeds 17, 29, 43, 71, 101; 100 steps; batch 4; eight train and eight OOD examples) produced 0% free-running exact match for both A and B on both splits. Mean teacher-forced byte accuracy was A 14.64% train / 9.29% OOD and B 13.57% / 7.50%.

The four-stage curriculum used seeds 17/29/43, eight train and eight OOD examples per seed, 250 steps, batch 2, learning rate 1e-3, and a maximum of eight generated bytes. Both candidates had exactly 129,600 trainable parameters. All 24 candidate × stage × seed reports had 0% train and OOD free-running exact match.

| Stage | Candidate | Train byte accuracy | OOD byte accuracy | Mean seconds/seed |
|---|---|---:|---:|---:|
| One fact per prompt | A | 28.57% | 20.24% | 4.37 |
| One fact per prompt | B | 14.29% | 7.74% | 12.68 |
| Two distractors | A | 24.40% | 15.48% | 6.21 |
| Two distractors | B | 4.76% | 2.98% | 18.23 |
| Eight distractors, randomized target position | A | 13.69% | 11.31% | 11.83 |
| Eight distractors, randomized target position | B | 13.10% | 13.69% | 37.26 |
| Eight shuffled facts | A | 10.71% | 10.12% | 11.45 |
| Eight shuffled facts | B | 16.07% | 7.14% | 37.07 |

“Teacher-forced byte accuracy” measures individual next-byte predictions and must not be interpreted as successful retrieval. In this curriculum, even teacher-forced exact match was 0 for every candidate/stage/seed. “One fact per prompt” means each prompt contains one key/value fact; the training split still contains eight independent examples.

- Five-seed and curriculum artifacts: [workflow 48465994016](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48465994016). The matched-seed and staged-curriculum jobs completed successfully; the workflow's separate memorization-curve job was still running at the time of inspection.
- A corrected rerun is active in [workflow 48466395072](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48466395072); its three Oracle jobs passed, while its duplicate curriculum and memorization-curve jobs were still running at the last check.

### Decision and next experiment gate

Neither A nor B is selected. The tested training budgets do not fit even the eight-example retrieval set. Candidate B is roughly 3× slower on the measured CPU runner and has not shown a consistent exact-match advantage. Next compare parameter-matched GRU/MLP baselines and isolate B's memory contribution (read ablation, shuffled memory, and capacity sweep) under identical data, seeds, optimizer steps, and decode limits. Keep all per-seed reports and checkpoints; do not promote an architecture based on partial-byte accuracy.
