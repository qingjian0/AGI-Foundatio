# Cognitive benchmark V0

**Status:** deterministic synthetic task generators and protocol tests. This is a task suite, not a trained-model result.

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
| Causal identifiability | Recognize observational equivalence, choose a discriminating randomized intervention, and abstain when evidence is ambiguous | Rename variables and shift effect thresholds in held-out cases |
| Grid planning | Produce a shortest path to a goal | Swap grid aspect ratio |
| Selective unknown | Answer supported facts and abstain on absent attributes | Unseen entity identifiers and missing attribute queries |

## Critical limitations and required next revisions

1. These generators are intentionally small and deterministic. They test narrow competencies, not general intelligence.
2. The first retrieval task tests distractor robustness, not unbounded long-term memory or memory consolidation.
3. The original causal-intervention task supplies the structural equation and exogenous variable. It tests intervention semantics, not causal discovery.
4. The causal-identifiability task is a bounded paired-world exercise: the hypothesis pair and intervention menu are supplied. It does not discover arbitrary causal graphs or prove that the true world is in the hypothesis set.
5. Grid maps have no obstacles. This tests coordinate planning only; it does not establish search under partial observability or dynamic constraints.
6. The Boolean OOD split holds out one expression family, but only one expression family is insufficient to establish broad compositional generalization.
7. The causal-identifiability OOD split changes variable names and decision thresholds, but remains within a small declared synthetic generator family.
8. The task-conditioned supervised trainer exists, but the task suite is still a synthetic scaffold. Do not interpret a successful training smoke run as a capability result.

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
