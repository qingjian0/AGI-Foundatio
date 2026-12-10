# Architecture G3: full 200-candidate five-task validation

**Status:** implementation added; the full workflow launches when this protocol is committed. Results remain pending until all 200 candidate jobs and the aggregate job complete.

## Scope

G3 evaluates every candidate in the V1 and V2 catalogs. It deliberately does not pre-filter by G2 ranking: a candidate that performs poorly on symbol-copy composition can still be useful on a different task family.

- V1: 100 candidates
- V2: 100 candidates
- Total: 200 unique candidates
- Seeds: 17, 29, 43, 71, 101
- Reports: 1,000 candidate/seed reports
- Task-level OOD scores: 5,000 candidate/seed/task observations

## Five task families

| Task | Train distribution | OOD shift |
|---|---|---|
| Delayed retrieval | Retrieve a key/value among eight distractor facts | Unseen key/value identifiers |
| Compositional rules | Evaluate a Boolean rule from supplied facts | Held-out XOR/AND composition |
| Causal intervention | Predict an outcome under an explicit intervention | Intervention differs from observed state |
| Grid planning | Produce a shortest path on a small rectangular grid | Grid aspect ratio changes |
| Selective unknown | Answer supported facts or emit UNKNOWN | Unseen entity identifiers and absent attributes |

These are deterministic synthetic operational tests. They do not measure general intelligence, open-world reasoning, causal discovery, or real-world planning.

## Matched protocol

Each candidate/seed run:

- 1,000 AdamW optimizer steps
- Batch size 8
- 32 train examples per task (160 total)
- 32 OOD examples per task (160 total)
- Learning rate 0.001
- Gradient clipping at 1.0
- Maximum 16 generated UTF-8 bytes
- CPU execution, one PyTorch thread
- Five fixed seeds per candidate

The data generator is seeded independently for each run. Every report records the SHA-256 of its exact train/OOD prompt-target set, model parameter count, estimated active parameters per token, training throughput, evaluation latency, and peak process memory.

## Execution and aggregation

The G3 workflow expands the two manifests, checks 100 unique IDs in each catalog and zero cross-catalog overlap, then runs eight candidate jobs concurrently. Each candidate job trains five seeds and uploads five reports. The aggregate job refuses to publish a ranking unless all 1,000 reports are present, unique, and cover all five tasks.

The aggregator reports:

- Per-task OOD exact match across seeds
- Macro-average OOD exact match across the five tasks
- Worst-task OOD exact match
- Seed-to-seed standard deviation
- Parameter count, active parameters, latency, and peak memory
- Multi-objective Pareto front
- Top 30 and Top 10 candidates
- Architecture-family summaries

The ranking prioritizes macro-average and worst-task OOD exact match, then stability, latency, and parameter count. The Pareto analysis additionally includes peak memory.

## Interpretation gate

No candidate is promoted on teacher-forced byte accuracy alone. A strong result must show meaningful free-running exact match across multiple task families, acceptable worst-task performance, and stable behavior across seeds. Report all per-task results; do not hide a collapsed task behind a high macro average.

G3 is a broader architecture-selection gate, not the final 0.1B pretraining run. After G3, rerun leading candidates with expanded task distributions and stronger baselines before selecting the architecture for scale-up.
