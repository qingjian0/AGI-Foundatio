# Architecture G3: full 200-candidate five-task validation

**Status:** G3 v1 run 48634543107 completed with 200/200 candidates and 1,000/1,000 reports. A protocol audit found an unintended key-width shift in delayed retrieval; G3 v1.1 is being rerun with fixed-width held-out keys.

## G3 v1 result audit and v1.1 correction

G3 v1 completed successfully on 2026-12-11:

- 200 unique candidates, 5 seeds each, 1,000 validated reports
- 46 candidates on the computed Pareto front
- Preliminary macro-OOD Top 10: V2-021 (52.75%), HIE-005 (51.75%), EPI-005 (51.38%), V2-033 (51.38%), V2-034 (51.38%), V2-025 (51.25%), EPI-004 (51.00%), V2-024 (50.63%), V2-027 (50.63%), EPI-002 (50.63%)

The v1 ranking is retained as an audit artifact, not used for architecture promotion. All 200 candidates scored 0% on delayed retrieval OOD. Inspection of the generator found that training keys were formatted as `K0000` while OOD keys were formatted as `K10000`: the OOD split unintentionally changed key width as well as identifier identity. For V2-021, delayed-retrieval train exact match averaged 76.875% across five seeds while OOD exact match was 0%.

G3 v1.1 corrects this confound: train keys use `K0000`–style four-digit IDs and OOD keys use a disjoint four-digit range beginning at `K1000`. Prompt and target widths remain matched. A regression test checks disjoint IDs, equal key widths, equal prompt byte lengths, and fixed target byte lengths. The runner records benchmark version `cognitive-benchmark-v0.1`.

All 200 candidates will be rerun under the same five-seed, 1,000-step protocol. Do not merge v1 and v1.1 scores into one ranking.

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
