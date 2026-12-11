# Architecture G3: full 200-candidate five-task validation

**Status:** G3 v1.1 completed successfully on 2026-12-11. All 200 candidates and 1,000 reports passed aggregation checks. The results are a synthetic architecture-screening benchmark, not a general intelligence or language-model quality score.

## G3 v1 result audit and v1.1 correction

G3 v1 completed with 200 candidates and 1,000 reports, but its ranking is retained only as an audit artifact. All candidates scored 0% on delayed-retrieval OOD. The generator used four-digit train keys such as `K0000` and five-digit OOD keys such as `K10000`, unintentionally changing key width as well as identifier identity.

G3 v1.1 corrected the confound: train keys use a four-digit format and OOD keys use a disjoint four-digit range beginning at `K1000`. Regression tests check disjoint IDs, equal key widths, equal prompt byte lengths, and fixed target byte lengths. The runner records benchmark version `cognitive-benchmark-v0.1`. The v1 and v1.1 rankings must not be merged.

## G3 v1.1 final execution

- Workflow run: [48695126973](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48695126973)
- Aggregate artifact: `architecture-g3-200x5-summary` (artifact ID `16491053824`)
- 200 unique candidates: 100 V1 + 100 V2
- 5 fixed seeds: 17, 29, 43, 71, 101
- 1,000 validated candidate/seed reports
- 5 tasks and 5,000 candidate/seed/task observations
- 32 candidates on the computed Pareto front
- No candidate job failures

### Final Top 30

The aggregator ranks by macro OOD exact match and then applies the documented tie-break ordering. The table includes the five-task macro mean, seed standard deviation, and per-task OOD means. Percentages are averaged over five seeds.

| Rank | Candidate | Macro OOD EM | Seed SD | Delayed retrieval | Composition | Causal | Grid | Selective unknown |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | HIE-005 | 53.25% | 1.99 | 0.00% | 66.25% | 90.63% | 10.00% | 99.38% |
| 2 | V2-021 | 52.75% | 4.36 | 0.00% | 65.63% | 88.13% | 10.63% | 99.38% |
| 3 | V2-034 | 51.38% | 4.06 | 0.00% | 66.25% | 81.88% | 10.63% | 98.13% |
| 4 | V2-033 | 51.38% | 4.06 | 0.00% | 66.25% | 81.88% | 10.63% | 98.13% |
| 5 | V2-025 | 51.25% | 1.63 | 0.00% | 63.75% | 84.38% | 8.75% | 99.38% |
| 6 | EPI-004 | 51.00% | 4.98 | 0.00% | 66.25% | 81.25% | 10.63% | 96.88% |
| 7 | EPI-005 | 50.63% | 1.31 | 0.00% | 67.50% | 75.63% | 13.13% | 96.88% |
| 8 | V2-024 | 50.63% | 2.40 | 0.00% | 60.00% | 78.75% | 15.00% | 99.38% |
| 9 | EPI-002 | 50.63% | 4.24 | 0.00% | 65.63% | 81.88% | 6.25% | 99.38% |
| 10 | V2-039 | 50.50% | 3.05 | 0.00% | 63.75% | 75.63% | 14.38% | 98.75% |
| 11 | V2-027 | 50.13% | 3.43 | 0.00% | 64.38% | 75.63% | 12.50% | 98.13% |
| 12 | EPI-012 | 50.00% | 3.33 | 0.00% | 65.63% | 75.63% | 9.38% | 99.38% |
| 13 | V2-029 | 49.88% | 3.78 | 0.00% | 63.75% | 79.38% | 13.75% | 92.50% |
| 14 | V2-035 | 49.63% | 2.46 | 0.00% | 63.75% | 75.63% | 10.63% | 98.13% |
| 15 | EPI-009 | 49.63% | 6.48 | 0.00% | 62.50% | 81.25% | 11.88% | 92.50% |
| 16 | EPI-008 | 49.50% | 3.29 | 0.00% | 63.75% | 75.63% | 8.75% | 99.38% |
| 17 | EPI-007 | 49.38% | 2.13 | 0.00% | 63.75% | 75.63% | 11.88% | 95.63% |
| 18 | V2-040 | 49.25% | 2.81 | 0.00% | 63.75% | 75.63% | 12.50% | 94.38% |
| 19 | V2-036 | 49.25% | 3.36 | 0.00% | 63.75% | 75.63% | 9.38% | 97.50% |
| 20 | HIE-002 | 49.13% | 0.94 | 0.00% | 67.50% | 75.63% | 6.25% | 96.25% |
| 21 | V2-031 | 48.88% | 2.83 | 0.00% | 65.63% | 75.63% | 3.75% | 99.38% |
| 22 | V2-028 | 48.63% | 2.48 | 0.00% | 63.75% | 75.63% | 8.13% | 95.63% |
| 23 | V2-010 | 48.63% | 3.20 | 0.00% | 63.75% | 81.25% | 6.88% | 91.25% |
| 24 | V2-023 | 48.63% | 3.39 | 0.00% | 63.75% | 75.63% | 8.75% | 95.00% |
| 25 | V2-007 | 48.63% | 3.43 | 0.00% | 65.00% | 81.25% | 4.38% | 92.50% |
| 26 | EPI-003 | 48.50% | 2.26 | 0.00% | 65.00% | 75.63% | 2.50% | 99.38% |
| 27 | TRA-010 | 48.50% | 4.02 | 0.00% | 63.75% | 78.13% | 5.63% | 95.00% |
| 28 | HIE-007 | 48.38% | 2.78 | 0.00% | 66.25% | 75.63% | 4.38% | 95.63% |
| 29 | V2-022 | 48.25% | 2.86 | 0.00% | 56.88% | 75.63% | 8.75% | 100.00% |
| 30 | HIE-009 | 48.00% | 3.29 | 0.00% | 63.75% | 70.63% | 6.25% | 99.38% |

### Family-level summary

| Family | Candidates | Mean macro OOD EM | Best macro OOD EM | Pareto count |
|---|---:|---:|---:|---:|
| Episodic memory | 22 | 48.78% | 52.75% | 2 |
| Hierarchical memory | 20 | 48.27% | 53.25% | 5 |
| Transformer | 25 | 38.49% | 48.63% | 8 |
| Dynamic compute | 18 | 34.88% | 39.38% | 4 |
| Recurrent | 22 | 34.23% | 40.25% | 4 |
| Retrieval augmented | 20 | 31.56% | 36.00% | 5 |
| State space | 20 | 25.98% | 29.88% | 0 |
| Hybrid | 16 | 25.14% | 46.00% | 0 |
| Iterative reasoning | 20 | 21.26% | 28.25% | 0 |
| Mixture of experts | 17 | 19.54% | 23.50% | 4 |

The Top 30 consists of 16 episodic-memory candidates, 11 hierarchical-memory candidates, and 3 transformer candidates.

## Critical benchmark finding

All 200 candidates still score exactly 0% mean OOD exact match on `delayed_retrieval` in v1.1, despite the key-width correction. This means the original formatting confound was not the only cause of failure. The current delayed-retrieval task, training setup, decoding/output contract, or evaluation path still does not yield OOD generalization.

The grid-planning scores are also low: even the Top 30 range only from 2.50% to 15.00%. The macro score therefore overstates balanced capability. HIE-005 is the highest aggregate scorer, not a validated general-purpose architecture.

## Five task families and matched protocol

| Task | Train distribution | OOD shift |
|---|---|---|
| Delayed retrieval | Retrieve a key/value among eight distractor facts | Unseen key/value identifiers |
| Compositional rules | Evaluate a Boolean rule from supplied facts | Held-out XOR/AND composition |
| Causal intervention | Predict an outcome under an explicit intervention | Intervention differs from observed state |
| Grid planning | Produce a shortest path on a small rectangular grid | Grid aspect ratio changes |
| Selective unknown | Answer supported facts or emit UNKNOWN | Unseen entity identifiers and absent attributes |

Each candidate/seed run used 1,000 AdamW steps, batch size 8, 32 train examples per task, 32 OOD examples per task, learning rate 0.001, gradient clipping 1.0, maximum 16 generated UTF-8 bytes, CPU execution, and one PyTorch thread. Each candidate was evaluated on the same five fixed seeds.

Every report records the SHA-256 of its exact train/OOD prompt-target set, parameter count, estimated active parameters per token, training throughput, evaluation latency, and peak process memory.

## Interpretation and next gate

No candidate is promoted to the 0.1B pretraining architecture based on this synthetic benchmark alone. The next research gate is to debug delayed retrieval end-to-end, add substantially more examples and sequence lengths, strengthen grid-planning coverage, and introduce independent algorithmic baselines. Then rerun the shortlist with expanded distributions and longer training.

After that, validate the leading architectures on real Chinese/English text modeling, code, mathematics, and held-out language data, while measuring throughput and memory under the actual training environment. G3 is architecture screening only; no 0.1B foundation model has been trained yet.

## Original G3 v1 scope and audit record

G3 v1 evaluated the same 200-candidate catalog with seeds 17, 29, 43, 71, and 101. Its preliminary ranking is superseded by v1.1 and must not be used for architecture promotion. The v1.1 run is the only ranking reported in this document.
