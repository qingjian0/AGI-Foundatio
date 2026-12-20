# ANC AMA-Bench held-out real-trajectory evaluation v1

Date: 2026-12-20
Dataset: AMA-bench/AMA-bench
Pinned revision: a5777378066f53229a94557a7b192435cd027909
Official file: test/open_end_qa_set.jsonl
License declared by dataset repository: MIT
Primary research: https://proceedings.mlr.press/v306/zhao26bs.html

## Why this benchmark

AMA-Bench evaluates agent memory over machine-generated interaction trajectories containing actions and observations, rather than only conversational text. Its paper reports that similarity-only memory systems miss causal and objective information, and presents causality-graph construction plus tool-augmented retrieval as a stronger direction. The paper reports 57.22% average accuracy for AMA-Agent and an 11.16-point gain over its strongest baseline; these are paper results, not ANC results.

Related evidence changes the design:
- MemoryAgentBench (ICLR 2026) separates accurate retrieval, test-time learning, long-range understanding and selective forgetting.
- EvoMemBench (2026) finds no single memory form dominates all task types; retrieval and procedural memory help under different conditions.
- UMA (EMNLP 2026) trains a policy to maintain structured memory and answer questions jointly, motivating a later learned-write-policy ablation.

## Data and provenance contract

The adapter accepts the official Open-Ended QA JSONL and pins the dataset repository revision. Structured tool actions and observations are preserved as parsed JSON and separately canonicalized for lexical indexing; the adapter does not assume every event payload is a plain string. It writes:
- episodes.jsonl: each episode, raw structured action/observation events plus canonical searchable text, stable event IDs, observation hashes, temporal edges and repeated-state links.
- tasks.jsonl: each expert QA item, type, question UUID, gold answer and explicit step references extracted from the question.
- summary.json: source SHA-256, output hashes, dataset revision/license/split, counts and evidence-annotation coverage.

The official test split remains official_split=test and training_eligible=false. This dataset must not be added to the formal pretraining corpus.

## Evidence labels and interpretation

The expert questions sometimes name exact steps (for example, “At step 19…”). The adapter extracts those turn references and checks them against the episode. These are weak, non-exhaustive evidence annotations, not complete gold evidence spans. Questions without explicit step references remain in the task manifest but are excluded from event-retrieval scoring. Missing references are counted and excluded. Reversed ranges are normalized; excessively wide ranges are excluded from reference supervision rather than partially expanded or allowed to abort full-corpus ingestion.

The retrieval benchmark compares:
1. BM25 over action and observation text.
2. A one-hop temporal causal-window expansion around the strongest lexical anchor.
3. Recency ranking.
4. Deterministic random ranking.
5. Oracle turn-reference ranking as an upper-bound diagnostic.

Retrieval never reads the gold answer. Reports include Recall@K, complete-evidence rate and MRR on the explicit-reference subset, plus coverage. The evaluation does not claim answer accuracy, full AMA-Bench score, model inference, or exhaustive evidence recall.

## Reproduction

Download the immutable test file from the pinned Hugging Face revision, then run:

    python scripts/prepare_ama_bench.py --input /tmp/open_end_qa_set.jsonl --output-dir artifacts/ama-bench
    python scripts/evaluate_ama_bench_retrieval.py --manifest-dir artifacts/ama-bench --top-k 1,5,10 --output artifacts/ama-bench/retrieval-baselines.json

## Next research gate

A retrieval result alone is not evidence that ANC learns to remember. The next stage must connect the task manifest to a model-in-the-loop evaluator and compare recurrent-only, exact FP32 scan, packed INT4 exhaustive/IVF, causal-window retrieval and oracle evidence under matched token, latency and memory budgets. Add answer EM/F1, abstention calibration, three seeds and disjoint episode partitions only after the inference adapter is wired. A later continual-learning stage should separately test update correctness, retention under interference, adaptation to changed facts and selective forgetting.


## First full held-out run (2026-12-20)

GitHub Actions run: 50622437773  
Evaluated code head: 0be86b3704d4d0330a0b719e16936394069a5944  
Run result: both unit and real-dataset jobs passed; artifact anc-ama-bench-heldout-evaluation was uploaded.

Pinned full test split results:
- 208 episodes, 14,944 events, 2,496 QA tasks, across six domains.
- 1,817 tasks have fully aligned explicit turn references (72.796% coverage); 2 have missing references and 677 do not name turns.
- Source SHA-256: 45c36052e1520d87ad9de4114f71c9df42d4aac9cf158c0c353e800b653d65ff.
- Episode manifest SHA-256: f601323ea839e293f65d415693ce3d1e6531e7d5603e5977767b72ed82bf690e.
- Task manifest SHA-256: 5faa51842ce5852fc8ef959caa8c7097d3a7290cfed13376a6a073b4a7b0bb36.

| Retrieval baseline | Recall@1 | Recall@5 | Recall@10 | Complete evidence@10 | MRR |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.0686 | 0.2717 | 0.4446 | 0.3522 | 0.2532 |
| One-hop temporal window | 0.0686 | 0.2527 | 0.4379 | 0.3467 | 0.2341 |
| Recency | 0.0756 | 0.2157 | 0.3302 | 0.2818 | 0.1994 |
| Deterministic random | 0.0267 | 0.1450 | 0.2888 | 0.1970 | 0.1707 |
| Oracle diagnostic | 0.7098 | 0.9735 | 0.9908 | 0.9791 | 1.0000 |

Interpretation:
1. BM25 beats random retrieval, but absolute Recall@10 is only 44.46% on the explicit-reference subset. This is a retrieval baseline, not ANC model performance.
2. The naive temporal-neighbor expansion is slightly worse than BM25. Merely adding adjacent events is not a sufficient causal-memory mechanism; retain it as a negative control, not a promoted design.
3. The large gap to the oracle shows substantial headroom, but the oracle is constructed from the reference labels and is not a deployable system.
4. The 72.80% coverage is annotation coverage, not benchmark accuracy. Explicit references are weak and non-exhaustive; answer accuracy, evidence-span F1 and model inference remain unmeasured.

The exact JSON report is stored alongside this document as AMA-BENCH-RETRIEVAL-BASELINES-2026-12-20.json.
