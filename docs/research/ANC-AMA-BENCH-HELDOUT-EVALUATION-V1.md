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
