# Top-30 shared retrieval mechanism matrix v1

**Status:** protocol and runner committed; GitHub Actions execution pending. No candidate score is promoted by this document.

## 1. Purpose

This matrix moves the Top-30 track beyond registry and forward-shape checks. It evaluates all 30 instantiated candidate architectures on byte-level autoregressive fact retrieval with identical data, optimizer settings, and context length. It is a new diagnostic, not a rerun of G3.

## 2. Fixed candidate coverage

The candidate list is loaded from `experiments/architecture-search/top30-unified-registry-v1.json`. Catalog identity is resolved from the candidate ID: `V2-*` uses arch-search-v2; the other finalists use arch-search-v1.

All 30 retain their G3 rank as provenance only. The experiment reports each candidate ID and family; it does not rank by G3 macro score alone.

## 3. Dataset contract

Generator: `scripts/top30_retrieval_dataset_v1.py`

Each seed creates six fact-count strata: 4, 8, 12, 16, 24, and 32 facts, with four examples per stratum (24 base examples per split).

| Split | Examples | Contract |
|---|---:|---|
| Train answerable | 24 | Query key exists in facts; key/value pairs come from the train assignment bank |
| Train unknown | 24 | Query key is absent; unknown query keys are reserved for training only |
| Assignment OOD | 24 | Same 64-key fact vocabulary as training; per-key value assignments are disjoint |
| Key OOD | 24 | New U-prefixed key namespace |
| Format OOD | 24 | Assignment OOD facts and answers in the alternate prompt format |
| Unknown OOD | 24 | Query key absent from facts; held-out unknown keys are disjoint from train-unknown keys |

The train and held-out unknown query-key pools are disjoint subsets of the same 64-key fact vocabulary. A bipartite matching allocator assigns one unique query key to each unknown example while ensuring it is absent from that prompt's facts. Each unknown query key nevertheless appears as a fact in other examples in its own split. This prevents a global out-of-vocabulary or numeric-range shortcut; the model must determine membership in the current prompt. The generator checks this contract for every seed.

A prompt-only symbolic oracle must return 100% exact match on every split. The model receives only the prompt; target and target-value metadata are used for supervision and contract checks, never concatenated to the input.

The manifest SHA-256 covers every split's deterministic example hashes. For a given seed, all 30 candidates must report the same manifest hash.

## 4. Training and measurement

Runner: `scripts/run_top30_retrieval_matrix.py`

| Parameter | Value |
|---|---|
| Seeds | 17, 29, 43 |
| Steps per seed | 400 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Gradient clipping | 1.0 |
| Tokenization | UTF-8 bytes (256-token alphabet) |
| Common context | 512 bytes |
| Generation limit | 16 bytes |
| Device | CPU |

Native context-profile length is recorded for provenance, but the model's runtime truncation limit is set to 512 for this experiment so context profile does not create an unintended data-access advantage. Parameter count and external runtime-memory capacity remain separately reported.

Primary results:
- Exact match for Assignment OOD, Key OOD, Format OOD, and Unknown OOD.
- Per-seed scores, three-seed mean and population standard deviation.
- Training loss, target-token evaluation metrics, throughput, elapsed time, actual parameter count, compiler formula count, and runtime memory slots.

The runner does not use the deterministic oracle to generate model predictions. It trains each candidate's own autoregressive output head.

## 5. Execution

Workflow: `.github/workflows/top30-retrieval-mechanism-matrix.yml`

The workflow first validates the registry, data contract, deterministic manifests, symbolic controls, and a one-step HIE-005 training smoke. Only then does it launch the 30-candidate matrix. The maximum parallel job count is 10. Each candidate job runs all three paired seeds and uploads one JSON report. A final aggregation job downloads all 30 reports, rejects missing candidates or inconsistent per-seed manifest hashes, verifies parameter inventories, and computes per-task means, population standard deviations, and multi-objective Pareto fronts. It uploads JSON and Markdown aggregate reports.

Artifacts are named `top30-retrieval-{candidate_id}`. The workflow is considered complete only when all 30 matrix reports exist and all expected seed/manifests are present.

## 6. Interpretation gates

- A passing workflow means the benchmark executed; it is not evidence that retrieval generalization is good.
- Do not compare one candidate's score with another unless their manifest hashes and protocol fields match.
- Preserve per-seed results. Do not replace them with a single aggregate rank.
- Treat a candidate as a mechanism winner only after repeatable gains over matched controls, with no material regressions in Unknown OOD.
- This autoregressive screen still does not implement the separate fact-slot KV store or deterministic pointer/copy head proposed in F1/F2. Those remain distinct fusion mechanisms.
- Chinese/English factual questions, code-symbol retrieval, math facts, multi-hop reasoning, and planning remain external validation gates.

## 7. Current verified state

- Top-30 registry validator: previously passed.
- Top-30 implementation census: passed for all 30; 30/30 instantiated, 30/30 CPU forward shapes correct, and 30/30 compiler parameter counts exactly matched actual trainable parameter counts.
- Retrieval data generator, runner, regression tests, 30-way workflow, and paired-seed aggregation stage are committed.
- The long-running matrix is triggered by a branch push or explicit workflow dispatch, not by every PR synchronization. A branch-level concurrency group cancels stale queued matrices when newer experiment code supersedes them.
- Current mechanism-matrix CI status must be read from the live Actions run; queued or in-progress jobs are not experiment results.
