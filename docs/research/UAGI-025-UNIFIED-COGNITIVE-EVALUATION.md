# UAGI-025 — Unified cognitive evaluation protocol

**Status:** implementation includes stateful adapters, six-family four-way dataset generation, deterministic JSONL materialization, B0-B4 training, held-out evaluation, paired-seed bootstrap aggregation, and an experiment-matrix runner. Historical revision `0d6dc283d3108a5295c37464ab0eccfebd71d319` passed the complete CI workflow in run `48257394633` (tests, both training smoke groups, all four unified adapters, experiment-matrix smoke, and Ruff). This is pipeline validation, not a confirmatory capability result.  
**Parent:** UAGI-024 matched dense/sparse systems comparison.  
**Research question:** under controlled parameter and training budgets, do recurrent models acquire transferable task competence rather than merely fit synthetic prompt templates?

## 1. Scope and existing assets

UAGI-025 is a narrow cognitive evaluation harness, not a broad AGI benchmark. It reuses the Candidate A/B models, UAGI-022 dense M-tier model, UAGI-023 sparse M-tier model, and the original task benchmark. New implementation files:

- `src/agi_ai/cognitive_adapters.py`
- `src/agi_ai/benchmark.py`
- `scripts/materialize_cognitive_dataset.py`
- `scripts/train_unified_cognitive.py`
- `scripts/evaluate_unified_cognitive.py`
- `scripts/aggregate_paired_experiments.py`
- `scripts/run_unified_experiments.py`

## 2. Unified model contract

`src/agi_ai/cognitive_adapters.py` implements stateful adapters for Candidate A, Candidate B, Dense M, and Sparse M. The interface normalizes reset, token forward, one-token step, total/active parameter accounting, routing metrics, and state snapshots.

- Reset state before each independent example.
- Preserve recurrent and episodic state within a prompt/completion stream.
- Keep state isolated between batch examples.
- Report active parameters separately from total trainable parameters.

Adapter tests cover chunked-vs-single-pass equivalence, reset isolation, batch reset behavior, parameter accounting, and sparse routing metrics.

## 3. Dataset generation and leakage controls

Generator version: `uagi-025-dataset-v2`.

`build_partitioned_suite` materializes train/dev/test/OOD directly; it does not relabel one generated split. Six task families are currently present:

1. **Delayed retrieval:** key/value retrieval across distractors, with disjoint split namespaces.
2. **Boolean composition:** train/dev/test use one four-variable composition family; OOD holds out a different operator nesting.
3. **Supplied-SCM intervention:** train/dev/test use AND/OR mechanisms; OOD uses XOR mechanisms. This tests intervention semantics for a supplied mechanism, not causal discovery.
4. **Obstacle-aware grid planning:** shortest paths on static obstacle maps; OOD uses larger grids, denser obstacles, and obstacle-induced detours.
5. **Selective unknown:** answer known facts and abstain on absent facts, with disjoint entity namespaces.
6. **Sequential state transition:** finite-state counter updates over 2–4 actions in train/dev/test; OOD holds out longer 6–8 action chains.

The materializer writes train/dev/test/OOD JSONL and a manifest with generator version, seed, counts, per-task counts, deterministic IDs, and SHA-256 hashes. It rejects exact and whitespace/case-normalized prompt duplicates across the complete dataset. The prompt is the only model input; split, ID, metadata, and manifest fields remain outside the prompt.

Known data limitations:
- Surface paraphrase/serialization OOD is not yet implemented.
- The current structural/action OOD families are limited and synthetic.
- The grid world is static and fully observable; no dynamic obstacles or partial observability.
- Sequential state transition is a finite-state arithmetic task, not long-horizon embodied planning.

## 4. Objective arms and unified training

`scripts/train_unified_cognitive.py` trains all four adapter families with AdamW and explicit recurrent-state resets.

| Arm | Training objective |
|---|---|
| B0 | Byte-level next-token target loss with shuffled global sampling |
| B1 | Same byte objective with scenario-balanced sampling |
| B2 | Candidate-label sequence ranking |
| B3 | Ranking plus auxiliary target-byte generation |
| B4 | B3 plus a differentiable Brier-style confidence surrogate |

Candidate ranking uses length-normalized target NLL. Candidate labels are task-shaped; the gold answer is ranked against deterministic negatives. B0 samples from a shuffled global queue; B1–B4 cycle through task queues. Sampling avoids replacement until each queue is exhausted and then reshuffles.

Use `--profile` to enable matmul FLOP estimates. Without it the field is null. The trainer records updates, optimizer, parameter counts, planned/observed gold-example byte exposure, exact model-forward token/call counts (including repeated candidate scoring), PyTorch-profiler matmul FLOP estimates, elapsed training time, and CUDA peak allocated memory when applicable. Profiler FLOPs cover supported matmul/addmm operators only; they omit some elementwise, embedding lookup, optimizer, and kernel work, so they are a lower-bound diagnostic rather than total hardware FLOPs. Cross-run comparisons require the same PyTorch/profiler and hardware setup. Paired model runs with the same seed/objective use the same materialized data and sampling order.

**B4 limitation:** the training Brier term is a confidence-training surrogate, not proof of calibrated probabilities. Calibration is assessed separately on held-out data.

## 5. Held-out evaluator and baselines

`scripts/evaluate_unified_cognitive.py` reports free generation and constrained candidate ranking as separate evaluation modes on dev/test/OOD.

Metrics include:
- exact match and macro task accuracy;
- per-task confusion matrices;
- false-attribution count/rate and abstention accuracy;
- coverage and selective accuracy;
- confidence Brier score, ECE, and reliability bins;
- thresholded risk-coverage points.

Baselines:
- Always-Abstain;
- Majority;
- Random-Legal;
- Symbolic Oracle (upper bound).

The evaluator does not make a capability claim. Constrained ranking is diagnostic and cannot replace free-generation results.

## 6. Paired seeds and experiment matrix

`scripts/aggregate_paired_experiments.py` pairs reports by model, objective, and seed, then computes deterministic 95% percentile bootstrap intervals over seed-level metric differences.

`scripts/run_unified_experiments.py` orchestrates dataset materialization, model/objective training, held-out evaluation, baselines, and paired aggregation. Example confirmatory command:

```bash
python -m scripts.run_unified_experiments \
  --models candidate_a dense_m sparse_m \
  --objectives B0 B2 \
  --seeds 17 23 31 47 59 61 73 83 97 101 \
  --steps 100 --batch-size 8 \
  --output-dir uagi-025-results
```

At least 10 pre-registered seeds are required for confirmatory comparisons. Bootstrap intervals over fewer seeds are exploratory and do not establish generalization. No full 10-seed confirmatory matrix has been run yet.

## 7. Matched controls and remaining measurement gaps

For paired comparisons, hold constant:
- materialized examples and order;
- objective arm, seed, optimizer family/hyperparameters;
- batch size, update count, and target/input byte exposure;
- evaluation examples and decoding limits.

The current runner matches update count and gold-example byte exposure. Training reports now include exact model-forward token/call counts, profiler-supported matmul FLOPs, elapsed time, and CUDA peak allocated memory. It does not yet enforce a measured FLOPs-matched budget; profiler estimates omit some operations and are not total FLOPs. Inference latency, end-to-end peak memory, and per-expert gradient norms still require dedicated measurements. Active parameter count is not a compute proxy; UAGI-024's dense/sparse systems benchmark remains the separate systems-comparison path.

## 8. CI validation status

Previously passed:
- adapter/exporter baseline CI: run `48247999372`;
- B0-B4 objective/benchmark CI: run `48254193511`;
- four-adapter end-to-end training, evaluator, and experiment-matrix smoke: run `48256027916`;
- obstacle-aware planning tests: run `48256181165`;
- abstention/false-attribution metric tests: run `48256427482`.

The latest sequential-action generator, dataset version bump, and backward-compatible count updates are being revalidated in the current branch runs. CI smoke tests validate the pipeline only; they are not scientific results.

## 9. Capability gates

Any future capability claim must demonstrate:
1. Free-generation performance above Always-Abstain, Majority, and Random-Legal.
2. Improvement on structural, action, and sequential OOD—not only IID or surface variants.
3. No unacceptable false-attribution increase as coverage rises.
4. Useful held-out calibration and selective risk-coverage.
5. Paired multi-seed improvement with uncertainty intervals.
6. Reproduction under parameter-matched and compute-matched accounting.
7. No split leakage or evaluation-time training-data reuse.

Failure or inconclusive results must remain visible. No model capability, sparse speedup, or AGI claim is made by this implementation.
