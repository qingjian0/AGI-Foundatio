# UAGI-025 — Unified cognitive evaluation protocol

**Status:** adapters, deterministic four-way dataset generation, unified B0-B4 training, and a held-out evaluator are implemented. CI passed for all four adapter training smoke paths and all objective-arm gradient tests. The evaluator is newly added and awaiting CI; multi-seed statistical aggregation remains pending.  
**Parent:** UAGI-024 matched dense/sparse systems comparison.  
**Research question:** under a controlled parameter and training budget, do dense and sparse recurrent models acquire transferable task competence rather than merely fitting synthetic prompt templates?

## 1. Existing assets and integration decision

Reuse rather than replace:

- `src/agi_ai/benchmark.py`: deterministic JSONL-compatible prompt/target task examples.
- `scripts/train_task_model.py`: byte-level teacher-forced target loss and free autoregressive generation.
- `scripts/run_task_experiments.py`: multi-seed orchestration and per-task aggregation.
- `docs/cognitive-benchmark-v0.md`: task definitions and documented limitations.
- UAGI-022 dense M-tier model and UAGI-023 sparse M-tier model.

UAGI-025 must not silently treat the current V0 suite as a broad AGI benchmark. Its current five families are narrow probes: delayed retrieval, Boolean composition, supplied-SCM intervention, obstacle-free grid paths, and selective unknown. The causal task tests intervention semantics with a supplied mechanism; it does not test causal discovery. The planning task does not test obstacles, partial observability, or dynamic worlds.

## 2. Unified model contract

Add one adapter boundary so the task harness does not branch on architecture internals:

```python
class CognitiveModelAdapter(Protocol):
    def reset(self, batch_size: int, device: torch.device) -> None: ...
    def forward_tokens(self, input_ids: Tensor) -> Tensor: ...
    def step(self, token_ids: Tensor) -> Tensor: ...
    def parameter_count(self) -> int: ...
    def active_parameter_count(self) -> int: ...
    def routing_metrics(self) -> Mapping[str, float]: ...
```

**Implemented in the current branch:** `src/agi_ai/cognitive_adapters.py` provides stateful adapters for Candidate A, Candidate B, Dense M, and Sparse M. It normalizes logits, preserves recurrent/episodic state across chunks, resets state between independent streams, and exposes total/active parameter counts plus sparse routing metrics. `tests/test_cognitive_adapters.py` checks chunked-vs-single-pass equivalence, reset isolation, parameter accounting, routing metrics, and batch reset behavior. CI is pending for the current head.

The adapter owns per-example state reset. No recurrent state or episodic memory may leak between independent examples. Within-example state must persist across prompt and generated completion bytes. Report runtime active parameters separately from total trainable parameters.

## 3. Data and leakage controls

Each example is an immutable record with:
- task family and generator version;
- split and deterministic example ID;
- prompt and target;
- generator metadata sufficient to audit the underlying mechanism;
- a stable content hash.

The dataset builder must write train/dev/test/OOD JSONL plus a manifest containing seed, generator version, counts, and SHA-256 hashes. Split assignment occurs before model training. The same materialized records and byte order are used for every model in a paired seed.

Required split families:
- IID held-out examples;
- surface OOD: paraphrase and serialization changes;
- parameter OOD: unseen values and ranges;
- structural OOD: new rule compositions, graph topologies, causal mechanisms;
- action OOD: unseen action sequences and obstacles;
- sequential OOD: longer horizons, distractors, and delayed dependencies.

**Implemented exporter and generators:** `scripts/materialize_cognitive_dataset.py` writes train/dev/test/ood JSONL plus a manifest containing generator version, seed, split/task counts, deterministic example IDs, and SHA-256 hashes. The benchmark now generates four partitions directly rather than relabeling samples. Retrieval and selective-unknown tasks use disjoint entity namespaces; composition OOD uses a held-out four-variable expression family; causal OOD uses XOR equations while training uses AND/OR; grid OOD uses a larger width range. Exact and whitespace/case-normalized duplicate prompts are rejected across the complete dataset. The `prompt` field is the only model input; split, ID, and metadata remain separate JSON fields. Tests cover deterministic generation, split disjointness, OOD rule shifts, hash integrity, and duplicate rejection. Do not place answer labels, split names, IDs, or hidden generator state in the prompt unless they are part of the task semantics.

## 4. Objective arms

Run separate, named objective arms; never mix results under one model label:

- B0: byte-level next-token baseline.
- B1: byte objective with task- and scenario-balanced sampling.
- B2: candidate-label sequence ranking using length-normalized target NLL.
- B3: ranking plus auxiliary byte generation.
- B4: B3 plus confidence calibration.

For ranking, score each legal candidate completion with the same model and prompt:

`s_k(x) = -NLL(y_k | x) / max(1, |y_k|)`

`p_k(x) = softmax(s_k(x) / T)`

`L_rank = -log p_gold(x)`

The primary result must include unconstrained free generation. Constrained candidate ranking is a separate diagnostic and cannot replace free-generation scores. Unknown/abstain must be an explicit legal target, not a hidden fallback.

## 5. Matched experimental controls

For every paired seed, match:
- exact training records and their order;
- total trainable parameter budget (M-tier: 1,296,000);
- optimizer family and hyperparameters;
- optimizer update count and batch construction;
- target-byte exposure and total input-byte exposure;
- model selection and hyperparameter-search budget;
- evaluation examples and decoding limits.

Report two complementary comparisons:
1. **Parameter-matched:** same total parameters and training exposure.
2. **Compute-matched:** same measured training FLOPs or a documented hardware-time budget.

Do not infer compute equivalence from active parameter count. Sparse dispatch overhead, routing, memory traffic, and kernel launches must be measured.

## 6. Seeds, metrics, and statistics

Confirmatory runs use at least 10 pre-registered seeds. Pilot runs may use fewer but must be labeled exploratory.

Report per seed and aggregate:
- free-generation exact match and macro scenario accuracy;
- constrained ranking accuracy as a separate metric;
- per-task and per-OOD-slice confusion matrices;
- false attribution rate;
- abstention accuracy, coverage, selective accuracy, and risk-coverage curve;
- NLL, Brier score, expected calibration error, and reliability bins;
- parameter count, active parameters/token, updates, input/target bytes, estimated FLOPs, wall time, inference latency, peak memory;
- sparse expert loads, dead-expert fraction, routing entropy, and per-expert gradient norms.

Provide paired per-seed differences and 95% confidence intervals. Report all seeds and failures. Never hide a failed task family behind an aggregate. For small sample sizes, use paired bootstrap over seeds or a justified paired t interval and state the method. Do not treat individual examples as independent seeds.

## 7. Mandatory baselines and gates

Baselines:
- Always-Abstain;
- majority label;
- random legal answer;
- A/B reference candidates;
- parameter-matched dense M and sparse M;
- task-valid symbolic oracle / solver where applicable.

A capability claim requires all of:
1. Free-generation performance above Always-Abstain and majority/random baselines.
2. Improvement on structural OOD, not only surface or IID splits.
3. No unacceptable false-attribution increase when coverage rises.
4. Calibrated uncertainty and meaningful selective risk-coverage.
5. Paired multi-seed improvement with uncertainty intervals.
6. Reproduction under both parameter-matched and compute-matched accounting.
7. No split leakage or evaluation-time training data reuse.

Failure on any gate is reported as a negative or inconclusive result, not reframed as progress.

## 8. Implementation sequence

1. **Done; CI passed:** adapter contract and tests for dense, sparse, Candidate A, and Candidate B state handling.
2. **Implemented; CI pending:** four-way dataset generation, deterministic JSONL export, manifest hashes, and duplicate/leakage tests. OOD task families have composition, causal-equation, and grid-size shifts.
3. **Implemented; CI pending:** unified B0-B4 trainer for all four adapters, task-shaped candidate ranking, optional scenario-balanced sampling, recurrent-state reset per independent example, and exact input/target byte accounting. B4 confidence loss is a training surrogate; held-out calibration evaluation is still required.
3. Extend the trainer to run objective arms with shared data order and byte accounting.
4. Add baselines and free-generation/ranking/calibration metrics.
5. Add paired multi-seed runner, confidence intervals, and machine-readable JSONL/CSV summaries.
6. Run tiny CI smoke tests only; CI smoke outputs are not scientific results.
7. Execute exploratory 3-seed pilot, inspect failures, then pre-register the 10+ seed confirmatory run.

## 9. Current known blockers

- The V0 generator has only one or very few structural OOD mechanisms per family.
- The new adapters are implemented, but the task trainer and experiment orchestrator do not yet use them.
- Current trainer samples examples with replacement, so exact byte exposure and task balance need explicit accounting.
- Current reports omit calibration, confidence, confusion matrices, baseline comparisons, and FLOPs.
- Current multi-seed runner defaults to five seeds and does not provide paired difference intervals.
- The current CI smoke run at one update per candidate is pipeline validation only; its zero OOD exact match is not a capability result.

**No model capability, sparse speedup, or AGI claim is made by this specification.**
