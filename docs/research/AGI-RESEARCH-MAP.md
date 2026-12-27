# Unified general-AGI research map

> 来自 [PR #5](https://github.com/qingjian0/AGI-Foundatio/pull/5) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

**Purpose:** consolidate the research strands developed for AGI-Foundatio into one falsifiable program.  
**Scope:** general-purpose intelligence research. The 129,600-parameter Foundation track is a constrained experimental baseline, not a universal parameter ceiling or a definition of AGI.  
**Evidence rule:** distinguish analytical derivation, implemented code, automated tests, executed experiments, trained checkpoints, and independently replicated capability.

## 1. Research objective and system boundary

The long-term objective is a native, general-purpose intelligent system that can acquire and revise knowledge from experience; construct useful internal representations and world models; reason logically and causally; plan and act; use and ground language; maintain and consolidate memory; transfer across tasks and domains; recognize uncertainty; and improve itself through controlled experiments.

The engineering direction is local-first execution. Previously stated performance aspirations include a strong contemporary-model intelligence benchmark, first-token latency around or below 2 seconds, and sustained single-request generation around or above 200 tokens/s. These are target requirements only: they require named hardware, workloads, measurement methodology, and quality parity tests before they can be treated as achieved.

No single architecture, parameter count, benchmark, language score, unit test, or self-reported capability establishes AGI.

## 2. Core capability map

The system must eventually demonstrate an integrated cognitive cycle. The following capabilities are operational research obligations, not a claim that each should be a separate neural module.

| Capability | Operational definition | Falsifiable evidence |
|---|---|---|
| Perception and input grounding | Convert text and other observations into task-relevant state | Robustness to noise, paraphrase, modality shifts, and misleading inputs |
| Representation and abstraction | Build reusable entities, attributes, relations, concepts, and latent state | Probes, invariance, compositional transfer, and representation intervention |
| Composition | Combine known elements in unseen, non-adjacent and hierarchical arrangements | Held-out compositions and rule families |
| Logic and constraints | Maintain consistency, infer implications, solve constraints, and represent unknowns | Deduction, contradiction, satisfiability, and abstention tests |
| World modeling | Predict state transitions and consequences of actions | Multi-step prediction and held-out dynamics |
| Causal reasoning | Distinguish correlation, intervention, counterfactual, and mechanism | Hidden-variable SCMs, interventions, counterfactuals, and mechanism shifts |
| Active learning and exploration | Select observations or actions that reduce decision-relevant uncertainty | Matched-budget active-vs-passive experiments |
| Memory | Encode, retrieve, update, consolidate, and forget information appropriately | Delay, interference, capacity, retrieval precision, and continual-learning curves |
| Planning and agency | Select action sequences under goals, constraints, and partial observability | Obstacle-rich unseen environments, long horizons, and reactive baselines |
| Language | Understand and generate compositional, grounded language | Held-out syntax/semantics, instruction following, and grounded generation |
| Metacognition | Estimate uncertainty, detect failure, and abstain or seek evidence | Calibration, selective risk, and false-confidence rate |
| Continual learning | Acquire new tasks without unacceptable forgetting or drift | Sequential task learning, retention, adaptation speed, and rollback |
| Self-improvement | Propose, test, accept, or reject changes using reliable evidence | Controlled modification, ablations, held-out validation, and anti-metric-gaming checks |
| Integration | Coordinate the capabilities in long-horizon tasks | End-to-end tasks with component ablations and external replication |

A capability name in a design document is not evidence that the capability exists. Each claim needs an executable test with a defined failure condition.

## 3. Research line A — constrained Foundation model candidates

The repository currently specifies two alternative byte-level recurrent candidates, each with exactly 129,600 unique trainable scalar parameters.

- **Candidate A:** 360-dimensional state, tied 256×360 byte embedding/output tensor, and rank-52 recurrent update.
- **Candidate B:** 240-dimensional state, tied 256×240 byte embedding/output tensor, full-rank 240×240 recurrence, and learned query/key projections for content-addressed episodic state memory.

These are competing hypotheses. Neither is a selected or validated AGI architecture. The original isolated 360×360 matrix proposal was rejected as incomplete because it omitted explicit input/output and memory accounting.

The 129,600 count applies only to this Foundation baseline. Extended and General research may change capacity or operators when evidence identifies a bottleneck; every comparison must report parameters, FLOPs, runtime state, optimizer state, and compute separately.

**Required falsification:** compare against parameter-matched MLP, GRU/recurrent, low-rank, structured-composition, and task-valid symbolic/algorithmic baselines. Match data, training tokens, compute, optimizer-search budget, and seeds. Include ablations of memory, recurrence, objectives, and input/output paths. Reject both candidates if improvements do not survive held-out tasks and matched baselines.

Primary specifications:
- [Foundation parameter contract](../foundation-129600.md)
- [Candidate A](../foundation-candidate-a.md)
- [Candidate B](../foundation-candidate-b.md)

## 4. Research line B — cognitive benchmark and training path

Benchmark V0 defines deterministic UTF-8 prompt/completion tasks:

1. delayed key/value retrieval after distractors;
2. held-out Boolean composition;
3. explicit structural-causal-model intervention;
4. grid shortest-path planning;
5. selective unknown answers for missing facts.

The first version is deliberately narrow. Its causal task supplies the structural equation and exogenous variable, so it tests intervention semantics, not causal discovery. Its grid task has no obstacles. Its retrieval task is not unbounded memory. Its Boolean holdout is too small to establish general compositionality.

The repository has a task-conditioned supervised trainer and greedy exact-match evaluator. A benchmark scaffold or smoke-training run is not a capability result.

**Required V1 expansion:** hidden-variable causal inference, observational/interventional separation, counterfactuals, obstacle-rich and partially observed planning, multi-hop and hierarchical rule induction, interference-heavy memory, temporal prediction, mechanism changes, and held-out task-family generation. Use simple oracle/symbolic baselines where applicable.

Primary specification: [Cognitive benchmark V0](../cognitive-benchmark-v0.md).

## 5. Research line C — optimization, memory, and recurrent dynamics

The follow-up experiment branch investigates training diagnostics and recurrent-gain sensitivity while preserving the 129,600 trainable-scalar budget. Recurrent gain is a fixed runtime hyperparameter, not an extra trainable parameter.

Reported findings in PR #3:
- A five-seed V0 pilot on an earlier experiment head produced 0 train and 0 OOD exact-match for every task and both candidates. This is a negative result for that training/model setup, not proof of intrinsic impossibility.
- Both candidates passed a one-byte prompt/one-byte target optimization sanity task.
- Eight-example delayed retrieval still failed, with outputs collapsing to repeated bytes.
- In a one-example, 500-step long-context gain sweep, Candidate B reached 1.0 train exact-match at gains 0.05, 0.1, and 0.2, but 0.0 at gain 1.0. Candidate A reached 1.0 at gain 0.05; gains 0.1 and 0.2 were near-misses; gain 1.0 failed.
- All one-example OOD scores remained 0.0.
- Hidden-state inspection showed substantial tanh saturation, especially in B.

Interpretation: recurrent gain is a plausible optimization/saturation variable worth isolating. Single-example overfitting is not generalization, and no A/B winner is established. The multi-example gain, memory-window, compact-retrieval, and single-fact sweeps in the open experiment workflow must be treated as pending until their exact-SHA artifacts are inspected.

PR and implementation history: [PR #1 — benchmark scaffold](https://github.com/qingjian0/AGI-Foundatio/pull/1), [PR #3 — matched-seed and diagnostic experiments](https://github.com/qingjian0/AGI-Foundatio/pull/3).

## 6. Research line D — causal identifiability and active experiments

UAGI-001/002 isolates whether an agent can distinguish hidden mechanisms, detect insufficient evidence, choose discriminating experiments, and avoid confident conclusions when its candidate model family is incomplete.

Toy causal variables:
- (U): issued command;
- (A): whether execution actually occurs;
- (Y): whether the environment produces the desired outcome;
- (Z): noisy telemetry about execution.

Two hypotheses can have the same (P(Y=1)=pq=0.6): execution failure (H_E:(p=0.6,q=1)) and environment-response failure (H_W:(p=1,q=0.6)). Outcome-only observations cannot distinguish them, even with arbitrarily many samples. Calibrated telemetry with distinct true-positive and false-positive rates can make the joint observations informative under the stated conditional-independence assumptions.

Key research conclusions:
- More observations of a structurally uninformative variable do not solve non-identifiability.
- Unknown telemetry error rates cannot silently be treated as calibrated.
- An intervention is valid only if the intervention channel is independently verified and does not invalidate transport assumptions.
- Bayesian posterior thresholds are decision rules, not unconditional frequentist guarantees.
- Expected information gain is conditional on the candidate hypothesis family; model misspecification can produce confident wrong answers.
- An unknown-family comparator can flag predictive mismatch, but does not discover the true causal mechanism.
- A capable agent needs an inconclusive/abstain path and an evidence-source audit.

Active experiment selection should compare passive sampling, random actions, heuristic actions, expected-information-gain actions, and cost/risk-constrained policies under matched interaction and compute budgets. Later experiments must include telemetry drift, correlated measurement errors, simultaneous faults, hidden confounders, invalid interventions, and held-out mechanisms.

Implementation and detailed specification are in [PR #4 — UAGI identifiability and active experiments](https://github.com/qingjian0/AGI-Foundatio/pull/4). At the time this map was written, PR #4 was open; its simulation had not been runtime-tested in the available GitHub-only editing session. Historical Monte Carlo numbers in that draft must be re-run from the committed script before being promoted to verified results.

## 7. Research line E — general learning, memory, planning, language, and self-improvement

The integrated research program must test the following coupled loops rather than treating a list of isolated modules as sufficient:

1. **Observe → represent → predict:** infer latent state and uncertainty from partial observations.
2. **Predict → intervene → compare:** select actions, observe consequences, and revise causal/world models.
3. **Retrieve → compose → reason:** use memory to support novel multi-hop and non-adjacent composition.
4. **Goal → plan → act → evaluate:** maintain goals, constraints, and long-horizon plans under changing environments.
5. **Learn → consolidate → transfer:** improve from experience while retaining prior capabilities.
6. **Hypothesize → experiment → falsify → revise:** autonomously generate testable explanations and update mechanisms.
7. **Monitor → abstain → recover:** detect uncertainty, unreliable tools, distribution shift, and model failure.
8. **Modify → validate → rollback:** make self-improvements only when held-out tests and safety invariants support them.

Each loop needs a task generator, baseline, controlled intervention, ablation, metrics, and held-out evaluation. Avoid using the same generator both to train and certify a capability.

## 8. Evaluation and evidence protocol

Every experiment record should include:
- stable experiment ID, hypothesis, preregistered success/failure conditions;
- source commit SHA, code version, dependency lock, hardware, and runtime;
- dataset/generator version, split hashes, provenance, and contamination controls;
- seeds, training examples/tokens, steps, optimizer settings, compute budget, and checkpoint hash;
- per-task and per-seed metrics, uncertainty intervals, calibration, and failure examples;
- parameter count, FLOPs estimate, peak memory, latency, throughput, and energy where measurable;
- baseline, ablation, matched-budget details, and deviations from protocol.

Minimum evaluation principles:
- held-out compositions, entities, domains, environments, and mechanism families;
- interventions and counterfactuals, not only observational correlations;
- multiple independent seeds for capability comparisons;
- confidence intervals and per-seed results, not only aggregate averages;
- calibration and selective risk, including false-confident decisions;
- adversarial, noisy, partial-observation, and distribution-shift conditions;
- external replication before broad capability claims.

A passing unit test validates an implementation property. A CI pass validates a code revision. Neither establishes learning or intelligence.

## 9. Evidence ledger and repository state (2026-12-08)

| Work | Repository state | What can be claimed |
|---|---|---|
| Benchmark generators and task-training scaffold | PR #1 merged | Code and protocol are in main; not AGI evidence |
| 129,600 parameter registry and version contract | PR #2 merged | Exact accounting contract and alternative candidates documented; not trained capability |
| Matched-seed and recurrent diagnostics | PR #3 open | Experiment code/workflow and reported results exist on branch; inspect exact artifacts before treating runs as reproducible evidence |
| Causal identifiability and active experiment research | PR #4 open | Research specification and standard-library simulation exist on branch; runtime validation was not yet confirmed |
| Unified research map | This document | Consolidates the research program and evidence boundaries |

Current PRs:
- [PR #1](https://github.com/qingjian0/AGI-Foundatio/pull/1)
- [PR #2](https://github.com/qingjian0/AGI-Foundatio/pull/2)
- [PR #3](https://github.com/qingjian0/AGI-Foundatio/pull/3)
- [PR #4](https://github.com/qingjian0/AGI-Foundatio/pull/4)

## 10. Priority sequence

1. **Reproducibility first:** run PR #4 simulation self-checks and small/full deterministic trials; verify PR #3 workflow artifacts against exact commit SHAs.
2. **Repair experimental comparability:** make the data-generating process, seeds, training budgets, and evaluation splits explicit and shared across candidates and baselines.
3. **Diagnose learning failure:** separate optimization failure, representation failure, generation/decoding failure, and task difficulty; do not respond to every failure by changing architecture.
4. **Strengthen memory tests:** multi-example retrieval, distractor/interference sweeps, memory ablations, capacity curves, and held-out key/value combinations.
5. **Implement causal discovery and active experiments:** unknown telemetry calibration, intervention validity, active policy baselines, drift, multi-fault, and open-world mechanism revision.
6. **Expand V1 benchmark:** hidden variables, counterfactuals, obstacles, partial observability, long-horizon planning, rule induction, and mechanism shifts.
7. **Test transfer and continual learning:** sequential task acquisition, retention, domain transfer, and controlled online adaptation.
8. **Integrate capabilities:** long-horizon tasks that require memory, causal models, planning, language, uncertainty, and self-correction together.
9. **Evaluate local performance:** measure quality/latency/throughput on named local hardware only after capability protocols are stable.

## 11. Explicit non-claims

This repository does not yet demonstrate AGI. It does not establish that:
- either 129,600-parameter candidate is generally intelligent;
- recurrence, associative memory, Bayesian inference, or information gain alone is sufficient for AGI;
- a synthetic benchmark score transfers to real-world generality;
- one-example overfitting implies retrieval or compositional generalization;
- an anomaly bucket discovers unknown causal mechanisms;
- more observations solve structural non-identifiability;
- local latency or throughput targets have been achieved.

The central research question remains empirical: can an integrated system acquire reusable models, reason and act across genuinely novel task families, learn from its own interventions, detect its own limits, and improve under independent falsification?
