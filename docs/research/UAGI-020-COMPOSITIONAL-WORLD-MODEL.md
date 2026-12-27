# UAGI-020 — Compositional, Causal, Continual World Models

Use `--prefer-simple` for the MDL experiment. The default retains strict consensus. Both reject unseen triggers.

Status: deterministic simulator, MDL-biased version-space learner, and 20-seed experiment implemented. The original strict-consensus learner had zero coverage; the MDL persistence-prior revision now achieves 97.5% mean coverage and 97.5% unconditional exact match on the current synthetic finite-state task. Broader baselines and rule-family stress tests remain outstanding.

## Research conclusion

UAGI-019's finite Boolean version-space learner is a useful transparent baseline, but it does not scale into a general world model. UAGI-020 should study reusable transition mechanisms over structured state, action, object, and environment variables.

Three research findings motivate this specification:

1. **Active, counterfactual data acquisition.** OnlineWM (arXiv:2609.23753, 2026) argues that static offline data misses model-specific weak regions and that observational prediction losses can ignore action effects. It combines active simulator queries with counterfactual comparisons between different actions from identical states.
2. **Compositional reuse.** "Benchmarking World Models for Continual Learning on Compositional Tasks" (arXiv:2609.22055, 2026) separates learning new task content from reuse of prior mechanisms. Its benchmark recombines previously seen primitives and reports that modularity can improve the reuse/forgetting balance, while the problem remains unsolved.
3. **Differential retention.** "What Should World Models Forget?" (arXiv:2610.03713, 2026) distinguishes invariant knowledge from facts that become obsolete as the environment changes. It proposes measuring invariant retention jointly with revision latency rather than collapsing both into a conventional forgetting score.

## Design principles

### 1. Factorized state

Represent the environment as a typed structured state rather than a single opaque vector:

- entities: stable object identifiers and object types;
- attributes: position, status, capability, and configuration;
- relations: spatial, ownership, containment, and causal links;
- environment context: global rules and local conditions;
- time: step index and event order.

The first executable benchmark should use small discrete variables. Continuous state and perceptual encoders are later extensions.

### 2. Reusable transition mechanisms

Model state changes as a composition of local mechanisms:

`s[t+1] = F(s[t], a[t], c[t], e[t])`

where `c` is context and `e` is exogenous change/noise.

Each mechanism should declare:
- required input variables;
- affected output variables;
- action dependence;
- context conditions;
- confidence and evidence count;
- invariance timescale class.

A modular predictor should be compared against a monolithic predictor with matched parameter/data budgets.

### 3. Counterfactual action grounding

For the same initial state, query at least two alternative actions:

`delta(a_i,a_j | s) = F(s,a_i) - F(s,a_j)`

The evaluator checks whether the model predicts the *difference* caused by the action, not merely the most common next state. Include no-op and randomized-action controls to expose spurious action-agnostic predictions.

### 4. Active experiment selection

At each step, select a state/action query using expected reduction in predictive uncertainty, weighted by relevance to downstream planning. Also retain a random-query baseline and a fixed offline dataset baseline.

Do not use model confidence alone as a proxy for information gain. Evaluate actual reduction in held-out prediction error after the query.

### 5. Stratified knowledge retention

Tag learned knowledge by expected invariance timescale:

| Stratum | Examples | Update policy |
|---|---|---|
| Invariants | object permanence, geometric consistency, stable action-effect constraints | protect; regression-test after every update |
| Environment regularities | map layout, typical agent behavior | revise after accumulated evidence |
| Instance configuration | object location, door state | revise promptly on contradiction |
| Transient state | current velocity, temporary visibility | expire rapidly |

This is a benchmark label and update policy, not a claim that all real-world invariants are known in advance. The experiment must include explicit tests for false invariant assumptions.

## Benchmark curriculum

1. **Primitive identification:** learn individual mechanisms from sparse interaction.
2. **Compositional transfer:** combine previously learned mechanisms in unseen arrangements.
3. **Action counterfactuals:** predict different outcomes from the same starting state under different actions.
4. **Context shift:** preserve reusable mechanisms while adapting environment-specific parameters.
5. **Rule drift:** revise stale regularities without erasing invariant knowledge.
6. **Partial observation:** infer hidden state from observation histories and action outcomes.
7. **Long-horizon planning:** use learned dynamics in receding-horizon planning; compare predicted and realized returns.

## Required baselines

- B0: no-learning / frozen initial model.
- B1: transition lookup table.
- B2: online monolithic predictor.
- B3: modular predictor with reusable mechanisms.
- B4: modular predictor + active query selection.
- B5: B4 + counterfactual action objective.
- B6: B5 + stratified retention.

All comparisons must match interaction budgets, trainable parameter budgets where applicable, random seeds, and task order.

## Metrics

Report each metric separately, not as a single AGI score:

- one-step and multi-step held-out prediction error;
- action sensitivity / counterfactual accuracy;
- query efficiency (error reduction per environment query);
- compositional forward transfer;
- backward transfer;
- invariant retention after updates;
- revision latency for obsolete regularities;
- false drift and false invariant-alarm rates;
- planning success and realized-vs-predicted return gap;
- uncertainty calibration and abstention quality.

Use at least 20 seeds for final comparisons. Publish per-seed raw records and confidence intervals. Separate simulator-generated results from external model inference and physical deployment.

## Promotion gates

A learned world model advances only if it:
1. beats lookup and monolithic baselines on held-out compositions;
2. improves action counterfactual accuracy over an action-agnostic predictor;
3. adapts to environment changes faster than a frozen model;
4. preserves explicitly tested invariants better than an unconstrained update baseline;
5. improves downstream planning under equal interaction budgets;
6. reproduces across seeds and task-order permutations.

## Scope boundary

Passing this benchmark demonstrates specific system-identification, transfer, adaptation, and planning capabilities in the tested environments. It does not by itself establish AGI, open-world understanding, or real-world robotics competence.


## Executable implementation update

The implementation now includes:

- `src/agi_ai/compositional_world.py`: immutable Boolean world state, reusable local mechanisms, simultaneous effect application, separate agent actions and exogenous events, and explicit conflict detection.
- `src/agi_ai/compositional_learner.py`: a finite version-space learner over conjunctive Boolean preconditions. It receives only observed before/trigger/after triples, keeps trigger-specific hypotheses, and abstains unless all surviving hypotheses agree on every state variable.
- `tests/test_compositional_world.py` and `tests/test_compositional_learner.py`: transition, counterfactual, event separation, trigger separation, schema validation, and conservative prediction tests.

The learner's hypothesis space grows exponentially with the number of Boolean state variables (approximately (3^{n-1}) precondition patterns per output, times two effects, plus an explicit no-op hypothesis). Prediction now applies a minimum-description-length preference: persistence has zero complexity, while a learned mechanism costs one unit plus its precondition literals. Equally preferred hypotheses must still agree or the learner abstains. This inductive bias must be tested against false-persistence and hidden-rule controls; it is not a scalable general-purpose model.

Initial strict-consensus experiment (seeds 17–36, 24 train / 8 held-out states per seed) had mean coverage 0.0 and unconditional exact match 0.0, against a no-change baseline of 0.88125. After adding an explicit persistence hypothesis and minimum-description-length preference, the same 20-seed CI experiment completed with mean coverage 0.975, unconditional exact match 0.975, and no-change baseline accuracy 0.88125. Abstentions count as incorrect in unconditional exact match. This is evidence of held-out generalization within this finite synthetic rule family, not evidence of broad world-model competence. Next required checks: exact-state lookup with a no-change fallback, matched monolithic baseline, false-persistence controls, multiple rule families, counterfactual action tests, and environment drift. The report was emitted in CI logs and archived as artifact `uagi-020-compositional-20-seed`.
