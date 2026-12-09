# UAGI-028 — Modular Causal World Model and Compositional Continual Learning

**Status:** research specification; implementation and empirical results pending.  
**Parent:** UAGI-027 observation-only belief-state research.  
**Decision:** retain the existing repository and staged research branches. Do not replace the project with a larger monolithic language model. Test a modular, action-conditioned, uncertainty-aware world-model architecture against matched monolithic and non-learning baselines.

## 1. Core research question

Can an agent infer latent state from partial observation, discover reusable action-conditioned mechanisms, compose those mechanisms for unseen tasks, and retain earlier mechanisms while adapting to new contexts?

The target is not merely next-observation accuracy. The target is **decision-relevant, compositional, continual predictive competence**.

## 2. Evidence motivating this direction

Recent work provides four relevant constraints:

1. The 2026 compositional continual world-model benchmark separates primitive-task acquisition from later recombination and measures forward transfer and forgetting. Its reported modular dynamics model improves the reuse/forgetting balance, but does not eliminate the problem.
2. The 2026 Physical AI world-model survey treats partial observability, uncertainty calibration, multi-step error accumulation, model exploitation, and closed-loop decision utility as coupled design issues.
3. ICLR 2025 work on language agents and causal world models reports benefits from combining causal representations with language interfaces, particularly on longer-horizon planning.
4. Continual-learning literature identifies stability/plasticity, replay, parameter isolation, modularity, and transfer as distinct axes; no single method is universally dominant.

These results motivate a hypothesis, not a claim that modularity or causal representations alone produce AGI.

## 3. Proposed architecture hypothesis

Separate the system into explicit interfaces:

- **Observation encoder:** maps raw or structured observations to evidence features.
- **Belief updater:** maintains a distribution or calibrated approximation over latent state and context.
- **Mechanism library:** stores reusable transition components with explicit preconditions, effects, uncertainty, and provenance.
- **Causal transition model:** predicts state changes conditioned on candidate actions and active mechanisms.
- **Composition/router:** selects and composes mechanisms for a new task, while allowing an unknown-mechanism fallback.
- **Task adapter:** represents task-specific goals, reward, constraints, and observation conventions without rewriting shared dynamics.
- **Planner:** evaluates candidate action sequences using short model rollouts, uncertainty penalties, and replanning.
- **Experiment controller:** selects interventions that distinguish competing hypotheses and updates the model from outcomes.
- **Continual consolidation:** decides whether new evidence updates an existing mechanism, creates a new module, or remains task-specific.

The language model, if used, is an interface for instructions, abstraction proposals, and explanations. It is not treated as the source of ground-truth dynamics.

## 4. Formal interface

Let the agent history be:

h_t = (o_0, a_0, r_0, ..., o_t)

Maintain an internal belief:

b_t = q(z_t, c_t, m_t | h_t)

where:
- z_t: latent environment state;
- c_t: context or regime (e.g. hidden phase, friction, rule variant);
- m_t: active mechanism hypotheses.

For candidate action a_t, predict:

p(o_{t+1}, r_{t+1}, d_{t+1} | b_t, a_t, M)

where M is the selected mechanism composition.

The agent must report predictive uncertainty and distinguish:
- aleatoric uncertainty: multiple outcomes under the same known context;
- epistemic uncertainty: insufficient evidence or unknown mechanism;
- context uncertainty: uncertainty about which dynamics regime is active.

The benchmark evaluator may access simulator state. Agent-facing code must not.

## 5. Falsifiable hypotheses

- **H1 — Belief sufficiency:** history-conditioned belief improves prediction and decisions over a reactive observation-only baseline on state-aliasing tasks.
- **H2 — Causal intervention:** action-conditioned mechanism models predict unseen interventions better than passive sequence memorization.
- **H3 — Compositional transfer:** a mechanism library solves held-out combinations of previously learned primitives with fewer interactions than training from scratch.
- **H4 — Continual retention:** modular updates reduce forgetting on old tasks while preserving adaptation speed on new tasks.
- **H5 — Uncertainty utility:** calibrated uncertainty improves closed-loop decisions under OOD shifts compared with equally accurate but overconfident models.
- **H6 — Active experiment value:** selecting actions for information gain reduces samples needed to identify hidden mechanisms.

Each hypothesis must have an explicit null result and ablation.

## 6. Benchmark curriculum

Build a controlled progression:

1. **POMDP state aliasing:** identical observations, distinct latent states and futures.
2. **Hidden dynamics context:** identical geometry, different transition rules or phases.
3. **Causal intervention:** actions selectively change one latent mechanism or variable.
4. **Primitive mechanism curriculum:** learn isolated mechanics such as push, block, unlock, rotate, switch, or moving obstacle.
5. **Compositional generalization:** test unseen combinations of learned primitives.
6. **Continual sequence:** introduce new mechanisms and contexts incrementally, then retest all prior tasks.
7. **Distribution shift:** change object identity, layout, observation noise, dynamics parameters, and task goals independently.
8. **Long-horizon closed loop:** let the agent act, observe, update beliefs, replan, and recover from prediction errors.

Keep train/dev/test/OOD splits disjoint by generated mechanism compositions and environment seeds. Publish generator versions and hashes.

## 7. Required matched baselines

- B0: reactive observation-only policy.
- B1: fixed observation/action history window.
- B3: observation-history lookup baseline from UAGI-027.
- B4: exact Bayesian/filtering baseline on tractable finite worlds.
- B5: recurrent neural predictive model without explicit mechanism modules.
- B6: monolithic causal transition model.
- B7: modular mechanism library with learned routing/composition.
- B8: oracle latent-state model, evaluator-only upper bound.

Match interaction budgets, training data, parameter counts where meaningful, compute budgets, and planning budget. Report unmatched capacity separately.

## 8. Metrics and promotion gates

Report:
- one-step and multi-step observation/state/reward prediction;
- proper probabilistic scores (NLL/Brier) and calibration;
- hidden-state/context inference where identifiable;
- intervention and counterfactual prediction accuracy;
- success rate, return, regret, recovery, and constraint violations in closed loop;
- sample efficiency and active experiment count;
- forward transfer, backward transfer, and per-task forgetting;
- held-out composition success;
- parameter count, memory, latency, and compute.

Promotion requires:
1. improvement over B0/B1 on state aliasing;
2. improvement over B5/B6 on held-out mechanism compositions under matched budgets;
3. measurable reduction in forgetting without collapsing new-task adaptation;
4. calibrated uncertainty under OOD contexts;
5. closed-loop benefit, not merely offline prediction gain;
6. reproducible multi-seed results and ablations.

Smoke tests are not evidence of generalization. Final comparative claims require at least 20 seeds where computationally feasible; otherwise report the exact seed count and uncertainty intervals without overstating significance.

## 9. Architecture decisions to test, not assume

- Shared backbone vs frozen reusable backbone plus task-specific heads.
- Monolithic dynamics vs mixture-of-experts or explicit mechanism modules.
- Hard routing vs soft routing vs uncertainty-aware routing.
- Replay vs parameter isolation vs modular expansion vs hybrids.
- Symbolic mechanism slots vs latent object-centric modules.
- Bayesian filtering vs learned recurrent belief.
- Short-horizon replanning vs longer imagined rollouts with uncertainty control.
- Language-model proposal generation vs learned causal discovery vs hybrid.

Use ablations to identify which component causes each gain. Do not add components solely because they sound cognitively plausible.

## 10. Implementation order

1. Complete UAGI-027 observation-only boundary and baseline tests.
2. Add a deterministic mechanism benchmark with 3–5 primitives and held-out combinations.
3. Add evaluator-only intervention recorder and causal ground-truth labels.
4. Implement B5 recurrent and B6 monolithic causal baselines.
5. Implement B7 modular mechanism library and routing.
6. Add continual task curriculum and forgetting/transfer evaluation.
7. Add uncertainty-aware active experiment selection.
8. Integrate a language interface only after structured action/mechanism interfaces are stable.

## 11. Stop/rethink criteria

Rethink the modular hypothesis if:
- modularity fails to improve held-out composition under matched capacity;
- routing overhead exceeds transfer benefits;
- modules fragment shared mechanisms or increase forgetting;
- the model cannot distinguish correlation from intervention effects;
- uncertainty estimates fail to predict closed-loop failures;
- gains disappear under seed, split, or compute controls.

A negative result is a valid research result and should redirect the architecture.

## 12. Scope boundary

UAGI-028 is a testable architecture and benchmark proposal. It does not establish general intelligence, autonomous scientific discovery, or AGI. The project advances only when measured capabilities transfer across tasks, mechanisms, contexts, and interaction histories.
