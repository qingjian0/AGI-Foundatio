# UAGI-028 — Exact Finite-State Bayesian Belief Filter

**Status:** first exact finite-state Bayesian filtering baseline implemented; CI validation pending.
**Parent:** UAGI-027 observation-only history interface.
**Research question:** when current observations alias multiple hidden states, can an agent maintain a calibrated posterior over latent states and update it from actions and new observations?

## 1. Main result

UAGI-028 adds `src/agi_ai/belief_state.py`:

- `FiniteBeliefFilter`: generic finite-state Bayesian filtering with categorical transition and emission tables.
- Predict-correct update:
  `b'(s') ∝ P(o'|s') Σ_s P(s'|s,a)b(s)`.
- Action-conditioned next-state and observation distributions.
- Expected information gain for candidate actions and deterministic tie-broken information-seeking action selection.
- Explicit prior reset, posterior snapshots, MAP state, entropy, and effective support size.
- Atomic update behavior: an impossible observation raises an error without mutating the current posterior.
- `build_gridworld_belief_filter`: constructs a finite oracle transition/emission model from a known `GridWorld`, with hidden moving-obstacle phase represented in the latent state.

The agent update API receives only action and observation. The helper deliberately uses the simulator specification to build the known-dynamics baseline.

## 2. Initial controlled benchmark

Script: `scripts/evaluate_belief_filter.py`.

Environment:
- 4×2 grid.
- Two-phase moving obstacle.
- Position-only observation (radius 0).
- Uniform prior over the two initial phases.
- Two RIGHT actions per episode.
- Both possible initial phases evaluated.

The two hypotheses produce the same first post-action position but different second post-action positions. The second observation therefore resolves the hidden phase.

Expected deterministic smoke metrics:
- Initial belief entropy: ln(2) ≈ 0.6931 nats.
- Final phase accuracy: 1.0 across two episodes.
- Mean posterior mass on true final phase: 1.0.
- Mean final belief entropy: 0.0 nats.

These are exact results in a hand-constructed two-phase toy world with known dynamics. They validate the filter implementation, not world-model learning, broad generalization, or AGI.

## 3. Assumptions and limitations

- Transition and observation likelihood tables are supplied and known.
- State space is finite and explicitly enumerated.
- The current grid-world helper is an oracle-model adapter, not a learned transition model.
- The filter currently conditions on action and observation; reward/done conditioning is not yet part of its update contract.
- Exact enumeration scales poorly with map size, object count, and latent-variable count.
- The model assumes the supplied transition/emission model is correct; model uncertainty and unknown parameters are not yet represented.
- No particle filter, variational belief model, neural recurrent state estimator, or learned world dynamics is included.

## 4. Required next experiments

1. **Noisy observation likelihoods:** compare exact posterior probabilities against empirical frequencies and measure Brier/log loss.
2. **Unknown dynamics:** learn transition parameters from interaction and separate parameter uncertainty from state uncertainty.
3. **Belief-aware action selection:** compare random, reactive, and expected-information-gain probes under equal interaction budgets.
4. **State-aliasing suite:** systematically generate observation-equivalent latent states with distinct action-conditioned futures.
5. **Active sensing:** compare expected-information-gain action selection with random and reactive controls under equal interaction budgets.
6. **Scaling curve:** increase map dimensions, obstacle phases, keys/doors, and hidden variables; record state count, memory, update latency, and exactness.
7. **Neural comparison:** compare finite Bayesian filter, history lookup, GRU, and a compact state-space model on identical observation streams.
8. **Multi-step predictive evaluation:** evaluate observation log loss and rollout calibration at horizons 1, 2, 4, 8, and 16.

## 5. Integration plan

- UAGI-019 supplies mechanism drift detection.
- UAGI-020 supplies compositional mechanism hypotheses and counterfactual transition structure.
- UAGI-025 supplies shared multi-task evaluation, paired seeds, and calibration metrics.
- UAGI-026 supplies the executable environment and oracle full-state baseline.
- UAGI-027 supplies the observation-only input boundary and topology-disjoint data.

The integration target is a layered agent with a posterior over latent state, a separately learned transition model, an uncertainty-aware action selector, and a verifier that compares predicted and observed outcomes. Keep state uncertainty, model uncertainty, and observation noise as distinct quantities.

## 6. Falsification criteria

The explicit-belief approach is not a useful improvement if:
- it fails to outperform reactive/history baselines on controlled state-aliasing cases;
- posterior confidence is systematically overconfident under misspecified dynamics;
- active information-seeking fails to improve identification under matched interaction budgets;
- exact inference becomes intractable at the smallest task scale where learned recurrent models remain effective.

A passing unit test or toy benchmark is implementation validation only. Promotion requires topology-held-out, multi-seed, noisy-observation and unknown-dynamics experiments.


## 7. 2026 literature review and architecture implications

A targeted literature review changes the next-step design in four ways.

### 7.1 Separate belief estimation from policy reasoning

The September 2026 preprint *Belief-State Engine: Augmenting LLMs for Principled Planning Under Partial Observability* proposes an external Bayesian inference module and a policy that consumes the normalized posterior rather than an ever-growing raw interaction trace. Its central architectural implication is testable in this repository: compare (a) policy with raw history, (b) policy with an explicit belief summary, and (c) policy with belief plus action-conditioned rollout. Do not assume the belief interface helps until the same task and interaction budget show improved decision consistency and return.

Reference: https://arxiv.org/abs/2609.10036

### 7.2 Expose present-state belief as well as future simulation

*Towards a Belief-Based World Model for LLM Agents* (August 2026) argues that sampling future trajectories is not a substitute for exposing uncertainty about the current state. It distinguishes pragmatic actions that advance the task from epistemic actions that gather information. This supports an interface with two separate outputs: current posterior over latent state and action-conditioned predictive futures. It also motivates tests where a sensing action is useful even though it does not directly advance the goal.

Reference: https://arxiv.org/abs/2609.00455

### 7.3 Avoid representing distinctions that the sensing process cannot resolve

Jiao, Ho, and Peng's 2026 *Observable Quotient World Models for Knowledge-State Abstraction under Partial Observability* formalizes state abstraction through action-conditioned observation laws. Its key design implication is that the agent should distinguish hidden states only when the admissible sensing-action family can distinguish them; otherwise the useful representation is a belief over observable equivalence classes. The paper also defines quotient information gain for active sensing.

This is a close research neighbor to UAGI-028. The present implementation maintains a posterior over enumerated simulator states and does not yet construct observable equivalence classes. The next increment should test quotient beliefs and verify that unobservable distinctions do not create false certainty or waste capacity.

Reference: https://doi.org/10.1016/j.knosys.2026.116768

### 7.4 Evaluate action consequences, not only plausible predictions

Zhou and Zhang's 2026 preprint *Learning Counterfactual World Models for Embodied Reasoning under Partial Observability* describes counterfactual collapse: a model can generate plausible futures while failing to distinguish interventions with different behavioral consequences. Its proposed direction combines recurrent belief state, action-conditioned latent dynamics, and contrastive counterfactual objectives.

For AGI-Foundatio, every learned world model should therefore face paired same-belief, different-action tests. Measure whether it predicts the correct divergence in outcomes, not just average observation reconstruction.

Reference: https://arxiv.org/abs/2609.05834

### 7.5 Closed-loop validation and uncertainty taxonomy

Kirchner, Purschke, and Knoll's 2026 survey organizes world models by state abstraction, temporal dynamics, uncertainty source/treatment, structural prior, observation modality, and decision coupling. It highlights compounding rollout error, planner exploitation, horizon management, and uncertainty calibration as core evaluation problems.

Reference: https://doi.org/10.1007/s44163-026-02122-1

## 8. Revised architecture decision

Keep three uncertainty sources separate:

1. **State uncertainty:** which latent state or observable-equivalence class is currently occupied?
2. **Model uncertainty:** which transition/observation mechanism is correct?
3. **Outcome stochasticity:** how variable are outcomes even when state and model are known?

UAGI-028 currently represents the first quantity under a known model. Its entropy must not be presented as total system uncertainty.

The next implementation sequence is revised:

- **UAGI-028A — Observable quotient belief:** construct action-conditioned observation-equivalence classes for small finite worlds; compare full-state posterior and quotient posterior; test unobservable-state invariance.
- **UAGI-029 — Unknown-dynamics belief:** add a posterior over transition mechanisms/parameters, initially with a finite categorical model family or Dirichlet transition counts. Report state entropy and model entropy separately.
- **UAGI-030 — Counterfactual dynamics:** for the same belief, compare candidate actions under shared latent-state samples; add paired intervention accuracy and counterfactual-collapse tests.
- **UAGI-031 — Epistemic/pragmatic control:** compare random, greedy reward, expected information gain, and task-value-of-information policies under matched interaction budgets.
- **UAGI-032 — Learned belief model:** compare exact finite filter, history lookup, GRU/RSSM-style recurrent latent model, and a compact state-space model on identical streams and splits.

Promotion requires multi-seed held-out environments, noisy observations, unknown dynamics, calibration, multi-step rollout, and closed-loop decision utility. Toy exact-inference tests remain implementation checks only.
