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
