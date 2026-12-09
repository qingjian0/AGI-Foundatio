# UAGI-027 — Observation-Only Belief-State World Model

**Status:** research specification; implementation and empirical results pending.  
**Parent:** UAGI-026 executable world-model prototype.  
**Research question:** can an agent infer and update a useful belief over hidden world state from observation/action history alone, then use that belief for calibrated prediction and planning in unseen layouts?

## 1. Why this increment comes next

UAGI-026 provides a deterministic grid-world simulator, local observation windows, a tabular transition model, and a planner over learned transitions. Its current transition learner is trained from full simulator state labels and is scoped to a world specification. The observation API is partial, but observation-only learning and belief-state inference are not implemented.

Do not replace the UAGI-026 baseline. Extend it with an explicit observation-only interface and preserve the full-state simulator as an oracle available only to the evaluator.

## 2. Information boundary

The agent may receive only:
- the current local observation;
- its own previous action;
- scalar reward and terminal signal, if exposed by the environment contract;
- its own persistent internal state.

The agent must not receive:
- global map or obstacle coordinates;
- hidden world phase;
- full simulator state;
- transition labels or evaluator metadata;
- world-generation seed or held-out topology identifier.

The evaluator may use hidden state to score predictions, but must keep it outside the agent input path. Add tests that fail if hidden fields enter serialized model inputs.

## 3. Belief-state contract

Let the interaction history be:

`h_t = (o_0, a_0, o_1, a_1, \ldots, a_{t-1}, o_t)`

The agent maintains an internal belief representation:

`b_t = Update(b_{t-1}, a_{t-1}, o_t)`

The interface should expose:
- `reset(initial_observation)`;
- `update(previous_action, observation, reward, done)`;
- `predict(action)` returning a distribution or a documented point prediction plus uncertainty;
- `snapshot()` for deterministic replay and audit.

The belief representation may be a distribution over a finite set of latent states, a factored symbolic belief, or a learned recurrent state. Keep the interface architecture-neutral. Any trainable state encoder or predictor parameters must be counted in model parameter reports.

## 4. Required benchmark cases

1. **State aliasing:** construct pairs of hidden states with identical current local observations but different future dynamics. A memoryless policy should be unable to distinguish them; an agent using history should improve.
2. **Hidden phase:** moving obstacles create phase-dependent transitions that are not fully visible in one observation.
3. **Occluded objects:** keys, doors, or obstacles outside the local window must be inferred through later observations and interaction.
4. **Action-conditioned disambiguation:** choose actions whose resulting observations distinguish competing hidden-state hypotheses.
5. **Held-out topology:** evaluate on map layouts and obstacle arrangements absent from training.
6. **Rule/context shift:** preserve reusable transition knowledge while adapting to changed instance configuration or moving-obstacle schedules.

Generate train/dev/test/OOD worlds independently. Record generator version, seeds, topology hashes, task counts, and split hashes. Reject duplicate world specifications across partitions.

## 5. Matched baselines

- **B0 — Reactive:** current observation only; no persistent state.
- **B1 — History window:** fixed-length observation/action history.
- **B2 — Oracle-state:** full-state transition model; evaluator-only upper-bound reference.
- **B3 — Observation lookup:** tabular model keyed by observable history signatures.
- **B4 — Explicit belief:** finite-state Bayesian/filtering baseline where the world family makes it tractable.
- **B5 — Recurrent learned model:** learned recurrent belief and action-conditioned transition predictor.

Match interaction data, environment-query budgets, training compute, and trainable parameter budgets where applicable. Report oracle-state results separately; never count them as an observation-only agent result.

## 6. Metrics

Report separately:
- hidden-state localization accuracy where ground truth is identifiable;
- one-step observation prediction log loss and accuracy;
- multi-step rollout error at horizons 1, 2, 4, 8, and 16;
- uncertainty calibration, Brier score, and selective risk/coverage;
- action-effect and counterfactual prediction accuracy;
- planning success and realized-versus-predicted return gap;
- sample efficiency by environment interaction count;
- transfer to unseen map topology and context shifts;
- memory use, inference latency, and parameter count.

A model may be uncertain or abstain when multiple hidden states remain observationally equivalent. Do not penalize calibrated uncertainty as if it were a wrong point prediction.

## 7. Required tests

- Same observation, different hidden state: verify the benchmark exposes state aliasing.
- Same history and action sequence: verify deterministic replay where the environment is deterministic.
- Reset isolation: no belief leakage between episodes or batch members.
- Input audit: hidden state, map, phase, and seed never enter agent inputs.
- History sensitivity: selected cases require history to disambiguate.
- Calibration: confidence decreases on unseen or ambiguous transitions.
- OOD split integrity: no topology overlap between training and held-out partitions.
- Oracle separation: evaluator-only state labels cannot be accessed through the agent adapter.
- Reproducibility: fixed seeds reproduce datasets and aggregate metrics.

## 8. Promotion gates

Do not promote a model based only on one-step accuracy. A candidate must:
1. beat B0 on state-aliasing and hidden-phase tasks;
2. beat B1 or explain where the extra learned state provides no measurable value;
3. maintain calibrated uncertainty on ambiguous and OOD cases;
4. improve multi-step prediction or planning over the reactive baseline;
5. transfer to held-out topologies under matched interaction budgets;
6. pass leakage, reset-isolation, and deterministic-replay tests;
7. report multi-seed confidence intervals and per-seed records.

Use at least 20 seeds for final comparative claims. Smoke tests may use fewer seeds but must be labeled as smoke tests.

## 9. Implementation sequence

1. Add an agent-facing observation/action protocol without exposing `WorldState` or `WorldSpec`.
2. Add an evaluator-only transition recorder and hidden-state audit.
3. Add state-aliasing and hidden-phase world generators.
4. Implement B0, B1, and B3 first; add B4 where exact filtering is tractable.
5. Add B5 only after the observation-only data path and baseline suite are stable.
6. Add held-out topology evaluation and multi-step rollout scoring.
7. Integrate tests into CI and publish reproducible experiment manifests.

## 10. Scope boundary

UAGI-027 is a belief-state and partial-observability research increment. It is not a claim of general world understanding, causal discovery, multimodal perception, or AGI. Neural world models, object-centric representations, counterfactual planning, and continual mechanism reuse remain subsequent research increments.

## 11. Deliverables

- `src/agi_ai/belief_state.py` or an equivalent architecture-neutral module;
- an observation-only agent adapter with an auditable input schema;
- state-aliasing and hidden-phase benchmark generators;
- matched baseline implementations and evaluator;
- deterministic dataset manifests and per-seed experiment records;
- tests for information boundaries, belief updates, calibration, reset isolation, and OOD integrity;
- a research report with negative as well as positive results.
