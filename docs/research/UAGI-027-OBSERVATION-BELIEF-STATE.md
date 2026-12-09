# UAGI-027 — Observation-Only Belief-State World Model

**Status:** observation-history interface, finite-history predictive baseline, topology-disjoint dataset generator, and reactive/history lookup evaluator implemented. GitHub Actions run 48266871358 passed the full test, legacy smoke, UAGI-025 smoke, UAGI-027 dataset/evaluator smoke, and lint workflow. No posterior belief filter or neural recurrent model is implemented.
**Parent:** UAGI-026 executable world-model prototype.
**Research question:** can an agent infer and update a useful predictive state over hidden world conditions from observation/action history alone, then use it for calibrated prediction and planning in unseen layouts?

## 1. Why this increment comes next

UAGI-026 provides a deterministic grid-world simulator, local observation windows, a tabular transition model, and a planner over learned transitions. Its current transition learner is trained from full simulator state labels and is scoped to a world specification. The observation API is partial, but observation-only learning and belief-state inference are not implemented there.

UAGI-027 adds a separate agent-facing interface. The full-state UAGI-026 model remains an evaluator-side oracle baseline and must not be used as an agent input.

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

## 3. Implemented observation interface

Source: src/agi_ai/observation_model.py

Implemented:
- AgentEvent: one agent-visible observation/action/reward/done record;
- ObservationHistory: bounded history with explicit episode reset;
- ObservationLookupModel: memoryless (observation, action) lookup baseline;
- HistoryLookupModel: finite-history/action lookup baseline;
- ObservationBeliefTracker: architecture-neutral reset/update/predict/snapshot interface, defaulting to finite-history prediction.

The history-conditioned model can distinguish two episodes that end in the same current observation but have different preceding observation/action histories. The UAGI-027 tests also construct a hidden-moving-obstacle phase case where identical current observations lead to different next states.

**Terminology boundary:** the current default tracker stores a finite predictive history and performs empirical lookup. It is not a normalized Bayesian posterior, does not infer a distribution over hidden simulator states, and does not generalize to unseen histories. It is a baseline that makes history use testable.

## 4. Required benchmark cases

1. State aliasing: construct pairs of hidden states with identical current local observations but different future dynamics. A memoryless policy should be unable to distinguish them; an agent using history should improve.
2. Hidden phase: moving obstacles create phase-dependent transitions that are not fully visible in one observation.
3. Occluded objects: keys, doors, or obstacles outside the local window must be inferred through later observations and interaction.
4. Action-conditioned disambiguation: choose actions whose resulting observations distinguish competing hidden-state hypotheses.
5. Held-out topology: evaluate on map layouts and obstacle arrangements absent from training.
6. Rule/context shift: preserve reusable transition knowledge while adapting to changed instance configuration or moving-obstacle schedules.

Generate train/dev/test/OOD worlds independently. Record generator version, seeds, topology hashes, task counts, and split hashes. Reject duplicate world specifications across partitions.

## 5. Matched baselines

- B0 — Reactive: current observation only; no persistent state.
- B1 — History window: fixed-length observation/action history.
- B2 — Oracle-state: full-state transition model; evaluator-only upper-bound reference.
- B3 — Observation lookup: tabular model keyed by current observation and action.
- B4 — Explicit belief: finite-state Bayesian/filtering baseline where the world family makes it tractable.
- B5 — Recurrent learned model: learned recurrent belief and action-conditioned transition predictor.

The implemented HistoryLookupModel is a finite-history lookup baseline within B1, not B4. Match interaction data, environment-query budgets, training compute, and trainable parameter budgets where applicable. Report oracle-state results separately; never count them as an observation-only agent result.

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

## 7. Observation dataset and current implementation tests

Dataset generator: scripts/materialize_observation_dataset.py. It writes train/dev/test/OOD agent-input JSONL files and separate evaluator-label JSONL files. Train/dev/test use 6x6 maps with 3 static obstacles. OOD is split into independent size shift (8x8, 5 obstacles, approximately matched density), density shift (6x6, 9 obstacles), and combined shift (8x8, 16 obstacles, matched high density). It records topology hashes and file SHA-256 values and rejects topology overlap across splits. The agent-input object contains only observation/action history and the queried action; hidden phase, full state, and topology identifiers are held in separate evaluator-label records.

Baseline evaluator: scripts/evaluate_observation_dataset.py. It trains two empirical lookup baselines using train split only: reactive (current observation + action) and finite-history (bounded observation/action/reward/done history + action). It reports coverage, overall accuracy, accuracy on covered examples, and mean confidence on covered examples separately for train/dev/test and each OOD shift. These are lookup baselines, not learned latent-state inference or a scientific capability result.

Initial smoke evaluation on one seed and 32 examples per split found reactive lookup overall accuracy of 0.9375 train, 0.125 dev, 0.125 test, and 0.40625 combined OOD; finite-history lookup achieved 1.0 train, zero dev/test, and 0.0625 combined OOD. The original OOD setting changed both map size and obstacle density, so it is retained only as a preliminary combined-shift smoke result; v2 separates these axes.


The initial test suite covers:
- agent-visible history reset/update and bounded retention;
- memoryless observation lookup behavior;
- history-conditioned lookup behavior;
- action separation;
- identical-current-observation histories mapping to distinct predictions;
- a simulator-level hidden-phase aliasing fixture.

Still pending:
- end-to-end training/evaluation datasets with topology-disjoint splits;
- evaluator-only hidden-state audit across the complete runner;
- Bayesian belief baseline and calibration tests;
- multi-step rollout and planning comparison;
- 20-seed comparative experiments;
- recurrent neural transition/belief model.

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

## 9. Next implementation sequence

1. Add an evaluator-only transition recorder and hidden-state audit.
2. Add deterministic state-aliasing and hidden-phase world generators.
3. Add B0, B1, and B3 end-to-end baseline runners.
4. Add B4 exact filtering for a tractable finite hidden-state world family.
5. Add held-out topology evaluation and multi-step rollout scoring.
6. Add B5 only after the observation-only data path and baseline suite are stable.
7. Integrate tests into CI and publish reproducible experiment manifests.

## 10. Scope boundary

UAGI-027 is a partial-observability and predictive-state research increment. It is not a claim of general world understanding, causal discovery, multimodal perception, or AGI. Neural world models, object-centric representations, counterfactual planning, and continual mechanism reuse remain subsequent research increments.

## 11. Controlled OOD lookup smoke results

GitHub Actions run 48266871358 evaluated generator v2 with one seed, two worlds per split, and up to 16 steps per world (32 examples per split). Results are exact-context lookup baselines, not learned-model results.

| Split | Reactive coverage | Reactive overall accuracy | Finite-history coverage | Finite-history overall accuracy |
|---|---:|---:|---:|---:|
| Train | 1.0000 | 0.9375 | 1.0000 | 1.0000 |
| Dev | 0.1250 | 0.1250 | 0.0000 | 0.0000 |
| Test | 0.2188 | 0.1250 | 0.0000 | 0.0000 |
| OOD size | 0.5313 | 0.4063 | 0.0625 | 0.0625 |
| OOD density | 0.0625 | 0.0313 | 0.0313 | 0.0313 |
| OOD combined | 0.0313 | 0.0313 | 0.0000 | 0.0000 |

The reactive lookup baseline generalizes only where a held-out observation/action context happens to match a training context. The finite-history lookup memorizes training histories and has almost no held-out coverage. The higher OOD-size score is therefore a coverage artifact in a tiny sample, not evidence that larger maps are easier. Increase the number of independent worlds and seeds before interpreting these differences.

The controlled OOD axes are: size shift (8x8 with 5 obstacles, approximately matching train density), density shift (6x6 with 9 obstacles), and combined shift (8x8 with 16 obstacles).
