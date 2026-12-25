# General AGI Core Parameter Ontology V1

**Status:** research specification / falsifiable architecture proposal. Not an implemented model and not an AGI claim.

## 1. Design rule

A parameter budget is not an intelligence specification. Every parameter group must have:
1. a named computational responsibility;
2. an explicit input/output contract and information path;
3. at least one training signal that updates it;
4. a probe that can show whether it contributes;
5. an ablation showing what capability is lost when it is removed or randomized.

Do not allocate parameters merely to reach a round number. Do not label a collection of generic MLP experts as memory, planning, causal reasoning, or self-improvement without the corresponding mechanisms and tests.

## 2. Preserve baselines; introduce cognitive candidates

- **A Core A0:** preserve the existing 129,600-parameter byte-level recurrent model unchanged as the historical baseline.
- **A-Expanded V0:** preserve the existing 129,600,000-parameter sparse-expert model as a scale-up baseline. It is not yet evidence of general cognition.
- **A-Cognitive-Core V1:** proposed same-budget architecture with explicit cognitive pathways. It must be implemented as a separate candidate, not silently substituted for A0.
- **A-Cognitive-Expanded V1:** proposed 1000x parameter tier, retaining the same cognitive contracts while scaling capacity. It must be compared against both A0 and A-Expanded V0.

## 3. Core cognitive loop

The system should implement a closed loop, not a set of disconnected heads:

1. **Perceive and encode:** convert observations (initially bytes/text; later modality-specific observations) into typed latent tokens.
2. **Maintain state:** update a recurrent workspace containing current context, task state, goals, uncertainty, and active entities.
3. **Remember:** write selected events to episodic memory; retrieve by content and task relevance; track provenance and confidence.
4. **Model the world:** predict state transitions and observation changes under candidate actions.
5. **Reason:** compose retrieved facts and learned rules; distinguish observation, inference, hypothesis, and unknown.
6. **Plan and act:** evaluate candidate action sequences against goals, predicted outcomes, cost, and risk.
7. **Monitor and revise:** compare predictions with outcomes, detect contradiction/error, retrieve evidence, and revise beliefs or plans.
8. **Learn from feedback:** update shared representations and relevant mechanisms without erasing previously acquired capabilities.

A conceptual recurrent interface is:

```text
z_t       = Perceive(o_t)
r_t       = Retrieve(memory_t, query(state_t, z_t))
state_t+1 = Update(state_t, z_t, r_t, goal_t)
world_hat = Predict(state_t+1, candidate_action)
plan      = Select(candidate_actions, world_hat, value, uncertainty)
memory_t+1= Write(memory_t, state_t+1, provenance, surprise)
monitor   = Check(prediction, observation, constraints)
revision  = Revise(state_t+1, memory_t+1, monitor)
```

This is a functional contract, not a claim that the present repository already implements these modules.

## 4. Exact 129,600-parameter allocation hypothesis

The following is a **budget proposal for A-Cognitive-Core V1**, not a claim that the existing A0 tensors already have these meanings.

| Cognitive subsystem | Parameters | Responsibility |
|---|---:|---|
| Perception and shared representation | 30,720 | byte/text embedding, typed feature projection, shared latent interface |
| Recurrent workspace and state update | 24,576 | maintain context, task state, entities, goals and active bindings |
| Episodic memory controller | 18,432 | query/key/value projections, write/retain/retrieve control |
| World-model transition | 16,384 | predict next latent state and action-conditioned outcomes |
| Reasoning and composition | 12,288 | rule composition, variable binding and multi-step latent operations |
| Planning and action selection | 8,192 | candidate-action scoring and goal-conditioned selection |
| Value and uncertainty estimation | 8,192 | outcome value, confidence, calibration and abstention |
| Metacognitive monitoring and revision | 10,816 | prediction-error monitoring, contradiction detection and revision control |
| **Total** | **129,600** | |

The shared representation and workspace are deliberately reusable by the other subsystems. These numbers are parameter ceilings, not a requirement to create eight isolated networks. The implementation must publish a tensor-level manifest mapping every trainable tensor to exactly one primary budget owner; shared tensors must be counted once and have their sharing declared.

At this scale, the design may be severely capacity-constrained. If a subsystem cannot demonstrate a useful independent contribution within its allocation, record the negative result rather than hiding the deficit with uncounted parameters or external pretrained models.

## 5. Exact 129,600,000-parameter expansion hypothesis

A-Cognitive-Expanded V1 uses the same subsystem responsibilities with a 1000x budget per subsystem:

| Cognitive subsystem | A Core V1 | Expanded V1 |
|---|---:|---:|
| Perception and shared representation | 30,720 | 30,720,000 |
| Recurrent workspace and state update | 24,576 | 24,576,000 |
| Episodic memory controller | 18,432 | 18,432,000 |
| World-model transition | 16,384 | 16,384,000 |
| Reasoning and composition | 12,288 | 12,288,000 |
| Planning and action selection | 8,192 | 8,192,000 |
| Value and uncertainty estimation | 8,192 | 8,192,000 |
| Metacognitive monitoring and revision | 10,816 | 10,816,000 |
| **Total** | **129,600** | **129,600,000** |

The 1000x relationship is a total trainable-parameter budget contract, not a requirement that every matrix dimension be multiplied by 1000. A literal 1000x width increase would create different compute and memory scaling. The expanded implementation must specify per-module shapes, active parameters per token/action, total parameters, optimizer state, activation memory, FLOPs or a reproducible compute proxy, and routing/load behavior.

The existing ten-expert A-Expanded V0 remains a control. It must not be described as ten cognitive faculties.

## 6. Training objectives must match the mechanisms

A multi-task training curriculum should include separately reported losses and probes:

- **Perception / prediction:** next observation or masked observation prediction; byte-level loss is only a baseline.
- **Working state:** state tracking across long sequences, entity binding and state-update consistency.
- **Episodic memory:** delayed recall, interference, selective write, retrieval precision/recall, provenance and memory-capacity sweeps.
- **World model:** action-conditioned next-state prediction, multi-step rollout error and counterfactual outcome prediction.
- **Reasoning:** variable binding, compositional rules, multi-hop evidence use and systematic held-out compositions.
- **Planning:** obstacle and resource-constrained tasks, reachable/unreachable goals, plan execution and replanning after surprise.
- **Value / uncertainty:** calibration, selective prediction, abstention when evidence is insufficient and risk-sensitive decisions.
- **Metacognition:** detect injected errors and contradictions, request missing information, compare alternatives, revise after counter-evidence.
- **Continual learning:** sequential task acquisition with retention/forgetting measurements and replay or consolidation controls.

A possible total objective is:

```text
L = w_obs L_observation
  + w_state L_state_tracking
  + w_mem L_memory
  + w_world L_transition
  + w_reason L_composition
  + w_plan L_plan_and_outcome
  + w_value L_value_and_calibration
  + w_meta L_error_detection_and_revision
  + w_retain L_retention
```

Weights must be logged and selected using validation data only. Report every component loss independently; a low aggregate loss must not hide a failed cognitive subsystem.

## 7. Required proof obligations

Before calling either V1 candidate a useful general-purpose core:

- Exact parameter count and tensor ownership; no unreported trainable parameters.
- Gradient reachability for every intended trainable subsystem; finite gradients and optimizer updates.
- Information-flow tests proving each subsystem receives the evidence it is supposed to use.
- Ablations: remove memory, world model, planning, uncertainty, or metacognitive revision one at a time.
- Matched A0 / A-Expanded V0 / A-Cognitive-Core V1 / A-Cognitive-Expanded V1 comparisons.
- Train, validation and untouched OOD splits; systematic composition, length, distractor, mechanism and environment shifts.
- Multiple seeds with confidence intervals.
- Compute-matched and data/step-matched comparisons; report total versus active parameters.
- Continual-learning retention, calibration, failure recovery and adversarial counterexample tests.
- Reproducible checkpoints, data generator versions, configuration and result artifacts.

Passing unit tests or a one-step training smoke only proves code paths execute. It does not prove learning, transfer, reasoning, autonomy, or AGI.

## 8. Audit note: A-Expanded V0 has an initialization-gradient bottleneck

The current V0 implementation zero-initializes each expert's output matrix so its initial function exactly equals A Core. This is useful for a clean functional-preservation test, but it has a measurable optimization consequence:

- On the first task-loss backward pass, the selected expert's output matrix can receive a gradient.
- Because the expert output is initially zero, the down-projection and router receive zero task-loss gradient through that residual path on that first step.
- Unselected experts receive no token-level task gradient.
- The current unit test verifies a finite gradient on the selected expert's output matrix; it does **not** establish first-step router learning, balanced expert utilization, or broad expert coverage.

This is not proof that V0 cannot train: after output weights move away from zero, later gradients can reach earlier layers. It is a reason to measure optimization dynamics rather than infer them from one successful smoke step.

Required V0 diagnostics before using it as a serious scale baseline:
- Per-step router gradient norm and entropy.
- Per-expert token load, update count and parameter-gradient norm.
- Fraction of dead/unselected experts across batches and seeds.
- Loss and gradient reachability over the first several optimizer steps.
- Compare exact-core-preserving zero initialization with small nonzero residual initialization and/or an explicit load-balancing auxiliary objective; report whether each changes initial function equivalence.

## 9. Immediate implementation sequence

1. Keep A0 and A-Expanded V0 frozen as baselines.
2. Define typed latent/state interfaces and a tensor-level parameter registry for A-Cognitive-Core V1.
3. Implement the smallest end-to-end loop first: observe -> update state -> retrieve -> predict -> choose action -> compare outcome -> revise.
4. Add one probe per subsystem before scaling training.
5. Verify every subsystem's gradients and ablations; reject dead or decorative modules.
6. Implement the expanded tier only after the 129.6K candidate demonstrates measurable, reproducible subsystem contributions.
7. Run matched multi-seed and compute-controlled comparisons; publish negative results.

## 9. Current evidence boundary

The repository currently contains A0, a non-parametric episodic-memory candidate B, and A-Expanded V0 sparse experts. The synthetic benchmark includes narrow retrieval, Boolean-rule, supplied-SCM intervention, obstacle-free grid-path, and selective-unknown tasks. These are useful probes but do not cover the full cognitive loop. A-Cognitive-Core V1 and A-Cognitive-Expanded V1 in this document are proposals awaiting implementation and empirical validation.


## 10. A-Cognitive-Core V1 implementation checkpoint (2026-12-08)

A first executable candidate now exists at `src/agi_ai/cognitive_core.py`, exported as
`agi_ai.ACognitiveCore`. It preserves A0 and has its own exact 129,600 trainable
parameters. Its tensor-level allocations match the budgets above:

| Owner | Implemented tensors | Exact parameters |
|---|---|---:|
| Perception | 128x64 encoder, 128x128 refinement, 48x128 confidence projection | 30,720 |
| Workspace | 128x128 recurrent update, 128x64 observation skip | 24,576 |
| Episodic memory | 64x128 query, 64x128 key, 16x128 write gate | 18,432 |
| World model | 128x128 action-conditioned transition | 16,384 |
| Reasoning | tied 96x128 analysis/synthesis map | 12,288 |
| Planning | 8x128 action embeddings, 56x128 seven-horizon score lattice | 8,192 |
| Value/uncertainty | two 32x128 projections | 8,192 |
| Metacognition | 64x128 monitor, 16x64 correction down-map, 64x16 correction up-map, 24x24 calibration | 10,816 |
| **Total** | | **129,600** |

The implementation ties the perception encoder to the observation decoder, so that
shared tensor is counted once. Runtime episodic memory contains eight 128-dimensional
slots and has zero trainable parameters. The controller uses content-addressed reads,
a gated write, and a ring cursor. Its state is explicitly passed between calls.

The executable loop is: feature observation -> perception -> memory retrieval ->
recurrent workspace update -> tied compositional transform -> prediction-error
monitoring and local revision -> candidate action scoring -> action-conditioned
latent transition -> next-observation prediction -> value/uncertainty estimation ->
episodic write.

Important evidence limits:
- The input contract is a 64-dimensional floating-point observation feature vector.
  A raw text tokenizer, image/audio encoder, or multimodal sensor stack is not included.
- The seven-horizon planning head is a learned action-score lattice, not yet a
  searched action tree, rollout-based model-predictive controller, or verified planner.
- The reasoning path is a tied latent composition map, not yet a symbolic theorem
  prover or demonstrated variable-binding mechanism.
- Metacognition currently performs prediction-error-driven local correction. It does
  not yet establish independent contradiction verification, source provenance,
  autonomous research, or reliable self-modification.
- This implementation checkpoint is not a training result or an AGI claim.

`tests/test_cognitive_core.py` adds exact-budget/ownership checks, three-step memory
and prediction checks, and finite nonzero gradient checks for every trainable tensor.
The multi-step gradient test is intentional: content-addressed memory keys/queries
cannot be meaningfully gradient-tested while all memory slots are empty or only one
slot is valid. The test must observe multiple memory writes before assessing those
paths.

A-Cognitive-Expanded V1 at exactly 129,600,000 parameters remains unimplemented.
It must preserve these same subsystem contracts and undergo matched measurements
before the 1000x budget is treated as useful capacity rather than parameter count.
