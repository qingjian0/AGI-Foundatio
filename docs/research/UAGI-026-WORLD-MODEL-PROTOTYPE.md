# UAGI-026 — Executable world-model prototype

**Status:** initial simulator and empirical transition-model baseline implemented; CI pending.  
**Parent:** UAGI-025 unified cognitive evaluation.  
**Research question:** can an agent learn transition dynamics from interaction, quantify model uncertainty, plan through predicted transitions, and improve its model through targeted exploration?

## 1. Prototype scope

This first implementation deliberately uses a tabular empirical world model rather than claiming a learned neural world model. It establishes an executable environment, an observation boundary, a transition-learning interface, and a model-based planner that can be compared against an oracle simulator.

Source: `src/agi_ai/world_model.py`

## 2. Environment

`GridWorld` supports:
- bounded 2D movement and WAIT;
- static obstacles;
- a collectible key and locked door;
- a goal with terminal reward;
- phase-indexed moving obstacles;
- local observation windows rather than a full-map observation.

A state contains agent position, world phase, and key possession. Observations expose the agent's position, a local tile window, and key possession. The complete map remains environment-side state.

The simulator is deterministic for a fixed world specification and action sequence.

## 3. Empirical transition model

`TabularWorldModel` stores counts for:
`(state, action) -> next_state`

It provides:
- empirical next-state prediction;
- prediction confidence from transition frequencies;
- uncertainty score, equal to 1 for unseen state-action pairs;
- least-observed-action exploration;
- breadth-first planning over known transitions only;
- held-out one-step prediction accuracy reported separately from model coverage.

This is an interpretable baseline, not a scalable learned world model. It establishes the contracts needed to compare later neural predictors and latent-state models.

## 4. Validation protocol

**Important limitation:** the tabular predictor currently learns from full simulator state labels and should be scoped to one world specification. The local observation API exposes partial observations, but belief-state inference and observation-only model learning are not yet implemented.

Tests cover:
- key/door/goal dynamics;
- phase-dependent obstacle motion;
- local observation boundaries;
- deterministic transition learning and confidence;
- uncertainty-driven exploration;
- planning through learned transitions;
- deterministic bounded rollouts;
- invalid world geometry.

CI smoke tests establish code correctness only. They do not establish sample efficiency, generalization, or autonomous planning capability.

## 5. Next research increments

1. Add randomized world generation with held-out map topologies.
2. Compare tabular model prediction with a neural transition predictor.
3. Measure one-step and multi-step transition prediction error on held-out worlds.
4. Add counterfactual rollouts and action-effect prediction.
5. Add belief-state tracking for partial observability.
6. Compare model-predictive control, learned-model search, and oracle planning.
7. Measure active exploration efficiency against random exploration.
8. Add object-centric state representations and compositional transfer.

## 6. Capability gates

A world-model claim requires held-out transition accuracy, multi-step rollout quality, calibrated uncertainty, improved planning success over reactive and random baselines, and transfer to unseen world layouts. A tabular model that memorizes state-action pairs is not evidence of general world understanding.
