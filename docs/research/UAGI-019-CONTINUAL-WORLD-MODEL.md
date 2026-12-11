# UAGI-019 — Continual World-Model Learning

Status: executable symbolic prototype; no neural world model or AGI claim.

## Research question

Can an agent infer a hidden transition law from interaction, predict an unseen state/action combination, and detect when the environment's law changes?

## Minimal environment

The environment implements a hidden binary transition function:

- AND: next = state AND action
- OR: next = state OR action
- XOR: next = state XOR action

The rule is private to the environment. The learner receives only observed transitions. The initial hypothesis class contains all three rules.

## Implemented learner

`OnlineBooleanWorldModel` maintains a version space of rules consistent with observed transitions. It:
1. filters hypotheses after each observation;
2. predicts only when all surviving hypotheses agree;
3. chooses an unseen probe that most evenly splits the remaining hypotheses;
4. detects a transition inconsistent with every current hypothesis, records drift, and reopens the hypothesis set.

This is a transparent symbolic baseline. It does not learn neural representations, discover an unrestricted causal graph, or demonstrate general intelligence.

## Falsifiable checks

Run:

```bash
python -m pytest tests/test_continual_world.py -q
```

The tests verify hidden-rule identification from three observations, active probe selection, rule-drift detection, and the environment's rule opacity.

## Required next experiments

- Add observation noise and measure false drift alarms.
- Add multiple latent state variables and compositional transition laws.
- Compare no-memory, raw transition replay, and abstract-rule memory.
- Measure held-out prediction accuracy, query efficiency, drift-detection delay, forward transfer, backward transfer, and forgetting across at least 20 seeds.
- Add an LLM/Transformer interface only after the symbolic protocol and scoring are stable.

## Promotion criterion

A later learned model must beat the table-lookup baseline on held-out compositions and rule shifts under matched observations and seeds. Passing these unit tests validates the prototype implementation only.
