# UAGI-028 — Compositional mechanism reuse

**Status:** integration tests and evaluation contract added on top of UAGI-020.  
**Parent:** UAGI-020 compositional transition environment and its `OnlineMechanismLearner`.  
**Research question:** can learned local transition mechanisms be reused after a new sequence of primitive actions?

## 1. Reused implementation

This increment deliberately reuses `src/agi_ai/compositional_learner.py` from UAGI-020 rather than introducing a second learner with a competing hypothesis implementation.

The existing `OnlineMechanismLearner`:
- learns from explicit `(before_state, trigger, after_state)` records;
- maintains a version space of conjunctive Boolean mechanism hypotheses;
- updates the version space by eliminating hypotheses inconsistent with observations;
- predicts only when all surviving hypotheses agree on every state variable;
- abstains when the action is unseen or the remaining hypotheses disagree.

## 2. New validation

`tests/test_compositional_mechanism_reuse.py` validates:
1. recovery of a key-and-location conjunction from four pre-state combinations;
2. reuse of the learned `open_door` mechanism after a separate `take_key → approach_door` action sequence;
3. abstention for an unseen trigger;
4. abstention after contradictory observations;
5. reduction of the version space after informative observations.

The sequence-reuse test separates mechanism learning from sequence execution: the learner sees independent open-door transitions during training, then predicts the result after a newly composed sequence of primitive actions.

## 3. Remaining limits

The learner remains a bounded symbolic model over Boolean variables. It does not yet handle stochastic or continuous dynamics, hidden-state belief inference, disjunctive mechanisms, or learned mechanism sharing across different trigger labels. Its confidence is represented by agreement of the surviving hypothesis set, not a calibrated probability.

## 4. Reproduction command

Run the focused suite with:

```bash
pytest tests/test_compositional_mechanism_reuse.py
```

The parent UAGI-020 experiment runner remains the multi-seed benchmark entry point; this PR adds sequence-level integration tests rather than claiming a completed confirmatory run.

## 5. Next experimental gates

- Compare with a transition lookup table and always-inertia baseline.
- Hold out action sequences while preserving exposure to each primitive mechanism.
- Report prediction coverage separately from accuracy on covered samples.
- Add rule drift and measure detection/revision latency.
- Run at least 20 independent seeds before a generalization claim.
- Later compare a neural transition predictor under matched data and compute budgets.

CI validates software behavior only; no AGI or general world-understanding claim is made.
