# UAGI-010 — Bounded hypothesis-space expansion

## Research question

Can an agent detect that its current mechanism set is inadequate, use an
intervention to distinguish competing explanations, and admit an externally
proposed missing mechanism only after independent evaluation?

## Implementation

`src/agi_ai/mechanism_discovery.py` adds:

- Mechanism scoring by mean squared prediction error.
- A disagreement-based intervention selector over a finite set of candidate
  interventions.
- A bounded hypothesis-expansion evaluator: candidates are ranked on a
  discovery split, then the selected candidate is evaluated once on held-out
  cases. Admission requires a held-out improvement margin.

The intervention selector uses population variance of predictions. It is a
heuristic for finding discriminating interventions, not Bayesian expected
information gain.

## Critical limitation

The implementation does not invent a mechanism from nothing. The candidate
pool must be supplied by an external search procedure, researcher, or future
candidate generator. This is intentionally explicit: selecting a good member
from a supplied pool is not open-ended scientific discovery.

## Falsification protocol

1. Compare an incumbent model against a candidate pool containing both a
   genuinely better mechanism and deliberately overfit alternatives.
2. Keep discovery and held-out cases disjoint.
3. Construct held-out interventions outside the discovery range.
4. Verify that a candidate that fits discovery data but fails held-out tests
   is rejected.
5. Compare disagreement-based intervention selection with random selection
   under equal experiment budgets.
6. Repeat across seeds and report uncertainty before claiming robust gains.

## Acceptance criteria

- A candidate must improve held-out error by a predeclared margin.
- Empty candidate pools and invalid numerical values must fail explicitly.
- Intervention selection must return the candidate with maximal model
  disagreement for the deterministic test cases.
- Synthetic tests establish software behavior only; they do not establish
  real-world causal validity or AGI capability.
