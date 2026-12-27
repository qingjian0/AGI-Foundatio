# UAGI-007: Counterexample minimization and evidence-gated mechanism revision

**Status:** executable utilities and synthetic unit tests. No autonomous discovery or empirical generalization claim.

## Research question

When a model fails, can the system reduce the failure to a small reproducible case, propose a mechanism change, and reject changes that do not survive held-out regression checks?

## 1. Bounded counterexample shrinking

The new shrinker accepts:
- an initial failing input;
- a caller-defined deterministic simplification relation;
- a failure predicate comparing model and reference behavior;
- a hard evaluation budget.

It greedily accepts the first simplification that preserves failure, then repeats. At termination it reports whether all immediate simplifications of the returned input were checked. This is 1-minimality under the supplied shrink relation, not a globally smallest input. Search order matters; a different shrink relation can produce a different local minimum. A budget-exhausted result must not be described as minimal.

## 2. Evidence-gated mechanism revision

The revision evaluator compares a baseline and candidate predictor against the same oracle over caller-supplied held-out cases. It records:
- baseline and candidate accuracy;
- fixed cases;
- regression cases;
- net accuracy change;
- acceptance under an explicit minimum improvement and regression budget.

The default policy rejects any regression. A caller may explicitly set a nonzero regression budget, but the accuracy threshold still applies. The evaluator cannot establish that the data are genuinely held out, that the oracle is correct, or that the candidate mechanism is causally valid. Those are protocol obligations.

## 3. Research loop integration

The intended controlled loop is:

1. Detect an out-of-distribution or intervention failure.
2. Save the original case, model version, oracle version, and random seed.
3. Shrink the case under a versioned simplification relation.
4. Form competing mechanism explanations.
5. Generate a candidate revision without changing the frozen evaluation set.
6. Evaluate baseline and candidate on the same held-out cases.
7. Reject regressions or insufficient improvement.
8. Add accepted failures and fixes to permanent regression fixtures.
9. Re-run cross-task and distribution-shift suites.

This PR implements steps 3 and 6-7 as reusable primitives. It does not yet autonomously perform steps 1-2, 4-5, or 8-9.

## 4. Tests and limitations

Run:

    python -m pytest tests/test_falsification.py tests/test_active_exploration.py
    ruff check src/agi_ai/falsification.py tests/test_falsification.py

Synthetic tests cover local shrinking, evaluation-budget exhaustion, invalid inputs, held-out fixes, and regression rejection. They do not estimate real-world causal discovery, model robustness, or general intelligence.

## 5. Next falsification targets

- Test shrinkers on structured sequences, trees, and intervention graphs; report reduction ratio and oracle-call budget.
- Compare greedy shrinking with delta debugging on the same seeded failing cases.
- Separate development, validation, and final test sets to detect leakage.
- Test revision selection under label noise and an imperfect oracle.
- Require multi-seed, cross-task non-regression before mechanism promotion.
- Connect accepted revisions to a versioned model registry and auditable experiment ledger.
