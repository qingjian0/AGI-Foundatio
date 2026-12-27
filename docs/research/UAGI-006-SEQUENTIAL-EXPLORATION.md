# UAGI-006: Sequential exploration and counterexample-driven mechanism discovery

**Status:** executable research primitives and deterministic unit tests. No field validation or AGI claim.

## Research question

Can a research agent detect a changing mechanism online, select the next experiment to distinguish competing explanations, and expose model failure with reproducible counterexamples?

UAGI-006 connects three components: sequential evidence monitoring, Bayesian experiment selection under explicit information/cost/risk models, and counterexample search against an executable oracle.

## 1. Sequential change detection

The new active_exploration module implements two two-sided monitors:

- **CUSUM:** accumulates positive and negative deviations from a declared in-control mean after a reference allowance k, alarming when either statistic exceeds h.
- **Page-Hinkley:** maintains an online mean and cumulative deviations with tolerance delta, testing both directions against a threshold.

Both expose per-observation statistics, direction, count, and reset. Thresholds must be selected for the stream noise, sampling rate, and acceptable false-alarm/detection-delay tradeoff.

These implementations are not automatically calibrated sequential hypothesis tests. Classical guarantees require distributional assumptions and threshold design matched to the desired false-alarm probability or average run length. Autocorrelation, adaptive threshold tuning, multiple parallel streams, and changing variance need separate evaluation. The fixed-window Hoeffding detector in UAGI-005 remains a distinct diagnostic.

## 2. Active experiment design

For prior hypotheses H, candidate action a, and possible outcome e:

IG(a) = Entropy(H) - sum_e P(e|a) Entropy(H|e,a)

The executable score_experiments accepts a complete likelihood table P(e|H,a), validates normalization, and ranks actions by:

U(a) = IG(a) - lambda * Cost(a) - gamma * Risk(a)

Cost and risk are explicit non-negative inputs. The selector is only as reliable as the candidate hypothesis family and likelihood model. An unmodeled mechanism can make the posterior confidently wrong; later work must add open-family checks, held-out interventions, and abstention. A risk penalty is not a substitute for a safety policy.

## 3. Counterexample-driven falsification

generate_counterexamples enumerates a caller-supplied deterministic candidate domain and compares predictions with an executable oracle. It returns bounded, indexed disagreements suitable for regression fixtures.

The implementation does not claim to synthesize arbitrary new mechanisms. Search coverage is limited to the supplied candidates and oracle correctness. Future work should add grammar-guided boundary search, minimal counterexample shrinking, intervention generation, and independent held-out verification.

## 4. Tests and reproducibility

Run:

    python -m pytest tests/test_active_exploration.py tests/test_reliability_diagnostics.py
    ruff check src/agi_ai/active_exploration.py tests/test_active_exploration.py

Tests cover both drift directions, reset and invalid inputs, informative versus uninformative experiments, cost/risk tradeoffs, invalid likelihood tables, and bounded counterexample retrieval. These are synthetic unit tests, not empirical detection-rate or model-quality estimates.

## 5. Required next falsification experiments

1. Sweep thresholds over stationary, abrupt-shift, gradual-drift, and autocorrelated streams; report false alarms per 10,000 observations and detection-delay distributions.
2. Compare random, fixed, pure-IG, cost-aware, and risk-aware policies under matched interaction budgets and held-out seeds.
3. Add a deliberately misspecified hypothesis family and measure false-confident selection.
4. Generate counterexamples on held-out intervention combinations; shrink each to a minimal failing case and verify it with an independent simulator.
5. Test whether a proposed mechanism revision improves held-out prediction without regressing prior passing cases.
6. Integrate with Foundation only after model outputs are measured against symbolic/oracle baselines and the exact parameter budget is preserved.

Passing these tests validates specific exploration components, not AGI.
