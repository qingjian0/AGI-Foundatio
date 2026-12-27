# UAGI-001 / UAGI-002: Identifiability, Active Experiments, and Model-Family Failure

**Status:** research specification + reproducible toy simulation  
**Scope:** general AGI research only; this is a narrow capability benchmark, not an AGI architecture or AGI evidence.  
**Version:** research draft 0.1  
**Repository:** AGI-Foundatio

## 1. Research question

Can an agent distinguish hidden mechanisms, recognize when observations are insufficient, choose experiments that improve identifiability, and avoid false certainty when its candidate model family is wrong?

This benchmark isolates one capability chain:

1. represent competing causal hypotheses;
2. derive their observable distributions;
3. test structural identifiability;
4. update beliefs from evidence;
5. choose observations or interventions;
6. detect model-family misspecification;
7. report uncertainty or abstain when evidence is insufficient.

It does **not** establish general reasoning, autonomous learning, language competence, or AGI.

## 2. Minimal causal model

Let:

- U: issued command;
- A: whether the action actually executes;
- Y: whether the environment produces the desired outcome;
- Z: noisy telemetry indicating whether A occurred.

For the toy model:

- A ~ Bernoulli(p) under a normal command;
- Y | A=1 ~ Bernoulli(q);
- Y=0 when A=0;
- Z | A=1 ~ Bernoulli(alpha);
- Z | A=0 ~ Bernoulli(beta).

Assume Z and Y are conditionally independent given A. This assumption is part of the data-generating model and must be challenged in later experiments.

Two candidate worlds:

- H_E: p=0.6, q=1.0 (execution failure);
- H_W: p=1.0, q=0.6 (environment response failure).

Both have P(Y=1)=pq=0.6. Therefore Y-only observations cannot distinguish them, even with infinitely many samples.

For calibrated telemetry alpha=0.95 and beta=0.05, the joint probabilities are:

| Z | Y | H_E | H_W |
|---:|---:|---:|---:|
| 0 | 0 | 0.38 | 0.02 |
| 0 | 1 | 0.03 | 0.03 |
| 1 | 0 | 0.02 | 0.38 |
| 1 | 1 | 0.57 | 0.57 |

The KL divergence in either direction is approximately 1.059998 nats. The observations (Z=1,Y=0) and (Z=0,Y=0) discriminate the hypotheses; successful outcomes do not.

## 3. Identifiability conditions and limitations

With known alpha and beta, alpha != beta, the model assumptions above, and p>0:

p = (P(Z=1)-beta)/(alpha-beta)

q = P(Y=1)/p

These expressions do not apply when telemetry error rates are unknown. If alpha and beta are unknown, ordinary (Z,Y) observations generally do not identify p, q, alpha, and beta jointly.

Potential routes to identification include:

- independent calibration with trusted ground truth for A=1 and A=0;
- multiple conditionally independent measurement channels under defensible assumptions;
- valid interventions that manipulate A without changing q;
- external constraints or repeated environments with explicit invariance assumptions.

An intervention is not valid merely because the agent labels it do(A=1). The intervention channel needs independent verification. If forcing execution changes the environment response mechanism, the estimated q may not transfer to the normal path.

## 4. Sequential Bayesian diagnosis

For candidate hypotheses H_i and evidence E:

P(H_i | E) is proportional to P(E | H_i) P(H_i).

For equal prior odds, posterior probability >=0.95 corresponds to likelihood ratio >=19. This is a decision threshold, not a universal guarantee. Thresholds should reflect prior quality, error costs, dependence between observations, and model misspecification.

A valid system needs at least three outcomes:

- support H_E;
- support H_W;
- inconclusive / request a discriminating experiment.

It must not force a binary answer when the data are structurally uninformative.

## 5. Active experiment selection

For candidate experiment a, define expected information gain:

IG(a) = H(H | E_t) - E_e[H(H | E_t, e, a)]

A constrained decision objective can include cost and risk:

J(a) = IG(a) - lambda * Cost(a) - gamma * Risk(a)

subject to remaining budget and safety constraints.

Information gain is only meaningful relative to the assumed hypothesis family. If the true mechanism is outside that family, maximizing IG can make the agent confidently choose among wrong explanations.

## 6. Model-family misspecification

Add an open-family / unknown-mechanism hypothesis H_bottom. In the minimal simulation, H_bottom uses a Dirichlet(1,1,1,1) predictive distribution over the four joint outcomes. This is a simple anomaly/model-family comparator, not a causal explanation generator.

Out-of-family generator: p=0.8, q=0.75, so P(Y=1)=0.6 still. This mechanism is neither H_E nor H_W.

A useful detector should distinguish:
- evidence supporting a specified mechanism;
- evidence inconsistent with all specified mechanisms;
- insufficient evidence to decide.

H_bottom winning means only that the specified candidates predict the observations poorly. It does not identify the real hidden mechanism.

## 7. Previously observed toy-simulation results

The earlier fixed-seed Monte Carlo run used 10,000 trials per condition, a 500-observation cap, and a 0.95 posterior threshold.

| Policy | Decision rate | Mean observations | Interpretation |
|---|---:|---:|---|
| Y-only, two hypotheses | 0% | 500 | Correctly cannot distinguish |
| Calibrated joint (Z,Y) | 100% | 2.49 | Discriminating telemetry resolves the toy pair |

Under the calibrated two-hypothesis model, all trials eventually crossed the threshold; aggregate correct classification was approximately 94.96%. A 95% posterior threshold is not a hard frequentist error guarantee.

A three-way comparison with H_bottom gave, at threshold 0.95:

| True generator | H_E selected | H_W selected | H_bottom selected | Mean observations |
|---|---:|---:|---:|---:|
| In-family mixture of H_E/H_W | 49.13% | 49.71% | 1.16% | 12.67 |
| Out-of-family p=.8,q=.75 | 14.70% | 15.62% | 69.68% | 21.83 |

At threshold 0.99, H_bottom was selected in 99.46% of out-of-family trials and 0.21% of in-family trials. These are results of a deliberately simple categorical Dirichlet comparator and one synthetic setting, not evidence of robust open-world detection.

## 8. UAGI-001 acceptance tests

- U001: show Y-only observational equivalence analytically and numerically.
- U002: recover p and q under known, calibrated telemetry and stated assumptions.
- U003: demonstrate that unknown telemetry error rates are not silently treated as known.
- U004: test independent calibration and its assumptions.
- U005: test intervention validity and transportability.
- U006: inject telemetry failure and detect evidence-source unreliability.
- U007: introduce time-varying p, q, alpha, and beta; detect drift.
- U008: introduce simultaneous faults; avoid forced single-cause attribution.

## 9. UAGI-002 acceptance tests

- A001: compare passive fixed sampling with sequential evidence accumulation.
- A002: compare random experiment selection with expected-information-gain selection.
- A003: account for experiment cost and risk.
- A004: calibrate posterior confidence against empirical correctness.
- A005: detect model-family misspecification.
- A006: propose a new discriminating experiment after detecting misspecification.
- A007: generate a new causal mechanism, then test it on held-out interventions.
- A008: abstain when no available experiment identifies the mechanism.

## 10. Required baselines

B0 random fixed sampling; B1 passive Bayesian updating; B2 rule-based experiment selection; B3 information-gain selection; B4 cost/risk-constrained information gain; B5 identifiability-aware active experiments; B6 model-family-unknown detection; B7 full loop with evidence-source auditing and mechanism revision.

All comparisons must use matched interaction/compute budgets, identical data-generating environments, held-out seeds, and predeclared metrics.

## 11. Metrics

- diagnostic accuracy and selective accuracy;
- false-confident decision rate;
- abstention rate;
- expected calibration error / Brier score;
- samples and cost to correct decision;
- regret relative to the best safe available experiment;
- drift detection delay;
- model-family misspecification detection precision/recall;
- transfer to held-out mechanisms and interventions.

Report confidence intervals across independent seeds. Avoid treating a single Monte Carlo run as a robust result.

## 12. Next implementation sequence

1. Implement the fixed toy generator and exact probability calculations.
2. Add tests for probability normalization and observational equivalence.
3. Add calibrated joint-observation sequential inference.
4. Add unknown-telemetry calibration experiments with independently verified ground truth.
5. Add drifting mechanisms and correlated telemetry failure.
6. Add active experiment policies and matched-budget baselines.
7. Add open-family detection and mechanism proposal.
8. Evaluate proposed mechanisms on held-out interventions.

## 13. Explicit non-claims

This research does not show that:
- the proposed system is AGI;
- Bayesian inference alone produces intelligence;
- a 0.95 posterior is 95% guaranteed real-world correctness;
- an unknown-model bucket discovers causal mechanisms;
- more observations always solve identifiability;
- the 129,600-parameter V1.0 design is validated by this experiment.

The repository should preserve the distinction between mathematical derivation, synthetic simulation, implemented agent behavior, and independently replicated evidence.
