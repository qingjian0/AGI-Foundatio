# UAGI-017 — Identifiability-aware intervention design

**Status:** implemented research benchmark; synthetic validation pending CI.  
**Scope:** distinguish observational equivalence with controlled interventions, and abstain when the available action set cannot identify the hypotheses.  
**Parameter accounting:** deterministic Python runtime logic; zero trainable scalars are added to either the 129,600-parameter Foundation target or the 129,600,000-parameter extended target.

## 1. Research question

UAGI-016 constructed two causal explanations that produce identical observed score vectors when a relevant latent variable is hidden. Residual alarms can detect a change but cannot decide which causal story generated it.

UAGI-017 asks: given two explicit hypotheses that agree on observational data, can an intervention be chosen that makes their predictions disagree, and can the system refuse to decide when no available intervention separates them?

This is not unrestricted causal discovery. The hypothesis pair and intervention semantics are supplied explicitly.

## 2. Paired synthetic worlds

Both worlds have binary context c ∈ {-1,+1} and naturally assigned treatment x ∈ {-1,+1}. Their observational outcome is the same:

y = c + 0.5cx + ε, where ε follows Normal(0, 0.2²).

The two structural explanations differ:

- **Latent-confounder world:** hidden state z = c x is formed before treatment assignment; y = c + 0.5z + ε. Under valid randomized assignment, z is not changed by the assigned treatment.
- **Mechanism-interaction world:** y = c + 0.5cx + ε; the outcome responds directly to the assigned treatment.

The observational records are deliberately paired and identical. Observational association alone therefore cannot select between these explanations.

## 3. Intervention policy

The available actions are passive observation and randomized assignment of x within each context stratum. The selector compares the hypotheses' predicted treatment contrasts and chooses the action with the largest disagreement per unit cost.

This is a **maximum-predicted-disagreement heuristic**. It is not expected information gain, Bayesian optimal experimental design, or a guarantee of globally optimal interventions. When all available actions have disagreement below the configured threshold, the selector returns **abstain**.

## 4. Evidence and abstention

The evaluator estimates the randomized x=+1 versus x=-1 outcome contrast separately within each context. A normal-approximation interval is calculated from the two sample variances.

- **mechanism_effect:** both context strata have a lower absolute-effect bound above the predeclared threshold.
- **no_detectable_effect:** both upper absolute-effect bounds are below the threshold. This is evidence of no detected causal response in this generator; it does **not** prove that latent confounding is the unique explanation.
- **underdetermined:** passive data, insufficient cell counts, or intervals overlapping the decision threshold.

Abstention is a correct outcome when evidence is insufficient, not a benchmark failure.

## 5. Comparisons and metrics

The benchmark compares max-disagreement selection, random choice between passive observation and randomized assignment, and an observe-only baseline. It reports resolution rate, accuracy among resolved trials, abstention rate, and false-attribution rate. Paired worlds and seeds make the comparison reproducible.

## 6. Limits and falsification criteria

This benchmark does not establish causal identification in arbitrary systems. It assumes the declared hypotheses include the true generator, random assignment is implemented as specified, assignment does not alter the hidden confounder, context and treatment are measured correctly, and the binary structural equations are adequate.

The result is falsified for this generator if randomized assignment fails to separate the worlds at the preregistered threshold, passive data are confidently classified, or the active selector fails to choose the only discriminating action. Future tests must include hidden direct effects, intervention non-compliance, measurement error, continuous variables, multiple confounders, and out-of-hypothesis-set worlds.

## 7. Relationship to AGI training parameters

UAGI-017 is presently a hand-specified research utility, not a learned capability in Candidate A or Candidate B. Its code does not change either exact trainable-parameter count. A learned intervention policy must fit within the chosen budget, compare against this deterministic baseline, include calibration and abstention tests, and generalize to held-out causal structures.

Passing this synthetic benchmark is evidence about the stated generator only, not proof of general causal reasoning or AGI.


## 8. Measured synthetic result

GitHub Actions run #135 validated the standalone UAGI-017 implementation with 20 seeds, two causal worlds per seed, and 128 observations per world (40 strategy/world trials per strategy).

| Strategy | Resolved rate | Accuracy among resolved trials | Abstention rate | False-attribution rate |
|---|---:|---:|---:|---:|
| Maximum predicted disagreement | 95% | 100% | 5% | 0% |
| Random action | 35% | 100% | 65% | 0% |
| Observe only | 0% | Not defined (no resolved trials) | 100% | 0% |

The active policy resolved more cases than random action selection in this fixed generator. Its 5% abstention rate is intentional: finite-sample intervals overlapped the decision threshold in two paired world-trials. The observe-only baseline abstained on every case rather than inventing a causal explanation.

The result supports the value of active intervention **for this declared hypothesis pair and generator only**. The 100% resolved accuracy is not evidence of real-world causal-discovery accuracy, and the 95% resolution rate is not a universal expected performance guarantee. Out-of-hypothesis-set cases, intervention non-compliance, measurement error, continuous variables, and multiple hidden confounders remain untested.

The same commit passed 97 repository tests, the UAGI-017 benchmark, both model smoke-training paths, the cognitive-task smoke paths, the multi-seed orchestration smoke, and Ruff. The CI emitted one environment warning because NumPy is absent from the minimal dependency set; no validation step failed.
