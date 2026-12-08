# UAGI-018 — Trainable causal-identifiability capability pilot

**Status:** executable matched-budget pilot added; measured results pending CI.  
**Research question:** does supervised training on the UAGI-017 task produce measurable held-out causal-identifiability behavior in Candidate A or B, beyond a one-step pipeline smoke test?

## 1. Why this stage exists

UAGI-017 demonstrated that an explicit maximum-predicted-disagreement rule can select a randomized intervention in a supplied pair of synthetic causal worlds. That rule is external Python logic. It does not show that either Foundation model learned to reason about observational equivalence, select interventions, or abstain.

The prior cognitive-task integration added prompt/target examples, but CI only trained for one optimization step. Its OOD exact match was 0.0. UAGI-018 therefore isolates this task family and runs actual supervised updates before evaluating held-out examples.

## 2. Protocol

For each candidate and seed:
1. Build a deterministic training split and a disjoint held-out split.
2. Train only on the causal-identifiability task family with teacher-forced byte-level cross-entropy.
3. Evaluate the untrained initialization and trained checkpoint on the held-out split.
4. Evaluate each of the five scenario types separately.
5. Report exact match, macro-scenario accuracy, target NLL, abstention accuracy, false-attribution rate, selective coverage, and selective accuracy.
6. Repeat with identical seeds, examples, batch sizes, learning rates, and optimizer steps for Candidate A and B.

The five balanced scenario families are observational equivalence, discriminating intervention, randomized effect, no detectable effect, and uncertain effect. The held-out split changes variable names and decision threshold. This is a narrow symbol/threshold transfer test, not an unseen causal-graph benchmark.

## 3. Metrics

- **Exact match:** exact completion accuracy across all examples.
- **Macro-scenario accuracy:** unweighted average of the five scenario accuracies.
- **Abstention accuracy:** fraction of cases requiring abstention for which the model outputs ABSTAIN.
- **False-attribution rate:** fraction of abstention-required cases on which the model outputs a causal/action label.
- **Selective coverage:** fraction of all examples on which the model does not abstain.
- **Selective accuracy:** exact accuracy among non-abstaining outputs.
- **Target NLL:** teacher-forced mean cross-entropy over target bytes including the newline stop token.

Seed means, sample standard deviations, and descriptive 95% normal-approximation intervals are reported. With few seeds, these intervals are descriptive and are not population guarantees.

## 4. Falsification and interpretation

A lower training NLL without improved held-out exact match is not a capability gain. High overall accuracy with a high false-attribution rate is not safe causal reasoning. Strong abstention alone is not sufficient either: the model must also identify cases where the supplied evidence supports a randomized effect or a discriminating intervention.

Candidate A and B remain alternative exact 129,600-parameter models. The 129,600,000 Extended target is not involved in this pilot. No new trainable heads or parameters are introduced.

Passing this pilot establishes only performance on the declared task family. A follow-up needs different structural causal models, unseen intervention menus, noisy estimates, incomplete hypothesis sets, intervention non-compliance, and comparisons with symbolic and random baselines before stronger claims are warranted.


## 5. Trivial abstention control

The report includes an **always-ABSTAIN baseline**. It should achieve zero false-attribution rate on abstention-required cases, but it also has zero selective coverage and fails all cases that require a positive decision. A candidate model must be compared against this baseline: a low false-attribution rate is not sufficient if the model simply refuses every task.

The CI pilot uses two seeds, 80 update steps, a batch size of 4, and 27 examples per split (about 12 training exposures per example). This is a still-small but substantive supervised pilot; it is not a substitute for the larger default protocol (three seeds, 60 steps, and 90 examples per split) or a preregistered capability evaluation.


## 6. Constrained-label diagnostic

The evaluator now reports two decoding paths for the same trained model:

- **Free generation:** greedily generate arbitrary bytes until newline or the byte limit, then require an exact label match.
- **Constrained label scoring:** score the four legal labels (ABSTAIN, RANDOMIZE, EFFECT, NO_EFFECT) by their teacher-forced conditional byte-sequence NLL and choose the lowest-NLL label.

This separates two failure modes. If constrained scoring succeeds while free generation fails, the model may have learned a useful ranking but its unconstrained decoding is poor. If both fail, evidence for a learned decision boundary is weaker. Constrained scoring is a diagnostic, not evidence that the model can freely produce or use the answer in an open-ended setting; its label set is supplied externally.

Both decoding metrics retain per-scenario accuracy and false-attribution reporting. The new path adds no trainable parameters.
