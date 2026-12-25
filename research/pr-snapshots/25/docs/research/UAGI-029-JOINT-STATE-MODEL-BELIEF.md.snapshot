# UAGI-029 — Joint State–Model Belief

**Status:** implementation and CI validation pending.
**Parent:** UAGI-028 exact finite-state belief filter and UAGI-028A observable quotient.
**Research question:** can an agent maintain and update a posterior over both the hidden physical state and the unknown environment mechanism from action-observation histories?

## 1. Motivation

UAGI-028 assumes transition and observation laws are supplied. It estimates the hidden state under those known laws, but it does not learn which law governs the environment. UAGI-029 introduces a finite candidate-model family and maintains the joint posterior:

\[
b_t(s,\theta)=P(s_t=s,\theta\mid o_{0:t},a_{0:t-1}).
\]

The model identity \(\theta\) is static within an episode; the physical state evolves under the selected candidate mechanism.

## 2. Bayesian update

For action \(a_t\), first predict:

\[
\bar b_{t+1}(s',\theta)=
\sum_s P_\theta(s'\mid s,a_t)b_t(s,\theta).
\]

Then condition on observation \(o_{t+1}\):

\[
b_{t+1}(s',\theta)=
\frac{P_\theta(o_{t+1}\mid s')\bar b_{t+1}(s',\theta)}
{\sum_{\tilde s,\tilde\theta}
P_{\tilde\theta}(o_{t+1}\mid\tilde s)
\bar b_{t+1}(\tilde s,\tilde\theta)}.
\]

This is a Bayes-adaptive finite POMDP filter. The joint posterior is the source of truth; state and model marginals are derived views.

## 3. Uncertainty decomposition

Report separately:

- State entropy \(H(S)\): uncertainty about the current physical state.
- Model entropy \(H(\Theta)\): uncertainty about the candidate mechanism.
- Joint entropy \(H(S,\Theta)\): total uncertainty in the joint latent variable.
- Mutual information \(I(S;\Theta)=H(S)+H(\Theta)-H(S,\Theta)\): dependence between state and model hypotheses.

Keeping only independent state/model marginals is generally lossy. Different models can induce different state distributions, making state and model statistically dependent even when their separate marginals look uninformative.

## 4. Implementation

- `src/agi_ai/bayes_adaptive.py`: candidate model schema, exact joint prediction, Bayesian correction, marginalization, entropy decomposition, MAP model.
- `tests/test_bayes_adaptive.py`: hand-computed posterior, model identification, impossible-observation atomicity, validation.
- `scripts/evaluate_joint_belief.py`: deterministic two-mechanism diagnostic.
- CI smoke stage executes the evaluator and tests.

## 5. Deterministic diagnostic

Two candidate mechanisms begin with equal prior probability. Under action `move`, model A produces state x with probability 0.8, while model B produces x with probability 0.2. Observing x yields:

\[
P(A\mid x,move)=0.8,\quad P(B\mid x,move)=0.2.
\]

This checks exact Bayesian model selection when the state observation is informative. It does not demonstrate learning outside the supplied model family.

## 6. Limitations

- Finite, explicitly enumerated state and observation spaces.
- Candidate transition/emission tables are supplied, not learned from raw interaction.
- Candidate model identity is stationary within an episode.
- No continuous parameters, Dirichlet transition learning, neural posterior approximation, or scalable planning.
- No task reward/value-of-information planner is included.
- A correct posterior under a misspecified candidate set can still be confidently wrong.

## 7. Falsification and next experiments

1. Add an out-of-family mechanism and measure posterior overconfidence / misspecification detection.
2. Add stochastic emissions and transition noise with calibration metrics.
3. Compare joint filter with an independent-marginal approximation; measure the loss caused by discarded state-model dependence.
4. Add reward/task congruence and observable quotienting conditional on model hypotheses.
5. Add active experiment selection under matched interaction budgets.
6. Compare exact finite filter with particle filtering and neural amortized inference.
7. Evaluate across held-out mechanisms, seeds, and longer action sequences.

## 8. Research references

- Ross, Chaib-draa, and Pineau, *Bayes-Adaptive POMDPs*: https://storage.googleapis.com/lacuna-pdfs-lunar-airport-385023/pdfs/20/c0/20c0685e2dce60714268659b28c6394f92a36a24f5b89b52b0e6c0942d66ea3b.pdf
- Ho, Jamgochian, and Kochenderfer (2025), *Model Identification Adaptive Control with ρ-POMDP Planning*: https://arxiv.org/abs/2505.09119
- Arcieri et al. (2026), *Deep belief Markov models for POMDP inference*: https://doi.org/10.1016/j.neunet.2025.108386

The 2026 Deep Belief Markov Model work is a relevant later neural-inference direction, but it does not replace the need for an exact joint finite-state reference implementation and controlled model-identification tests.
