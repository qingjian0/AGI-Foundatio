# UAGI-020 — Small-sample fit-versus-transfer diagnostic

**Status:** executed successfully in GitHub Actions run #212; report artifact inspected.  
**Budget:** both candidates remain exactly 129,600 trainable scalars.

## Protocol

- Reuse the UAGI-018 causal-identifiability task generator, model implementations, training loop, and evaluator.
- Compare Candidate A with recurrent_up × 0.1 and Candidate B with recurrent × 0.1.
- Use 9 training examples and 9 independently generated OOD examples per seed.
- Use seeds 17 and 29, 120 optimizer steps, batch size 4, learning rate 3e-4, CPU, one thread, and deterministic PyTorch algorithms.
- Report free-generation and forced-choice results separately.

## Results

| Metric | Candidate A | Candidate B |
|---|---:|---:|
| Train free-generation exact match | 0% | 0% |
| OOD free-generation exact match | 0% | 0% |
| Train forced-choice exact match | 27.8% | 11.1% |
| OOD forced-choice exact match | 27.8% | 11.1% |
| OOD false-attribution rate | 100% | 100% |
| Train exact-match gate | failed | failed |

Both candidates are classified as `training_fit_not_established`. The always-ABSTAIN baseline scored 44.4% exact match, 40% macro-scenario accuracy, 0% false attribution, and 0% coverage.

## Additional finding

Per-example forced-choice score inspection showed near-identical label scores across all prompts within each candidate/seed group. Each of the eight candidate × seed × split groups selected one constant label for all nine examples. Per-label score ranges were below 3e-5 nats, much smaller than the absolute score magnitudes. This points to weak prompt conditioning in the evaluated decision path.

UAGI-021 formalizes this as a post-hoc diagnostic. The observed score invariance does not, by itself, identify the underlying mechanism.

## Interpretation

The experiment does not establish that the candidates can fit the training examples. Therefore OOD performance cannot be interpreted as a clean generalization test. The next step is input-conditioning/state-representation diagnosis, not candidate selection or an architecture claim.

The experiment is synthetic and tiny. It cannot prove general reasoning, causal discovery, or AGI.
