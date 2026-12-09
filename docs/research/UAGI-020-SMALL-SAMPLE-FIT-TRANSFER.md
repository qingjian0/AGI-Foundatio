# UAGI-020 — Small-sample fit-versus-transfer diagnostic

**Status:** implementation added; experiment result pending CI artifact inspection.  
**Budget:** both candidates remain exactly 129,600 trainable scalars.

## Motivation

UAGI-019 reduced recurrent gradient magnitudes in the predeclared gain variants, but none of the six variants improved free-generation OOD exact match above 0%. Forced-choice scoring reached at most 27.8% exact match / 30.0% macro-scenario accuracy, still below the constant ABSTAIN control (44.4% exact / 40.0% macro). The experiment therefore did not select an architecture.

A critical unresolved question is whether the candidates can learn the task at all under the current byte-level interface and optimization budget. If training-set fit is not established, OOD failure cannot be cleanly attributed to generalization. UAGI-020 separates these failure modes with a deliberately tiny training set.

## Protocol

- Reuse the existing UAGI-018 causal-identifiability task generator, model implementations, training loop, and evaluator.
- Compare Candidate A with recurrent_up × 0.1 and Candidate B with recurrent × 0.1, the two predeclared UAGI-019 variants with substantially reduced extreme gradient norms.
- Use exactly 9 training examples and 9 independently generated OOD examples per seed.
- Use seeds 17 and 29, 120 optimizer steps, batch size 4, learning rate 3e-4, CPU, one thread, and deterministic PyTorch algorithms.
- Keep both candidates at exactly 129,600 trainable scalars.
- Report free-generation and forced-choice results separately, including train and OOD exact match, macro-scenario accuracy, false-attribution rate, selective coverage, and target NLL.
- Retain the always-ABSTAIN baseline. Do not change task labels, architecture, or parameter count.

## Interpretation

- If training exact match remains below 80%, classify the result as training_fit_not_established. This points to an optimization, representation, or insufficient-training issue; it does not identify which one.
- If training fit reaches at least 80% but OOD exact match does not exceed the 4/9 always-ABSTAIN exact-match reference, classify it as training_fit_without_baseline_exceeding_transfer.
- If both thresholds are exceeded, classify it only as preliminary_transfer_signal_requires_replication.

These thresholds are diagnostic gates, not statistical significance tests. Nine OOD examples per seed are too few for strong capability claims. Two seeds do not establish robust generalization. Forced-choice scoring is not equivalent to free generation and must remain a separate metric.

## Falsification and limitations

This experiment cannot prove general reasoning, causal discovery, or AGI. The task remains synthetic, bounded, and generated from a known family. Variable renaming and a shifted threshold are narrow distribution shifts, not broad transfer. A model may memorize the nine training prompts. Conversely, failure to fit nine examples may reflect an unsuitable optimization protocol rather than a fundamental representational impossibility.

The experiment is intended to determine the next engineering question, not to promote a model. No candidate is selected from UAGI-020 alone.

## Reproducibility

The runner writes the full JSON report, including per-seed outputs, to experiments/uagi-020/report.json. CI should upload this report as a separate artifact. Source revision, seeds, task generator, optimizer settings, and exact parameter count must remain recorded.
