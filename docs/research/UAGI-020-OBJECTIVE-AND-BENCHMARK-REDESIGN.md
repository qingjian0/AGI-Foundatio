# UAGI-020 — Objective and benchmark redesign for causal decisions

**Status:** protocol specification; implementation and validation pending.  
**Parent evidence:** UAGI-018 and UAGI-019 reports on `research/uagi-006-mainline`.  
**Parameter scales:** evaluate four tiers: 129,600 (12.96万), 1,296,000 (129.6万), 129,600,000 (1.296亿), and 1,296,000,000 (12.96亿) trainable parameters. Relative to the existing small tier, these are 1×, 10×, 1,000×, and 10,000×. Neither larger tiers nor scale alone are presumed superior.

## 1. Decision from UAGI-019

The Actions #203 artifact (`uagi-019-recurrent-gain-report`) reports six predeclared recurrent-gain variants, two seeds (17, 29), 40 updates per run, batch size 4, and 27 examples per split.

All six variants have 0% OOD free-generation exact match and 0% OOD macro-scenario accuracy. All six have 100% false-attribution rate on abstention-required cases under free generation. Constrained label scoring reaches only 11.1% or 27.8% exact match depending on candidate/variant; no result exceeds the always-ABSTAIN control (44.4% exact match, 40% macro-scenario accuracy, zero coverage).

Reducing recurrent gain improves numerical behavior substantially:
- Candidate A baseline: median pre-clipping gradient norm 2,853.27; maximum 131,147,767,808; 29/80 updates exceed 1e6.
- Candidate A gain 0.1: median 3.56; maximum 73.70; zero updates exceed 1e3.
- Candidate B baseline: median 4.20; maximum 3,302.75.
- Candidate B gain 0.1: median 3.05; maximum 9.25.

**Interpretation:** recurrent scaling is a stability intervention, not a demonstrated capability improvement. Do not select A or B based on UAGI-019.

## 2. Audit findings that constrain the next experiment

The current UAGI-018 pilot is deliberately narrow:
- `causal_identifiability` generates a small, highly templated task family.
- Its OOD split changes variable symbols and a decision threshold, but retains the same underlying hypothesis structure and scenario templates.
- The pilot uses 27 examples per split and samples training examples with replacement for 40 updates (160 draws per run).
- The four-label constrained decoder is useful diagnostically, but its supplied label set does not test open-ended answer generation.
- Two seeds are insufficient for a stable estimate of small capability differences.

These are limits of the experiment, not proof that the model family cannot learn causal reasoning. UAGI-020 must distinguish representation failure, objective failure, optimization instability, and genuine generalization failure.

## 3. Research question

Does directly training a model to rank structured causal decisions, with balanced scenario exposure and calibrated abstention, improve held-out decision quality over the current byte-level next-token objective?

The experiment must answer three separate questions:
1. Can the model rank the correct decision above the three alternatives?
2. Can it express the decision through unconstrained autoregressive generation?
3. Does its confidence support a useful risk/coverage trade-off on genuinely novel causal structures?

## 4. Experimental arms

Run the objective comparison across four explicitly reported parameter scales: 129,600, 1,296,000, 129,600,000, and 1,296,000,000 trainable parameters. Within each scale, B0–B4 must share the same model family, tokenizer, data splits, seeds, optimizer-update count, and training protocol. Keep the existing 129,600-parameter Candidate A/B results as the small-tier reference. Construct capacity-scaled counterparts at 1,296,000, 129,600,000, and 1,296,000,000 parameters from the same audited model family; document every width/depth/memory change and count all trainable parameters, including embeddings, recurrent blocks, output heads, and auxiliary modules. Do not compare a small model from one family with a large model from an unrelated family and attribute the difference to scale.

| Arm | Objective / sampling | Purpose |
|---|---|---|
| B0 | Existing byte-level target cross-entropy and current sampling | Reproduction baseline |
| B1 | Byte-level cross-entropy with balanced scenario sampling | Isolate exposure imbalance |
| B2 | Candidate-label sequence ranking loss | Directly train decision ranking |
| B3 | Ranking loss plus auxiliary byte-level generation loss | Preserve free-form label generation |
| B4 | B3 plus proper confidence calibration objective | Test selective reliability |

No arm may use test labels for threshold tuning. Calibration parameters and decision thresholds are selected on a separate validation split, then frozen before test evaluation.

### Parameter-scale factorial

Treat parameter count as a preregistered experimental factor, not an informal follow-up:
- **S (12.96万):** exactly 129,600 trainable parameters, preserving the existing candidate budget (1×).
- **M (129.6万):** exactly 1,296,000 trainable parameters (10× S).
- **L (1.296亿):** exactly 129,600,000 trainable parameters (1,000× S).
- **XL (12.96亿):** exactly 1,296,000,000 trainable parameters (10,000× S).
- Cross each of the four scales with objective arms B0–B4 where implementation and compute permit. Report missing cells explicitly; do not silently substitute a different objective or architecture. Treat the full 4×5 matrix as the target design, but stage execution by scale and publish resource estimates before launching expensive tiers.
- Keep data, split definitions, evaluation cases, seed list, and optimizer-update count paired across scales. Report both update-matched results and measured compute (FLOPs or a clearly documented proxy), wall time, peak memory, and token/byte exposure. Because equal updates do not imply equal compute, add a compute-matched comparison where feasible and label it separately.
- Report parameter counts from the instantiated model, not nominal configuration values. Add a test asserting the exact count for both tiers and fail closed if the large model is outside a preregistered tolerance; the target is exact count.
- Keep optimizer, schedule, regularization, and batch-size choices explicit. If a setting must differ for numerical or memory reasons, document it as a confound and run a controlled sensitivity comparison.
- Do not assume the 1.296亿 model will be better. The key test is whether scale improves structural/model-class OOD, calibrated selective decisions, and free generation—not merely training loss or in-distribution accuracy.
- A full 10-seed × 5-objective × 2-scale confirmatory matrix may be expensive. First run deterministic unit tests and a small smoke matrix, then estimate compute and publish the complete preregistered run plan before launching the confirmatory matrix. Do not quietly reduce seeds after seeing results.

### Ranking objective

For each prompt, score every legal label by its conditional sequence negative log-likelihood. Convert scores into a normalized distribution and minimize multiclass cross-entropy against the gold label:

```text
s_k(x) = - length_normalized_NLL(label_k | prompt)
p_k(x) = softmax(s_k(x) / temperature)
L_rank = -log p_gold(x)
L_total = L_rank + alpha * L_generation + beta * L_calibration
```

The length normalization choice, temperature, and loss weights must be declared before the confirmatory run. Report a sensitivity analysis because length normalization changes the interpretation of sequence probability. Do not silently tune these values against the test set.

For calibration, use a proper scoring rule (Brier score or log score) on the full decision distribution. Expected calibration error may be reported as a diagnostic, not used as the sole optimization target.

## 5. Benchmark redesign

Create a versioned generator rather than silently changing UAGI-018 examples.

### Training distribution
- Randomize scenario order and record generation seeds.
- Randomize variable names, row order, equation formatting, and harmless distractors.
- Balance the four decision labels and all scenario families.
- Vary effect magnitudes, interval widths, noise, sample sizes, and intervention costs.
- Include examples where every supplied hypothesis is inadequate; the correct action is to request another experiment or abstain.
- Keep prompt length and target-length distributions balanced where possible.

### Generalization splits
1. **Surface OOD:** unseen symbols, formatting, and entity names.
2. **Parameter OOD:** unseen coefficients, thresholds, noise, and sample sizes.
3. **Structural OOD:** unseen graph motifs and different confounding/interaction structures.
4. **Action OOD:** unseen intervention menus, including no identifying action.
5. **Model-class OOD:** the true mechanism is outside the supplied candidate set.
6. **Sequential OOD:** evidence arrives over multiple rounds and the agent must update or retract its previous belief.

Keep all split-generation seeds and hidden ground truth out of model-visible prompts.

## 6. Baselines and metrics

Required baselines:
- Always-ABSTAIN.
- Majority-label.
- Random legal label.
- Existing Candidate A/B UAGI-018 checkpoints/configuration.
- A deterministic symbolic decision oracle for cases whose rules are explicitly specified.
- A calibrated simple statistical baseline where assumptions permit it.

Report:
- Free-generation exact match and macro-scenario accuracy.
- Constrained-label exact match and macro-scenario accuracy.
- Per-scenario accuracy and confusion matrix.
- False-attribution rate on abstention-required cases.
- Coverage, selective accuracy, and risk-coverage curve.
- Brier score and calibration error.
- Performance by OOD family.
- Parameter count, optimizer updates, token/byte exposures, wall time, and gradient statistics.

Never combine all outcomes into one score without also reporting the component metrics.

## 7. Preregistered promotion criteria

A candidate is not promoted merely because training loss decreases or gradient norms improve.

For a confirmatory run, require:
- At least 10 independent seeds for the main comparison (small CI runs are smoke tests only).
- Exact and macro accuracy both exceed the always-ABSTAIN baseline on the same held-out cases.
- False-attribution rate is reported at a predeclared minimum coverage; the model cannot win by abstaining on everything.
- Improvement is present on structural OOD, not only surface renaming.
- Free generation improves, not only externally constrained label scoring.
- Confidence intervals and paired per-seed differences are reported.
- Exact parameter count is verified for the assigned scale, and all compute differences are disclosed; no unreported parameter or compute-budget violation.

If these conditions are not met, retain the current candidate as unpromoted and diagnose the failure; do not increase training steps as the only response.

## 8. Falsification criteria

The proposed objective is not supported if:
- B2/B3 do not improve held-out constrained-label decisions over B0/B1;
- gains disappear on structural or model-class OOD;
- false attribution remains high at useful coverage;
- constrained scoring improves but free generation remains unusable;
- calibration improves only by collapsing coverage;
- gains are not reproducible across seeds.

A negative result should lead to a representation audit or a change in task formulation, not automatic scaling.

## 9. Implementation sequence

1. Add a new versioned UAGI-020 task generator and validate label/scenario balance.
2. Audit the existing model family and define a capacity-scaling recipe with exact parameter accounting for both 129,600 and 129,600,000 parameters.
3. Add differentiable candidate-label scoring and ranking loss; verify gradient flow at both scales.
4. Add balanced sampling and a separate validation-only calibration stage.
5. Add unit tests for score normalization, gradient flow, label ordering, class balance, hidden-split isolation, and exact parameter counts at all four scales.
6. Run a tiny CI smoke test for the 12.96万 and 129.6万 tiers, plus documented instantiation/count and forward-pass smoke tests for the 1.296亿 and 12.96亿 tiers where runner memory permits; then a staged multi-seed pilot.
7. Publish compute estimates and the full factorial run plan before confirmatory training.
8. Inspect artifacts before any architecture or training-budget decision.

## 10. Scope guardrails

UAGI-020 tests a narrow causal decision capability. Passing it would not establish general causal reasoning or AGI. The benchmark must remain falsifiable, versioned, and reproducible. All generated results must distinguish measured evidence from interpretation.
