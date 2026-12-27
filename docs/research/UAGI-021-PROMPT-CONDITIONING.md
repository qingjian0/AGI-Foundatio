# UAGI-021 — Prompt-conditioning collapse diagnostic

**Status:** post-hoc analyzer implemented; measured against the UAGI-020 report.  
**Input:** `experiments/uagi-020/report.json`; no retraining or model changes.

## Motivation

UAGI-020 showed 0% free-generation exact match for both candidates and weak forced-choice accuracy. Inspection of per-example label scores revealed that each candidate selected one identical label for all nine examples within each seed. The numeric score ranges across prompts were only around 10^-6 to 10^-5 despite score magnitudes in the tens. This is evidence of near prompt-invariance in the evaluated label-scoring path.

## Method

For each candidate, seed, and split, compute:
- Per-label max-minus-min conditional NLL across prompts.
- Maximum score range and its ratio to mean absolute score.
- Distribution of the selected label and winner agreement.
- A conservative collapse flag: every prompt selects the same label and every label's score range is at most 1e-3 nats.

This is a descriptive threshold, not a significance test. The analyzer consumes the detailed score rows already preserved in UAGI-020's artifact.

## UAGI-020 observations

Across both candidates, both seeds, and both splits, all eight seed/split groups selected one identical label for all nine prompts. The largest observed per-label score range was below 3e-5 nats, far below the 1e-3 diagnostic threshold. Candidate A selected EFFECT for seed 17 and ABSTAIN for seed 29. Candidate B selected EFFECT for both seeds.

This pattern means the candidate's forced-choice decision was effectively a seed-dependent constant rather than a response to scenario content. It explains why train and OOD forced-choice results were nearly identical: the decision rule was not distinguishing examples in either split.

## Interpretation and next experiment

The immediate research target is input-conditioned state representation and the readout path, not another blind recurrent-gain sweep. UAGI-022 should isolate:
1. Hidden-state separation across prompts at the final prompt position.
2. Per-label logit/NLL sensitivity to controlled prompt edits.
3. Sensitivity by prompt position and truncation length to locate where information is lost.
4. A small supervised diagnostic that predicts whether prompt perturbations change the target label, separately from end-to-end generation.

Do not infer whether the underlying cause is recurrent-state saturation, memory overwrite, optimization, byte-level output calibration, or evaluator mismatch from UAGI-021 alone. Those require controlled interventions.

## Guardrails

This is a narrow synthetic benchmark and a post-hoc analysis of two seeds. Near prompt-invariance is a failure signature, not a general capability conclusion. No candidate is selected.
