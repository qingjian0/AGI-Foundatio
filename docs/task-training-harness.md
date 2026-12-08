# Task-conditioned training harness

`scripts/train_task_model.py` is the first supervised bridge from the deterministic cognitive benchmark to Foundation candidates A and B.

## Objective

For each example, the model receives the prompt bytes followed by teacher-forced target-prefix bytes. Cross-entropy is applied only to target positions, including a newline stop byte. No separate task head or learned tokenizer is introduced; all trainable tensors remain inside the exact-budget candidate.

Evaluation uses greedy autoregressive generation until newline or a fixed maximum byte count. It reports exact-match accuracy globally and per task for both the in-distribution and held-out OOD suite.

## Example

```bash
python scripts/train_task_model.py --candidate a --steps 100 --batch-size 8 --seed 17
python scripts/train_task_model.py --candidate b --steps 100 --batch-size 8 --seed 17
```

Use multiple seeds and identical hyperparameter-search budgets for any A/B comparison. The default single run is a pipeline smoke experiment, not a statistically meaningful comparison.

## Known limits

- The current generator suite is small and synthetic; the task semantics and splits are documented in `cognitive-benchmark-v0.md`.
- This harness uses per-example teacher forcing and greedy decoding; it is intentionally simple and may be slow for long prompts.
- It reports exact match only; calibration, NLL on held-out completions, confidence intervals, compute accounting, and parameter-matched baselines remain future work.
- Candidate B memory is reset between examples; only within-example context is available.
- Training and evaluation metrics from one seed must not be interpreted as evidence of general intelligence.

## Multi-seed protocol runner

Run both candidates on five shared seeds with identical task data and optimization
budgets:

```bash
python scripts/run_task_experiments.py --steps 100 --batch-size 8 --examples-per-task 128
```

The runner writes one JSON report and checkpoint per candidate/seed, plus
`summary.json` with overall and per-task train/OOD means, sample standard
deviations, and two-sided 95% Student-t intervals (normal approximation above
31 seeds). One-seed intervals are explicitly marked as not estimable. This is
a reproducibility and variance-reporting tool, not a substitute for stronger
baselines or richer task distributions.


## New causal-identifiability task family

The task suite now includes `causal_identifiability`, which teaches/evaluates three distinct response types through the existing byte-level completion objective:

- **Passive observational equivalence:** return `ABSTAIN` when two supplied causal hypotheses induce the same observations.
- **Intervention selection:** return `RANDOMIZE` when random assignment is the only listed action that separates the hypotheses.
- **Randomized evidence interpretation:** return `EFFECT`, `NO_EFFECT`, or `ABSTAIN` according to two context-stratified confidence intervals and an explicit decision threshold.

The held-out split changes variable names and the decision threshold. This is a narrow synthetic transfer test, not unrestricted causal discovery. It reuses the existing prompt/target pathway and introduces no extra task head, tokenizer, or trainable scalar. Candidate A and Candidate B must continue to satisfy their exact 129,600-parameter audit; the 129,600,000-parameter extended target remains a separate future scaling level.

A smoke-training run only verifies that the task can enter the optimization pipeline. Capability claims require multi-seed held-out accuracy, per-scenario abstention and false-attribution rates, matched baselines, and tests outside the declared generator.


## UAGI-018 supervised capability pilot

Run a focused matched-budget experiment on only the causal-identifiability task, comparing Candidate A and B with identical seeds and training schedules:

```bash
python scripts/run_uagi_018_capability_pilot.py --candidates a b --seeds 17 29 43 --steps 60 --batch-size 4 --examples-per-split 90
```

The report measures held-out exact match, macro-scenario accuracy, target NLL, abstention accuracy, false-attribution rate, selective coverage, and selective accuracy. It also includes an always-ABSTAIN baseline so that a model cannot appear safe merely by refusing every question. The benchmark remains synthetic and bounded; model capability claims require broader structural and distribution shifts.
