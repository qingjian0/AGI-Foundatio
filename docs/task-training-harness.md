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
