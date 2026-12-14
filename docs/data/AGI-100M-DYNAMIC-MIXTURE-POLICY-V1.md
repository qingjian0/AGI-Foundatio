# AGI-100M dynamic corpus mixture policy v1

## Purpose

Replace a fixed, one-time corpus sampling ratio with a reproducible category-level schedule. The schedule changes by training phase and progress, and can consume weighted human-audit quality rates and per-category validation-loss ratios when those signals exist.

This is a sampling policy, not a change to the 2B-token target budget and not a source-rights approval.

## Inputs and precedence

1. Pinned acquisition snapshot with per-category `target_tokens` and measured `actual_tokens`.
2. Optional weighted human-audit feedback: `high_or_medium_quality_rate` in [0,1].
3. Optional per-category `validation_loss_ratio` relative to the run's validation-loss baseline.
4. Training phase (`warmup`, `middle`, `late`) and normalized progress in [0,1].

Missing feedback is neutral. The script hashes the snapshot and feedback so every emitted mix can be traced to its exact inputs.

## Schedule

The target budget shares are the base distribution. For each category:

- Deficit ratio = max(0, target - actual) / target.
- Overfill ratio = max(0, actual - target) / target.
- Deficit urgency = 1 + phase_strength × sqrt(deficit ratio).
- If overfilled, divide urgency by (1 + phase_strength × min(overfill ratio, 3)).
- Quality factor = 0.5 + audited high/medium-quality rate, when available.
- Validation-loss factor is clipped to [0.8, 1.25], when available.
- The final relative multiplier is clipped to [0.35, 1.8] and multiplied by the base target share; category weights are normalized to sum to 1.

Phase strength varies continuously with progress:
- Warmup: 0.1 + 0.3 × progress.
- Middle: 0.45 + 0.35 × progress.
- Late: 0.25 + 0.2 × progress.

Quality and validation-loss feedback become more influential in middle and late training. Warmup stays close to the target mix while the model stabilizes.

## Current snapshot illustration

Using the 2026-12-14 acquisition snapshot, at progress=0.5 and without human/validation feedback, the scheduler produces:

| Category | Warmup | Middle | Late |
|---|---:|---:|---:|
| Chinese general | 32.73% | 35.47% | 33.34% |
| English general | 18.30% | 19.38% | 18.55% |
| Math and logic | 8.96% | 5.54% | 8.15% |
| Code | 12.03% | 12.02% | 12.04% |
| Science and technology | 10.19% | 10.87% | 10.34% |
| Books and encyclopedia | 8.05% | 8.17% | 8.08% |
| Education and tutorials | 4.82% | 3.98% | 4.65% |
| Other languages | 4.93% | 4.56% | 4.86% |

This illustration is computed from the acquisition snapshot, not the combined legacy+latest re-curated corpus. It does not include human audit or model validation feedback. The merged curation workflow must finish and its new token counts must replace this snapshot before production training ratios are locked.

## Operational commands

```bash
python scripts/dynamic_mixture_scheduler.py \
  --input corpus/mixture/quota-gap-snapshot-49121354289.v1.json \
  --output artifacts/dynamic-mixture-middle.json \
  --phase middle --progress 0.5
```

With feedback:

```bash
python scripts/dynamic_mixture_scheduler.py \
  --input corpus/mixture/quota-gap-snapshot-49121354289.v1.json \
  --feedback artifacts/weighted-human-audit-feedback.json \
  --output artifacts/dynamic-mixture-late.json \
  --phase late --progress 0.8
```

## Guardrails and next integration

- The current implementation emits category weights only; it does not yet modify the model training dataloader.
- Document-level selection remains train-only and requires `license_review_status=verified`.
- Category labels and quality feedback remain provisional until the 600-row weighted human audit is annotated and evaluated.
- Validation-loss feedback must be generated on a fixed, held-out per-category validation set; never use training loss as a substitute.
- Recompute the acquisition snapshot after global exact/near dedup and SentencePiece recount, then regenerate the dynamic plan.
- Next engineering step: connect these weights to a deterministic weighted shard sampler with checkpointed RNG state, per-category token counters, and a maximum per-update weight change to prevent oscillation.


## Evidence-aligned implementation audit (2026-12-14)

The scheduler is a category-weight planner, not a training-integrated dynamic sampler. It applies phase strength inside deficit/overfill urgency and again in an outer interpolation. For deficit-only categories this gives 1 + s² × sqrt(deficit). The current illustration matches the implementation; preserve it as heuristic-v1 and make the second damping step explicit before changing the formula.

The current pretraining loop reads one token tensor and samples windows uniformly. It does not yet consume category weights, select category shards, track exposure by category, or calculate category-specific validation losses. The next engineering gate is a deterministic category-aware sampler with checkpointed RNG and counters, then fixed per-category evaluation.

Research references support both trajectory-based updates (RegMix-D, Findings IJCNLP-AACL 2026) and periodic semi-dynamic updates (TiKMiX, ACL 2026). Repetition-aware mixture scaling and auxiliary-language mixing also matter in data-constrained settings. Compare static prior, heuristic-v1, periodic semi-dynamic, and trajectory-predicted schedules under matched tokens and multi-domain evaluation.

Research and implementation decision: [AGI-100M dynamic mixture research, 2026-12-14](AGI-100M-DYNAMIC-MIXTURE-RESEARCH-2026-12-14.md).
