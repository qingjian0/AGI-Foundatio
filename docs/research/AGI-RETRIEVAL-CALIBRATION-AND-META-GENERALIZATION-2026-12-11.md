# Retrieval calibration and meta-generalization — 2026-12-11

## Executive summary

Two additional retrieval experiments completed and their artifacts were downloaded and inspected:

- 4,800-step target-weighted calibration: no candidate passed the train-fit gate.
- Five-seed four-fact meta-associative retrieval: all candidates remained near or below chance-level value prediction on held-out maps.

These results do not support promoting Candidate A, Candidate B, or the no-read ablation to an associative-memory architecture.

## 1. Target-weighted 4,800-step calibration

- Workflow: [Run 48749640441](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640441)
- Artifact: `16504836384` (`associative-retrieval-target-weighted-4800`)
- Downloaded ZIP SHA-256: `e89bac8bfacef4977bc691a62a5ef6253093106ba4401642928f3c0184195619`
- Protocol: `associative-retrieval-shared-map-v5-target-weighted`
- 3 variants × 3 seeds (17, 29, 43) = 9 cells; 4,800 optimizer steps; 24 training queries; 64 independently generated OOD maps per context length; one query per OOD map.
- Training set has only 7 unique maps across 24 queries.
- All 9 checkpoints load with `torch.load(weights_only=True)`.

| Variant | Train Exact Match | OOD 16 facts | OOD 24 facts | Mean final target loss | Train-fit gate |
|---|---:|---:|---:|---:|---:|
| Memory B, cap 256 | 12.50% | 6.25% | 4.69% | 2.321 | 0/3 |
| Memory B, no-read | 13.89% | 4.17% | 4.69% | 2.185 | 0/3 |
| Recurrent A | 6.94% | 3.65% | 2.08% | 2.337 | 0/3 |

The target-weighted loss fell from approximately 5.3–5.9 to 2.0–2.7, while stop loss became very small, but exact answer prediction remained poor. Because no variant fits its training set, OOD rates cannot be interpreted as evidence of learned generalization. The 16- and 24-fact OOD evaluations use distinct map hashes within their respective sets, but each map contributes only one query.

## 2. Five-seed four-fact meta-associative retrieval

- Workflow: [Run 48749640393](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48749640393)
- Artifact: `16504756505` (`retrieval-meta-generalization-v1`)
- Downloaded ZIP SHA-256: `c04a6eb665a0c154cb5378ef0d83c1ce3ba952e34a52b48536712a37d9eb733d`
- Protocol: `meta-associative-retrieval-four-fact-v1`
- 3 variants × 5 seeds (17, 29, 43, 71, 101) = 15 cells.
- Per seed: 64 training maps / 256 training queries; 16 OOD maps / 64 OOD queries; four facts per map; 16-symbol value alphabet; 2,400 optimizer steps.
- All 15 checkpoints load with `torch.load(weights_only=True)`.

| Variant | Train Exact Match | OOD Exact Match | OOD correct / total |
|---|---:|---:|---:|
| Memory B | 6.64% | 6.56% | 21 / 320 |
| Memory no-read | 6.25% | 7.19% | 23 / 320 |
| Recurrent A | 3.52% | 2.19% | 7 / 320 |

With a 16-symbol value alphabet, uniform symbol guessing is 6.25%. Memory B is effectively at that baseline on OOD; no-read is slightly higher, and recurrent A is lower. None of the variants demonstrates reliable retrieval or a memory-reader advantage. Per-map results are sparse: each OOD map contains four queries, and most maps have zero correct answers.

## 3. Checkpoint serialization verification

- Calibration: 9/9 `.pt` checkpoints loaded with `weights_only=True`.
- Meta-generalization: 15/15 `.pt` checkpoints loaded with `weights_only=True`.
- This verifies compatibility of these artifacts only; it does not retroactively validate older checkpoints.

## 4. Interpretation and next experiment

The central bottleneck remains exact answer retrieval, not merely training duration or stop-token prediction. The 4,800-step target-weighted run did not pass train fit, and the four-fact meta-generalization run stayed near the 16-symbol chance baseline.

Next experiment should isolate one variable at a time:
1. One fixed map and one query, with exact autoregressive fit required before scaling.
2. Compare target-byte logits at each position under teacher forcing against greedy decoding to locate the first divergence.
3. Verify target/stop alignment and generation-state continuity.
4. After exact fit, introduce fresh maps while preserving the value alphabet; then separately test unseen values.
5. Keep a no-read and shuffled-binding control to verify that predictions track the actual key/value pairing.

Do not interpret OOD accuracy until the training fit gate passes.
