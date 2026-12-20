# ANC-native trained evidence address — matched v2 experiment results

Date: 2026-12-20
Branch: \`research/anc-trained-address-v1\`
Training commit: \`5309c8e03ab3efbca5bb9a4ce262beb69033e410\`
CI run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50615089492
Artifact: https://github.com/qingjian0/AGI-Foundatio/actions/runs/50615089492/artifacts/17362065677

## Protocol

- ANC model: 7,552 trainable parameters.
- Three seeds: 17, 29, 43.
- Two matched training modes per seed.
- 200 AdamW updates per seed and mode; batch size 16.
- Same initial model weights and same selected entity/attribute/value training examples across the two modes.
- 204 train combinations; 52 held-out entity–attribute combinations; all atomic entity and attribute IDs are present in training.
- Training mode A uses one note/query template.
- Training mode B independently randomizes note and query templates from two equal-length templates.
- Notes include randomly changing values; queries omit the value.
- Evaluation reports unseen compositions, separate template-shift evaluation, semantic-only and dual-address routes, five dynamic-address weights, shuffled binding, random retrieval, archive bytes, and CPU lookup latency.

## Aggregate results

| Training mode | Fixed monitor loss before | Fixed monitor loss after | Unseen pair Top-1, default 0.75/0.25 | Unseen pair semantic-only | Shifted template Top-1, default 0.75/0.25 | Shifted template semantic-only |
|---|---:|---:|---:|---:|---:|---:|
| Single template | 2.6672 | 0.2071 | 85.9% | 89.7% | 11.5% | 10.9% |
| Cross-template augmentation | 2.6672 | 0.2280 | 75.0% | 83.3% | 84.0% | 88.5% |

The cross-template arm improves held-out template transfer from 11.5% to 84.0% under the default dual address, while reducing held-out unseen-composition retrieval from 85.9% to 75.0%. The result is a measured trade-off, not a universal win.

## Address-weight sweep

Mean Top-1 across the three seeds:

| Training mode / evaluation split | Semantic only | 95/5 semantic/dynamic | 90/10 | 75/25 | 50/50 |
|---|---:|---:|---:|---:|---:|
| Single-template / unseen compositions | 89.7% | 89.7% | 88.5% | 85.9% | 73.7% |
| Cross-template / unseen compositions | 83.3% | 83.3% | 82.1% | 75.0% | 66.0% |
| Single-template / template shift | 10.9% | 10.9% | 10.9% | 11.5% | 12.2% |
| Cross-template / template shift | 88.5% | 87.8% | 87.2% | 84.0% | 75.0% |

The fixed fast-minus-slow residual address does not show a consistent positive marginal effect. Higher dynamic weights degrade unseen-composition retrieval. Keep dynamic addressing as an explicit experimental ablation; do not describe it as a validated improvement.

## Baselines and resource measurements

- Mean shuffled-binding exact control: 1.9%.
- Mean random retrieval control: 1.3% observed; theoretical chance is about 1.9% with 52 candidates.
- Evidence archive stores 332 bytes per note in this 7,552-parameter diagnostic setup.
- CPU retrieval timings for the tiny 52-note archive are about 0.106–0.108 ms/query across tested weights. These are small in-process CPU lookup timings, not end-to-end GPU serving measurements.

## Interpretation and next experiment

The contrastive objective aligns query and note representations well enough to retrieve unseen entity–attribute pairs in the synthetic protocol. Cross-template augmentation substantially improves template transfer, but at a cost to pair-composition accuracy. The fast/slow residual channel has not earned a fixed share of the address score.

Next, retain semantic-only as the primary address baseline, keep dynamic addressing as an ablation, and test:
1. larger template families with held-out templates rather than one template pair;
2. multiple values, updates, and conflicting facts per entity–attribute pair;
3. multi-hop query composition;
4. real-text documents and independently held-out sources;
5. retrieval and replay against no-read, random, shuffled-binding, and oracle controls;
6. same compute and memory budgets against a packed ANN index and a strong attention baseline.

This experiment uses a small 7,552-parameter ANC model and synthetic byte records. It is not 100M pretraining, natural-language retrieval, long-context validation, or an AGI capability result.
