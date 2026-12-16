# HIE-005 Retrieval V2 Pilot Postmortem — 2026-12-16

## Run provenance

- Repository: `qingjian0/AGI-Foundatio`
- Pull request: #46, branch `research/top30-unified-research-v01`
- Head: `2819195bad9e2c1f81c59885cef22bc49c39e75d`
- GitHub Actions run: `49747232663` — completed successfully
- Artifact: `top30-retrieval-v2-HIE-005` (artifact ID `16979700321`)
- Protocol: seeds 17/29/43; 400 updates per seed; batch 16; AdamW; learning rate 0.001; 288 unique training examples per seed; 6,400 sampled presentations per seed.
- Aggregation: hierarchical bootstrap, 2,000 replicates.

## Results

| OOD split | Raw EM | Gated EM | Answerable EM | Unknown EM | Balanced accuracy | Byte accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Assignment remapping | 19.21% | 35.76% | 0.69% | 37.73% | 48.96% | 23.62% |
| Unseen numeric key ID | 25.46% | 39.70% | 0.00% | 50.93% | 48.50% | 31.54% |
| Unseen key prefix | 29.98% | 40.86% | 0.23% | 59.72% | 50.35% | 32.80% |
| Unseen value vocabulary | 24.19% | 35.76% | 0.00% | 48.38% | 49.88% | 30.37% |
| Alternate serialization | 21.41% | 36.81% | 0.00% | 42.82% | 49.88% | 25.84% |

The always-UNKNOWN control scored exactly 50.00% exact match on every balanced OOD split for all three seeds. HIE-005's raw and threshold-gated exact match remained below that trivial control on every split.

## Training and calibration observations

- Training loss fell from 5.48–5.76 to 0.29–0.35.
- Each seed sampled 6,400 presentations from 288 unique examples: 22.22 presentations per unique example on average.
- The selected validation thresholds were 1.4451, 1.3375, and -1.9634 for seeds 17, 29, and 43.
- Validation balanced accuracy was only 51.04%, 51.74%, and 50.35%, respectively.
- The threshold direction differed sharply for seed 43, which also showed large false-accept / false-unknown swings across OOD splits.

The loss decrease therefore demonstrates optimization on the tiny synthetic training set, not successful retrieval generalization. The answerable exact-match rate is effectively zero across the OOD suite; balanced accuracy is approximately chance.

## Decision

**HIE-005 does not pass the current synthetic retrieval promotion gate.** Keep it as the historical hierarchical-memory reference; do not promote it and do not infer that the architecture is universally invalid. The evidence rejects this particular trained configuration on this benchmark.

Do not start the 2B-token foundation pretraining based on this result. Continue with the already-defined paired comparison against EPI-005 and TRA-010. After that comparison, expand the seed count and diagnose the retrieval mechanism before any architecture promotion.

## Evaluation/reporting correction

The original Markdown aggregate table emitted ten metric cells but declared only nine metric columns: `byte_accuracy` had no header, shifting the displayed AUROC/AUPRC labels. The renderer header and regression test are corrected in the follow-up commit. The underlying JSON metrics were correctly named; this was a Markdown presentation defect, not a score-calculation defect.

## Scope

This is a synthetic key-value retrieval diagnostic. It does not measure Chinese or English language modeling, code generation, mathematics, or general AGI capability.
