# Candidate C v4 updated-key vs untouched-key audit

Date: 2026-12-11

## Provenance

- Repository: `qingjian0/AGI-Foundatio`
- Workflow run: `48780514878`
- Run head SHA: `aeb9b32506c46f513bbf10276b731e003272bf66`
- Artifact ID: `16520696434`
- Artifact name: `explicit-kv-overwrite-v4`
- GitHub artifact SHA-256: `33f410e24769a57263b081dde651c7d020280ad7c6ede7e27cffffa9cdadf6b9`
- Artifact inspection: 10 per-seed JSON reports, 10 checkpoints, and one summary JSON.
- All ten checkpoints loaded with `torch.load(..., weights_only=True)`; each state dict contains six tensors and exactly 129,600 scalars.
- All ten seeds used 1,200 optimizer steps and dataset seed 20261213.
- All ten seeds reached 100% train exact match.
- Train/OOD final-map hashes: 24 / 20, with no overlap.

## OOD result

Across ten seeds:

| Metric | Mean | Across-seed SD | 95% t interval |
|---|---:|---:|---:|
| OOD micro exact match | 57.58% | 5.88 pp | 53.38–61.78% |
| OOD map-macro exact match | 67.00% | 3.66 pp | 64.38–69.62% |
| Overwritten-key query exact match | 65.50% | 7.98 pp | 59.79–71.21% |
| Unmodified-key query exact match | 56.89% | 5.79 pp | 52.74–61.03% |

Per-fact-count mean OOD exact match:

| Unique facts | Mean |
|---:|---:|
| 2 | 73.75% |
| 4 | 79.38% |
| 8 | 73.44% |
| 16 | 59.53% |
| 32 | 48.91% |

The updated-key split contains 20 queries per seed; untouched-key contains 228 per seed. Therefore query-type rates have very different denominators and must not be interpreted as equally weighted map-level estimates. All seeds share the same fixed dataset seed (20261213), so the reported across-seed intervals quantify initialization/training-seed variation on this dataset, not variation across independently sampled datasets.

## Same-checkpoint inference controls

| Control | OOD micro exact | OOD map macro |
|---|---:|---:|
| Learned content read | 57.58% | 67.00% |
| Cyclically shuffled values | 0.40% | 0.22% |
| Query-code modulo-slot baseline (named `random_read` in code) | 6.09% | 12.98% |
| First-slot-only baseline (`position_only`) | 6.81% | 15.41% |
| Disabled read | 1.25% | 0.88% |
| No-write | 1.25% | 0.88% |

The `random_read` control is deterministic query-token modulo slot count, not stochastic random retrieval. The shuffled-values control cyclically rolls the value slots; it is not a random permutation.

## Interpretation

This run supports a learned key/query/value binding signal on the v4 synthetic latest-write-wins task: the learned read is substantially above the same-checkpoint controls, and both updated and untouched queries are above those controls.

The updated-key result (65.50%) is higher than the untouched-key result (56.89%), but the updated-key sample is much smaller. At 32 facts, mean exact match is 48.91%, showing a substantial capacity/generalization drop. The writer still uses a hand-coded exact-tensor-equality overwrite controller; the model is not learning a general write policy.

These results do not establish natural-language memory, general reasoning, or AGI, and v4 is not directly comparable to v3 or v5 because the task protocols differ.
