# Candidate C v4 — overwritten-key versus untouched-key audit

Date: 2026-12-11
Workflow: `48780514878`
Artifact: `16520696434`
Protocol: `explicit-kv-overwrite-v4`
Dataset seed: `20261213`

## Independently checked artifact

The artifact contains ten per-seed JSON reports, ten model checkpoints, and a summary. All ten checkpoints were loaded with `torch.load(..., weights_only=True)`. Each checkpoint report declares 129,600 trainable parameters and 1,200 optimizer steps. All ten seeds passed the 100% training exact-match gate.

The ten reports contain 24 unique training map hashes and 20 unique OOD map hashes; their intersection is empty.

## Query-type results

Pooled counts across ten seeds:

| Query type | Correct | Total | Pooled exact |
|---|---:|---:|---:|
| Overwritten key | 131 | 200 | 65.50% |
| Unmodified key | 1,297 | 2,280 | 56.89% |
| All queries | 1,428 | 2,480 | 57.58% |

Mean per-seed exact-match rates:

| Query type | Mean | Seed SD | 95% t interval (df=9) |
|---|---:|---:|---:|
| Overwritten key | 65.50% | 7.98 pp | 59.79%–71.21% |
| Unmodified key | 56.89% | 5.79 pp | 52.74%–61.03% |
| All queries | 57.58% | 5.88 pp | 53.38%–61.78% |

The overwritten-key rate is 8.61 percentage points higher than the untouched-key rate in this fixed v4 protocol. This is descriptive evidence, not a causal estimate: the query classes have different denominators and the maps have a fixed update schedule.

## Same-checkpoint controls

| Inference mode | OOD exact | Map-macro exact |
|---|---:|---:|
| Learned content read | 57.58% | 67.00% |
| Shuffled values | 0.40% | 0.22% |
| Deterministic query-code slot baseline | 6.09% | 12.98% |
| Position-only | 6.81% | 15.41% |
| Disabled / no-write | 1.25% | 0.87% |

The control names are implementation-specific. The query-code slot baseline is deterministic, not stochastic random sampling; shuffled values are a deterministic cyclic corruption.

## By unique fact count

| Unique facts | Learned exact |
|---:|---:|
| 2 | 73.75% |
| 4 | 79.38% |
| 8 | 73.44% |
| 16 | 59.53% |
| 32 | 48.91% |

Performance still degrades at larger memory sizes. The updated-key advantage does not establish reliable overwrite memory.

## Interpretation

The model can fit the v4 training maps and has a clear binding-sensitive OOD signal. It also retrieves overwritten-key queries at a higher rate than untouched-key queries in this dataset. However, 34.5% of overwritten-key OOD queries remain incorrect, and the protocol has only one overwritten key per map, exactly two updates, and both updates at the end of the write stream.

The next experiment should vary update position, number of updated keys, update count, and update schedule signatures. It should include maps with no updates, updates interleaved with new-key writes, and held-out schedule patterns. Updated-key and untouched-key metrics must remain separate.

This benchmark measures a synthetic KV memory mechanism only. It does not establish natural-language memory, long-context language understanding, or general intelligence.


## Re-run reproducibility check

The earlier v4 run `48779679555` (artifact `16521595545`) was downloaded and compared with the query-type follow-up run `48780514878` (artifact `16520696434`).

- Earlier run: 1,422 / 2,480 correct = 57.34%.
- Query-type follow-up: 1,428 / 2,480 correct = 57.58%.
- Difference: 6 predictions, or 0.24 percentage points.
- Both runs used the same ten initialization seeds, dataset seed, model size, and nominal training configuration.
- The query-type instrumentation did not alter the optimizer loop, but CPU training was not configured with an explicit deterministic-algorithm guarantee.

The difference is small but demonstrates that reruns are not bitwise reproducible under the current workflow. Treat the per-seed confidence intervals as variation across initialization seeds for a single run, not as a complete estimate of both seed and execution variability. V5 should record deterministic backend settings, thread counts, package versions, and run-level repeat experiments on at least a subset of seeds.
