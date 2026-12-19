# Candidate C v4 — repeated-key latest-write-wins pilot (2026-12-11)

## Verified run

Workflow: [48779679555](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48779679555)  
Artifact: [16521595545](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48779679555/artifacts/16521595545)  
ZIP SHA-256: `b2f80bfce60f1c185cd193bdd68ff2f4a048a5cef4678125b3ba9a4876bbbc53`

The workflow, contract tests, Ruff, ten-seed training, and artifact upload all completed successfully. The artifact was downloaded and independently checked.

## Protocol

- Protocol: `explicit-kv-overwrite-v4`; dataset seed 20261213.
- Ten initialization seeds: 17, 29, 43, 71, 101, 113, 127, 149, 173, 197.
- 1,200 steps per seed; learning rate 0.001.
- Exactly 129,600 trainable parameters.
- 65 printable ASCII key symbols and 65 value symbols.
- Train: 2/4/8 unique facts, 8 maps per count.
- OOD: 2/4/8/16/32 unique facts, 4 maps per count.
- Each map writes two successive updates to the same key. The final update is the correct answer for that key.
- Train/OOD map hashes are disjoint.
- All ten checkpoints passed `torch.load(weights_only=True)`; parameter count was 129,600 in every checkpoint.

## Results

All ten seeds reached 100% training exact match.

| Same-checkpoint inference mode | OOD exact | Map-macro exact |
|---|---:|---:|
| Learned content-addressed read | 57.34% | 66.88% |
| Shuffled values | 0.44% | 0.23% |
| Random slot | 6.09% | 12.98% |
| Position-only | 6.82% | 15.41% |
| Disabled / no-write | 1.29% | 0.94% |

Learned OOD exact by unique fact count:

| Unique facts | Exact |
|---:|---:|
| 2 | 73.75% |
| 4 | 79.38% |
| 8 | 73.44% |
| 16 | 59.22% |
| 32 | 48.59% |

## Interpretation

The latest-write-wins slot update passes unit and dataset contract tests. The ten-seed model fits the training protocol exactly and retains a large gap over shuffled-value, random, positional, disabled, and no-write controls.

Pooled OOD exact (57.34%) is close to Candidate C v3's 57.30% on the same 65-symbol space. Adding overwrite semantics therefore did not materially improve aggregate OOD generalization. The model has not yet been shown to generalize overwritten-key queries specifically: the first v4 artifact does not separate overwritten-key queries from untouched-key queries.

Follow-up workflow [48780514878](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48780514878) adds this split and remains in progress at report time. No conclusion about overwritten-key OOD accuracy is made until that artifact is inspected.
