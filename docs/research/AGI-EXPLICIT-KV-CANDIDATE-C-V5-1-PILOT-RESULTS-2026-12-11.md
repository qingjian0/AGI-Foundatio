# Candidate C v5.1 Randomized Schedule Pilot Results

Date: 2026-12-11

## Run provenance

- Workflow: Candidate C v5.1 one-seed full pilot
- GitHub Actions run: `48809595390`
- Commit: `659667b9c073986b22a290928f32e868166a024d`
- Artifact ID: `16538014161`
- Artifact: `explicit-kv-overwrite-v5-1-one-seed-pilot.zip`
- Artifact size: 526,771 bytes
- Artifact SHA-256: `fe741d3cc365b0e8551345f56e85619d6c3a071e9cce3ff7df488a7a165ce82e`
- Model seed: 17
- Dataset seed: 20261214
- Training steps: 1,200
- Learning rate: 0.001
- Trainable parameters: 129,600
- Training runtime reported by the runner: 1,871.88 seconds

The ZIP was downloaded and its SHA-256 was checked against the GitHub artifact digest. Its JSON report and summary were read from the downloaded archive.

## Dataset and split

- Training maps: 96
- Training queries: 1,440
- OOD maps: 32
- OOD queries: 480
- Training canonical schedule signatures: 96
- OOD canonical schedule signatures: 32
- Train/OOD signature intersection: 0
- Final-map hash overlap: 0
- Full write-history hash overlap: 0

The four fact-count buckets were 4, 8, 16, and 32. Each bucket included four update profiles: one randomly selected key updated once; one randomly selected key updated twice; two distinct randomly selected keys updated; and four distinct randomly selected keys updated. OOD signatures were held out at the complete event-sequence level.

## Main result

| Metric | Result |
|---|---:|
| Train exact match | 1,440 / 1,440 = 100% |
| OOD exact match | 480 / 480 = 100% |
| OOD map-macro exact match | 100% |
| Updated-key queries | 64 / 64 = 100% |
| Untouched-key queries | 416 / 416 = 100% |
| 4 facts | 32 / 32 = 100% |
| 8 facts | 64 / 64 = 100% |
| 16 facts | 128 / 128 = 100% |
| 32 facts | 256 / 256 = 100% |
| Final train loss | 0.00022884 |
| OOD learned loss | 0.00030435 |

## Same-checkpoint controls

All controls used the same trained checkpoint and the same 480 OOD queries.

| Read mode | Correct | OOD exact match |
|---|---:|---:|
| Learned content addressing | 480 / 480 | 100.00% |
| Latest slot | 32 / 480 | 6.67% |
| First slot | 32 / 480 | 6.67% |
| Random value permutation | 38 / 480 | 7.92% |
| Query-code modulo slot | 34 / 480 | 7.08% |
| Disabled | 8 / 480 | 1.67% |
| No write | 8 / 480 | 1.67% |

The learned reader substantially outperformed simple first/last-slot access and the tested retrieval-disruption controls on this pilot distribution.

## Interpretation and limitations

This is one model initialization on one generated dataset. It is a pilot result, not a multi-seed estimate. The 32 OOD signatures cover the held-out schedules sampled for this run, not every legal schedule.

The benchmark uses synthetic byte-symbol keys and values. The overwrite controller locates existing slots using exact tensor equality; this is deterministic explicit write control, not a learned write-addressing policy. Therefore this result does not establish natural-language memory, broad algorithmic generalization, or general reasoning.

The v5.1 result must not be ranked directly against v4 or v5 as if the data distributions and protocols were identical.

## Next replication

The follow-up matrix uses 10 model seeds crossed with 3 independent dataset seeds (30 runs). Each run preserves the 129,600-parameter budget and evaluates learned retrieval against the same-checkpoint latest-slot baseline. The matrix reports each model/data-seed pair separately; no pooled claim should be made until all artifacts are downloaded and audited.
