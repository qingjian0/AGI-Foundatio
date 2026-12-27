# Copy/Lookup Control v3 — 12-Seed Replication — 2026-12-11

## Result

The 12-seed replication reproduces a large B-over-A advantage on the compositional copy/lookup control.

- Workflow: [Run 48736568961](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48736568961)
- Artifact: `16496732320`
- Artifact SHA-256: `059c14b7eda70b3df4a8916af5fd52baf0afe010fbbcd2daee67a818d9d00e79`
- 49 files: 24 JSON reports, 24 PyTorch checkpoints, one summary.
- All 24 checkpoints loaded successfully with `torch.load(..., weights_only=True)`.

## Protocol

- Candidates A and B, each with 129,600 trainable parameters.
- Seeds: 11, 17, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61.
- 8 training and 8 held-out prefix examples per seed and candidate.
- 500 optimizer steps, batch size 4, learning rate 0.001.
- Three-byte prompt prefix and at most two generated answer bytes.
- 12 seeds × 2 candidates = 24 model/seed cells.

## Results

| Candidate | Train exact match | Held-out exact match | Held-out correct |
|---|---:|---:|---:|
| A | 100% | 38.54% | 37/96 |
| B | 100% | 86.46% | 83/96 |

- Absolute held-out difference: **B +47.92 percentage points**.
- B won on all 12 matched seeds: 12 wins, 0 ties, 0 losses.
- Mean paired seed-level difference: +47.92 percentage points.
- Exploratory seed-bootstrap 95% interval: approximately +34.4 to +62.5 percentage points.

Per-seed held-out correct counts (A → B):
- 11: 1/8 → 8/8
- 17: 3/8 → 6/8
- 23: 7/8 → 8/8
- 29: 1/8 → 8/8
- 31: 4/8 → 5/8
- 37: 2/8 → 7/8
- 41: 3/8 → 6/8
- 43: 3/8 → 6/8
- 47: 3/8 → 7/8
- 53: 4/8 → 8/8
- 59: 5/8 → 7/8
- 61: 1/8 → 7/8

## Interpretation boundary

This is a **copy-generalization control**, not a hidden key/value associative-retrieval benchmark. The prompt directly contains the target symbol in its prefix; held-out examples change the prefix pattern while retaining the symbol-copy requirement. It tests whether the model can transfer a small compositional copy rule across prefixes.

The result is meaningful evidence that candidate B's architecture helps on this narrow control. It does not prove that B can retrieve a value from a key among multiple facts, bind arbitrary key/value pairs, or generalize to unseen maps. The separate fixed-map, four-fact permutation, and multi-map generalization experiments address those harder questions.

## Next comparison

Retain this as a positive control. The decisive next result is whether B beats A and No-Read on held-out random maps, with all candidates trained on the same multi-map examples and evaluated on disjoint maps. Do not use this copy-control score as an associative-retrieval score.
