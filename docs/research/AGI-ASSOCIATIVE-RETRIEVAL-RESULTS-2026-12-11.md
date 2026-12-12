# Associative retrieval results — 2026-12-11

## Scope

This report records two completed CPU experiments on the `research/agi-100m-from-scratch-v1` branch. Both use 129,600-parameter candidates. These are synthetic diagnostic tasks, not full-scale pretraining or evidence of general intelligence.

## Four-fact fixed-map permutation test

- Workflow: [Run 48735256671](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48735256671)
- Artifact: `16499425949`, `four-fact-retrieval-permutation-v1`
- Artifact SHA-256: `67f3f3dd9fa6d589f5cc5bfe73aea18d8c254c08583943b186b9836018e5e3f4`
- Protocol: one fixed map with four key/value pairs; two training fact orders; four held-out fact orders; 8 train prompts and 16 held-out prompts per cell; 1,200 full-batch optimizer steps; five seeds (17, 29, 43, 71, 101) per variant.
- All 15 checkpoints loaded successfully with `torch.load(..., weights_only=True)`.

| Variant | Train Exact Match (mean) | Held-out order Exact Match (mean) | Train-fit cells | Held-out 100% cells |
|---|---:|---:|---:|---:|
| recurrent-a | 70.00% | 68.75% | 3/5 | 2/5 |
| memory-b | 70.00% | 63.75% | 3/5 | 2/5 |
| memory-no-read | 60.00% | 55.00% | 1/5 | 0/5 |
| Overall | 66.67% | 62.50% | 7/15 | 4/15 |

Among cells that passed the 100% training-fit gate, held-out-order means were 97.92% for recurrent-a (3 cells), 89.58% for memory-b (3 cells), and 81.25% for memory-no-read (1 cell).

**Interpretation:** some initializations can learn this single fixed mapping and preserve it under fact-order permutations. The test contains only one unique mapping, so it does not test learning a reusable key/value retrieval rule across new maps. The fit-gated subset is small; no architecture promotion follows.

## Four-fact multi-map meta-generalization

- Workflow: [Run 48735674327](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48735674327)
- Artifact: `16498378207`, `retrieval-meta-generalization-v1`
- Artifact SHA-256: `de8526ba880a8eab51703ffddd7470a471365b0e4ce0b720039d081bf071d5ce`
- Protocol: 64 training maps (256 queries), 16 held-out maps (64 queries), four facts per map, 2,400 optimizer steps, batch size 4, five seeds per variant.
- The runner constructs train and OOD maps from separate deterministic seeds and rejects any overlapping map signatures before training. An independent reconstruction found 64 unique train maps, 16 unique OOD maps, and zero overlap.
- All 15 checkpoints loaded successfully with `torch.load(..., weights_only=True)`.

| Variant | Train Exact Match (mean) | OOD Exact Match (mean) | OOD map-macro mean |
|---|---:|---:|---:|
| recurrent-a | 3.91% | 3.44% | 3.44% |
| memory-b | 6.17% | 5.63% | 5.63% |
| memory-no-read | 6.41% | 6.56% | 6.56% |
| Overall | 5.50% | 5.21% | 5.21% |

Each cell produced the same OOD prediction for all 64 queries in that cell (a constant one- or two-byte output). This is prediction collapse, not key-conditioned retrieval.

**Baseline clarification:** the runner reports a 25% `random_fact_value_baseline`, which corresponds to choosing one of the four values already present in a map uniformly at random. A separate uniform guess over the full 16-symbol value alphabet is 6.25%. These baselines answer different questions and should both be reported in future summaries; 25% should not be presented as the only generic chance baseline.

**Interpretation:** none of the variants learned to fit the 64 training maps. OOD performance therefore cannot be interpreted as successful generalization. The memory reader did not show a measurable advantage over the no-read control on this run.

## Reproducibility and limitations

- The four-fact permutation artifact contains 15 per-cell JSON reports and 15 checkpoints.
- The multi-map artifact contains 15 per-cell JSON reports and 15 checkpoints.
- The reported means are averages over five initialization seeds, not confidence intervals over a large independent population of maps.
- The multi-map OOD split has 16 unique maps; each map contributes four queries. The map, not each query independently, is the primary generalization unit.
- These tasks use short synthetic byte-level prompts and do not establish natural-language retrieval, long-context memory, or general reasoning.

## Next experiment gate

1. Keep the current candidates unselected.
2. Add an easier compact key/value task with short single-byte keys and values, and retain a prompt-only symbolic oracle.
3. Report key localization, value-copy accuracy, answer-stop accuracy, and exact match separately.
4. Add both chance baselines (uniform over the value alphabet and uniform over values present in the map).
5. Require the training fit gate to pass before interpreting OOD scores; increase training exposure only after verifying prompt construction, target alignment, and optimization diagnostics.
