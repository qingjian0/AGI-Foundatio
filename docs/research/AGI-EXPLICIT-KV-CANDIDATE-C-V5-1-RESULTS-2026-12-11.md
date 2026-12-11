# Candidate C v5.1 randomized schedule validation — 2026-12-11

## Run provenance

- Workflow: [48791095411](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48791095411)
- Branch: `research/candidate-c-v5-1-implementation`
- Protocol: `explicit-kv-overwrite-v5.1`
- Model seeds: 17, 29, 43
- Dataset seeds: 20261215, 20261216, 20261217
- Total cells: 9 (3 model seeds × 3 independently generated datasets)
- Steps per cell: 1,200
- Learning rate: 0.001
- Train examples per cell: 896
- OOD examples per cell: 1,472
- OOD fact counts: 2, 4, 8, 16, 32
- OOD update profiles: interleaved double update to one key, interleaved updates to two distinct keys, and interleaved updates to four distinct keys
- Train/OOD final-map hashes and write-history hashes are disjoint in every cell.
- Train/OOD structural schedule signatures are disjoint; each dataset replica has 33 train signatures and 54 OOD signatures.
- All nine checkpoint files were loaded with `torch.load(..., weights_only=True)`; each contains exactly 129,600 trainable parameters.

Artifacts:
- Dataset seed 20261215: `16525138561`
- Dataset seed 20261216: `16525862563`
- Dataset seed 20261217: `16526069762`

## Results

**All 9/9 model-dataset cells achieved 100% train exact match and 100% OOD exact match.**

| Dataset seed | Model seed | Train EM | OOD EM | OOD map macro | Updated-key EM | Untouched-key EM | Parameters |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261215 | 17 | 100% | **100%** | 100% | 100% | 100% | 129,600 |
| 20261215 | 29 | 100% | **100%** | 100% | 100% | 100% | 129,600 |
| 20261215 | 43 | 100% | **100%** | 100% | 100% | 100% | 129,600 |
| 20261216 | 17 | 100% | **100%** | 100% | 100% | 100% | 129,600 |
| 20261216 | 29 | 100% | **100%** | 100% | 100% | 100% | 129,600 |
| 20261216 | 43 | 100% | **100%** | 100% | 100% | 100% | 129,600 |
| 20261217 | 17 | 100% | **100%** | 100% | 100% | 100% | 129,600 |
| 20261217 | 29 | 100% | **100%** | 100% | 100% | 100% | 129,600 |
| 20261217 | 43 | 100% | **100%** | 100% | 100% | 100% | 129,600 |

Across nine cells this is 8,064 training examples and 13,248 OOD examples evaluated, with zero exact-match errors.

Every OOD fact-count stratum (2/4/8/16/32) and every OOD update profile reached 100% exact match. Both updated and untouched keys were retrieved perfectly, including overwrite histories that changed one, two, or four keys.

## Negative controls

Mean OOD exact match across the nine cells:

| Read/control mode | OOD exact match |
|---|---:|
| Learned content-addressed read | **100.00%** |
| Per-map shuffled value slots | 5.91% |
| Query-code modulo slot | 7.70% |
| First slot | 7.61% |
| Latest occupied slot | 7.61% |
| Disabled | 1.64% |
| No write | 1.64% |

The shuffled-values control uses a deterministic, recorded, non-identity permutation per map; it is not the previous cyclic-roll control. The first/last-slot and query-modulo controls test position and simple query-code heuristics. The large gap supports learned key/value binding rather than fixed-position, recency, or value-order shortcuts.

## Training and schedule audit

- Primary objective: query-count-weighted loss.
- Group-balanced loss is recorded as a diagnostic, not used as the primary optimizer objective.
- Group sample counts and per-signature query exposures are recorded.
- Query insertion positions and update-target insertion positions are recorded.
- Per-schedule-signature metrics are included in each seed report.
- The schedule pool is generated before byte keys and values; full ordered signatures include append events and update-target key indices.
- The train and OOD schedule-signature sets are disjoint.
- The model checkpoint round-trip confirms the exact 129,600-parameter budget.

## Decision

**Candidate C v5.1 passes this structured associative-memory mechanism gate.** It is currently the strongest verified memory result in this research program: exact OOD retrieval and latest-write-wins behavior across three model seeds and three separately generated datasets, with position/value-shuffle controls near chance.

This is not a general-language memory or AGI result.

## Important mechanism boundary

The learned component is the content-addressed read: the query representation scores stored key representations and retrieves the associated value representation.

The write controller still uses exact equality of encoded key vectors to determine whether a key already exists and should be overwritten. Therefore, the result demonstrates a learned neural read over a deterministic latest-write-wins memory controller; it does **not** demonstrate learned write-address discovery or autonomous memory formation.

The benchmark also remains synthetic:
- keys are single-byte symbols from a 16-symbol alphabet and values are single-byte ASCII symbols;
- the current `value_decoder` emits one byte per read; it is not an autoregressive sequence decoder and has no learned EOS/length prediction;
- there are no paraphrased or semantically described keys;
- no natural-language conflict resolution is tested;
- no persistent multi-session memory lifecycle is tested;
- the 32-fact ceiling is not a long-context stress test.

## Next research gates

1. Add a v5.2 sequence decoder for multi-byte values (teacher-forced byte targets plus EOS), then test variable-length ASCII and UTF-8 payloads; expand keys to multi-character and Unicode strings.
2. Add semantically equivalent query descriptions and controlled key paraphrases; separate exact symbolic lookup from semantic retrieval.
3. Test learned write-addressing separately from the deterministic equality-based overwrite controller.
4. Test memory growth, eviction, deletion, collision handling, and repeated conflicting updates.
5. Integrate the memory mechanism into representative architecture candidates only after parameter-matched ablations.
6. Preserve all nine checkpoints and evaluate them on a new, independently generated benchmark family before making any broad capability claim.
