# AGI-10M factor-grid audit — S4 design boundary

**Scope:** audit the existing 1,000-entry registry without changing candidate identity or claiming model implementation.

## Verified result

The catalogue is balanced by family count, but it is **not** a matched cross-family factorial design:

- 25 architecture families × 40 candidates per family = 1,000 entries.
- Each family has 40 unique factor vectors.
- All 1,000 factor vectors are unique across the complete catalogue.
- No factor vector is shared by two different families.
- Therefore there are zero matched cross-family factor vectors.

The earlier interpretation that 40 factor templates repeat across all 25 families was incorrect. The audit script, test, and report now encode the verified result.

## Consequence for architecture comparisons

A direct comparison of family averages would mix architecture-family effects with different factor combinations. For example, a Transformer candidate and an RWKV candidate do not currently share an identical factor vector. A measured difference could therefore come from the core family, the factor choices, or their interaction.

The current 1,000-entry list is useful as a broad exploratory catalogue, but it cannot yet support clean matched family-effect estimates.

## Corrected S4 compiler and experiment contract

Build a new matched design with two distinct factor layers:

1. **Cross-family controls:** parameters that can be defined comparably across families, such as trainable-parameter budget, context budget, training tokens, optimizer, seed, data split, and evaluation suite.
2. **Family-native mechanisms:** architecture-specific choices such as attention form, state-space scan, RWKV time-mixing, convolution kernel, world-model latent transition, causal intervention operator, or workspace routing. These must remain native to each family rather than being forced into one universal module.

Then create family-aware candidate builders. Each builder must declare which factor axes are applicable, not applicable, or require a native translation. A matched comparison should pair candidates only when the shared controls and declared comparable factors agree.

## Evidence boundary

This audit records:

- 1,000 catalogue entries checked;
- 25 families with 40 candidates each;
- 1,000 unique factor vectors;
- 0 cross-family matched factor vectors;
- 0 candidate-specific graphs compiled by this audit;
- 0 candidate models instantiated by this audit;
- 0 candidate training runs.

## Reproduction

```bash
python scripts/audit_agi_10m_factor_grid.py
python -m pytest -q tests/test_agi_10m_factor_grid.py
```

## Family-native factor applicability audit (2026-12-18)

The successful Architecture validation run **50268070039** produced the current factor-applicability report:

- 25 families × 40 candidates = 1,000 catalogue rows.
- The shared nine-key generic vector creates 9,000 generic factor slots.
- **2,320 slots (25.7778%) are ignored** by the corresponding family contract.
- **960 of 1,000 candidates** contain at least one ignored generic factor slot.
- **4,880 family-native axis slots** are absent from the existing catalogue rows.
- The applicability audit itself compiled 0 candidate-specific graphs, instantiated 0 candidate models, and trained 0 candidates.

The last three counts describe this audit's migration scope, not the separate selected-reference readiness report. In the same successful run, the readiness report found four selected candidate variants compiled, instantiated, and runtime-validated; 996 of the 1,000 catalogue variants remain schema-generated only.

The machine report is attached to Architecture run 50268070039 as artifact 17213682623. A generic factor value is not evidence that a family implements that mechanism. The current registry remains a search-space catalogue, not a runnable 1,000-model portfolio.
