# AGI-10M factor-grid audit — S4 design boundary

**Scope:** audit the existing 1,000-entry registry without changing candidate identity or claiming model implementation.

## Result

The catalogue has a useful balanced structure:

- 25 architecture families × 40 factor templates = 1,000 candidate entries.
- The 40 factor vectors are repeated once in every one of the 25 families.
- Every family therefore has 40 candidates and every factor template has 25 family instances.
- Candidate IDs and family-plus-factor signatures remain unique.

This means the registry is best interpreted as a **cross-family factorial comparison design**, not as 1,000 unrelated parameterized architectures. It can support controlled comparisons of family effects under a shared set of factor templates.

## Important semantic boundary

The same generic factor name does not guarantee the same executable mechanism across families. For example, an `attention` factor in a Transformer, RWKV, convolutional model, world model, or liquid network cannot be wired to the same module by default. Likewise, `memory`, `routing`, and `state_update` require family-specific semantics.

Therefore this audit deliberately records:

- 1,000 catalogue entries audited;
- 40 shared factor templates identified;
- 0 candidate-specific graphs compiled by this audit;
- 0 candidate models instantiated by this audit;
- 0 candidate training runs.

## S4 compiler contract

The next compiler layer must use two explicit stages:

1. **Family mechanism builder:** one builder per family, with a declared core topology and native mechanisms. The builder must reject unsupported factor combinations rather than silently substitute another architecture.
2. **Factor application and budget solver:** apply only the factors declared meaningful for that family, solve dimensions against the 10,000,000 trainable-parameter target, then instantiate the actual PyTorch module and compare measured parameter count with the formula.

Every candidate report must include candidate ID, family, factor template ID, applied factors, ignored/not-applicable factors, exact formula count, measured trainable count, runtime-state size, forward/backward result, mechanism-fidelity tests, and status.

## Promotion gates

A candidate becomes `compiled` only after graph construction; `instantiated` only after actual module construction and parameter audit; `runtime_validated` only after forward/backward and family-specific mechanism tests; and `trained` only after a recorded training run. These statuses must never be collapsed into one boolean.

## Reproduction

```bash
python scripts/audit_agi_10m_factor_grid.py
python -m pytest -q tests/test_agi_10m_factor_grid.py
```
