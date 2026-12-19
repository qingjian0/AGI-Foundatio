# AGI-10M family-native architecture contracts

**Target:** 10,000,000 trainable parameters.  
**Registry:** 1,000 catalog entries across 25 families.  
**Purpose:** prevent false-positive compilation by requiring explicit family-native mechanism contracts.

## Readiness audit

| Readiness status | Families | Candidate entries | Meaning |
|---|---:|---:|---|
| Exact 10M reference prototype | 3 | 120 | A family-level 10M reference exists; none of the 120 factor variants is thereby individually implemented. |
| Legacy module available; 10M adapter required | 5 | 200 | Related native modules exist on the older research branch, but they are not wired into the current 10M registry compiler. |
| Component available; family wrapper required | 1 | 40 | Linear attention exists as a Transformer component, not as a complete standalone family implementation. |
| Native module required | 6 | 240 | The inspected legacy stack has no family-native module. |
| Theory specification required | 5 | 200 | Theoretical families need executable mathematical and runtime contracts before compilation. |
| Original hypothesis specification required | 5 | 200 | Original AGI mechanisms need operational definitions and tests before compilation. |

The counts above describe *family-level readiness*, not runnable candidate counts. Candidate-specific compiled, instantiated, runtime-validated, and trained counts remain zero in this report.

## Family-specific semantic boundaries

The machine-readable contract in `experiments/architecture-search/agi-10m-family-contracts-v1.json` defines, for every family:

- its native core mechanism;
- the current or legacy reference implementation, if one exists;
- the mechanisms actually present in that reference;
- semantic mismatches that must not be silently mapped;
- the next implementation and validation gate.

Examples:

- T10 is a one-block, three-head causal Transformer reference with a 711-wide hidden state and 5,473-wide feed-forward layer. It has exactly 10M trainable parameters, but does not represent all 40 Transformer candidates.
- The legacy SSM scan is a selective state-space reference, not an assertion of full Mamba/S4 fidelity.
- Linear attention is available as an attention component, not proof that RetNet, GLA, and DeltaNet have all been implemented.
- A conventional RNN is not an RWKV implementation.
- A recurrent language model is not a world model without latent prediction objectives and rollout evaluation.
- A generic learned router is not an active-inference or global-workspace implementation.
- Theoretical and original families remain specification work until equations, interfaces, and falsifiable tests exist.

## Required candidate lifecycle

`catalogued → specified → compiled → instantiated → runtime_validated → trained → evaluated`

Every transition must have its own report and evidence. The compiler must reject unsupported factor combinations rather than replacing them with a generic recurrent core.

## Reproduction

```bash
python scripts/audit_agi_10m_family_contracts.py
python -m pytest -q tests/test_agi_10m_family_contracts.py
```
