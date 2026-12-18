# AGI-10M family-specific factor schema

## Why this schema is required

The current 1,000-entry registry assigns the same nine generic factor keys to all 25 architecture families:

`attention, memory, routing, position, depth, context, norm, state_update, inner_expansion_ratio`.

Those keys are not semantically interchangeable across families. For example, a Transformer needs explicit head count and attention implementation; an RWKV candidate needs time-mix/channel-mix and decay semantics; a world model needs latent transition and prediction-target definitions; a causal-structural candidate needs a graph, structural mechanisms, and intervention operators.

A universal factor vector can therefore create the appearance of systematic variation while leaving the family-native mechanism unspecified.

## New contract

`experiments/architecture-search/agi-10m-family-factor-schema-v1.json` defines for each family:

- applicable generic factors;
- optional generic factors;
- required native axes that are currently absent from the registry;
- compiler outputs that must be explicitly declared.

The schema is a migration contract, not a claim that the existing 1,000 candidates have already been repaired.

## Audit

Run:

```bash
python scripts/audit_agi_10m_factor_applicability.py
python -m pytest -q tests/test_agi_10m_factor_applicability.py
```

The generated report counts ignored generic-factor slots and missing native-axis slots per family. A candidate cannot enter compilation while required native axes remain absent. A compiler must reject unsupported or semantically irrelevant generic factors instead of silently mapping them onto another mechanism.

## Next migration sequence

1. Preserve the existing registry as immutable v1 historical metadata.
2. Generate a v2 candidate registry with family-native axes and provenance for every value.
3. Require factor-level design metadata: value domain, sampling method, constraints, and interaction rules.
4. Validate each family-specific schema before generating candidate IDs.
5. Only then run candidate compilation, exact parameter auditing, runtime tests, and matched-budget training.

## Measured migration gap (2026-12-18)

The successful Architecture validation run **50268070039** quantified the difference between universal factor slots and the required family-native schema:

| Measure | Result |
|---|---:|
| Catalogue candidates | 1,000 |
| Architecture families | 25 |
| Generic factor slots | 9,000 |
| Ignored generic factor slots | 2,320 (25.7778%) |
| Candidates with at least one ignored generic slot | 960 |
| Missing family-native axis slots | 4,880 |

These are catalogue/schema coverage counts. They do not mean 4,880 trained or implemented components. The generated audit lists missing axes by family; preserve the v1 catalogue as historical metadata and use the v2 family-native registry for future candidate generation.

The same run's separate readiness report validated four selected candidate variants (three ordinary runtime smokes and one extended RWKV runtime check); 996 catalogue rows remain schema-generated only. The factor-applicability report itself compiled/instantiated/trained zero candidate rows. These scopes must not be collapsed into a single success count.

Artifact: [Architecture validation 50268070039](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50268070039)
