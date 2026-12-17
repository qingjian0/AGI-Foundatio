# AGI-10M family-native candidate registry v2

## Purpose

The v1 registry remains an immutable historical catalogue. It gave all 25 architecture families the same nine generic factor keys, although the mechanisms differ. The v2 migration defines a family-specific search space before any candidate is sent to a compiler.

## Committed artifacts

- \`experiments/architecture-search/agi-10m-family-native-search-space-v2.json\`: family-specific native axes, value domains, deterministic sampling parameters, constraints, interaction rules, compiler outputs, readiness status, and semantic boundaries.
- \`scripts/generate_agi_10m_family_native_registry.py\`: deterministic generator and consistency checker.
- \`experiments/architecture-search/agi-10m-1000-family-native-registry-v2.json\`: generated v2 catalogue, 40 variants per family.
- \`tests/test_agi_10m_family_native_registry.py\`: counts, axis fidelity, uniqueness, constraints, and deterministic-reproduction checks.

## Generation design

Each native axis declares its values and a coprime cyclic stride. The generator samples 40 deterministic variants per family, preserves the v1 family allocation and provenance classes, and rejects missing required axes, duplicate factor vectors, duplicate IDs, and invalid family constraints.

The sampling method is a reproducible 40-point design, not a full factorial sweep. A factor value is a design choice, not proof that an implementation exists or is supported by the current PyTorch code.

## Parameter budget contract

Every candidate carries a 10,000,000 trainable-parameter target with a 1% tolerance. The future family compiler must solve the family-specific graph dimensions against this budget and report measured trainable parameters, active parameters per token, runtime memory, FLOPs, and execution cost separately. Runtime memory is not silently counted as trainable weights.

## Current status boundary

- 1,000 v2 family-native candidate specifications generated: 25 families × 40.
- Provenance allocation retained: 600 established, 200 theoretical, 200 original.
- Candidate-specific graph compilation: 0.
- Candidate-specific PyTorch instantiation: 0.
- Candidate-specific training runs: 0.
- The three existing exact-10M reference prototypes remain reference baselines; they do not turn their 120 related registry entries into compiled candidates.
- Theoretical and original families remain specification-only until their mechanisms and evaluation interfaces exist.

## Validation

Run:

\`\`\`bash
python scripts/generate_agi_10m_family_native_registry.py --check
python -m pytest -q tests/test_agi_10m_family_native_registry.py
\`\`\`

The architecture workflow runs the checker and tests on both push and pull-request events. This verifies the schema and generated catalogue only; compilation, parameter counting, training, and capability evaluation remain separate gates.
