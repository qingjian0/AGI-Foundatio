# Architecture Search V2 — 100 additional candidates

## Scope
This is a second, additive portfolio. V1 remains unchanged. IDs are V2-001..V2-100. The 100 entries are blueprints, not yet executable models.

## Portfolio
Ten families receive ten candidates each: Transformer, recurrent, episodic memory, hierarchical memory, retrieval augmented, state-space, iterative reasoning, dynamic compute, mixture of experts, and hybrid. Each family varies its primary mechanism plus width, depth, and context profiles.

## Required engineering gates
1. Extend the candidate schema and compiler to accept V2 IDs and factor axes.
2. Implement every factor as a distinct runtime path; reject unsupported factors rather than silently mapping them to defaults.
3. Compile all 100 and audit exact formula-to-instantiated parameter counts.
4. Run forward/gradient/finiteness tests and factor-effect tests.
5. Only after G0 passes, run 100 × 3 seeds × 1,000 steps (300 jobs), matched data/protocol with V1.
6. Aggregate V1+V2 into a 200-candidate Pareto ranking. Do not compare raw scores across changed datasets or protocols.

## Evidence boundary
Manifest generation and identity uniqueness are the only claims established by this commit. No V2 candidate is represented as compiled, instantiated, trained, or ranked.
