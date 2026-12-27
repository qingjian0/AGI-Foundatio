# G4 retrieval stress benchmark v0.3

Date: 2026-12-12

## Purpose

This increment implements the evidence-first prerequisite in
`ARCHITECTURE-RESEARCH-PLAN-V2.md`. It does not expand the neural candidate
catalog or promote a model. It creates a reproducible, inspectable retrieval
stress suite and checks the task generator with independent symbolic and
oracle controls before any HIE/EPI/fusion comparison.

## Protocol

- Fact counts: 4, 8, 12, 16, 24, 32.
- Keys: multi-character identifiers (`K000`–`K063`); key-OOD uses a disjoint
  `U000`–`U063` namespace.
- Values: mixed numeric, alphanumeric, punctuation, and UTF-8 strings.
- Splits:
  - `train`: training key namespace and first assignment partition.
  - `assignment_ood`: same key namespace and value vocabulary, disjoint
    key-value assignments.
  - `key_ood`: disjoint key namespace.
  - `format_ood`: paired with assignment OOD; same facts and target, alternate
    prompt surface format.
  - `unknown_ood`: absent query key; target is `UNKNOWN`.
- Each split has the same fact-count grid and deterministic sample IDs.
- Every example records fact count, target position/key/value, assignment
  hashes, and canonical example SHA-256.

## Mandatory controls

The symbolic parser reads the prompt and looks up the query key without using
target metadata. The oracle control reads the known target metadata. Both must
achieve 100% exact match on every split, including UTF-8 values and unknown
queries. A failure blocks neural training because it indicates a benchmark,
parser, or target-contract defect.

## Decision gates

1. Confirm the workflow passes and inspect the uploaded JSON manifest.
2. Add randomized repeated-value, near-duplicate-key, and multi-hop cases.
3. Integrate the benchmark with the inference-complete B0–B3 locator/copy
   runner; require an overfit smoke before any multi-seed experiment.
4. Only after the mechanism gate passes, compare HIE-005, EPI-005, a small
   Transformer control, and a parameter-matched HIE+EPI fusion.

## Non-claims

This workflow validates synthetic benchmark construction and deterministic
baselines only. It does not train a neural model, produce an architecture
ranking, establish Chinese/English transfer, or select a foundation-model
architecture.
