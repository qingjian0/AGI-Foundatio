# Corpus audit pack — include token-budget evidence

Date: 2026-12-17

The acquired-mixture human-audit workflow now carries the three small, machine-generated reports from its exact verified source artifact into the audit pack:

- `expansion-audit.json`: tokenizer-based token totals, per-category quota coverage, unique-document count, exact duplicate removals, and source license-review statuses.
- `mixture-rebalance-plan.json`: deterministic quota-gap plan, marked planning-only and not training approval.
- `dynamic-mixture-plan.json`: phase-aware category sampling plan, marked planning-only and not training approval.

This avoids treating a successful 1.5 GB artifact download as sufficient evidence while leaving its actual token accounting inaccessible in the small audit artifact. The audit report continues to bind the sample to source run 49860814531 and artifact 17030259275. Human labels and rights review remain separate gates.
