# G4.1 multi-key UTF-8 pointer-label utilities

Date: 2026-12-12

This increment adds a separately testable label/parser layer for the v0.3
retrieval stress benchmark. It does not claim that a neural model has learned
32-fact retrieval.

## Implemented

- Parse canonical and alternate benchmark prompt formats.
- Parse multi-character keys and up to 32 facts.
- Resolve the target by query key and optional expected fact index, not by
  searching for a value string. Repeated values are therefore unambiguous.
- Calculate source spans in UTF-8 bytes, including multi-byte values.
- Generate absent multi-character query keys in both prompt formats.
- Standardize position output as two-digit hexadecimal (P00–P1F) and retain
  explicit UNKNOWN handling.

## Validation

Six tests cover the 32nd fact, duplicate values, UTF-8 byte offsets, both
unknown-query formats, output encoding, duplicate keys, and index mismatch.

## Remaining integration gates

1. Wire these utilities into the B0–B3 trainer and inference evaluator.
2. Raise locator output classes from 12 to 32 and value span limits to the
   measured UTF-8 byte-length maximum.
3. Measure complete prompt byte lengths against each candidate context.
   The legacy 128-byte context is not assumed to fit 32-fact prompts.
4. Run an overfit smoke with complete prompts, then the 3-seed ablation.
