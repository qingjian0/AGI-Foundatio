# Candidate C v5.2 Multi-byte Sequence Memory — Implementation Status

Date: 2026-12-11  
Status: implementation and smoke-validation stage; full 3×3 experiment pending.

## Objective

Extend Candidate C v5.1 from one-byte Value classification to autoregressive retrieval of variable-length byte sequences while retaining the exact 129,600 trainable-parameter budget.

## Model design

- Reuse v5.1 byte embedding/output matrix, recurrent matrix, key/query/value encoders, and value decoder.
- Add no trainable parameters.
- Preserve deterministic exact-key latest-write-wins slot replacement from v5.1.
- Encode retrieved Value state and generate bytes autoregressively.
- Use byte ID 0 as EOS; generated payload is limited to 16 bytes.
- Teacher-forced inputs are shifted right: first logit is predicted from retrieved memory; subsequent steps consume the preceding target byte.
- Loss is masked after each example's EOS target.

## Synthetic data protocol

- Keys are four-byte ASCII identifiers in the `K000`–`K999` family.
- Values are ASCII or UTF-8 strings with 2–16 encoded bytes.
- Each map has 2, 4, or 8 facts and one latest-write update to a randomly selected existing key.
- Training maps use 4 facts; OOD maps use 2/4/8 fact buckets.
- Train and OOD maps use separate deterministic data seeds and final-map SHA-256 disjointness is asserted.
- Each batched value is padded to a fixed 16-byte input width. This prevents the same value representation from depending on unrelated examples' lengths in the batch.

## Experiment matrix

Nine independent cells:
- Model seeds: 17, 29, 43.
- Dataset seeds: 20261215, 20261216, 20261217.
- 1,200 optimizer steps per cell.
- 128 training maps and 32 OOD maps per fact-count bucket.
- Each cell saves its own checkpoint and JSON report, then independently reloads the checkpoint with `weights_only=True` and checks the 129,600 parameter count.

The GitHub Actions matrix runs at most three cells concurrently. Each cell uploads its report and checkpoint separately.

## Metrics

- Exact sequence match overall.
- ASCII vs UTF-8 exact match.
- Exact match by UTF-8 byte length.
- Updated-key vs untouched-key exact match.
- Six controls: shuffled Value slots, first slot, latest slot, query modulo slot, disabled retrieval, and no-write.
- Train/OOD final-map hashes and checkpoint reload status.

## Promotion gates

Retain the v5.2 plan's strict criteria:
- Overall OOD sequence EM at least 95%.
- Every UTF-8 byte-length bucket at least 90%.
- ASCII and UTF-8 each at least 90%.
- Every update/query condition at least 90%.
- Each negative control at most 15%.
- All nine checkpoints load and report exactly 129,600 trainable parameters.

A failed gate blocks promotion; do not average away a failed length, encoding, or update bucket.

## CI history and current evidence

- The first CI attempt found a literal escaped-newline SyntaxError in the initial source edit. The source was rewritten with valid Python; a subsequent contract run passed.
- The next CI attempt passed all 24 selected memory tests but failed Ruff's import-order check in the new test file. The import spacing was corrected.
- The runner was subsequently repaired and strengthened with fixed-width 16-byte padding, per-query-type metrics, and broader UTF-8 length coverage.
- The current workflow includes contract tests, Ruff, a one-cell smoke run, then the full 3×3 matrix. Fresh completion status must be taken from the Actions run and artifacts; no full experiment result is asserted in this document.

## Interpretation boundary

This is a controlled synthetic associative-memory benchmark. Even a full pass would establish sequence retrieval under this task distribution, not natural-language long-term memory, semantic paraphrase retrieval, learned write addressing, or general intelligence. Write addressing still uses exact equality of encoded keys. Those capabilities require separate experiments.
