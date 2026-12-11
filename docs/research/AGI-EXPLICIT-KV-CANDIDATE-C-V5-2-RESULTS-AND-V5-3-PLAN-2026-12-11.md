# Candidate C v5.2 Full Matrix Results and v5.3 Diagnostic Plan

Date: 2026-12-11

## Run provenance

- Pull request: [#40](https://github.com/qingjian0/AGI-Foundatio/pull/40), remains Draft.
- Branch: `research/candidate-c-v5-2-multibyte`
- Head tested: `f2ac8534c3a0375ded249f642285c50e3592da3b`
- Workflow: [48818900580](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48818900580)
- Contract tests: passed.
- Ruff: passed.
- One-cell smoke and checkpoint round-trip: passed.
- Full matrix: all 9/9 cells completed and uploaded artifacts.
- Matrix: model seeds 17/29/43 × data seeds 20261215/20261216/20261217.
- Each cell: 1,200 optimizer steps, 128 training maps, 32 OOD maps per fact-count bucket (2/4/8).
- Each cell: exactly 129,600 trainable parameters and checkpoint reload passed.

## Full matrix results

| Data seed | Model seed | Train sequence EM | OOD sequence EM | OOD exact correct / examples |
|---:|---:|---:|---:|---:|
| 20261215 | 17 | 0.78% | 0.00% | 0 / 96 |
| 20261215 | 29 | 6.25% | 0.00% | 0 / 96 |
| 20261215 | 43 | 6.25% | 0.00% | 0 / 96 |
| 20261216 | 17 | 7.81% | 0.00% | 0 / 96 |
| 20261216 | 29 | 1.56% | 1.04% | 1 / 96 |
| 20261216 | 43 | 7.03% | 0.00% | 0 / 96 |
| 20261217 | 17 | 3.12% | 0.00% | 0 / 96 |
| 20261217 | 29 | 7.81% | 0.00% | 0 / 96 |
| 20261217 | 43 | 3.91% | 2.08% | 2 / 96 |

Aggregate:
- Train exact match: 57/1,152 = 4.95%.
- OOD exact match: 3/864 = 0.35%.
- ASCII OOD: 0/456 = 0%.
- UTF-8 OOD: 3/408 = 0.74%.
- Updated-key OOD: 2/432 = 0.46%.
- Untouched-key OOD: 1/432 = 0.23%.
- All nine checkpoints reloaded successfully; all report 129,600 parameters.

Negative controls, pooled over all nine cells (864 OOD examples per control):
- Shuffled values: 2/864 = 0.23%.
- Query modulo slot: 1/864 = 0.12%.
- First slot: 0/864.
- Latest slot: 0/864.
- Disabled retrieval: 0/864.
- No write: 0/864.

The learned read is not meaningfully above the controls because its OOD exact match is only 3/864. These values are a failure result, not evidence of successful multi-byte retrieval.

## Promotion decision

**Candidate C v5.2 does not pass promotion.** Required OOD EM was at least 95%; observed pooled OOD EM was 0.35%. Train EM was also only 4.95%, so the immediate failure is not merely OOD generalization. Do not merge or promote this decoder.

The GitHub Actions run is green because all jobs executed and uploaded artifacts successfully. The workflow currently validates execution and checkpoint integrity; it does not turn model-quality gates into a failing job. A green workflow must not be interpreted as a model-quality pass.

## Why v5.2 is not yet a fair extension of v5.1

The task difficulty and optimization exposure changed substantially:

1. v5.1 used one-byte keys from a 16-symbol alphabet and one-byte values from a 16-symbol alphabet. v5.2 uses four-byte keys from a 1,000-key family and variable-length 2–16-byte ASCII/UTF-8 values.
2. v5.1's optimizer evaluates all grouped training examples every optimizer step. With 896 training examples and 1,200 steps, that is approximately 1,075,200 query-example exposures.
3. v5.2 samples 16 maps per step. With 1,200 steps, it performs 19,200 query-example exposures, approximately 56× fewer than v5.1. At 128 training maps this averages about 150 exposures per map.
4. v5.2 trains only on four-fact maps, while its OOD split includes two-, four-, and eight-fact maps. v5.1 training included two-, four-, and eight-fact structures.

Therefore the result establishes that this particular v5.2 training protocol failed; it does not establish that a tied-weight autoregressive decoder is inherently incapable of multi-byte retrieval. Exposure, key complexity, value sequence complexity, and memory addressing were changed together and must now be separated.

## v5.3 diagnostic experiment design

Run small, independently interpretable experiments before another full matrix:

### A. Decoder-only oracle retrieval
- Supply the correct stored Value state directly to the sequence decoder.
- Train on the same 2–16-byte ASCII/UTF-8 payload distribution.
- Measure byte-level accuracy, EOS accuracy, sequence EM, and length buckets.
- Purpose: isolate whether the autoregressive decoder can encode and reproduce sequences at all.

### B. Single-slot end-to-end retrieval
- One key/value fact per map; no competition between memory slots.
- Keep the four-byte key and multi-byte value.
- Purpose: isolate query/key matching plus sequence decoding without multi-slot addressing.

### C. Multi-slot single-byte retrieval
- Two/four/eight facts per map, but one-byte values.
- Purpose: isolate whether the 4-byte key family and query/key encoders still learn content addressing under the v5.2 data protocol.

### D. Multi-slot multi-byte retrieval without updates
- Two/four/eight facts, 2–16-byte values, no overwrite event.
- Purpose: isolate multi-slot selection plus sequence decoding.

### E. Full latest-write-wins task
- Reintroduce one update per map after A–D pass.
- Balance updated-key and untouched-key queries exactly.
- Preserve shuffled-value, first-slot, latest-slot, query-modulo, disabled, and true no-write controls.

## Optimization and reporting changes for v5.3

- Match v5.1's approximate per-example exposure rather than matching only its optimizer-step count.
- Use a training curriculum: single-slot short payloads → multi-slot short payloads → multi-slot variable-length payloads → UTF-8 and update histories.
- Train on two-, four-, and eight-fact maps if those are target evaluation structures.
- Record first, final, and trailing-window training loss; per-byte token accuracy; EOS accuracy; sequence EM; encoding/length/query-type buckets.
- Keep the train/OOD final-map hash disjointness assertion.
- Record examples seen, total query-example exposures, and mean exposures per map.
- Add explicit machine-evaluated promotion gates to the runner. The runner should write reports and then mark promotion false if any required bucket fails; CI job success alone remains execution status, not quality status.
- Retain all per-cell checkpoints and artifacts.

## v5.3 promotion gates

- Decoder-only oracle sequence EM ≥95% overall and ≥90% in every observed byte-length bucket.
- Single-slot sequence EM ≥95%.
- Multi-slot single-byte retrieval ≥95%.
- Full task OOD sequence EM ≥95%.
- ASCII and UTF-8 OOD sequence EM each ≥90%.
- Updated-key and untouched-key OOD sequence EM each ≥90%.
- Every observed byte-length bucket ≥90%.
- Every negative control ≤15%.
- Every cell checkpoint reloads and contains exactly 129,600 trainable parameters.
- No averaging may conceal a failed condition.

## Artifact inventory

Workflow run: [48818900580](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48818900580)

- Smoke: `16538653099`
- Model 17 / data 20261215: `16540329558`
- Model 17 / data 20261216: `16540696524`
- Model 17 / data 20261217: `16539883148`
- Model 29 / data 20261215: `16538643288`
- Model 29 / data 20261216: `16540566902`
- Model 29 / data 20261217: `16539533680`
- Model 43 / data 20261215: `16541355259`
- Model 43 / data 20261216: `16540592144`
- Model 43 / data 20261217: `16539238325`

## Interpretation boundary

This remains a synthetic associative-memory benchmark. Passing future v5.3 gates would establish performance only on the defined byte-string task distribution, not natural-language semantic memory, paraphrase retrieval, autonomous write addressing, persistent multi-session memory, or general intelligence.
