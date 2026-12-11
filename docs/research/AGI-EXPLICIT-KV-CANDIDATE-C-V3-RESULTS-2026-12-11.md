# Candidate C v3 — expanded symbol-space validation (2026-12-11)

## Result

Workflow: [48776847359](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48776847359)  
Artifact: [16519167791](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48776847359/artifacts/16519167791)  
Archive SHA-256: `5c1bb50c444fe521e7b91a92656f9edd9a51adc5d084966d653065cd89a107ed`

The run completed successfully. All ten seeds passed the 100% training-fit gate.

## Protocol

- Dataset seed: 20261212.
- Initialization seeds: 17, 29, 43, 71, 101, 113, 127, 149, 173, 197.
- 1,200 optimizer steps per seed; learning rate 0.001.
- Exactly 129,600 trainable parameters per model.
- 65 printable ASCII key symbols and 65 printable ASCII value symbols; prompt delimiters `<` and `>` are excluded.
- Train: 2/4/8 facts, 8 maps per size; 24 maps and 112 queries per seed.
- OOD: 2/4/8/16/32 facts, 4 maps per size; 20 maps and 248 queries per seed.
- Every map is queried once for each key; train and OOD map hashes are disjoint.
- Ten checkpoint files passed `torch.load(weights_only=True)` and parameter-count verification.

## Results

| Metric | Result |
|---|---:|
| Training exact | 100.00% (10/10 seeds) |
| Learned OOD exact | 57.30% |
| Learned OOD map-macro exact | 65.75% |
| Shuffled-value OOD exact | 0.40% |
| Random-slot OOD exact | 7.66% |
| Position-only OOD exact | 6.41% |
| Disabled / no-write OOD exact | 1.69% |

### Learned OOD exact by fact count

| Facts | Exact |
|---:|---:|
| 2 | 65.00% |
| 4 | 88.75% |
| 8 | 62.50% |
| 16 | 64.53% |
| 32 | 47.97% |

Across the ten seeds, learned pooled OOD exact averaged 57.30% (SD 6.62 percentage points; range 48.79–66.53%). At 32 facts, the within-map chance baseline is 3.125%; observed learned exact was 47.97%.

## Comparison with the 32-symbol pilot

The prior ten-seed pilot artifact `16519042450` used a 32-symbol alphabet and otherwise matched the initialization seeds, dataset seed, optimizer schedule, and fact-count split. Its archive SHA-256 was `49a21822e08c47dad5171e45d205a8e15897b1aec4f496e07f1a347b104054a4`.

| Metric | 32-symbol pilot | 65-symbol validation |
|---|---:|---:|
| Learned pooled OOD exact | 85.65% | 57.30% |
| Learned map-macro exact | 90.27% | 65.75% |
| 32-fact exact | 80.23% | 47.97% |
| Shuffled-value exact | 0.48% | 0.40% |

The larger symbol space produces a substantial generalization drop: 28.35 points pooled and 32.26 points at 32 facts. This is evidence of a symbol-space generalization gap, not evidence that binding has disappeared. Learned read remains far above shuffled-value and non-content-addressed controls.

## Decision

Candidate C remains binding-sensitive on this synthetic benchmark, but it fails the planned 90% OOD gate under the 65-symbol alphabet. Do not select it as a final architecture winner yet.

Next experiments:
1. Hold out entire key/value symbols from training and rotate alphabets at evaluation.
2. Measure symbol-frequency and per-symbol accuracy.
3. Add distractor facts and variable query positions.
4. Add repeated-key overwrite and continual writes.
5. Add multiple alternating queries against the same memory.
6. Implement A/B under the same explicit-KV protocol.

The 64-fact generator/oracle contract is tested, but 64-fact neural training has not been run. These results do not establish natural-language memory, a 97.6M model, or general intelligence.
