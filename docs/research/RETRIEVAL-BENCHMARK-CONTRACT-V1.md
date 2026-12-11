# Retrieval benchmark contract v1

**Status:** implementation committed; CI execution and model results are not yet verified.  
**Scope:** synthetic key/value retrieval mechanism benchmark only.

## Benchmark structure

The existing factorized generator produces 27 conditions:
- fact count: 4, 8, 12;
- target position: front, middle, end;
- target value width: 2, 4, 6 ASCII digits.

Train and OOD use disjoint numeric target-value ranges while preserving condition structure. The contract script checks that the train/OOD key-value assignment sets do not overlap, that train and OOD example counts match, and that all 27 OOD conditions are present. Each serialized example receives a SHA-256 content hash; each queried key/value assignment receives a separate hash. The JSON artifact includes both manifests.

## Required baselines

| Baseline | Information available | Purpose |
|---|---|---|
| Symbolic lookup | Prompt only; parse facts and query key | Exact parser/lookup sanity baseline |
| Oracle locator + copier | Gold target index and value metadata | Upper bound for task and metric correctness |
| Random fact | Prompt and random seed | Chance-level reference |
| First-position heuristic | Prompt, fixed first fact | Position-shortcut reference |

Symbolic lookup and Oracle must both score 100% exact match. If either fails, neural runs are blocked until the parser, generator, or target format is corrected.

## Inference-integrated neural arms

The previous M0–M3 auxiliary-only pilot is replaced by B0–B3:

| Arm | Training | Actual inference |
|---|---|---|
| B0 | Autoregressive loss | Autoregressive decoder |
| B1 | AR + fact-position localization | Predicted position + AR-generated value |
| B2 | AR + localization + source-span start/length | Predicted position + pointer-selected source bytes |
| B3 | B2 + copy/generate route loss | Pointer copy or AR fallback |

The pointer query is computed from the final prompt position. Its keys are prompt-position hidden states only. Training labels are UTF-8 byte offsets into the prompt source; target text is not fed into the pointer query. At inference, the selected source span is copied into the final answer. The model is not permitted to use the target value as an input to the pointer head.

The benchmark now includes one absent-key query per condition. B3 is trained to route absent-key examples to the autoregressive UNKNOWN answer; B2 has no route head and therefore serves as the no-abstention control.

## Metrics

- Joint exact match over answerable and absent-key examples.
- Fact localization accuracy over answerable examples.
- Exact value-copy match over answerable examples.
- Unknown-key accuracy over absent-key examples.
- Route counts and condition-level metrics.

Report base and auxiliary parameter counts separately. The pilot is a mechanism test, not a parameter-matched architecture comparison.

## Execution gates

1. Contract tests and symbolic/oracle baselines pass.
2. B0–B3 each complete one clean-checkout run and save JSON reports.
3. B1/B2/B3 can overfit a deterministic tiny set before any multi-seed run.
4. Inspect pointer route counts, localization, exact copy, unknown accuracy, and condition-level results.
5. Only then expand from seed 17 pilot to paired seeds 17/29/43.

## Current implementation record

- scripts/retrieval_benchmark_contract.py
- tests/test_retrieval_benchmark_contract.py
- scripts/run_retrieval_ablation.py
- tests/test_retrieval_ablation.py
- .github/workflows/retrieval-benchmark-contract.yml
- .github/workflows/retrieval-ablation-inference-v2.yml

The old pilot's 9 passing unit tests did not establish training success. The new code fixes the missing auxiliary-head call arguments, uses module execution for package imports, places pointer prediction in the inference path, and adds absent-key route examples. These changes are implementation claims only until CI and report artifacts confirm them.

## Known benchmark limits

- Values are currently numeric ASCII strings; this does not validate arbitrary Unicode copying.
- Absent-key tests currently use exact symbolic keys and numeric ASCII values; semantic ambiguity, paraphrased queries, contradictory facts, and adversarial distractors remain future work.
- Train/OOD value namespaces are disjoint, but broader key renaming, paraphrase, format-shift, long-context and near-duplicate-key tests remain future work.
- Symbolic lookup is a deliberately strong task-specific baseline; beating a random or positional heuristic is not sufficient evidence of language understanding.


## Balanced-negative revision

The first smoke run used only 27 absent-key examples against 216 answerable examples and collapsed the B3 route head to pointer-copy. The next runner revision now adds one absent-key example for each answerable example (1:1), selecting an unused key from the same 0–F key alphabet per prompt. This is intended to remove both class imbalance and the fixed-key identity shortcut. The revised run is pending CI.


## Balanced-negative pilot result

The balanced-negative revision completed all four B0–B3 jobs and all 15 contract tests passed. With 50 steps, batch size 4, and 8 examples per condition (432 train and 432 OOD examples after balancing):

| Arm | Train joint EM | OOD joint EM | OOD localization | OOD exact copy | OOD unknown accuracy |
|---|---:|---:|---:|---:|---:|
| B0 | 0.69% | 0.69% | 32.87% | 0.00% | 1.39% |
| B1 | 0.69% | 1.85% | 33.33% | 0.00% | 3.70% |
| B2 | 3.94% | 0.00% | 33.33% | 0.00% | 0.00% |
| B3 | 7.41% | 3.24% | 30.56% | 0.00% | 6.48% |

B3 no longer collapses exclusively to pointer-copy: it used all three routes. However, exact-copy OOD remains zero, and unknown-key accuracy remains low. At 50 steps this is still a smoke test, not a meaningful capacity comparison.

The next run changes to a tiny-set overfit gate: one example per factor condition, balanced positive/negative pairs (54 examples per split), 250 optimizer steps, and the same four arms. The gate asks whether the training set can be fit through the actual inference path before spending compute on larger or multi-seed runs.
