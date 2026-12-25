# UAGI-025 v2: pinned 100M–150M baseline cohort

Date: 2026-12-09  
Track: `frozen_zero_shot_base`  
Dataset: `uagi-025-dataset-v2`, seed 17, 8 examples per task per split

## Purpose and scope

This is a pipeline-validation pilot for the frozen zero-shot evaluator. It verifies that independent public checkpoints can be loaded by immutable revision and scored against exactly the same dev/test/OOD JSONL partitions. It is not a statistically powered leaderboard and does not establish a global top-20% rank.

The cohort is a 100M–150M total-parameter discovery band. Parameter counts are recorded from Hugging Face safetensors metadata and, where available, the evaluator's loaded `model.parameters()` count. Use the loaded unique-parameter count for the runtime cohort; retain metadata discrepancies explicitly rather than silently reconciling them.

## Pinned baseline manifest

| Model | Total parameters | Revision | Tokenizer | License | Pilot status |
|---|---:|---|---|---|---|
| HuggingFaceTB/SmolLM2-135M | 134,515,008 | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | same repository and revision | Apache-2.0 | automated CPU run |
| amd/AMD-Llama-135m | 134,105,856 | `9a224a07b9b0210299d8c19b9e694ac56ed3ba1d` | same repository and revision | Apache-2.0 | automated CPU run |
| openai-community/gpt2 | 124,439,808 loaded unique parameters; safetensors metadata reports 137,022,720 | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | same repository and revision | MIT | automated CPU run; count discrepancy recorded |
| AxiomicLabs/GPT-X3-150M | 149,400,930 | `13307c688426ad6ab297cd3f616715d6363f003d` | model repository; custom architecture | Apache-2.0 | pending custom-code loading validation |

## Interpretation constraints

- All listed checkpoints are pretrained base models; they are not comparable to an untrained from-scratch architecture by zero-shot score alone.
- Keep base vs instruct, pretrained vs from-scratch, language and adaptation tracks separate.
- GPT-X3 uses a custom `gptx3` architecture; it is not included in the first three-model CPU matrix until the remote-code and runtime path is verified.
- The pilot contains 48 examples per split (six tasks × eight examples), one seed and one checkpoint per model. Results are diagnostic only.
- Report strict exact match, normalized exact match, every per-task score, raw generations, model/tokenizer revisions, parameter count, runtime and dataset hashes. Do not rank models from a single aggregate pilot score.
- Different tokenizers receive the same raw prompt text, but token counts and truncation must be reported before any compute-matched comparison.
- A-Expanded V0 is a separate architecture-training candidate. Its total parameter count is 129.6M, but top-1 routing activates only a subset per token; compare both total parameters and measured FLOPs. Do not mix its training/adaptation results with frozen pretrained-base results.

## Reproduction

The pinned run is defined in `.github/workflows/uagi025-hf-baseline.yml`. It materializes seed 17 with eight examples per task and evaluates dev, test and OOD on CPU. Raw JSONL generations and JSON summaries are uploaded as a GitHub Actions artifact.

Workflow run: https://github.com/qingjian0/AGI-Foundatio/actions/runs/48309195621

## Next acceptance gate

1. Complete the three pinned model jobs and inspect loaded parameter counts and all raw outputs.
2. Verify GPT-X3 custom architecture loading, then add it as a fourth baseline.
3. Increase sample count and use multiple dataset seeds for the actual pilot comparison.
4. Build the from-scratch track with matched training tokens/FLOPs and include A-Expanded only after its routing/gradient diagnostics pass.
5. Expand the model-lineage cohort and preregister aggregation, confidence intervals and tie handling before claiming a top-20% position.

## First pilot results (run 48309195621)

All three model jobs completed successfully and uploaded artifacts. Each split contains 48 examples (8 per task × 6 tasks).

| Model | Loaded parameters | Dev strict / normalized EM | Test strict / normalized EM | OOD strict / normalized EM |
|---|---:|---:|---:|---:|
| SmolLM2-135M | 134,515,008 | 0% / 0% | 0% / 0% | 0% / 0% |
| AMD-Llama-135M | 134,105,856 | 0% / 0% | 0% / 0% | 0% / 0% |
| GPT-2 | 124,439,808 | 0% / 0% | 0% / 0% | 0% / 0% |

Interpretation: this pilot currently shows that the three pretrained base models do not produce exact target strings on this prompt distribution under greedy free generation. It does **not** establish that the models have zero underlying reasoning ability. The synthetic tasks use randomized identifiers and a specific answer protocol; inspect raw generations and task-level behavior before treating the score as a capability comparison. The next run adds raw-generation previews and token/latency diagnostics to each summary.

Artifacts:
- [SmolLM2-135M](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48309195621/artifacts/16287852236)
- [AMD-Llama-135M](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48309195621/artifacts/16286632798)
- [GPT-2](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48309195621/artifacts/16288136448)

## Raw-generation inspection

The preview-enabled rerun exposes why the first free-generation scores are all zero:

- AMD-Llama-135M decodes its first delayed-retrieval completions as repeated `?` characters.
- SmolLM2-135M emits long numeric strings and sometimes repeats prompt markers such as `<QUERY>` and `<ANSWER>`.
- GPT-2 continues copying the input structure (for example, `<FACTS>` and key/value fragments) rather than producing a standalone target.

These are real outputs under the frozen greedy-generation protocol, but they show that strict free-generation EM is strongly affected by prompt-format compatibility and tokenizer decoding behavior. The score must remain visible as a raw-generation metric, not the only measure of task competence.

The evaluator now records raw previews, input/output token counts, latency and context limits. Next evaluation iteration should add a separate constrained candidate-likelihood track with task-valid candidate sets (including actual distractor values for delayed retrieval and a full legal state domain for sequential transitions). Do not replace or hide the original free-generation results; report both tracks separately. AMD's question-mark output also requires token-ID/UNK-token inspection before interpreting it as a decoding failure.
