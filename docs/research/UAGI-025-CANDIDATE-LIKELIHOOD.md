# UAGI-025 candidate-likelihood track

## Purpose

This track measures whether a frozen causal language model assigns higher teacher-forced likelihood to semantically valid answers than to deterministic task-valid distractors. It is separate from free-generation exact match and from task-adaptation experiments.

## Scoring contract

For each prompt, the evaluator tokenizes the explicit answer prefix `prompt + " "` and each complete candidate string `prompt + " " + candidate + "\\n"`. Tokenization can merge bytes/subwords across the prompt-answer boundary, so the scorer computes the longest common token prefix for each complete string and scores the remaining continuation tokens. It does not concatenate independently tokenized prompt and answer IDs.

The score is mean next-token NLL over the continuation tokens; lower is better. Candidate ranking accuracy is top-1 correctness against the task's valid-answer set. Mean best-valid rank is also reported. Grid planning uses up to eight shortest valid paths plus deterministic longer detours; other task domains use task-specific complete finite candidate sets.

## Cohort and pilot

Pinned checkpoints in the first execution:
- SmolLM2-135M: `HuggingFaceTB/SmolLM2-135M`, revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`.
- AMD-Llama-135M: `amd/AMD-Llama-135m`, revision `9a224a07b9b0210299d8c19b9e694ac56ed3ba1d`.
- GPT-2: `openai-community/gpt2`, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`.

The initial pipeline pilot used one dataset seed and eight examples per task per split (48 rows per split). Its first scores are retained as pipeline history, but **must not be used as model-comparison results**: code review found that the original scorer tokenized prompt and answer independently, which can produce incorrect continuation IDs at tokenizer merge boundaries. The scorer was corrected to tokenize complete prompt-plus-answer strings and compute their shared prefix. The post-fix run is the first usable candidate-likelihood pilot.

## Reproduction

```bash
python scripts/materialize_cognitive_dataset.py \
  --output-dir artifacts/uagi025/seed-17 --seed 17 --examples-per-task 8

for split in dev test ood; do
  python -m scripts.evaluate_hf_uagi025_candidates \
    --model HuggingFaceTB/SmolLM2-135M \
    --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
    --tokenizer HuggingFaceTB/SmolLM2-135M \
    --tokenizer-revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 \
    --data-dir artifacts/uagi025/seed-17 \
    --split "$split" --device cpu --dtype float32
done
```

## Interpretation

This is a narrow synthetic-task likelihood diagnostic, not a general capability score or AGI test. Do not merge it with free-generation accuracy, adapted models, instruction-tuned models, different parameter bands, or different dataset hashes. A leaderboard-grade comparison requires multiple dataset seeds, larger per-task samples, exact checkpoint lineage, and confidence intervals. CPU CI success establishes reproducible execution, not superiority or top-20% standing.
