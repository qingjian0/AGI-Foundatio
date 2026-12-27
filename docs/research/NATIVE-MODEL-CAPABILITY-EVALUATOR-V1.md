# Native model capability evaluator V1

> 来自 [PR #55](https://github.com/qingjian0/AGI-Foundatio/pull/55) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

This evaluator measures one checkpoint at a time. The checkpoint itself must contain the complete model used for the result; no external model or retrieval service is loaded.

## Supported checkpoints

- Foundation A and B from the task trainer, stored under the checkpoint key model.
- The four registered 100M byte families: transformer, state_space, rwkv, and linear_attention. Their training checkpoint uses model_state_dict.
- A raw PyTorch state dictionary is also accepted.

The evaluator constructs the selected model from repository code, loads weights strictly, and records checkpoint SHA-256, model family, resolved candidate ID, parameter count, family-manifest SHA-256, benchmark-example SHA-256, seed, device, checkpoint provenance when supplied, and source commit when available.

## Run

Install the package and the matching PyTorch build, then run from the repository checkout:

```bash
python -m pip install -e ".[train,dev]"
python scripts/evaluate_native_model_capabilities.py \
  --model linear_attention \
  --checkpoint runs/seed-17-checkpoint.pt \
  --device cuda \
  --context-lengths 256,512,1024,2048 \
  --evidence-positions 0.05,0.50,0.95 \
  --long-context-repetitions 3 \
  --output artifacts/native-capability/seed-17.json
```

For a Foundation checkpoint, select `--model foundation-a` or `--model foundation-b`. For a family candidate, the default candidate ID is read from the matched-family manifest; `--candidate-id` can select another registered candidate.

## Report fields

The report records the training context separately from a hard runtime limit. The Transformer reference enforces its configured limit; the current SSM, RWKV, linear-attention, and recurrent Foundation implementations can be evaluated beyond their coded runtime limit. If training-context provenance is recorded, rows beyond it are marked as extrapolation; when it is missing, the report marks the status unknown. Actual memory and throughput still bound each run.\n\nThe report separates:

- benchmark generator base-split and held-out exact-match accuracy by task; the base split is not presumed to overlap the model's training data;
- byte-token accuracy, mean next-byte NLL, multiclass Brier score, and 10-bin token ECE;
- synthetic key retrieval accuracy by context window and evidence position;
- unsupported context lengths, rather than silently shortening them, and labels unknown training-context provenance as unknown.

The long-context generator places a key/value fact among distractor bytes. The reported window is the model-visible conditioning length in UTF-8 bytes, including the teacher-forced target prefix used to score all answer bytes. A row above the recorded training context is an extrapolation measurement, not evidence that the model was trained to use that length. If the checkpoint does not record its training context, the evaluator reports unknown. A sequence-level exact match is true only when the greedy next-byte choice matches every target byte, including the newline stop byte.

## Interpretation limits

The current task suite and long-context retrieval generator are synthetic diagnostics. They do not test natural-language comprehension, broad reasoning, independent causal discovery, or real-world transfer. A configured or supported window is not a measure of effective context by itself. This evaluator is the shared execution interface; the capability contract in `SINGLE-NATIVE-MODEL-CAPABILITY-CONTRACT-V1.md` remains the promotion standard.

## Archived checkpoint evaluation

The evaluator workflow also loads one fixed checkpoint from the completed Candidate B memory-ablation Actions artifact. This is a 129.6K-parameter synthetic copy-lookup mechanism experiment, not a natural-language-pretrained or 100M model. Its report is retained as an integration and cross-task diagnostic; it must not be used to rank the 100M family candidates.
