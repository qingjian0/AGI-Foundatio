# Hugging Face 认知任务统一评测

本指南区分旧版 smoke evaluator 与 UAGI-025 v2 冻结零样本评测。用于竞争基准的外部基座模型必须使用后者；旧版 `evaluate_hf_cognitive.py` 调用 legacy `build_suite()`，不得与 UAGI-025 v2 内部训练结果混排。

## 1. 生成并固定 UAGI-025 v2 数据

在包含 UAGI-025 代码的工作树（PR #14 分支或其后续集成分支）执行：

```bash
python scripts/materialize_cognitive_dataset.py --output-dir artifacts/uagi025/seed-17 --seed 17 --examples-per-task 64
```

该命令生成 `train.jsonl`、`dev.jsonl`、`test.jsonl`、`ood.jsonl` 和 `manifest.json`。manifest 记录 generator version、seed、每个 split 的样本数和 SHA-256。外部模型评测只读取 dev/test/ood；train 不用于零样本打分。

## 2. 冻结零样本评测

`scripts/evaluate_hf_uagi025.py` 直接读取 v2 JSONL，不训练模型、不更新权重。必须指定不可变模型 commit SHA：

```bash
python scripts/evaluate_hf_uagi025.py \
  --model HuggingFaceTB/SmolLM2-135M \
  --revision <MODEL_COMMIT_SHA> \
  --tokenizer HuggingFaceTB/SmolLM2-135M \
  --tokenizer-revision <TOKENIZER_COMMIT_SHA> \
  --data-dir artifacts/uagi025/seed-17 \
  --split test \
  --device auto \
  --max-new-tokens 32
```

对同一模型分别运行 `--split dev`、`test`、`ood`。不同模型必须使用相同的 dataset manifest/split hash、prompt、生成 token 上限和 decoding 配置。每个模型的 tokenizer 及其 revision 单独记录；若模型架构必须使用自定义代码，显式传入 `--trust-remote-code` 并在 cohort manifest 中记录。

## 3. 输出与评分

- JSONL 保存 example ID、原始生成、解码预测、target、task、split 和逐样本分数。
- summary 保存模型与 tokenizer commit、实际参数数、数据生成版本、split SHA-256、设备/dtype、运行时间及分任务结果。
- `strict_exact_match` 保留精确答案判据；`normalized_exact_match` 只统一大小写和连续空白，不删除标点或改写答案值。
- 不同 tokenizer 的 tokenization 不影响数据集输入文本一致性，但会影响模型实际 token 长度；后续正式排行榜必须另外报告输入 token 数和上下文截断情况。
- 每个 seed 的数据目录和原始 JSONL 结果都必须归档，不得只保存均值。

## 4. 赛道隔离

本脚本结果属于 `frozen_zero_shot_base`。不得与以下结果直接合并排名：

- UAGI-025 B0-B4 内部训练/适配实验；
- full-model 或 PEFT task-adaptation；
- from-scratch 架构训练；
- instruction-tuned/chat 模型；
- 不同语言任务集合或不同参数 cohort。

## 5. 旧版 evaluator 的定位

`scripts/evaluate_hf_cognitive.py` 仅保留为历史 smoke/兼容性入口，仍使用 legacy `build_suite()`，不可作为 v2 leaderboard 的外部基线。统一评测迁移完成后再决定是否删除旧入口。

## 6. 解释边界

UAGI-025 是六类合成任务的窄域操作性评测，不是通用智能证明。严格 exact match、归一化 exact match、OOD 表现和各任务结果必须分别报告；单一聚合分数不能替代原始逐样本结果。

## 7. Automated pinned baseline pilot

The workflow `.github/workflows/uagi025-hf-baseline.yml` runs frozen zero-shot evaluation on three pinned 100M–150M base checkpoints (SmolLM2-135M, AMD-Llama-135M and GPT-2) for dev/test/OOD, then uploads the raw generations and summaries as artifacts. The exact revisions, parameter counts, licenses, sample size and interpretation limits are recorded in `docs/research/UAGI-025-BASELINE-COHORT-2026-12-09.md`.

This is a one-seed, eight-examples-per-task-per-split pipeline pilot, not a leaderboard. It validates execution and exposes task-level behavior; it cannot support a top-20% claim. GPT-X3-150M remains pending custom architecture loading validation.
