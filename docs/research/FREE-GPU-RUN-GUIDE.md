# 免费 GPU 运行指南（Kaggle / Colab）

## 目标
在不创建 Hugging Face 付费 Sandbox/Job 的前提下，先完成公开模型的短时加载与生成 smoke test。

## Kaggle
1. 打开 https://www.kaggle.com/code ，新建 Notebook。
2. 在 Notebook Settings 中选择可用的免费 GPU 加速器（具体型号与配额以账户页面实时显示为准）。
3. 导入仓库中的 `notebooks/free_hf_backbone_smoke_kaggle.ipynb`，按顺序运行。
4. 首轮测试 Pythia-160M、SmolLM2-135M 与 GPT-X3-150M；每个模型最多生成 32 tokens、重复 2 次。
5. 保存 `/kaggle/working/*-smoke.json` 作为实验记录。Notebook 已固定 Pythia、SmolLM2、GPT-X3 的模型 revision，保证复现实验时使用同一权重。
6. 可选运行认知任务短测：Pythia 与 SmolLM2 各 3 个 seed、每任务 8 个样本，结果写入 `/kaggle/working/hf-cognitive/`。
7. 运行 `python scripts/compare_hf_backbone_reports.py --input-dir /kaggle/working --output /kaggle/working/hf-backbone-comparison.json`，汇总 smoke 与认知短测结果。汇总器保留逐次运行记录，并按模型 revision 合并；缺失指标保留为 null，不补造数据。

## Colab
可在 https://colab.research.google.com/ 新建 Notebook，复制 Kaggle Notebook 的代码单元。将仓库克隆分支替换为 `research/hf-backbone-benchmark-v1`，把输出目录从 `/kaggle/working` 改为 `/content`。免费 GPU 由 Colab 动态分配，不保证每次会话可用。

## 免费预算纪律
- 不创建 HF Sandbox、HF Jobs 或付费 Space 硬件。
- 不执行大规模训练；只做短时推理与环境兼容性验证。
- Mamba-3 需要 CUDA 扩展编译，单独处理，不放进首轮 smoke。
- 每个结果记录模型 revision、GPU 型号、torch/transformers 版本、加载耗时、生成速度、峰值显存。
- Smoke test 只验证模型能否加载和生成，不构成认知能力或 AGI 证据。
