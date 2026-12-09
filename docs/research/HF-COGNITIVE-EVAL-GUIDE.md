# Hugging Face 认知任务统一评测

本适配器把 AGI-Foundatio 的合成认知任务集直接交给 Hugging Face Transformers 因果语言模型，统一保存逐样本输出和分任务 exact-match 指标。

## CPU / 免费 GPU 运行

```bash
python -m pip install torch transformers accelerate safetensors
python -m scripts.evaluate_hf_cognitive --model pythia --device auto --seed 17 --examples-per-task 64 --max-new-tokens 32
python scripts/evaluate_hf_cognitive.py --model gpt-x3 --device auto --seed 17 --examples-per-task 64 --max-new-tokens 32 --trust-remote-code
```

GPU 环境中 `--device auto` 会使用可见 CUDA 设备；没有 GPU 时会回退 CPU。建议先用 8 个样本/任务完成短测，再扩大到 64 或 128。

## 输出

- `results/hf-cognitive/<model>-seed-<seed>.jsonl`：每条样本的 split、task、prompt、target、prediction、exact_match 和 metadata。
- `results/hf-cognitive/<model>-seed-<seed>-summary.json`：模型 revision、tokenizer、设备、dtype、耗时和分任务指标。

训练集与 OOD 集由 `agi_ai.benchmark.build_suite` 生成，使用相同 seed。报告分别列出 `train/<task>` 和 `ood/<task>`，不能把训练集分数当成泛化能力。

## 当前适配范围

当前适配器使用 Transformers `AutoModelForCausalLM`，支持 Pythia、GPT-X3、RWKV-7、Falcon-H1 等对应架构的 Transformers 加载路径。Mamba-3 SISO/MIMO 需要专用 `mamba_ssm` 加载器，暂不纳入此适配器，继续使用 `benchmark_hf_backbones.py` 做独立加载兼容性验证。

## 解释边界

这是合成任务的窄域精确匹配评测。不同模型 tokenizer、提示格式、生成长度和模型卡训练数据可能影响分数。至少使用 3 个 seed，并同时报告分任务结果、训练/OOD 差距、弃权率或无效输出；不得把单一 exact-match 分数解释为 AGI 证据。
