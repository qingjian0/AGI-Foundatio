# AGI-Foundatio

研究模型如何从经验中形成预测、找回证据，并在事实改变或证据不足时修正回答。

**[从项目总览开始](docs/PROJECT_OVERVIEW_ZH.md)** · [统一架构与接口](docs/AGI_UNIFIED_RESEARCH_ARCHITECTURE_ZH.md) · [版本验收标准](versions/README.md)

## 项目怎样组织

Foundation A/B 用于低成本机制对照，10M 注册表组织候选，100M 家族与 ANC-Omega 用于同规模比较。证据记忆负责保存与回放原文，UAGI 提供判断未知和选择实验的研究问题。各项工作通过共同任务、数据来源和评估指标联系起来。

| 要了解的问题 | 入口 |
|---|---|
| 哪些机制有证据，哪些仍需验证 | [实验结果与判断](docs/PROJECT_OVERVIEW_ZH.md#已有结果如何影响决策) |
| 状态、检索和回答怎样衔接 | [接口落地顺序](docs/AGI_UNIFIED_RESEARCH_ARCHITECTURE_ZH.md#接口落地顺序) |
| 正式训练需要哪些数据 | [语料发布流程](corpus/README.md) |
| 如何检查模型能力 | [评测协议](docs/research/ANC-NATIVE-CAPABILITY-EVALUATOR-V1.md) |

## Foundation 设计

Foundation 预算是 **129,600 个唯一可训练标量**，不是已训练权重或能力声明。候选 A 使用 360 维状态与 rank-52 更新；候选 B 使用 240 维状态、完整循环矩阵和内容寻址状态记忆。两者是替代候选，均未被证明具备通用智能。

- [参数与 promotion 合同](docs/foundation-129600.md)
- [Candidate A](docs/foundation-candidate-a.md)
- [Candidate B](docs/foundation-candidate-b.md)
- [合成认知基准 V0](docs/cognitive-benchmark-v0.md)

## 状态口径

- CI 通过表示对应 workflow 的断言通过；须分辨静态检查、fixture smoke、数值 parity、数据审计和能力评估。
- ANC Newton/tree parity 是数值正确性证据；CPU throughput 报告显示当前 recursive scan 慢于 serial，尚未晋升为生产后端。
- 10M registry 的规格数不等于实现数；100M optimizer 单步不等于训练收敛。
- 语料审批、实际 release、formal training、全尺寸 checkpoint 能力评估需分别报告。
- 每条结果都应保留代码 commit、数据/哈希、seed、硬件、指标、基线和结论范围。

## 安装与基础入口

项目要求 Python 3.11+；开发工具为 pytest、ruff、numpy，训练使用 PyTorch。根据平台安装合适的 PyTorch wheel 后：

```bash
python -m pip install -e ".[dev]"
```

Foundation byte-LM 和合成任务训练入口见 [training harness](docs/training-harness.md) 与 [task-training harness](docs/task-training-harness.md)。这些脚本不是正式 ANC-Omega 预训练入口。

## 主要工程目录

- `src/agi_ai/`：Foundation、10M/100M 家族、ANC-Omega 与证据记忆/检索实现。
- `experiments/architecture-search/`：候选 registry 与锁定 manifest。
- `scripts/`：训练、评估、编译、审计、benchmark 和 mechanism probes。
- `tests/`：实现与流程合同测试。
- `corpus/`：source registry、mixture、review 与 approval manifests。
- `reports/`、`docs/research/`：局部实验记录、结果和边界。
- `.github/workflows/`：CI 与按需实验入口。

完整阅读顺序与结果索引见 [中文项目总览](docs/PROJECT_OVERVIEW_ZH.md)。
