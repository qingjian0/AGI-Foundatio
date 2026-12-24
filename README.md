# AGI-Foundatio

研究智能系统如何利用证据修正错误，并把经验迁移到陌生问题。近期从两类可独立检查的任务开始，修复小程序和构造数学反例。

**[研究路线与首轮实验](docs/RESEARCH_ROADMAP_ZH.md)** · [项目总览与证据](docs/PROJECT_OVERVIEW_ZH.md) · [架构与接口](docs/AGI_UNIFIED_RESEARCH_ARCHITECTURE_ZH.md) · [版本验收标准](versions/README.md)

## 近期目标

同一模型拿到一次公开检查反馈后，能否比自行重答解决更多新题？计划保留同一份初答，分别让模型自行复查和根据反馈修订，再用模型看不到的评分规则比较结果。首轮协议已写入路线图，尚无该实验成绩。

| 研究方向 | 先做什么 | 如何决定后续投入 |
|---|---|---|
| 系统与任务 | 固定一份开源模型权重，独立检查代码补丁与数学反例 | 先测纠错，再单独测检索，记录额外成本和把正确答案改错的次数 |
| 原生架构 | 保留 Foundation 和 ANC-Omega，复用 10M 字节训练协议 | 同预算比较学习效率和资源，优势可复现后再评估扩大规模 |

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
