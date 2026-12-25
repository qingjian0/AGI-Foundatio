# AGI-Foundatio

面向通用智能架构的可证伪、可复现实验研究仓库。

> 当前状态：项目包含 Foundation、10M/100M 架构候选和 ANC-Omega/证据检索研究。仓库有可运行实现、工程 smoke 与局部实验结果；正式大规模预训练仍受语料 release gate 阻塞，已有结果不能证明通用智能。

## 从这里开始

- **[中文项目总览与统一导航](docs/PROJECT_OVERVIEW_ZH.md)**：项目目标、研究路线、训练/语料状态、结果边界和完整文档索引。
- [研究地图](docs/PROJECT_RESEARCH_MAP_2026-12-24.md)：目录与系统层次梳理。
- [仓库导航补遗](docs/research/PROJECT_RESEARCH_MAP_SUPPLEMENT_2026-12-24.md)：源码、配置、报告、workflow 分组和残余审计任务。
- [深挖记录](docs/research/PROJECT_RESEARCH_MAP_DEEP_DIVE_2026-12-24.md)：ANC 机制、训练路径、性能结果与证据边界。

## 研究路线

| 方向 | 范围 | 当前解释 |
|---|---|---|
| Foundation | 129,600 参数 Candidate A/B | 小型字节级循环原型；不是多模态完整系统 |
| 10M 搜索 | 1,000 个候选规格、25 个家族 | 搜索空间登记不代表都已实现或训练 |
| 100M 家族 | Transformer、SSM、RWKV、Linear Attention 等 | CPU 可运行/单步更新证据，不是模型质量排名 |
| ANC-Omega | 约 99.8M 参数 grouped recurrent byte model | 当前较深入工程主线；正式预训练未启动 |
| 记忆与检索 | ANC evidence bank、INT4 IVF、persistent traversal | 有局部合成结果；自然语言问答收益仍待验证 |
| Corpus | 14 个来源、目标 2B UTF-8 bytes | source approval/release 是正式训练前置条件 |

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
