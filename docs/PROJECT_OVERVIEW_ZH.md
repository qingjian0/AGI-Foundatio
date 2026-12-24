# AGI-Foundatio 项目总览

[首页](../README.md) · [研究路线与首轮实验](RESEARCH_ROADMAP_ZH.md) · [架构与接口](AGI_UNIFIED_RESEARCH_ARCHITECTURE_ZH.md) · [版本验收标准](../versions/README.md) · [语料来源](../corpus/README.md)

**长期问题是模型能否利用经验修正错误，并把这种能力迁移到陌生问题。** 近期优先研究代码与数学，因为程序行为和数学反例都能独立检查。路线图记录后续计划，本页记录哪些部件已有证据，以及它们能支持哪些判断。

## 从纠错到记忆

1. **反馈是否有用。** 同一份初答分别接受自行复查和公开检查反馈，独立比较修订结果。现有[五类合成任务](../src/agi_ai/benchmark.py)可用于回归诊断。首轮另需补充代码修复、数学反例和行为评分。
2. **过去的经验能否迁移。** 固定作答流程，在新题上比较不读库、随机片段、普通文本检索和候选检索。开源模型先读文本，ANC 可另测原生状态回放。
3. **更换计算核心有何收益。** 在单独的[原生训练对照](research/AGI-10M-MATCHED-TRAINING-PROTOCOL-V1.md)中固定数据与规模。外部模型辅助解题的改善只归给相应系统配置。

## 记忆机制的辅助诊断

用“记录中的值被更新后，模型会不会跟着修改答案”隔离记忆故障。表中列出可复用组件及拟接入的行为，完整联合实验尚待实施。

| 环节 | 使用什么 | 交给下一步什么 |
|---|---|---|
| 定义任务 | [合成任务](../src/agi_ai/benchmark.py) 与 [反事实样本](../scripts/anc_counterfactual.py) | 相同问题配不同事实，保留独立答案和证据位置。结构化指针单列为基线 |
| 选择模型 | Foundation A/B 做低成本对照，10M 筛选候选，100M 家族与 ANC-Omega 在同规模比较 | 固定候选配置、种子和预算。各规模传递实验假设，权重不默认继承 |
| 形成状态 | [ANC-Omega](../src/agi_ai/anc_omega.py) 的递归状态与快慢轨迹 | 保存查询前状态。分别记录上下文内记忆和外部证据库的贡献 |
| 找回依据 | [EvidenceBank](../src/agi_ai/anc_evidence_bank.py) 保存原文，IVF 加速查找，游标可选 | 在临时分支选证据，再从查询前状态回放。记录来源、版本、命中与回放字节 |
| 处理未知 | [UAGI 研究记录](research/CONTEXT-TRANSFER-2026-12-08.md) | 证据无法区分解释时保留未知。主动获取新观测、修正假设仍属拟接入功能 |
| 检查收益 | [能力评估器](../scripts/evaluate_native_model_capabilities.py) 和 [AMA 轨迹协议](research/ANC-AMA-BENCH-HELDOUT-EVALUATION-V1.md) | 分报找对证据、答对问题、正确拒答及计算开销。真实轨迹上的模型答题仍待接通 |

## 怎样判断融合是否有用

固定同一检查点和问题集，比较不读库、随机证据、打乱绑定、语义检索和已知正确证据五组。控制回放字节预算，记录无检索组节省的计算。再固定地址，比较全精度、量化穷举和 IVF，隔离索引误差。

- **给出正确证据仍答错**时，优先查回放顺序、上下文和生成能力。
- **正确证据能改善答案，但自动检索无收益**时，拆查写入遗漏、地址匹配和量化误差。
- **打乱绑定后成绩不降**时，排查模板捷径和答案泄漏。
- **旧值和新值互相冲突**时，分别测有时间依据时能否更新、缺乏依据时能否拒答。反事实替换本身无法证明因果发现。

## 已有结果如何影响决策

| 研究判断 | 证据与边界 |
|---|---|
| 保留串行参考实现 | [Newton 单层 CPU 实验](research/ANC-NEWTON-FORWARD-THROUGHPUT-V1.md) 在 2048 字节时慢约 25.94 倍。[全尺寸串行伴随实验](../reports/anc-100m-matched-serial-adjoint-training-perf-v1.json) 使用当时的 README 文本，复现须匹配报告中的内容哈希 |
| 优先比较语义地址 | [地址训练](research/ANC-TRAINED-EVIDENCE-ADDRESS-RESULTS-V2.md) 中，双地址跨模板增强把模板迁移从 11.5% 提至 84.0%，未见组合从 85.9% 降至 75.0%。两个指标需要同时报告 |
| 分开衡量压缩与命中 | [百万向量实验](research/ANC-EVIDENCE-CERTIFIED-IVF-RESULTS-V1.md) 中四探针与量化穷举一致，植入目标命中率仅 35.4%。[JOT](../reports/jot-resident-ivf-v1.json) 另测常驻索引，合成负载独立统计 |
| 暂不采用 ANC-CIM | [阶段记录](../reports/anc-stage-acceptance.json) 中三个种子的两组各为 0/8，CIM 的字节损失均更差。[日志审计](../scripts/anc_stage_evidence.py) 同时检查记录数量和数值。单项 false 不能独自证明模型退化 |
| 小学习率值得复查 | [全尺寸外部文本试验](research/ANC-100M-EXTERNAL-LR-PILOT-2026-12-20.md) 中每组仅训练 16 步、512 字节。三个种子的平均留出 BPB 在 3e-4 下为 6.0044，在 3e-5 下为 5.4310。正式训练日程仍待验证 |

## 两条可独立推进的工作

**系统评测**可以用固定权重和独立出题先行开展。当前原生评估器支持 ANC-Omega，已有 7,552 参数样例的接口记录。AMA-Bench 官方测试轨迹只用于留出评测。

**正式训练**依赖[配额计划](../corpus/mixture-v1.json)和[来源批准记录](../corpus/approvals-v1.json)。整理时批准数为 0/14，20 亿字节语料尚未发布。正式训练记录为零。合成样例、外部短试验和正式训练分别记账。

## 资料索引

下列地图与补遗保留整理过程。当前状态以本页及对应实现和实验报告为准。

| 文档 | 读者问题 |
|---|---|
| [README](../README.md) | 项目简述和仓库运行入口 |
| [研究地图](PROJECT_RESEARCH_MAP_2026-12-24.md) | 目录级主线、模块和证据摘要 |
| [地图补遗](research/PROJECT_RESEARCH_MAP_SUPPLEMENT_2026-12-24.md) | 仓库清单、最新阶段门和残余审计任务 |
| [深挖记录](research/PROJECT_RESEARCH_MAP_DEEP_DIVE_2026-12-24.md) | 训练、ANC 机制、实验边界和版本纠正 |
| [Foundation 预算合同](foundation-129600.md) | 129,600 参数如何计数及能力合同 |
| [Foundation A](foundation-candidate-a.md) / [B](foundation-candidate-b.md) | 两个候选的方程与反证计划 |
| [10M architecture validation](research/AGI-10M-1000-ARCHITECTURE-VALIDATION-V2.md) | 1,000 registry 的现实覆盖边界 |
| [100M validation V8](research/AGI-100M-ARCHITECTURE-VALIDATION-UPDATE-2026-12-19-V8.md) | family CPU profile、AdamW 和正式训练状态 |
| [ANC native evaluator](research/ANC-NATIVE-CAPABILITY-EVALUATOR-V1.md) | evaluator 支持与 fixture 边界 |
| [ANC Newton throughput](research/ANC-NEWTON-FORWARD-THROUGHPUT-V1.md) | parity 与 CPU 性能结论 |
| [Corpus README](../corpus/README.md) | 来源、审批与 release 流程 |

