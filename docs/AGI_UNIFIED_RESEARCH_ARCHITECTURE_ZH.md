# AGI-Foundatio 统一研究架构与融合路线

本文定义研究计划如何合流，不宣称把现有分支拼接后就得到 AGI。融合先统一合同和数据流，再用对照与消融决定保留哪些机制。

## 融合原则

Foundation、10M registry、100M family、ANC-Omega、EvidenceBank、UAGI、corpus pipeline 不是互相独立的项目，也不是需要直接塞进同一网络的模块。Foundation 是小预算机制基线；10M 是候选描述和筛选；100M 是家族工程/训练比较；ANC-Omega 是当前大规模循环模型候选；EvidenceBank/IVF/traversal 是外部证据记忆候选；UAGI 规定识别边界和主动实验原则；数据、训练、评估和 CI 是公共底座。

融合目标是统一任务接口、状态/证据接口、数据合同、评测协议、资源账本和晋级门。候选实现仍可竞争，不把尚未验证的机制预先合并成复杂网络。

## 统一系统分层

| 层 | 职责 | 当前候选 | 共同合同 |
|---|---|---|---|
| 任务/观测 | 文本、结构环境、动作结果、问题标准化 | Foundation benchmark、UAGI toy worlds、AMA trajectories | Observation/Task/EnvironmentState JSONL |
| 状态推理核心 | 序列处理、状态更新、预测和生成 | Foundation A/B、10M/100M families、ANC-Omega | 输入 + 可选 state → logits/prediction + next state |
| 工作/情景状态 | 短时上下文和快慢时间尺度 | Candidate B FIFO、ANC fast/slow traces | runtime state schema、reset/continue 规则 |
| 外部证据记忆 | 写入、寻址、检索、回放、冲突标注 | ANCEvidenceBank、INT4 IVF、persistent cursor | write(note, provenance)、retrieve(query, budget)、replay(hits,state) |
| 主动实验/控制 | 区分假设、选择动作、判断未知 | UAGI formalization、counterfactual probes | hypotheses/intervention/evidence/posterior/abstain |
| 学习/优化 | byte LM、任务监督、对比检索、适应 | trainers、task trainer、address trainer | dataset hash、objective、budget、seed、checkpoint lineage |
| 数据治理 | 来源、许可、配额、release、审计 | corpus registry/mixture/review/approval | immutable release manifest + provenance/hash |
| 评估/晋级 | 能力、效率、风险和校准 | native evaluator、AMA adapter、family benchmarks | preregistered suite、baseline、per-seed report、decision |

这些是统一研究合同的目标，不表示当前已有满足它们的完整 runtime bus。

## 统一经验闭环

```text
观察/问题
  → 核心模型更新状态并提出预测/解释
  → 检索原始证据（无检索、随机、oracle 作对照）
  → 比较预测与观察，检测冲突、未知和不确定性
  → 若不可识别，报告不确定或选择有信息价值且安全的干预
  → 追加不可变证据、来源、动作和结果
  → 训练/适应候选或更新记忆
  → 在独立 held-out 任务/机制评估，保留、回滚或拒绝
```

UAGI 提供识别边界、主动实验和拒绝过度确定的研究原则；ANC 提供状态计算和证据访问候选；数据治理保证经验可追溯；评估检查更新有没有可重复收益。现有仓库实现了若干独立部件，整体闭环尚未验证。

## 各研究线如何融合

### Foundation：低预算机制基线

A 测低秩循环状态，B 测固定 FIFO 状态检索。它们应用同一任务序列化、split、seed、loss 和报告合同，与 ANC 对接用于快速筛选机制假设。129K 与 100M 的原始分数不直接横比；Foundation 不是项目唯一终点。

### 10M：带阶段状态的候选池

每个规格应经历：specified → compiled → instantiated → contract-tested → matched-trained → capability-evaluated → promoted/rejected。只有到相同成熟阶段的候选才能比较。1,000 specs 不代表 1,000 个训练模型。

### 100M：统一核心架构擂台

Transformer、SSM、RWKV、Linear Attention、ANC-Omega 在同一 corpus release、token budget、搜索预算、硬件、评估套件下比较。工程指标（tokens/s、step time、显存、恢复）与学习/能力指标（held-out bits/byte、任务、校准、迁移、记忆效用）分表报告。单步更新不进入能力胜负；ANC-Omega 不能预设为冠军。

### ANC + EvidenceBank：模块化、可消融

概念接口：step(input, recurrent_state, memory_state, retrieved_evidence) → logits, next_state, diagnostics。外部 archive 不计入神经参数，但记录存储/延迟预算。至少比较 no-memory、random、semantic-only、semantic+dynamic、packed IVF、exact packed scan、oracle，以及 raw replay 对摘要拼接。多事实问题要测 evidence-set recall 和 answer NLL，不只看 Top-1 地址命中。

### UAGI：共同认识论任务层

把不可识别、校准传感器、干预选择、证据冲突、模型族外检测和成本/风险权衡变成可执行任务族。UAGI 小例子和模拟是形式化基线，不是 ANC 已具备自主科学能力。需要独立 generator、held-out mechanism 和被动/随机/信息增益/稳健主动实验基线。

### Corpus/实验记录：公共底座

所有候选引用同一不可变 corpus release 与 task-suite hash。release 记录 source IDs、revision、审批、用途、过滤、split/hash。每次训练报告绑定这些 ID，避免不同线的数据不可比。当前 14 个活动来源未批准，正式 corpus 尚不能形成。

## 统一 run/artifact 合同

每项实验至少记录 code commit、dirty state、candidate/family、model manifest/hash；corpus release、任务套件及 split hash、source approval IDs；seed、optimizer/搜索预算、token budget、steps、精度、设备和线程；train/validation/test 与每任务指标、校准、置信区间；参数量、optimizer state、峰值内存、吞吐和延迟；baseline、ablation、失败计数、停止原因；checkpoint hash、父 checkpoint、resume 次数；promotion decision、审阅人和依据。不等价硬件、任务或数据的结果不强行平均。

## 统一晋级阶梯

| 阶段 | 门槛 | 可以声称 |
|---|---|---|
| S0 Specification | 假设、预算、可证伪预测 | 候选已定义 |
| S1 Runnable | forward/data path 可执行 | 实现能运行 |
| S2 Contract | 参数、梯度、state、checkpoint、数据合同 | 实现合同通过 |
| S3 Mechanism | 匹配 synthetic task、消融、多 seed | 指定合成任务上的机制证据 |
| S4 Held-out | 独立真实数据/机制变化、强基线、多 seed | 有限范围的可迁移能力证据 |
| S5 Formal training | 批准 corpus、正式预算、恢复训练和固定评估 | 已按协议训练/评估 |
| S6 Promotion | 预注册阈值、独立复核、关键项无失败 | 候选在声明范围内晋级 |

任何一个模块晋级都不等于整体 AGI 晋级。负结果保留在 ledger。

## 当前融合状态与实施顺序

Foundation A/B 是小预算替代基线，尚无胜者。10M 有候选注册表，成熟度不一。100M 有 CPU 工程 smoke，正式预训练未启动。ANC-Omega 约 99.8M，serial 是参考路径，短序列 parity 有结果，Newton CPU 慢于 serial。证据记忆有合成检索结果，真实文本多跳问答效用未证明。ANC-CIM stage gate 不晋级。Corpus 2B bytes 是计划，14 source approval 为空。Evaluator 已支持 ANC-Omega 适配，但 fixture CI 不是全尺寸真实 checkpoint 评估；AMA 尚需 model-in-loop。

建议顺序：统一 manifest/task/checkpoint/report schema；给各候选接同一任务套件和公平预算；对 ANC-Omega + EvidenceBank 做 no-read/semantic/dynamic/IVF/oracle 消融；把 UAGI 写成 executable held-out task families；完成来源审批和 release 后做多 seed matched training；接通全尺寸 evaluator 与 AMA model-in-loop；最后只集成有重复证据支持的机制。

## 相关入口

- [中文项目总览](PROJECT_OVERVIEW_ZH.md)
- [Foundation 参数合同](foundation-129600.md)
- [10M 候选验证](research/AGI-10M-1000-ARCHITECTURE-VALIDATION-V2.md)
- [100M 家族验证](research/AGI-100M-ARCHITECTURE-VALIDATION-UPDATE-2026-12-19-V8.md)
- [ANC evaluator](research/ANC-NATIVE-CAPABILITY-EVALUATOR-V1.md)
- [ANC evidence retrieval](research/ANC-VALUE-INDEXED-PERSISTENT-TRAVERSAL-V1.md)
- [Corpus 流程](../corpus/README.md)
