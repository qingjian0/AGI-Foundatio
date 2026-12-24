# AGI-Foundatio 项目总览与统一导航

> **用途**：这是项目的单一阅读入口，统一目标、当前主线、研究支线、训练与数据状态、证据边界和文档索引。
> **快照**：2026-12-24；依据 GitHub main HEAD `41fe097dd14ac163b68bfb0d02e9feddd0bd808b` 及研究地图分支材料。
> **状态声明**：描述研究项目及局部实验，不代表已实现或验证 AGI。

## 1. 一句话理解

AGI-Foundatio 是一套以可证伪实验为核心的通用智能架构研究工程。它从 129,600 参数 Foundation 原型扩展到 10M/100M 家族候选，并把当前较深入的工程工作放在 ANC-Omega 的循环状态、梯度计算、证据记忆与检索上。项目已经有模型实现、实验脚本、来源治理、CI 和局部实验结果；但真实训练数据 release 尚未就绪，正式大规模预训练未开始，现有能力证据不足以支持通用智能结论。

## 2. 研究目标与验收思想

目标能力包括从经验学习、形成/修正表征、逻辑和因果推理、规划、语言、跨域迁移、记忆、持续适应及受控自我改进。项目的核心纪律是：

- 参数数、架构名、流畅输出、CI 通过或单一窄基准都不能单独证明 AGI；
- 区分设计假设、可运行代码、训练 checkpoint、实现测试、能力实验和独立复现；
- 使用匹配预算基线、消融、held-out 组合/域/机制、多 seed、误差和不确定性；
- 记录训练数据来源、revision、许可审查、seed、硬件、算力、checkpoint lineage；
- 机制不具可识别性时允许报告“不知道”，不以高置信度掩盖模型族外机制。

## 3. 当前研究地图

| 层/线 | 研究问题 | 现状 |
|---|---|---|
| Foundation 129,600 | 小参数下的循环状态、低秩更新和显式情景检索 | A/B 可运行并有合同测试；合成任务脚手架；未选择胜者 |
| 10M 注册表 | 如何系统组织架构候选和预算因子 | 1,000 个规格/25 家族；多数只是规格，候选训练证据不足 |
| 100M 家族 | Transformer、SSM、RWKV、Linear Attention 的可运行性/资源比较 | CPU full-context 前反传和单步 AdamW smoke；不构成模型质量结果 |
| ANC-Omega | 约 100M 参数 grouped recurrent byte model 和多尺度状态 | 有 manifest、实现、训练入口和数值实验；正式预训练未开始 |
| ANC 记忆/检索 | 状态寻址、原始证据存取/回放、压缩 IVF、跨查询游标 | 多个局部机制在合成数据有结果；真实问答闭环仍缺 |
| UAGI 可识别性 | 智能体如何发现未知、设计区分性实验并修正模型 | 有形式化小例子与模拟；尚未连成已验证的 ANC 自主实验能力 |
| 数据治理 | 如何构造可追溯、按来源批准的 byte corpus | 注册表、配额、review、审批和 staging 工具存在；release 被审批阻塞 |

### 3.1 Foundation

Candidate A：360 维状态、共享 byte embedding/output 表及 rank-52 recurrent update。Candidate B：240 维状态、完整循环矩阵和 query/key 投影，读写固定容量 FIFO 状态记忆。二者精确预算分别为 129,600，彼此是替代候选，不能把预算相加。V0 synthetic tasks 包括 delayed retrieval、Boolean composition、给定 SCM 的 intervention、无障碍 grid 和 selective unknown；这些测的是窄而确定的程序任务。

### 3.2 10M / 100M

10M registry 的 1,000 项不是 1,000 个实现或训练模型；报告显示其成熟度按规格、family wrapper、参考实现、编译和运行 smoke 分级。100M 的 family profile 主要回答在特定 CPU/PyTorch/shape 下能否跑以及资源大概如何。某家族单步更快或少用内存，不等于收敛更好或能力更强。

### 3.3 ANC-Omega

Canonical manifest：hidden width 2032、group dimension 16（127 groups）、4 layers、FF width 4064、byte vocab 256、训练上下文 2048、contraction bound 0.95。参数计数是 99,807,776，在约 100M 目标的 1% 容差内。基本递推为每组 h_t=tanh(x_t+W h_(t-1))，层间维护 recurrent state 和固定衰减的 fast/slow trace（0.90/0.99，输出 gain 0.25/0.10）。快慢 trace 当前是零可训练参数的 fixed-timescale baseline，不应称作已学成的语义长期记忆。

## 4. ANC 端到端概念路径

```text
bytes → embedding → grouped recurrent layers → logits
                         ├→ recurrent state
                         ├→ fast trace
                         └→ slow trace

note bytes + ANC states → address → EvidenceBank (raw bytes + metadata)
query → disposable search state → retrieve hit IDs
     → replay original evidence from caller base state
     → process query → answer logits

address vectors → packed INT4 spherical IVF → candidate evidence
session cursor → local centroid routing → drift/confidence check → global re-anchor
```

“IVF certified”指对当前量化 codebook 的检索候选排序有界/与 packed exhaustive scan 一致，不代表原始语义答案正确。Persistent traversal 是带状态的路由优化，仍须和准确率、P95、漂移情形一起评估。

## 5. 训练路径必须分开理解

| 路径 | 数据/目标 | 已做什么 | 不能推出什么 |
|---|---|---|---|
| Foundation byte LM | 本地文本，next-byte CE | 随机 chunk 训练、保存模型和 optimizer | 没有验证循环；chunk 重置状态；不代表多任务认知能力 |
| Foundation task trainer | synthetic prompt/target，target bytes CE | greedy exact match，支持 A/B 与 seed runner | 小型合成任务；指标/基线/校准仍有限 |
| ANC next-byte smoke | 重复合成短文本 | 小模型短训练、checkpoint replay 与切块状态一致性 | 不是 100M 正式 pretraining |
| 100M trainer smoke | synthetic fixture 或 dry-run | 生产采样/更新/存 checkpoint 的路径检查 | 不是正式 corpus release、收敛结果 |
| 100M formal training | 目标 2B byte corpus，manifest 驱动 | trainer 和严格 release gate 已实现 | release 未准备，formal runs=0 |

## 6. 数据与正式训练门

Corpus mixture v1 目标 2,000,000,000 UTF-8 bytes，按中文、英文、代码、数学/逻辑、科学技术和 general web 等类别分配给 14 个活动来源。UTF-8 bytes 是 identity byte-tokenizer 的单位，不可与历史 SentencePiece token 配额直接比较。

正式 release gate 核查：来源/mixture 版本、14 个 source IDs、精确逐源 byte quota、dataset/config/revision/public access、人工审批记录及 permitted use、release approval IDs、corpus SHA-256、release status。当前 approvals manifest 为空，mixture 是 proposed/not collected；acquisition workflow 在零批准来源时只产生 blocked planning/audit，不下载或组装正式 corpus。数据集页面的数据库级许可标签不能自动推出每条底层网页/文档都已获本项目批准。

正式训练入口需显式给 token budget，配置、训练报告、checkpoint 绑定 manifest、corpus hash、seed、预算、optimizer 和 RNG。训练入口存在不等于训练已开始。

## 7. 证据台账与正确读法

| 结果 | 发现 | 结论范围 |
|---|---|---|
| 100M 四家族 CPU profile/AdamW | 2048-token 指定 CPU 配置均可跑，单步梯度/optimizer 有限且参数改变 | 工程 smoke，不是收敛/质量比较 |
| ANC tree VJP/Newton parity | CPU 随机初始化下短序列输出/状态/全模型梯度接近 serial；16–128 token 通过 | 数值 parity，不是长上下文/加速证明 |
| ANC Newton forward throughput | CPU recursive scan 在 128/512/2048 每层显著慢于 serial | 负向 CPU backend 结果；不外推 fused CUDA |
| ANC evidence address v2 | 模板增强显著改善模板迁移，但未见组合检索下降；动态残差未证明有益 | 小型 synthetic 任务 |
| packed IVF | 100K/1M synthetic vectors；四 probe 在抽样上与 packed exhaustive 一致；1M planted target Top-1 低 | 索引对量化库的性质，不是语义检索能力 |
| persistent traversal | K2 降低 scan/P50，准确性和 P95 有折衷 | synthetic correlated/shift streams |
| AMA-Bench adapter | 真实轨迹上 BM25/时间窗等证据检索基线 | 不是 ANC 模型回答成绩 |
| ANC-CIM stage gate | 未晋级；matched retrieval pilot 三 seed 两边均 0/8，loss 更差且部分 memory/pointer checks fail | 明确负结果；workflow conclusion success 仅表示流程结束 |
| ANC evaluator integration | evaluator 支持 ANC-Omega manifest/checkpoint schema；CI 用 7,552 参数 fixture 测接口 | 不代表全尺寸真实 checkpoint 评估 |

最新 main HEAD `41fe097` 修正 ANC adjoint error bound 的范数（`||W^T||_1 = ||W||_inf`）并使无效证书 fail closed。代码注释说明它不包含浮点 roundoff，因此不是端到端浮点认证。

## 8. 主要未完成闭环

1. 14 个语料来源的人审批准、rights/attribution 处置、staging quota audit 和 immutable release。
2. ANC-Omega 正式多 seed 训练、可恢复训练证据、学习曲线、验证/测试 byte-LM 指标及实际 hardware profiling。
3. ANC-Omega 全尺寸训练 checkpoint 的 evaluator 运行；把真实轨迹 AMA-Bench 接入 answer/evidence/abstention model-in-loop。
4. 同预算 baseline、no-read/shuffle/random/oracle 和机制变化/长程/多跳/跨域任务。
5. 记忆写入/冲突事实/多证据互补/遗忘的真实文本实验。
6. 全量 workflow/script 证据追踪，消除旧 README 与近期主线的 drift。

## 9. Promotion ladder

```text
实现和参数合同
  → 小 fixture/integration smoke
  → matched synthetic mechanism experiment
  → real held-out data + multiple seeds
  → formal corpus/model training
  → independent capability evaluation
  → promotion decision
```

某一层通过，只允许声称该层规定的性质。工程 runner 成功不可自动跃迁为能力通过。

## 10. 统一文档入口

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

## 11. 状态维护

维护本总览时，优先引用 main 上最新可复核的实现与报告，并给每条结果记录 code SHA、run、dataset/hash、seed、硬件、task/metric、baseline 和 decision。历史分支结果应标为 branch evidence，不能仅因文件出现在 main 就假定实验在当前 HEAD 重跑。任何来源 approval 或 candidate promotion 状态变化都应更新此处、README 和具体证据文件，保留历史边界。
