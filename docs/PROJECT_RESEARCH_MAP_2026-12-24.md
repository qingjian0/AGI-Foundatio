# AGI-Foundatio 研究地图（2026-12-24）

> 历史整理稿。请先读[统一总览](PROJECT_OVERVIEW_ZH.md)。主线评估器已支持 ANC-Omega，旧版云端入口的限制仅适用于其固定版本。日志审计的 false 可能源于缺少记录，不能单独据此判定记忆或指针能力退化。

> 本文是按当前 `main` 文件树、实现、协议和已提交实验记录整理的导航与证据分层。它记录的是仓库状态快照，不是 AGI 能力声明。实验结果只有在其指定数据、硬件、代码版本和协议内成立。

## 0. 一句话结论

AGI-Foundatio 是一个由小预算 Foundation 原型、多尺度架构筛选、ANC-Omega 大模型实现、记忆/证据检索研究、语料治理及自动化实验组成的研究项目。当前最深的工程主线是 ANC-Omega；但正式 100M 预训练仍被语料审批阻塞，且新模型家族的能力评测器尚未完整接入。因此仓库已具备不少可执行研究基础设施和局部机制证据，尚没有可支持通用智能主张的完整训练—评估闭环。

## 1. 仓库规模与导航

当前主分支树约 575 个条目：约 177 个 Actions workflow、222 个脚本、65 个文档、49 个测试、16 个 `src/agi_ai` 文件。数量代表研究活动和自动化规模，不代表验证覆盖率。

| 路径 | 用途 | 阅读入口 |
|---|---|---|
| `README.md` | 旧版 Foundation 目标与项目规则摘要 | 快速入门；需结合本地图理解现状 |
| `src/agi_ai/` | 模型、ANC 状态、记忆与索引实现 | `anc_omega.py`、`anc_evidence_bank.py`、`anc_evidence_ivf.py`、`anc_persistent_traversal.py` |
| `experiments/architecture-search/` | 锁定候选 manifest 与参考配置 | 10M/100M/ANC-Omega 配置；不是训练结果 |
| `scripts/` | 训练、编译、评测、审计和研究探针 | 按报告或 workflow 反向定位 |
| `docs/research/` | 协议、结果、边界和决策记录 | 优先看最新日期、明确写出 protocol/results/limitations 的报告 |
| `corpus/` | 语料来源、配额、审批、review 状态 | acquisition plan 与正式 release 的边界 |
| `tests/` | 代码合同、回归和集成 smoke | 测试通过只说明对应断言通过 |
| `.github/workflows/` | CI 和按需实验调度 | workflow 触发方式、输入和 artifact 是证据链的一部分 |
| `notebooks/` | 云端训练入口草案/固定 commit 运行说明 | 静态检查不等于 notebook 执行或 GPU 训练 |
| `reports/`、`experiments/` | 局部结果与历史配置 | 核对来源 commit、seed、数据与协议 |

## 2. 项目路线：四个预算层次 + 机制主线

### 2.1 Foundation（129,600）

Candidate A 为 360 维状态、256×360 共享字节嵌入/输出表、秩 52 的循环修正；Candidate B 为 240 维状态、共享字节表、完整循环矩阵和 22 维 query/key 投影。两者精确预算相同，均无预训练 tokenizer，输入输出是 UTF-8 byte。A/B 是可证伪的小型结构假设，不能当完整多模态系统。基准 V0 覆盖延迟检索、布尔组合、给定 SCM 的干预预测、无障碍网格规划、选择性未知；任务窄且合成。

### 2.2 10M

注册表列 1,000 个规格、25 个家族：600 个成熟结构、200 个理论结构、200 个原创假设。注册表是搜索空间，不是 1,000 个已实现模型。验证记录显示只编译/运行少数参考实现，匹配候选训练仍为 0。R10/M10/T10 等精确预算原型提供结构基线，但需要候选级训练、对照和能力结果才能选优。

### 2.3 100M 家族工程验证

Transformer、对角 SSM、RWKV-inspired、Linear Attention 被实现为接近 100M 参数参考模型。CPU、单线程、FP32、batch 1、2048 token 的 profile 与一次 AdamW step 测了执行和内存。RWKV 在该轮已测单步速度较快，Linear Attention 内存较低但慢，Transformer 内存高；这些是 runner/实现条件下的工程观察，不是学习质量排名。正式预训练次数报告为 0。

### 2.4 ANC-Omega

ANC-Omega 配置约 99,807,776 可训练参数。模型按字节输入，以精确分组非线性递推推进多层状态；训练/推理状态包括 recurrent、fast memory、slow memory。当前串行 Torch 路径是数值参考。Tree VJP/Newton 是并行化研究后端，须分别通过梯度/状态 parity 和真实硬件收益后才能替代默认。

## 3. ANC 的端到端概念路径

```text
UTF-8 bytes → embedding → grouped recurrent layers
                         ↘ fast / slow state
                   next-byte logits

note bytes + state features → evidence archive/address
query → disposable state branch → retrieve candidates
     → replay selected raw evidence from caller base state
     → process query → answer logits

addresses → packed INT4 spherical IVF → candidate clusters
session cursor → local centroid neighborhood → confidence/drift gate → re-anchor
```

Evidence bank 保存原始 byte spans 和地址。检索不只返回向量：命中的原始证据可以重放进模型状态。IVF 的“认证”是对压缩 INT4 码本的 top-k 搜索给出界限，不代表语义或答案正确。持久 traversal 只是在连续 query 流中复用 centroid 游标，不替代证据本身。

## 4. 训练/数据闭环与阻塞

正式 100M trainer 从 locked manifest 建模，mmap 读取 byte corpus，规定 batch/context、optimizer、schedule、checkpoint 和验证/测试指标。真实训练必须带 corpus manifest，并在模型分配/训练前校验 release 状态、2,000,000,000 byte 精确大小、14 个 active source、逐源额度、revision、审批 ID、reviewer/license/use、版本指纹和 SHA-256。checkpoint 绑定语料 hash、模型 manifest、seed、预算与 optimizer 状态。

当前研究记录写明 14/14 来源待审批，正式 release corpus 不存在，正式 100M training runs 为 0。Acquisition workflow 在无审批时会产出 `blocked_no_approved_sources` 计划报告并跳过下载；这不是采集成功。FineWeb/Common Pile 的数据集级 license 声明不等于每条原始内容都已获准，项目要求保留逐源证据和人工决策。

另一个独立阻塞：当前旧 capability evaluator 不支持 ANC-Omega 的工厂/严格 checkpoint 合同，ANC-Omega 完成训练时只能记录 unsupported-family 状态，而不能伪造能力分数。完整闭环至少要先解决来源审批、语料 release、模型评测器支持、匹配基线和预注册阈值。

## 5. 已有证据目录（按能支持的结论分类）

| 证据 | 已测 | 能支持 | 不能支持 |
|---|---|---|---|
| 100M family profile / AdamW smoke | 四家族 CPU 2048-token 前反传/内存及单次更新 | 可实例化、能反传、能更新、资源粗测 | 收敛、质量、稳定速度排名、AGI |
| ANC 8/16/32/64/128-token parity | serial autograd 对 tree VJP/Newton | 指定随机初始化和短序列上的数值一致性 | 2K 长上下文 parity、GPU speedup、学习收益 |
| ANC production-trainer smoke | synthetic fixture、8 token、一步 AdamW、checkpoint/评估路径 | trainer 集成代码路径 | 正式语料训练、收敛或能力 |
| trained evidence address v2 | 7,552 参数、合成 entity-attribute、3 seeds | 模板增强迁移与组合准确率的具体折衷；动态 address 未获稳定收益 | 自然语言/多跳真实记忆 |
| certified IVF | 合成球面向量、INT4、100K/1M | 指定样本上对 packed full scan 的正确性/压缩性能 | 真实语义地址和答案质量 |
| persistent traversal | 合成相关/突变向量流 | 局部路由的 median latency/scan tradeoff | 真实对话检索质量；P95 甚至有退化 |
| AMA-Bench adapter | 固定真实轨迹测试 split 的显式 turn-reference 子集 | 数据适配、证据检索基线 | ANC 模型回答准确率或完整 benchmark 分数 |
| Foundation synthetic tasks | generator、训练/精确匹配入口 | 流程能运行；任务协议可执行 | 广泛能力和 statistically strong A/B |

## 6. 结果阅读纪律

每条结果必须带上：代码 HEAD/commit、数据来源与 split/hash、模型 manifest、seed、参数量、训练 token/update、硬件/精度、指标定义、baseline、artifact 和明确失败边界。不要把“pass”统一解释为能力通过：CI 可能只跑静态检查、shape/count contract、synthetic smoke、单步更新、数值 parity 或真实数据 retrieval adapter，各自证明范围不同。

## 7. 主要未决问题（按依赖顺序）

1. **数据发布**：14 源逐条审批和许可/归属处置；采集 staging；quota 和审计；生成不可变 release 与 hash。
2. **评测闭环**：实现 ANC-Omega evaluator/model factory/checkpoint contract；固定 held-out task/data；做语言建模与认知任务分离报告。
3. **训练有效性**：至少多 seed 的真实训练学习曲线、验证/测试 bits-per-byte、恢复训练、稳定性和吞吐；对照同预算家族。
4. **能力证据**：防泄漏任务、机制变化、因果发现、长程记忆、组合和跨域迁移；no-read/shuffle/random/oracle 与符号/神经基线。
5. **记忆实际效用**：从合成向量走到真实 held-out 文本；答案 NLL/EM/F1、证据集合召回、多跳互补事实、冲突更新、遗忘与预算匹配。
6. **后端收益**：更长序列 parity、真实 GPU profile、端到端 optimizer step 与吞吐/显存；在达到证据门槛前保留 serial reference。
7. **治理和可读性**：README 对齐当前 ANC/100M 状态；把 177 workflows 分类为 required CI、manual benchmark、scheduled/dispatch、historical/branch-specific，减少读者误判。

## 8. 建议的阅读顺序

1. `README.md` + 本文：目标和真实状态。
2. `docs/foundation-129600.md` 与 A/B：预算和早期原型。
3. `docs/research/AGI-10M-1000-ARCHITECTURE-VALIDATION-V2.md`：候选搜索边界。
4. 最新 AGI-100M architecture validation：CPU/AdamW 证据和零正式训练。
5. `src/agi_ai/anc_omega.py` + ANC-Omega manifest：核心模型和预算。
6. `docs/research/ANC-100M-*PARITY*` 与 trainer smoke：数值/工程路径边界。
7. `anc_evidence_bank.py`、`anc_evidence_ivf.py`、`anc_persistent_traversal.py` + 对应结果：记忆和检索。
8. AMA-Bench 报告：真实轨迹 adapter 与指标覆盖。
9. `corpus/`、`docs/data/`、source review：训练门控和来源状态。
10. 对照每个 workflow 的触发条件和 artifacts，再看报告引用的 commit。

## 9. 维护说明

这是 2026-12-24 对 GitHub `main` 可读取材料的研究地图快照。新增正式训练、审批状态、evaluator 支持、能力结果或 architecture promotion 后，应更新本文“阻塞”和“证据目录”，同时同步 README，保留旧实验的范围与 commit，不把历史结果静默合并成新结论。
