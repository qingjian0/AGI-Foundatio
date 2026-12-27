# AGI-Foundatio 项目深度梳理（2026-12-24）

> 来自 [PR #119](https://github.com/qingjian0/AGI-Foundatio/pull/119) 的历史记录。文中的路线、状态与统计保留原貌，当前入口见[主线说明](https://github.com/qingjian0/AGI-Foundatio/blob/main/README.md)。

## 0. 审计口径

本报告针对 GitHub 仓库 `qingjian0/AGI-Foundatio` 的 `main` 分支快照，审计基准提交：

- 分支：`main`
- HEAD：`41fe097dd14ac163b68bfb0d02e9feddd0bd808b`
- 主线最后提交：2026-12-23，修正 ANC adjoint 误差界的范数收缩，并对无效证书采用 fail-closed 处理
- 审计时间：2026-12-24

我读了根 README、关键架构/评测/训练文档、语料清单、主线提交与 CI 记录，并盘点了全树路径和 PR 元数据。对 220 个脚本与 177 个工作流，本报告完成的是文件/命名/文档/主线关系层面的盘点，不声称逐行审阅了全部实现。下面会把直接读到的事实、文档自述的实验结果、以及审计判断分开标记。

## 1. 项目到底是什么

### 1.1 仓库原有方向

当前 `main` 的 README 原来把项目定义为：研究一个本地优先的通用智能架构，目标能力包括经验学习、内部表征形成与修正、因果和逻辑推理、规划、语言、跨领域迁移、记忆及受控自我改进。README 明确写了：参数量、架构命名、流畅输出、单元测试或单一窄基准都不能单独证明 AGI。

最初的版本阶梯是：

| 阶段 | 原设计含义 |
|---|---|
| Foundation | 精确 129,600 个可训练标量的完整核心研究基线 |
| Extended | 只有基础版暴露出瓶颈后，扩展容量或计算算子 |
| General | 跨领域学习、迁移、持续适应和自主任务获取 |
| Complete | 学习、推理、规划、语言、记忆、自我改进的一体化系统 |

这是原研究设计路线，不是已完成的产品路线，也不是用户刚才重新确定的唯一方向。原设计的大前提仍可参考：每个主张要有对照、消融、可复现证据，不能把运行通路等同于能力。

### 1.2 用户刚刚重新说明的方向

这次对话中重新确认的是：

- 做开源智能系统；
- 第一阶段集中在代码和数学；
- 要“足够聪明”，目标是理解足够深，达到人类顶尖水平并争取超越；
- 不止复现已知答案，而是从已知推测未知；
- 能提出猜想、算法或解释，使用证明、代码或实验验证，并根据反例和失败修正。

这是项目愿景。它没有指定参数规模、架构、语料、许可证或训练计划。审计不能把仓库最近做得最多的 ANC 自动推成新愿景的实现路线。

## 2. 发展脉络：研究线如何变多

仓库和开放 PR 展示出至少五代并行探索。以下是按文档与目录整理的时间线，不代表每条都合入了 `main`。

### A. UAGI 认知、因果与世界模型探索

12 月 8 日的研究上下文记录了通用智能机制假设：经验学习、表征修正、逻辑/因果推理、规划、记忆、持续适应、自主实验和受控自我改进；还记录了 UAGI-001/002 可识别性与主动实验设计，以及后续未知遥测、机制漂移、模型族外机制发现、自主修正等问题。

随后 PR 形成世界模型/信念状态的分支链：UAGI-019/020 持续世界模型、UAGI-025 统一认知评测、UAGI-026 可执行世界模型、UAGI-027 观测式信念状态、UAGI-028 精确有限状态贝叶斯信念滤波及组合因果世界模型、UAGI-029 联合隐藏状态和动力学模型信念。这条线主要存在于开放 PR 和分支中，不能据此说这些模块已成为当前 `main` 的整合系统。

### B. Foundation：129,600 参数精确预算

`docs/foundation-129600.md` 把 129,600 定义为总可训练标量硬预算，要求计入嵌入、偏置、归一化、初始状态、记忆和辅助头等；冻结常数与运行时状态另行说明。它是参数记账和候选比较合同，不是“已训练出 129,600 参数的智能体”的证据。

两个在 `main` 有实现和合同测试的候选：

- **Candidate A**：256×360 绑定字节嵌入/输出表（92,160）+ 52×360 与 360×52 两个低秩矩阵（各 18,720）= 129,600。无训练偏置/归一化/输出头/学习初始状态；零状态开始。
- **Candidate B**：256×240 绑定字节嵌入/输出表（61,440）+ 240×240 全秩转移（57,600）+ 两个 22×240 查询/键投影（各 5,280）= 129,600。记忆是固定容量运行时状态（文档默认 128 项），不是训练参数。

两者都是字节级序列模型。统一 UTF-8 输入流只是接口一致，不自动代表模型理解自然语言、代码、数学或多模态语义。两个候选都没有被证明具备通用智能；“精确预算”只证明计数符合规格。

### C. UAGI 参数扩展与 10M 架构搜索

主线包含 10M 家族/注册表/编译相关研究文档和代码：

- 1,000 个候选规格、25 个家族：600 个已有架构候选、200 个理论候选、200 个原创假设。
- 文档列出的 3 个精确 10M 参考原型：R10 低秩递归、M10 全秩递归加情景状态检索、T10 单块因果 Transformer。
- 只有少数家族编译器有候选级运行烟测：Transformer、对角 SSM、RWKV 共 3 个。
- 文档明确说 997 个规格还不是经过逐候选验证的模型，另外 22 个家族没有对应 10M 参考原型。
- 没有完成候选级、匹配预算的训练比较，因此注册表规模不是已比较模型数，更不是模型胜负排名。

### D. AGI-100M 与 ANC-Ω

后续工程重心扩展到约 100M 参数字节模型及 ANC-Ω。当前 `main` 中的 ANC 文档描述了分组精确 tanh 递归、显式状态、快/慢记忆迹、绑定字节嵌入、残差前馈块和激活检查点。其 canonical 实现与训练入口被文档列为：

- `src/agi_ai/anc_omega.py`
- `scripts/train_agi_100m_linear_attention.py`
- `scripts/anc_certified_scan.py`（同一递归算子的数值参考）

主线文档写出的 ANC 候选解析参数量为 **99,807,776**。这是一项架构规格/参数审计，不是预训练质量证据。

ANC 的固定快/慢指数状态迹（衰减 0.90/0.99，输出增益 0.25/0.10）让每条序列运行状态从 8,128 增至 24,384 个 FP32 元素，仍不增加训练参数。文档明确将它称为固定时间尺度记忆基线，而非关联检索、选择性写入或长上下文能力证据。

全尺寸 CPU 训练烟测走了真实 trainer 路径：合成测试 fixture、99,807,776 参数、8 个字节 token、batch 1、sequence length 8、一次 AdamW 更新，并做微型验证/测试。主线文档报告 held-out BPB 从 7.887 恶化到 16.774。正确结论是“全尺寸代码路径能执行，但这次极小训练没有质量改进”；不是正式语料预训练、收敛或能力结果。正式的 100M 预训练没有完成。

### E. ANC 记忆与高效执行的支线

ANC 周围增加了不少单独实验线：

- 循环/伴随梯度与数值参考：serial、tree/Newton、adjoint parity、误差界；
- ANC evidence bank、语义地址、训练式地址对齐、原文回放；
- packed INT4 / IVF 检索、持久遍历、million-key 合成 CPU 检索；
- 长序列/状态 carry、checkpoint replay、延迟记忆；
- 固定与可学习 retention、字节语言模型、语料小规模训练。

这些是不同的机制或系统实验。它们有些只是小模型/合成数据/CPU 的探针，有些是管线合同；要逐项看具体报告，不能把“实验通过”合并成“ANC 记忆有效”或“模型已理解”。

## 3. 代码与目录现状

`main` 树递归列出 575 个路径项（含目录）。主要目录和文件数量如下：

| 路径 | 项数 | 实际角色 |
|---|---:|---|
| `src/` | 17（含目录项） | 16 个 Python 模块，含 Foundation、ANC、benchmark、检索和 Transformer/RWKV/SSM/linear-attention 家族 |
| `scripts/` | 222 个路径项；其中 220 个 Python 脚本 | 数据、审计、编译、训练、评测、benchmark、ANC/JOT/native 单项实验 |
| `tests/` | 49 个 Python 测试文件 | 参数/模型/数据/评测/流程和实验合同 |
| `docs/` | 65 个路径项，其中 45 个在 `docs/research/` | 设计、协议、审计、研究结果；存在多个日期和版本的并行文档 |
| `experiments/` | 11 个路径项 | 架构注册表、参考配置和结果输入 |
| `corpus/` | 5 个文件 | 来源登记、混合方案、批准表、来源审查决策和政策 |
| `parameters/` | 2 个路径项 | 参数/家族定义 |
| `reports/` | 11 个结果文件 | JSON 形式的 family profile、因子审计、ANC 数值/性能等 |
| `notebooks/` | 1 个路径项 | 云/交互训练入口 |
| `versions/` | 1 个路径项 | 版本记录/目录 |
| `.github/workflows/` | 177 个工作流 | Foundation、ANC、JOT、native、10M/100M、语料与 task 实验自动化 |

16 个 `src/agi_ai` Python 模块为：`ama_bench.py`、`anc_error_bounds.py`、`anc_evidence_bank.py`、`anc_evidence_ivf.py`、`anc_omega.py`、`anc_persistent_traversal.py`、`benchmark.py`、`foundation.py`、`foundation_memory.py`、`jot_resident_ivf.py`、`linear_attention_family.py`、`rwkv_family.py`、`scale10m.py`、`ssm_family.py`、`transformer_family.py`，以及 `__init__.py`。

工作流按文件名大致是：133 个 `native-`、21 个 `anc-`、15 个 `jot-`、3 个 `agi-`、2 个 `agi100m-`，以及 `ci`、`mixture`、`task` 各 1 个。很多文件名是单个研究问题；这能增加探针覆盖，也会显著提高 CI 成本、入口发现成本和维护成本。要通过工作流定义和运行记录确认哪些仍有用、哪些只需保留结果，不应只因文件多就直接删除。

项目配置当前为 `agi-foundatio 0.1.0`、Python >=3.11；基础依赖为空，`dev` 可选依赖为 pytest/ruff/numpy，`train` 可选依赖为 torch >=2.4。包描述仍写“Exact-budget native intelligence architecture research”。仓库公开但 GitHub 未识别到许可证，根目录也没有 `LICENSE` 文件。**公开可见不等于已明确授予开源复用权利**；如果项目目标是开源，许可证与第三方语料/代码的许可兼容是必须解决的项目问题。

## 4. 目前评测到底测了什么

### 4.1 Synthetic Cognitive Benchmark V0

`docs/cognitive-benchmark-v0.md` 定义五类 prompt/completion 任务：

1. 延迟检索：在 8 条干扰事实后找键值，OOD 使用未见 key/value 标识。
2. 组合规则：根据事实求布尔表达式，OOD 留出 XOR 与 AND 的组合。
3. 因果干预：已提供结构方程和外生变量，按 `do(X)` 预测；测试介入值与观测值不同，不测试从观察数据发现因果关系。
4. 网格规划：生成到目标的最短路径；V0 无障碍物，OOD 只换网格长宽比。
5. 选择性未知：回答有证据事实、缺失属性时拒答；OOD 使用未见实体标识。

文档自己列出了限制：生成器小且确定、检索只测有限干扰、因果任务把机制直接给了模型、网格没有障碍、Boolean 只留出一种组合。它没有代码编写/修错任务，没有证明评审器，也没有数学新定理/推导任务。它是能运行的任务支架，不是广义智能测试集。

### 4.2 Task training harness

`scripts/train_task_model.py` 用 byte-level teacher forcing 训练 Foundation A/B，只在目标字节位置算交叉熵；评估用贪心解码到换行/长度上限，报告精确匹配。多 seed runner 已存在，文档协议要求 5 seeds，但主线未找到与它对应的正式结果报表；文档也明确标出生成器小、指标不全、单 seed 不能说明通用能力。

根 README 仍把当前字节 LM 描述成尚无 task-conditioned trainer 的状态，这与当前 tree 中已存在 `train_task_model.py`、`run_task_experiments.py` 和较新 task harness 文档不一致。README 已滞后于实现，是仓库入口的维护问题。

### 4.3 Native capability evaluator

ANC evaluator 能严格加载检查点并记录哈希、来源、上下文长度和多项 synthetic task 指标。但文档所述 CPU CI 使用 7,552 参数 fixture 生成、保存和重载 checkpoint；这验证评估链路，不等于 99.8M 正式训练模型通过能力评测。文档还记录过一个旧 archived-checkpoint copy-lookup 实验，在 base 与 held-out 两组各 0/40 exact match；这是窄任务迁移失败的负结果，不是“整体模型 0 分”。

### 4.4 AMA-Bench retrieval

这里有真实交互轨迹数据上的检索基线，但不是 ANC 模型答题或完整 AMA-Bench 结果：

- 208 episodes、14,944 events、2,496 QA tasks、6 个 domain；
- 1,817 个任务具有可对齐的显式 turn reference（覆盖 72.796%）；无显式 reference 的任务未计入 reference retrieval 子集；
- BM25 Recall@10 = 0.4446，one-hop temporal window = 0.4379，recency = 0.3302，random = 0.2888，oracle diagnostic = 0.9908；
- 朴素邻近事件扩展低于 BM25，应保留为负控制；
- oracle 是诊断上界，不是可部署检索系统。

该报告证明检索评测 adapter 和若干基线运行了，且揭示较大召回差距；不证明模型已能从记忆回答问题。

### 4.5 ANC 数值/性能证据

`anc_certified_scan.py` 是递归算子的实验数值 oracle。文档明确说：浮点界不是 directed-rounding 形式区间证书；目前 adjoint bound 假设固定 upstream gradient，不是完整端到端训练梯度证书；超界时 serial fallback 才给出可靠参考。这是严格区分“数值估计”和“形式证书”的良好做法。Newton/tree 的速度优势仍需相同 GPU、精度、负载的端到端实测，CPU reference 不足以宣布更快。

## 5. 数据、语料和训练准备度

### 5.1 Proposed corpus

`corpus/mixture-v1.json` 是 **proposed_not_collected**，目标 2,000,000,000 UTF-8 字节（与 byte tokenizer token 一一对应），不是已抓取/已批准语料。计划配比为：

| 类别 | 份额 | 目标字节 |
|---|---:|---:|
| 中文 | 35% | 700M |
| 英文 | 20% | 400M |
| 代码 | 15% | 300M |
| 数学/逻辑 | 10% | 200M |
| 科学/技术 | 10% | 200M |
| 通用网页 | 5% | 100M |
| 书籍/百科 | 3% | 60M |
| 其他 | 2% | 40M |

### 5.2 Registry and approvals

来源登记表有 18 个来源条目：14 个 active mix 来源，另有 reserve/quarantine 来源。来源包括 FineWeb/FineWeb-2、Stack v2、arXiv、LibreTexts、PubMed、USGPO、News、Library of Congress、Project Gutenberg 等；部分条目使用逐文档许可，部分为数据库级或混合公共部门许可，必须逐一核对原始内容权利、归属义务和允许用途。

当前 `approvals-v1.json` 的 approved_sources 为空。来源审查决策文件列出 14 个 active sources，全部为 `pending`，没有 reviewer。文档禁止从“公开可访问”或 Hub license 标签推断批准。严格的 corpus validator 设计为：无批准不进入正式 ingestion。

因此：
- 2B-byte mixture 是目标配置，不是现成训练集；
- 14 个 active source 不能视作已获批准；
- 当前缺的不是只差下载，而是来源权利审查、证据哈希、允许用途和正式 release；
- 按这个 gate，正式预训练尚不能声称已经开始或完成。

### 5.3 当前训练等级

仓库有 local byte LM、task trainer、10M family runtime smoke、ANC production trainer 和 checkpoint/replay 代码。但这些阶段必须分开：

- **有**：前向/反向、参数核算、状态/chunk/replay、语料门禁、检查点读写、若干模型/流程 CI；
- **有小型试点/烟测**：合成字节数据、少量 token、单步/短程 CPU；
- **尚无**：经完整来源批准的正式 2B-byte release、可称为正式预训练的 100M 训练、经独立 held-out code/math tasks 证明的强能力结果。

## 6. CI、测试与开发状态

HEAD `41fe097` 的主线 Actions 最近有两项成功运行：Foundation validation 与 ANC state contract CPU。检查内容是这两个工作流实际覆盖的合同，不是全仓库每个研究工作流同时通过，也不是能力证明。更早的主线记录还包括 10M prototype/runtime、ANC full-size smoke 等工作流。

目录里有 49 个 test 文件，覆盖面很广，但：
- 测试合同通过只说明特定输入/配置的实现行为；
- 许多独立实验 workflow 按 dispatch 或 PR 分支运行，不能把单次全绿看成一个综合能力 gate；
- 结果来源于不同 commit、不同分支和不同 fixture；报告必须绑定准确 HEAD、数据哈希、参数配置和运行 ID；
- 需确认 177 个 workflow 是否都仍是当前支持的研究入口，避免重复成本和过时 workflow 长期占位。

## 7. PR/分支管理：当前最明显的仓库治理风险

当前 open PR API 返回 **57 个开放 PR**：

- 46 个 draft，11 个非 draft；
- 27 个以 `main` 为 base，30 个以其他研究/集成分支为 base；
- 按 PR 标题与分支名粗分类（类别有语义重叠，但每项只计一次）：17 个 UAGI/world-model、10 个 ANC/JOT、9 个 architecture、4 个 scale/data、3 个 docs、14 个其他。
- 这不是 57 项都能独立合并。多个分支存在明显堆叠关系，例子包括 Candidate C v5.1→v5.2→v5.3、architecture-search-100→v2-100、UAGI-026→027→028、ANC integration/contract 与 10M/100M source-review/phone training 分支。
- PR #90 自己写明几个快照有共同祖先、PR #89 仍排除在整合之外，且“不授权 merge main”；它是阶段收敛提案，不代表已完成的主线合并。
- 非 draft PR 并不等于验证完成；有的非 draft 仍有分支依赖或只做文档/管线。
- 过多工作流和开放 PR 使项目状态不易从 `main`、README 或 PR 列表一眼判断。

本次重新定向后，先前基于旧方向开出的 PR #118 已关闭，未合入。PR #119 当前提出新项目章程与 README 重写，仍未合入。不要把这两个 PR 混进已批准的主线状态。

## 8. 仓库与愿景之间的差距

| 用户新愿景要求 | 当前仓库状态 | 判断 |
|---|---|---|
| 开源智能系统 | 仓库公开，但没有 LICENSE/许可声明 | 代码开放可见，法律上的复用许可未明确 |
| 第一阶段深度理解代码 | 有 code 数据类别和很多模型脚本，没有专门 code understanding/coding/debug benchmark 主线 | 训练材料构想存在，能力证据缺失 |
| 第一阶段深度理解数学 | corpus 有 math_logic 配额；当前 synthetic suite 只有有限 Boolean 组合 | 有少量逻辑任务，不等于数学推导/证明能力 |
| 从已知推出未知 | OOD 在 Boolean 组合、键值标识等窄设置出现 | 有窄泛化探针，没有足以支撑广泛新问题推理的证据 |
| 提出猜想/算法 | 有很多 architecture hypothesis scripts | 提出架构候选不等于系统能独立提出有价值数学/代码新发现 |
| 证明/运行实验检查 | 有数值 oracle、pytest、合成 evaluator、CPU smoke | 检查机制基础较强；缺针对数学证明和真实代码任务的闭环评测 |
| 遇反例后修正 | 有 checkpoint/replay、若干失败分析、实验消融 | 工程复现和研究者迭代存在；模型自主纠错能力未证明 |
| 争取顶尖乃至超越 | 无足够独立、强基线、held-out 结果 | 这是愿景，不是当前能力结论 |

**核心判断：**仓库在“研究基础设施、精确参数架构、复现合同、模型记忆/递归实验”上很活跃，但尚没有一个被证据链确认的 code-and-math intelligent system。眼下最需要先梳理的不是再扩一个模型，而是明确目标评测、标注现有证据、决定哪些研究资产值得延续。

## 9. 应保留、待判定、应标历史的资产

### 建议保留为通用研究基础

- 精确参数计数和模型合同；
- 训练/检查点/replay 的确定性合同；
- corpus provenance、记录级许可和 fail-closed 审核；
- 合成任务生成器的 split/hash/version 机制；
- 对照、消融、负结果、seed 和运行 ID 的报告规范；
- 数值计算 serial oracle、误差估算边界和可靠 fallback；
- 可复用的评测框架与数据 adapter。

### 必须评测后再决定是否作主线

- Foundation A/B、R10/M10/T10、ANC-Ω；
- memory/evidence bank、IVF、retention、tree/Newton backend；
- 100M 的训练预算和 2B-byte corpus mixture；
- 目前探索过的 Transformer、SSM、RWKV、linear attention、各种 native/JOT 改造。

### 应清楚标作历史/未整合

- 仅存在于开放、堆叠 PR 的 UAGI world-model 与 Candidate C 链；
- 未安装/未训练/未评测的 registry candidate；
- 只有 smoke 或 pipeline status 的 workflow；
- 旧 README 与新实现已不一致的说明；
- 没有 mainline artifact 或完整来源链的临时结果。

这里的“历史”不是删除。先加状态标签和索引，确认有无可复现的重要证据，再决定是否归档、合并或重做。

## 10. 建议的整理顺序

### 第一步：项目章程和入口统一

PR #119 已提出 `docs/PROJECT-CHARTER.md` 和新 README。需要把它们作为“项目目标说明候选”，评审后再决定是否合入。此章程不选择模型。

### 第二步：建立研究资产总账

对每个实验 family 统一记录：

`ID | 问题 | 代码入口 | 主线/分支 | 数据与许可 | 参数/算力 | seed | control | result artifact | 当前结论 | evidence stage | next decision`

先自动生成文件清单，再人工核对文档与结果。找不到 run artifact 的记录写“缺失”，不要从成功工作流名称反推成绩。

### 第三步：整理 57 个 PR

逐项标记：可合并到 main、必须按依赖顺序合并、继续研究但不进 main、合并结果后关闭、过时关闭。先按 base/ref graph 找拓扑顺序，避免把一条长实验链全部保留为独立待合 PR。

### 第四步：锁定第一项 code/math 能力评测

评测先于选型。至少区分：
- 代码理解、按 spec 实现、单元测试失败后的 debugging、跨仓库/跨 API 迁移；
- 数学定义/推导、多步证明、反例检查、算法设计和复杂度推理；
- 已见形式 vs 结构新组合；
- 不准工具、可用解释器/测试器、可用 proof checker 的条件；
- 正确性、可靠性、校准、工具成本、重复运行、数据污染审查。
每道题要有预设验证器或专家审查规则。数学答案不能只按自然语言 exact match；代码不能只看是否能运行。

### 第五步：评测后再选模型和数据

只有拿到小而可信的 baseline 后，才决定 A/B、10M、ANC 或其他架构谁进入实验主线；确认 code/math 语料许可后再训。训练预算和开源 release 条款也要随之定义。

## 11. 当前明确不能下的结论

- 不能说 ANC 是用户重新确认方向的正式架构；
- 不能说 99.8M 模型已预训练或已具备代码/数学能力；
- 不能把 1,000 个 registry 候选说成 1,000 个已实现模型；
- 不能把 2B-byte 语料计划说成已收集/已批准语料；
- 不能把合成 benchmark 或 CI 通过说成通用智能证据；
- 不能把真实 AMA-Bench retrieval baseline 说成模型的 QA 成绩；
- 不能因仓库公开就说已经确定开源许可证；
- 不能假设 57 个开放 PR 可独立合并或都仍值得继续。

## 12. 初步结论

现在的项目更准确地说是：一个快速扩张的 AGI 架构与训练研究仓库，积累了不少可复现实验工具和技术候选，但项目入口、研究线、开放分支和能力验证尚未统一到“先深度理解代码与数学、再从已知推未知并验证新想法”的目标上。

这次梳理的第一件具体工作，是让新愿景进入一个明确可评审的章程 PR（#119），并开始将仓库状态按证据登记。接下来的重点应是把 220 个脚本、177 个 workflow、多个候选家族和 57 个开放 PR 转成可检索的研究资产总账与依赖图；完成它之前，不应继续把实验数量当作项目进展。

## 附录 A：开放 PR 完整清单（审计快照）

下表按 PR 编号列出审计时的开放 PR。base 不是 `main` 的条目依赖相应分支；开放状态不能单独说明其仍有效。

| PR | 标题 | 状态 | head → base |
|---:|---|---|---|
| [#3](https://github.com/qingjian0/AGI-Foundatio/pull/3) | Add cognitive experiments and exact-budget A-Expanded V0 | open | `research/task-experiments-v0` → `main` |
| [#4](https://github.com/qingjian0/AGI-Foundatio/pull/4) | Add UAGI identifiability and active experiment research | open | `research/uagi-active-identifiability` → `main` |
| [#5](https://github.com/qingjian0/AGI-Foundatio/pull/5) | Consolidate the general AGI research program and evidence map | open | `research/unified-agi-program-map` → `main` |
| [#6](https://github.com/qingjian0/AGI-Foundatio/pull/6) | docs: preserve AGI-Foundatio conversation context | open | `docs/chat-context-2026-12-08` → `main` |
| [#7](https://github.com/qingjian0/AGI-Foundatio/pull/7) | Preserve 129.6K A Core and derive 129.6M A-Expanded model | draft | `research/model-scale-ladder-0.1b-1b` → `main` |
| [#9](https://github.com/qingjian0/AGI-Foundatio/pull/9) | Add UAGI-006–023 exploration, causal research, and capability evaluation | open | `research/uagi-006-mainline` → `main` |
| [#11](https://github.com/qingjian0/AGI-Foundatio/pull/11) | UAGI-022: add exact-budget 1.296M recurrent prototype | draft | `research/uagi-022-scaled-recurrent-mainline` → `main` |
| [#12](https://github.com/qingjian0/AGI-Foundatio/pull/12) | UAGI-023: add exact-budget sparse expert recurrent prototype | draft | `research/uagi-023-sparse-expert-prototype` → `main` |
| [#13](https://github.com/qingjian0/AGI-Foundatio/pull/13) | UAGI-024: add matched dense-sparse systems comparison | draft | `research/uagi-024-dense-sparse-comparison` → `research/uagi-023-sparse-expert-prototype` |
| [#14](https://github.com/qingjian0/AGI-Foundatio/pull/14) | UAGI-025: define unified cognitive evaluation protocol | draft | `research/uagi-025-cognitive-evaluation` → `research/uagi-024-dense-sparse-comparison` |
| [#15](https://github.com/qingjian0/AGI-Foundatio/pull/15) | Research: Hugging Face backbone benchmark v1 | open | `research/hf-backbone-benchmark-v1` → `main` |
| [#16](https://github.com/qingjian0/AGI-Foundatio/pull/16) | Research: UAGI-019 continual world-model learning prototype | draft | `research/uagi-019-continual-world-model` → `main` |
| [#17](https://github.com/qingjian0/AGI-Foundatio/pull/17) | Research: UAGI-020 compositional continual world models | draft | `research/uagi-020-compositional-world-model` → `main` |
| [#18](https://github.com/qingjian0/AGI-Foundatio/pull/18) | UAGI-026: executable world-model prototype | draft | `research/uagi-026-world-model-prototype` → `research/uagi-025-cognitive-evaluation` |
| [#19](https://github.com/qingjian0/AGI-Foundatio/pull/19) | Research: UAGI-027 observation-only belief-state world model | draft | `research/uagi-027-observation-belief-state` → `research/uagi-026-world-model-prototype` |
| [#20](https://github.com/qingjian0/AGI-Foundatio/pull/20) | UAGI-028: validate compositional mechanism reuse | draft | `research/uagi-027-compositional-mechanism-learner` → `research/uagi-020-compositional-world-model` |
| [#22](https://github.com/qingjian0/AGI-Foundatio/pull/22) | Research: UAGI-028 modular causal world model and compositional continual learning | draft | `research/uagi-028-modular-causal-world-model-v2` → `research/uagi-027-observation-belief-state` |
| [#23](https://github.com/qingjian0/AGI-Foundatio/pull/23) | UAGI-028: Exact finite-state Bayesian belief filter | draft | `research/uagi-028-explicit-belief-filter` → `research/uagi-027-observation-belief-state` |
| [#24](https://github.com/qingjian0/AGI-Foundatio/pull/24) | UAGI-028A: Observable quotient belief states | draft | `research/uagi-028a-observable-quotient` → `research/uagi-028-explicit-belief-filter` |
| [#25](https://github.com/qingjian0/AGI-Foundatio/pull/25) | UAGI-029: joint hidden-state and dynamics-model belief | draft | `research/uagi-029-joint-state-model-belief` → `research/uagi-028a-observable-quotient` |
| [#29](https://github.com/qingjian0/AGI-Foundatio/pull/29) | Lock UAGI-Ω research charter and execution gates | open | `docs/uagi-omega-execution-charter` → `main` |
| [#30](https://github.com/qingjian0/AGI-Foundatio/pull/30) | Research: AGI-100M from-scratch language model v1 | draft | `research/agi-100m-from-scratch-v1` → `main` |
| [#31](https://github.com/qingjian0/AGI-Foundatio/pull/31) | Add cross-model UAGI-025 dataset parity audit | open | `research/uagi025-parity-audit-v1` → `main` |
| [#32](https://github.com/qingjian0/AGI-Foundatio/pull/32) | feat: add bounded-concurrency GitHub batch executor | draft | `feat/github-batch-executor` → `main` |
| [#33](https://github.com/qingjian0/AGI-Foundatio/pull/33) | Research: 100-candidate architecture search framework | draft | `research/architecture-search-100` → `main` |
| [#34](https://github.com/qingjian0/AGI-Foundatio/pull/34) | Research: add 100 additional V2 architecture candidates | draft | `research/architecture-search-v2-100` → `research/architecture-search-100` |
| [#35](https://github.com/qingjian0/AGI-Foundatio/pull/35) | research: add fact-segmented retrieval v1 contract | draft | `research/fact-segmented-retrieval-v1` → `research/architecture-search-v2-100` |
| [#36](https://github.com/qingjian0/AGI-Foundatio/pull/36) | Implement B4 fact-segmented retrieval matcher | draft | `research/fact-segmented-retrieval-b4` → `research/fact-segmented-retrieval-v1` |
| [#37](https://github.com/qingjian0/AGI-Foundatio/pull/37) | Research: run seed-matched B4 retrieval capability pilot | draft | `research/fact-segmented-retrieval-b4-pilot` → `research/fact-segmented-retrieval-b4` |
| [#38](https://github.com/qingjian0/AGI-Foundatio/pull/38) | Research: Candidate C v5.1 randomized write-schedule validation | draft | `research/candidate-c-v5-1-implementation` → `research/agi-100m-from-scratch-v1` |
| [#39](https://github.com/qingjian0/AGI-Foundatio/pull/39) | Research: record B3 route-weight sweep results | draft | `research/b3-route-weight-results` → `research/architecture-search-v2-100` |
| [#40](https://github.com/qingjian0/AGI-Foundatio/pull/40) | Research: Candidate C v5.2 autoregressive multi-byte decoder | draft | `research/candidate-c-v5-2-multibyte` → `research/candidate-c-v5-1-implementation` |
| [#41](https://github.com/qingjian0/AGI-Foundatio/pull/41) | Research: Candidate C v5.3 exposure-matched diagnostic pilot | draft | `research/candidate-c-v5-3-exposure-pilot` → `research/candidate-c-v5-2-multibyte` |
| [#42](https://github.com/qingjian0/AGI-Foundatio/pull/42) | Research: Candidate C v5.3 controlled generalization diagnostics | draft | `research/candidate-c-v5-3-generalization-diagnostics` → `research/candidate-c-v5-3-exposure-pilot` |
| [#43](https://github.com/qingjian0/AGI-Foundatio/pull/43) | Research: reproducible concurrency benchmark harness | draft | `research/concurrency-benchmark-harness` → `main` |
| [#44](https://github.com/qingjian0/AGI-Foundatio/pull/44) | Research: Candidate C v5.3 oracle retrieval/decoder decomposition | draft | `research/candidate-c-v5-3-oracle-decomposition` → `research/candidate-c-v5-3-generalization-diagnostics` |
| [#45](https://github.com/qingjian0/AGI-Foundatio/pull/45) | Research: G4 retrieval stress benchmark v0.3 | draft | `research/architecture-g4-retrieval-stress-v03` → `research/architecture-search-v2-100` |
| [#46](https://github.com/qingjian0/AGI-Foundatio/pull/46) | Research: unify Top-30 architecture registry and fusion plan | draft | `research/top30-unified-research-v01` → `research/architecture-search-v2-100` |
| [#48](https://github.com/qingjian0/AGI-Foundatio/pull/48) | Add mobile-friendly cloud GPU smoke-training notebook | draft | `feat/mobile-cloud-training-notebook` → `research/agi-100m-from-scratch-v1` |
| [#49](https://github.com/qingjian0/AGI-Foundatio/pull/49) | Restore mixture audit sampling YAML and round-trip the 600-document review pack | draft | `fix/mixture-audit-yaml-newlines` → `research/agi-100m-from-scratch-v1` |
| [#50](https://github.com/qingjian0/AGI-Foundatio/pull/50) | Measure four 100M families on CUDA and report missing corpus approvals | draft | `feat/byte-corpus-and-gpu-preflight` → `research/agi-10m-1000-architecture-v2` |
| [#51](https://github.com/qingjian0/AGI-Foundatio/pull/51) | Document the research branch dependencies and verified 100M evidence | draft | `docs/research-integration-snapshot-20261219` → `main` |
| [#53](https://github.com/qingjian0/AGI-Foundatio/pull/53) | Define single native model capability gates | draft | `research/single-native-model-capability-contract-v1` → `research/agi-10m-1000-architecture-v2` |
| [#54](https://github.com/qingjian0/AGI-Foundatio/pull/54) | docs: add unbounded AGI-native research plan | open | `docs/agi-native-unbounded-plan-20261219` → `main` |
| [#55](https://github.com/qingjian0/AGI-Foundatio/pull/55) | Add shared native model capability evaluator | draft | `feat/native-model-capability-evaluator-v1` → `research/single-native-model-capability-contract-v1` |
| [#56](https://github.com/qingjian0/AGI-Foundatio/pull/56) | Add phone-first cloud entry for resumable AGI-100M training | draft | `feat/agi100m-phone-cloud-training-v1` → `feat/agi100m-evidence-bound-release-v1` |
| [#57](https://github.com/qingjian0/AGI-Foundatio/pull/57) | Add source-by-source corpus approval review packet | draft | `docs/agi100m-source-review-pack-v1` → `research/agi-10m-1000-architecture-v2` |
| [#81](https://github.com/qingjian0/AGI-Foundatio/pull/81) | [ANC] Sweep Newton iteration budgets and count affine scans | draft | `research/anc-newton-budget-sweep-v1` → `main` |
| [#82](https://github.com/qingjian0/AGI-Foundatio/pull/82) | Evaluate residual-checked overlap for ANC grouped recurrence | draft | `research/anc-overlap-recurrence-v1` → `main` |
| [#87](https://github.com/qingjian0/AGI-Foundatio/pull/87) | ANC: commit-bound regression evidence and fail-closed stage gate | draft | `research/anc-stage-evidence-gate-v1` → `main` |
| [#88](https://github.com/qingjian0/AGI-Foundatio/pull/88) | ANC: resident packed INT4 IVF and matched million-key CPU benchmark | draft | `research/jot-packed-resident-ivf-v1` → `main` |
| [#89](https://github.com/qingjian0/AGI-Foundatio/pull/89) | ANC: repair empty/streaming state contracts and CUDA test device handling | draft | `research/anc-contract-empty-state-cuda-v1` → `research/anc-torch-adjoint-contract-v1` |
| [#90](https://github.com/qingjian0/AGI-Foundatio/pull/90) | ANC Ω-MAX: converge validated training, evidence and retrieval components | draft | `integration/anc-omega-stage-convergence` → `main` |
| [#99](https://github.com/qingjian0/AGI-Foundatio/pull/99) | ANC local corpus training with deterministic batch replay | open | `research/anc-local-byte-training` → `main` |
| [#100](https://github.com/qingjian0/AGI-Foundatio/pull/100) | ANC: full slot-retention and stochastic checkpoint replay contracts | draft | `research/anc-omega-retention-replay-contract-v1` → `main` |
| [#117](https://github.com/qingjian0/AGI-Foundatio/pull/117) | ANC: matched real-text retention initialization competition | draft | `research/anc-retention-language-20261223` → `integration/anc-unified-20261222` |
| [#119](https://github.com/qingjian0/AGI-Foundatio/pull/119) | docs: reset AGI project framing and audit repository | open | `docs/restart-project-charter` → `main` |

## 附录 B：语料来源登记全表

这是 main 快照中 registry 的全部 18 条来源记录。active 来源均在审查决策文件中列为 pending；reserve/quarantine 未计入 2B mixture。许可字段只是登记信息，不能替代源站条款和样本文档审查。

| Source ID | 类别 | 状态 | 许可登记 |
|---|---|---|---|
| `fineweb2_mandarin` | chinese | active / pending review | dataset_level_odc_by_upstream_review_required |
| `fineweb2_cantonese` | chinese | active / pending review | dataset_level_odc_by_upstream_review_required |
| `fineweb_en` | english | active / pending review | dataset_level_odc_by_upstream_review_required |
| `fineweb2_multilingual_other` | other | active / pending review | dataset_level_odc_by_upstream_review_required |
| `fineweb_edu_en` | english | active / pending review | dataset_level_odc_by_upstream_review_required |
| `commonpile_stackv2_open_code` | code | active / pending review | per_record_license_required |
| `commonpile_arxiv_math_cc` | math_logic | active / pending review | per_record_license_required |
| `commonpile_libretexts_math` | math_logic | active / pending review | per_record_license_required |
| `commonpile_pubmed_scitech` | science_technology | active / pending review | per_record_license_required |
| `commonpile_arxiv_abstracts_scitech` | science_technology | active / pending review | dataset_metadata_cc0_abstracts_only |
| `commonpile_usgpo_scitech` | science_technology | active / pending review | record_provenance_review_required |
| `commonpile_news_cc` | general_web | active / pending review | per_record_license_required |
| `commonpile_library_of_congress_books` | books_encyclopedia | active / pending review | dataset_license_cc_by4_per_record_review_required |
| `commonpile_project_gutenberg_books` | books_encyclopedia | active / pending review | per_record_public_domain_required |
| `fineweb2_multilingual_wikipedia_reserve` | chinese | reserve/quarantine; not allocated | share_alike_and_attribution_review_required |
| `gair_mathpile_commercial_reserve` | math_logic | reserve/quarantine; not allocated | cc_by_sa_4_share_alike_review_required |
| `openwebmath_quarantine` | math_logic | reserve/quarantine; not allocated | license_metadata_missing_quarantined |
| `codeparrot_github_code_clean_quarantine` | code | reserve/quarantine; not allocated | dataset_tag_does_not_replace_upstream_code_license_quarantined |

## 附录 C：`src/agi_ai` 模块职责与边界（按模块 docstring/接口核对）

| 模块 | 主要职责 | 明确边界/解读 |
|---|---|---|
| `foundation.py` | 129,600 参数字节级循环 Candidate A | 研究基线，不是 AGI 声明；绑定输入/输出嵌入 |
| `foundation_memory.py` | Candidate B，固定 FIFO 运行态记忆 + 学习 query/key | 记忆容量是运行参数；参数预算不包含动态存储 |
| `benchmark.py` | 五类确定性 synthetic task 生成器与 split 校验 | 模块 docstring 明确只测窄操作技能，不测通用智能 |
| `scale10m.py` | R10/M10/T10 精确 10M 原型 | 架构验证原型；docstring 明确未训练 |
| `transformer_family.py` | 按候选规格求解 10M Transformer 预算并实例化 | 这是家族编译器/参考模型，不代表每个 registry 候选已支持 |
| `ssm_family.py` | 10M 对角 SSM family reference | `s4_like` 是对角递归参考，不是 S4/S5/Mamba 精确复现 |
| `rwkv_family.py` | 10M RWKV-inspired matrix-state recurrent compiler | 文档明说不是 RWKV-4/5/6/7 精确实现或 checkpoint reproduction |
| `linear_attention_family.py` | 10M ELU+1 线性注意力参考实现 | 文档明说不是 RetNet、GLA 或 DeltaNet 精确复现 |
| `anc_omega.py` | ANC 因果 byte LM、分组 tanh recurrence、显式状态、memory scan、serial/tree-adjoint 路径 | tree/Newton 为可选实验路径；serial 仍是参考，数值/训练证书边界见 §4.5 |
| `anc_error_bounds.py` | 固定上游梯度条件下的 grouped recurrence 实数误差界 | 不是端到端训练梯度证书；并非形式向外舍入区间算法 |
| `anc_evidence_bank.py` | 非参数 ANC evidence archive、地址检索、原始 byte span replay | 是模型旁路的证据存储/检索机制；自身存在不证明模型学会记忆 |
| `anc_evidence_ivf.py` | ANC evidence address 的 packed INT4 spherical IVF 与自适应 probing | 重点是压缩与检索上界/停止条件，不是语言生成能力 |
| `anc_persistent_traversal.py` | 在关联查询间保留检索 cursor 的本地 traversal prototype | retrieval routing 组件，不是完整 agent 或自主规划器 |
| `jot_resident_ivf.py` | NumPy CPU resident packed INT4 IVF | docstring 明确不是 language model 或 GPU 性能声明 |
| `ama_bench.py` | 固定版本 AMA-Bench ingest、事件索引、BM25/turn retrieval metrics | 记录和检索工具；当前报告不是 learned model answer evaluation |
| `__init__.py` | 对可选 PyTorch 重组件采用 lazy imports | 让轻量数据/benchmark 工具在不装训练依赖时可用 |

这个模块清单说明 `src/` 其实有三类不同资产：早期精确参数模型、规模/家族编译参考、以及 ANC 记忆/数值/检索工具。把它们都叫“AGI 核心”会抹掉实现成熟度和证据差别。
