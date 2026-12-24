# AGI-Foundatio 深入梳理：训练路径、ANC 机制和证据谱系

> 历史整理稿。请先读[统一总览](../PROJECT_OVERVIEW_ZH.md)。主线评估器已支持 ANC-Omega，旧版云端入口的限制仅适用于其固定版本。日志审计的 false 可能源于缺少记录，不能单独据此判定记忆或指针能力退化。

**快照日期：2026-12-24**  
**审阅基准：GitHub `main` HEAD `41fe097dd14ac163b68bfb0d02e9feddd0bd808b`**  
**用途：**补充项目研究地图。主分支报告、分支实验、代码 smoke 和能力结果分开标记；不作 AGI 结论。

## 1. 需要先纠正的两处旧描述

1. **最新主分支含 ANC evaluator 支持。** `docs/research/ANC-NATIVE-CAPABILITY-EVALUATOR-V1.md` 和 `scripts/evaluate_native_model_capabilities.py` 已能从 manifest 建 ANC-Omega，并严格载入 trainer checkpoint。旧结论“evaluator 不支持 ANC”已过时。边界是 CI 只用 7,552 参数 fixture 做接口集成测试；没有全尺寸、真实训练 checkpoint 的能力评估。AMA-Bench 仍是另外一条 model-in-loop 工作。
2. **ANC Newton 有负向 CPU 性能结果。** parity 只是正确性；`ANC-NEWTON-FORWARD-THROUGHPUT-V1` 测了 128/512/2048，并发现 CPU recursive prefix scan 慢于 serial。不能只说“parity 通过”，必须同时讲性能否定结论。它不决定 fused CUDA 的表现。

## 2. 最新主分支变化和版本基线

主分支最新提交 `41fe097` 标题为 `fix: correct ANC adjoint error-bound norm contraction`。变化把反向伴随收缩范数写为 `||W^T||_1 = ||W||_inf`，并让无效证书 fail closed，再跨 seed 对 exact autograd 验界。`src/agi_ai/anc_error_bounds.py` 仍明确指出 roundoff 没被包络，所以这不是 IEEE 浮点端到端证明。主线最近先合入了 ANC next-byte/checkpoint replay smoke（#98），随后修正 error-bound 数学（#99 附近最新 commit）。提交标题和代码属于工程正确性演进，不等于候选能力提升。

## 3. ANC-Omega 数学/实现阅读要点

manifest `experiments/architecture-search/agi-100m-anc-omega-reference-v1.json` 锁定：四层、d=2032、group width p=16（每层 127 groups）、FF width 4064、context 2048、byte vocab 256、contraction bound 0.95。参数公式：

`V*d + 2*d + L*(2*d*d + (d/p)*p*p + 2*d*f + f + 5*d) = 99,807,776`

100M 只作目标名；实际差 192,224（0.192224%），在 manifest 1% tolerance 内。不是恰好 100,000,000。

每组的递推是 `h_t = tanh(x_t + W h_(t-1))`。group matrix 是 group 内 dense、group 间 block diagonal。fast/slow state 是衰减率 0.90/0.99、输出 gain 0.25/0.10 的固定 timescale trace；manifest 明记 trainable_parameters=0、experimental fixed-timescale baseline。它们是运行时状态，不是独立学习的长期记忆器。

推理状态估计：每序列 recurrent/fast/slow 各 8128 FP32 元素，总 24,384 元素、97,536 bytes。训练峰值要另算 activation、checkpoint、梯度、Adam moments 和临时缓冲。

## 4. ANC 计算后端证据链

| 路线 | 结果 | 判读 |
|---|---|---|
| Serial grouped tanh | exact production/reference recurrence | 当前生产数值参考 |
| Tree VJP | 8-token 全模型 gradient parity；后续 16/32/64/128 也通过 | 指定 CPU、seed、初始化和 objective 的数值一致性 |
| Newton states + recursive affine prefix | 层/长度状态误差很小，收敛接受 | 正确性成立不代表快 |
| CPU throughput | serial 128/512/2048 每层约 19,938/19,967/19,069 tok/s；Newton 约 1,428/958/735 tok/s；Newton 慢约 13.97×/20.83×/25.94× | CPU 版本明确不晋升；是一个有效负结果 |
| fused CUDA/Triton | 尚无匹配硬件证据 | 不能从 CPU 负结果外推 GPU，也不能借 ParaRNN 的速度宣称 ANC 加速 |
| full-size 100M parity | 8 token full model；长序列 study 至 128 token | 不证明 2K/8K parity 或训练质量 |

Newton benchmark 测单层 forward primitive，排除 embedding/projection/FFN、multi-timescale、backward、optimizer、checkpoint 和 DDP；不能直接当 end-to-end trainer 比速。

## 5. 三类训练脚本不是同一个阶段

### Foundation byte LM

`scripts/train_byte_lm.py` 只训 Candidate A/B 的 next-byte prediction。读取整个本地文本进入 tensor，从随机起点取 chunk，chunk 之间重置 recurrent state/memory；无 validation loop、scheduler、distributed training 或多任务目标。单次 loss 是小语料 byte-LM engineering baseline。

### Foundation synthetic task trainer

`scripts/train_task_model.py` 在 prompt 后 teacher-force target，仅 target 位置算 CE，newline stop byte；评估 greedy exact match。Candidate B memory 按 example reset。`run_task_experiments.py` 可做五 seed汇总，但强基线、校准、完整 compute accounting 和复杂 task family 仍欠缺。

### ANC Omega 100M trainer

独立入口沿用 `scripts/train_agi_100m_linear_attention.py`，由 locked manifest factory 选择 Linear Attention 或 ANC-Omega。真实正式运行需 release corpus manifest 通过来源/精确 byte quota/hash/审批校验。另有短 synthetic smoke 与小 ANC next-byte checkpoint replay smoke；这些不等价于正式 pretrain。

**因此不可混淆：**Foundation 本地训练、合成 task training、100M architecture one-step smoke、ANC 小模型 next-byte smoke、100M formal pretraining。

## 6. Capability evaluator 的正确状态

当前 evaluator 的 `_build_model` 有 `anc_omega` 分支，从 canonical manifest 构造，并从共享 trainer checkpoint `model_state_dict` strict load。记录 context 2048 是训练上下文；更长输入可运行但须标记 extrapolation。hash/参数/任务/内存和指标有记录。

共享 task suite含因果干预、组合规则、延迟 retrieval、grid、unknown 和多位置单事实 retrieval；指标含 exact match、token accuracy、NLL、Brier、ECE。synthetic CI 使用 7,552 参数 fixture + synthetic checkpoint，验证工厂/载入/报告协议，不是 99.8M 真实训练模型结果。AMA-Bench 真轨迹评测是独立入口，尚需接到 model-in-loop，并分报 answer accuracy、evidence grounding、abstention。

旧 PR #55 evaluator 对 129,600 参数 copy lookup 任务曾得 base/OOD 均 0/40 exact match；这是狭任务失败证据，说明任务/表示不匹配，不能推出或否定一般智能整体。

## 7. ANC-CIM 阶段门的真实结论

`reports/anc-stage-acceptance.json` 是 CPU synthetic log evidence。ANC-CIM 最新决定 `do not promote`：三 seed 的 matched retrieval pilot CIM/control 均 0/8 exact-match；三 seed byte-LM loss 更差；paired audit 中 memory_12x256 与 pointer_chains_12x256 都 false，CPU synthetic counts false。workflow conclusion success 只是 jobs 执行完成。GPU、chunk-last logits numeric evidence、packed INT4 million-key/实驻留检索、真实 corpus/pretraining 仍 open。历史 memory run虽一些 synthetic check true，stage acceptance 仍 incomplete。

## 8. Evidence memory / retrieval：从 raw note 到回答的缺口

现有代码链路：模型状态向量作 semantic/dynamic address → EvidenceBank 保存原始 byte span → cosine/可选动态地址排名 → IVF 加速候选搜索 → EvidenceHit 映射回 note id/position → replay 原始 bytes → answer logits。每个模块合同清楚，但全链路的真实问答收益尚未证明。

- **trained address**：7,552 参数、entity/attribute synthetic、三 seed；两模板增强提高模板转移而损失未见组合检索；动态快慢 residual address 未体现稳定增益。
- **INT4 IVF**：100K/1M synthetic unit vector、256 prototypes、32D；固定 4 probes 对 96 sampled queries 100% 同 packed exhaustive scan，但 1M 的 planted target Top-1 35.4%。前者是索引结果 parity，后者是目标识别，意义不同。
- **Persistent local traversal**：相关/突变 synthetic streams，K2 减少 scan 和 P50，但 packed-oracle agreement 下降且 P95 上升；默认保留 global IVF-4。
- **AMA-Bench**：真实 trajectories 适配的证据检索，BM25 Recall@10 0.4446、complete evidence@10 0.3522；未跑 ANC 生成回答。
- **VIPT 提案**：下一瓶颈是 related query stream 的 complementary evidence、多证据组合与价值感知邻居；现有 local cursor 不会学 utility graph。

## 9. 10M/100M 注册表与 promotion

10M stage 1 JSON 比较 README 的“4 compiler smoke”更早/不同口径：该报告记录 3 exact-10M prototypes、0 candidate variants individually implemented、0 compiled/instantiated/runtime validated candidate variants；后续 V2 报告才列出 family-native reference compiler/runtime smoke。版本不同，不应覆盖或平均；按 HEAD 和候选实例粒度解释。

100M manifest/status 字段可能是 `candidate_pending_runtime_and_training_validation` 或 `not_promoted`。`target_trainable_parameters=100000000` 搭配 1% tolerance 是规格约束；actual parameter count 与 promotion status 才是运行事实。任何 architecture shortlist 都不能当质量 winner。

## 10. Workflow 不是一张统一 green badge

当前 177 workflow 大量是 `workflow_dispatch` 的单项 probe/tournament，另外有 push/PR CI、矩阵 jobs、source dashboard/acquisition 和 smoke。某个 workflow 成功只对其 job 断言有效；例如一个 native probe 通过不会验证其他机制，acquisition planning 通过也不会批准数据。下一步审计要逐 YAML 抽取：`on` 条件、inputs、script、runner、timeout、artifact、与哪份 report/decision 对应。不能因存在或成功数量判项目进展。

## 11. 概念层面：项目“AGI”是目标函数，不是实现声明

研究章程把可识别性、未知/拒答、主动实验、模型族外机制作为理想系统的核心。UAGI-001 的 `P(Y=1)=p*q` 证明在指定模型下只观察结果无法拆分执行可靠度 p 和环境响应 q；校准独立 telemetry 或 do(A=1) 才能识别。UAGI-002 的序贯信息增益模拟展示了模型族闭合会导致高置信错判，需 unknown/bottom model 与开放假设。它是科学推理要求和受控模拟，不是当前 ANC 已具备自主科学能力。

这与模型主线有张力：Foundation/ANC 的主训练目标主要仍是 byte next-token CE；研究目标要求主动设计实验、辨认不可识别和模型外机制。把二者连接起来，需要明确的任务/交互训练协议和独立评估，现在不能由语言建模目标自动推导出来。

## 12. 下一轮完整审计的可执行顺序

1. 读取全部 177 workflow 的 YAML `on/jobs/run/upload-artifact`，生成 workflow→script→report map。
2. 从 222 scripts 按 workflow 引用归组，识别 orphan、重复、历史和主线脚本。
3. 枚举 `docs/research` 结果类文档和 `reports/*.json`，提取 SHA、run、seed、data、metric、decision 做一张 evidence ledger。
4. 对 14 corpus source 逐行比较 mixture allocation、registry pin、review decision、approval，确认各状态而非只看总计。
5. 从 `anc_omega.py` 的 forward/checkpoint/fast-slow state 与 trainer factory逐函数追踪；对照 manifest 参数公式和 checkpoint schema。
6. 核查分支结果是否已合入 main；报告路径存在不能说明其引用 HEAD 就是当前 main。
7. 最后更新 README 导航和当前阻塞，并由用户评审地图，不自动把实验候选晋级。

本文补充了深层结果与路径，但不声称以上七项逐文件审计已完成。
