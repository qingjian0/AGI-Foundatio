# AGI-100M 主线跨 PR 集成审计与训练准入门（2026-12-18）

## 结论

当前 AGI-100M 工作分布在三个仍开放的研究 PR 中：PR #30（从零训练与语料主线）、PR #47（10M/100M 多架构实例化与运行时验证）、PR #46（Top-30 检索/融合机制实验）。三者产物有价值，但尚未形成一套可直接启动正式训练的统一 release。

**正式 100M 预训练仍为 0 次。** 当前最重要的工作不是再扩充候选数量，而是消除 tokenizer、token budget、语料发布清单和架构配置之间的接口冲突。

## 1. 三条 PR 的边界

| PR | 当前定位 | 已有证据 | 尚未完成 |
|---|---|---|---|
| #30 | 原生语言模型、SentencePiece 语料和训练数据管线 | 16K 词表候选、文档级采样器、动态配比、语料采集/审计工具、预训练 smoke | 最新 CI、600 条人工审计、来源权利审批、正式语料冻结、GPU profile、正式训练 |
| #47 | 10M 架构搜索及 100M 同参数家族参考实现 | 1,000 个静态候选规格；4 个 100M 家族实际参数核验；Transformer 与 Linear Attention 已有 2,048-token CPU profile | SSM/RWKV 2,048 profile 完成、同设备统一 benchmark、GPU profile、匹配 token 训练、同参数预算复核 |
| #46 | Top-30 认知/检索机制研究 | F0/F1/F2 三种子训练与 OOD 报告；F2 在合成任务中实现 source-span exact copy | F0 完整 OOD 对照、Key Prefix 路由改进、自然语言任务迁移 |

PR #46 的约 13 万参数合成检索实验，不是 100M 基础模型训练证据；PR #47 的 1,000 个静态规格也不等于 1,000 个已训练模型。

## 2. 必须统一的四个接口

### 2.1 Tokenizer 与 token budget 冲突

PR #30 当前 baseline 配置使用：
- SentencePiece 词表候选：16,384 / 24,576 / 32,768；当前 YAML baseline 为 16,384。
- 训练预算：2,000,000,000 SentencePiece tokens。
- 训练配置：12 层、hidden size 768、12 heads、context 2,048、BF16。

PR #47 当前 100M linear-attention reference 使用：
- byte-level tokenizer，词表 256。
- release gate 要求 corpus 恰好 2,000,000,000 bytes。
- 训练预算按 1,999,998,976 byte tokens 计算，约 20.0 byte tokens/parameter。
- 参考模型参数量 99,971,370，训练默认 FP32，64-token activation checkpoint。

**两套预算不可直接视为同一个数据集规格。** 2B bytes 不等于 2B SentencePiece tokens；两种 tokenizer 的序列长度、上下文语义、吞吐、损失尺度和语料 quota 计算都不同。下一版 release manifest 必须明确 tokenizer 文件 SHA-256、tokenizer 类型、精确 token 计数器、corpus bytes、token 数及各自的校验方式。

### 2.2 架构候选冲突

PR #30 的 12-layer SentencePiece Transformer 是一个可运行 baseline；PR #47 已有四个接近 100M 的家族参考：

| Family | Candidate | 实际参数 |
|---|---|---:|
| Transformer | A100-TRF-001 | 100,024,704 |
| Diagonal SSM | A100-SSM-001 | 99,999,240 |
| RWKV-inspired | A100-RWKV-001 | 99,999,672 |
| ELU+1 Linear Attention | A100-LIN-001 | 99,971,370 |

PR #30 的 SentencePiece Transformer reference 实际参数量为 97,632,000；PR #47 四个家族候选约为 99.97M–100.02M，规模接近但不是严格相同参数预算（约 2.4% 差距）。固定 tokenizer 后还需把各家族重新求解到同一参数数，才能做“同参数”比较。

目前只有两份可核验的 2,048-token CPU profile。两者均为 batch=1、单线程、FP32、CPU，只完成 forward/backward，未包含 AdamW step：
| Family | Params | Forward | Backward | Peak RSS |
|---|---:|---:|---:|---:|
| Transformer | 100,024,704 | 13.783 s | 20.514 s | 5.83 GB |
| Linear Attention | 99,971,370 | 52.862 s | 146.807 s | 3.02 GB |

- 四个模型均通过短序列 CPU forward/backward。
- Transformer 2048 profile 与 256/512/1024 memory ladder 已通过；Linear Attention 2048 profile 已通过，另有独立的 sequence-2 AdamW update smoke。
- Diagonal SSM 旧 profile 在 runner shutdown signal 后中断，未生成有效报告；RWKV 旧 profile job 尚未得到可核验 Artifact。
- 新的 2048 full-context recovery workflow 已排队，concurrency group 已切换到 v2，避免旧 profile run 的锁阻塞新一轮。
- 尚无统一 GPU、相同精度、相同 batch/context、相同 token budget 的匹配训练；当前 CPU 结果不能外推为 GPU 训练吞吐或显存结论。

因此当前没有架构胜者。Transformer 在当前 CPU 测试中更快，Linear Attention 的 RSS 更低；两者尚未比较 optimizer-step 峰值，也没有同设备 GPU 对照。正式架构选择仍需完整上下文、optimizer step、峰值显存、吞吐、稳定性和匹配 token 验证曲线共同决定。

### 2.3 语料 quota 与实际采集冲突

PR #30 当前候选配比为 2B SentencePiece tokens：

| Category | Target share | Target tokens |
|---|---:|---:|
| Chinese general | 32% | 640M |
| English general | 18% | 360M |
| Math & logic | 10% | 200M |
| Code | 12% | 240M |
| Science & technology | 10% | 200M |
| Books & encyclopedia | 8% | 160M |
| Education & tutorials | 5% | 100M |
| Other languages | 5% | 100M |

绑定到 2026-12-17 acquisition artifact 的审计快照报告：
- 1,207,648,609 tokens，目标覆盖 60.3824%。
- 846,685 unique documents；去除 10,463 exact duplicates。
- Chinese general 79,813,135 / 640M（12.47%）。
- English general 108,544,337 / 360M（30.15%）。
- Science & technology 49,143,730 / 200M（24.57%）。
- Code 153,993,689 / 240M（64.16%）。
- Books & encyclopedia 90,232,437 / 160M（56.40%）。
- Math & logic 531,128,879 / 200M（265.56%），明显超额。
- 600 条分层人工抽审样本已生成，但该审计 artifact 中五个标注字段仍为空；来源许可审核仍 pending。

这意味着后续采集优先级应按缺口而不是原始计划顺序安排：中文优先，其次英文和科技；暂停扩充已超额的数学逻辑。实际重新配比必须先冻结同一 tokenizer 计数口径，再执行 downsample/rebalance。

### 2.4 Source registry 与 release gate 冲突

PR #30 使用 corpus/source-review-register.v1.json 等来源审查和 SentencePiece token manifest；PR #47 的训练入口使用另一套 source-registry-v1.json、mixture-v1.json、approvals-v1.json，并要求 14 个 active sources 的逐来源批准、精确 byte quota 和 2B-byte corpus hash。

这两套 registry / approval schema 必须映射为一个规范 release manifest，避免：
- 同一来源在两个注册表中 ID 不一致；
- 来源级许可批准与文档级采样状态混淆；
- token quota 和 byte quota 重复或漏算；
- tokenizer hash、dataset revision、split manifest 和 corpus SHA 不一致。

## 3. 现有运行状态快照

### PR #30：SentencePiece 语料与原生训练主线

- 当前 HEAD：`ffe26700f51e3894c526a67b1e9a5efad4be6eb8`。最近新增 `corpus/source-review-register.v1.json`，把 Wikimedia、Dolma 3.5、Orca Math、ArXiv 等所选来源的 revision/config 和来源审查信息登记到版本库，并增加 baseline provenance 一致性测试。
- 这次 source register 更新属于来源追溯，不代表许可批准：登记中的来源仍标记 `license_review_status=pending`。
- Foundation Run `50265016831`、curation Run `50265010761`、human-audit sampling Run `50265016761` 均已创建，当前状态 queued；Chinese/science source candidate pilot Run `50265016813` 为 pending。尚未取得这些新任务的成功 Artifact。
- 旧 acquisition snapshot 为 1,207,648,609 SentencePiece tokens（2B 目标的 60.3824%），846,685 unique documents，exact duplicate removed 10,463。600 条人工审计样本已生成，但五个标注字段仍为空；对应来源许可复核仍 pending。
- 动态混合链路已连接到训练入口：`pretrain_lm100m.py` 按累计训练 token 阈值加载并应用 schedule；checkpoint 保存 schedule SHA、切换索引、已应用前缀和 sampler 状态。Document-aware sampler 已进入训练入口，测试覆盖文档边界、索引完整性、训练调用与 checkpoint/resume。
- 动态 schedule 当前有 builder/compiler/runtime 单元测试；尚未找到将动态 schedule、完整训练循环、切换事件和 checkpoint/resume 全部串起来的端到端测试。下一轮补强该项，并核对正式运行命令是否强制 `--require-document-index` 与 token SHA 验证。

### PR #47：1000 候选与四家族原型

- 当前 HEAD：`73a78f21ca33f67060763fe5a98e8ebaaf60f192`。最新修复仅调整 Linear Attention 分块流式状态测试的 FP32 累加容差（absolute tolerance 1e-5→2e-5，relative tolerance 仍为 1e-5）；模型方程没有更改。
- 最新 10M architecture validation Run `50265335270` 已创建并排队，目标验证该修复。较早 Foundation Run `50263829822` 在 140 项测试中 139 项通过，唯一失败是 chunked-stream accumulator state 的严格浮点对照。
- 旧 2048 profile Run `50248857006`：Transformer memory ladder 和 Linear Attention profile 成功；SSM job 因 runner shutdown signal 中断且没有有效报告；RWKV job 尚无可核验 Artifact。新 profile recovery Run `50264698246` 已排队，head 为模型代码未变化的 `6a42520`，profile 并发组已切换为 v2。
- 10M/100M 的 profile/Smoke 是原型验证，不是 matched-budget 正式训练；截至本快照，10M matched-budget 正式训练仍为 0，100M 正式训练仍为 0。
- PR #47 的 14-source acquisition plan Run `50248852211` 生成的计划状态为 `blocked_no_approved_sources`：active sources=14，eligible sources=0，target=2,000,000,000 bytes；collect 和 audit 被跳过。不能把目标 bytes 当作已采集语料。

### PR #46：检索与融合机制

- PR #46 仍是独立研究线。约 13 万参数的合成检索实验不能作为 100M 语言模型预训练证据，也不能与四家族 100M profile 混为同一排名。
- 现有多种子 OOD 结果接近随机水平，尚未证明该检索机制能迁移到自然语言基础模型。

### 统一项目状态

- 2B SentencePiece-token 配置与 PR #47 的 2B-byte release contract 仍是两套不同数据口径，必须在唯一 release manifest 中明确选定并重算。
- PR #30 来源审核与 PR #47 14-source approval manifest 尚未统一；PR #47 目前 0/14 source approvals。
- 可复核的 2048 CPU profile 目前为 Transformer、Linear Attention 两家族；没有可比较的 SSM/RWKV 2048 报告，没有 GPU profile。
- 100M 正式预训练：0 次；正式权重：0；最终架构胜者：无；正式批准并冻结的统一语料：无。

## 4. 统一准入顺序

1. **锁定 tokenizer contract**：明确最终采用 SentencePiece 还是 byte-level；同时定义 byte count、model-token count、EOS 计数和 context 的语义。
2. **锁定 architecture contract**：四个 100M 家族在相同硬件、相同 precision、context 2,048 下完成 forward/backward、optimizer-step 峰值显存和吞吐测量；Transformer 补齐 full-context profile。
3. **锁定 corpus contract**：将两个 source registry 合并成一个规范 schema；每条 shard 固定 dataset revision、source/config、license evidence、split、tokenizer hash、byte/token quotas、SHA-256。
4. **完成数据审计**：完成人工样本标注、加权 precision/recall 与质量统计；逐来源完成许可和内容来源审查；按最终 tokenizer 重新去重、污染扫描、quota rebalance。
5. **建立唯一 release manifest**：包含模型配置、tokenizer、语料分片、split IDs、来源批准 IDs、token/byte 统计、全部 SHA-256。
6. **匹配预算 pilot**：同一语料快照、同一 token budget、相同 seeds 和 optimizer schedule，对架构候选做小规模训练；以 held-out bits-per-byte / bits-per-token、各领域验证损失和任务指标综合判断。
7. **冻结并启动正式训练**：只有 release manifest 所有哈希和审批通过，才启动正式 100M 训练。

## 5. 本审计使用的项目证据

- PR #30：https://github.com/qingjian0/AGI-Foundatio/pull/30
- PR #47：https://github.com/qingjian0/AGI-Foundatio/pull/47
- PR #46：https://github.com/qingjian0/AGI-Foundatio/pull/46
- 2026-12-17 acquired mixture audit：https://github.com/qingjian0/AGI-Foundatio/blob/research/agi-100m-from-scratch-v1/docs/research/AGI-100M-ACQUIRED-MIXTURE-AUDIT-2026-12-17.md
- 100M family runtime comparison：https://github.com/qingjian0/AGI-Foundatio/blob/research/agi-10m-1000-architecture-v2/reports/agi-100m-family-runtime-comparison-v1.json
- Native training entry：https://github.com/qingjian0/AGI-Foundatio/blob/research/agi-10m-1000-architecture-v2/docs/research/AGI-100M-NATIVE-TRAINING-ENTRY-V1.md
