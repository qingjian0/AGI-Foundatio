# AGI-100M 主线跨 PR 集成审计与训练准入门（2026-12-18）

## 结论

当前 AGI-100M 工作分布在三个仍开放的研究 PR 中：PR #30（从零训练与语料主线）、PR #47（10M/100M 多架构实例化与运行时验证）、PR #46（Top-30 检索/融合机制实验）。三者产物有价值，但尚未形成一套可直接启动正式训练的统一 release。

**正式 100M 预训练仍为 0 次。** 当前最重要的工作不是再扩充候选数量，而是消除 tokenizer、token budget、语料发布清单和架构配置之间的接口冲突。

## 1. 三条 PR 的边界

| PR | 当前定位 | 已有证据 | 尚未完成 |
|---|---|---|---|
| #30 | 原生语言模型、SentencePiece 语料和训练数据管线 | 16K 词表候选、文档级采样器、动态配比、语料采集/审计工具、预训练 smoke | 最新 CI、600 条人工审计、来源权利审批、正式语料冻结、GPU profile、正式训练 |
| #47 | 10M 架构搜索及 100M 同参数家族参考实现 | 1,000 个静态候选规格；4 个 100M 家族参考模型真实参数核验；CPU forward/backward | Transformer 2,048 context、SSM/RWKV 完整 profile 重跑、同设备 benchmark、GPU profile、匹配 token 训练 |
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

当前证据不是同条件排名：
- 四个模型都通过了短序列 CPU forward/backward。
- Linear Attention 有 2,048-token CPU profile 和独立的 sequence-2 AdamW update smoke。
- SSM/RWKV 的 2,048-token profile 工作流正在重跑。
- Transformer 仍缺 2,048-token 内存/吞吐 profile。
- 尚无统一 GPU、相同精度、相同 batch/context、相同 token budget 的匹配训练。

因此当前没有架构胜者。正式训练架构应由完整上下文可运行性、峰值显存、吞吐、稳定性和匹配 token 的验证曲线共同决定，而不是由短序列速度决定。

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

- PR #30 最新修复提交：13fd3afb8ca6774561ad73b9567f02f3f0816de0。修复了 Foundation lint 中 tests/test_architecture_search.py 的两个未使用 import。新的 Foundation、人工审计抽样及相关 CI 已排队；本提交尚无通过结果。
- PR #47：100M 家族验证工作流的失败点发生在 SSM full-context profile 阶段，日志显示 runner shutdown/cancel，不是模型数值断言失败。已对失败 job 发起单 job rerun，当前排队。
- PR #46：F0/F1/F2 结果报告已提交，PR 仍为 Draft。
- 100M 正式训练：0。
- 10M matched-budget 正式训练：0。
- 100M 最终架构胜者：无。
- 正式批准并冻结的统一训练语料：无。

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
