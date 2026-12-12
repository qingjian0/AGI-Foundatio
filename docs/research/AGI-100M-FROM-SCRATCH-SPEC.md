# AGI-100M 从零训练技术规格（候选 v1）

- 状态：研究候选 / E1（核心工程原型已实现；真实语料训练与能力验收未完成）
- 日期：2026-12-09
- 项目：`qingjian0/AGI-Foundatio`
- 分支：`research/agi-100m-from-scratch-v1`
- 目标：训练一个约 1 亿参数、随机初始化的自回归语言模型
- 关系：本规格属于基础模型研究候选；按 UAGI-Ω 总纲，进入正式 P2 主线前须完成 P0 仓库审计和 P1 统一评测基线

## 1. 目标与边界

第一版目标是建立可复现的小型语言模型基座，重点考察中文、英文、代码、数学文本建模和指令跟随的可学习性。

“从零训练”定义：
- 所有模型可训练权重均随机初始化；
- 不加载任何预训练模型权重；
- Tokenizer 从本项目获准使用的原始语料独立训练；
- 训练数据、过滤规则、数据顺序、配置、随机种子和 checkpoint 均可追溯；
- 允许使用公开训练框架、优化器实现和教师模型生成的后训练样本，但教师权重不进入学生模型。

本项目不把 100M 参数、训练 Loss 下降、CI 通过或合成任务得分等同于通用智能能力。

## 2. 基准模型配置与精确参数核算

基准架构为 Pre-LN Decoder-only Transformer，采用 RoPE、RMSNorm、SwiGLU、因果自注意力和输入/输出词嵌入权重共享。

| 配置 | 值 |
|---|---:|
| 层数 | 12 |
| Hidden size | 768 |
| Attention heads | 12 |
| Head dimension | 64 |
| SwiGLU intermediate | 2,048 |
| Vocabulary | 16,384（待比较） |
| Context length | 2,048 |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Linear biases | 开启，统一计数 |
| Embedding / LM head | 同一权重存储，共享 |
| Initialization | 随机初始化 |

### 2.1 参数核算

按上述线性层带 bias、RMSNorm 每层两组 scale、最终一组 scale、词嵌入共享计算：

- Token embedding：16,384 × 768 = 12,582,912
- 每层注意力：QKV 与输出投影，共 2,362,368
- 每层 SwiGLU：gate/up/down，共 4,723,456
- 每层 RMSNorm：1,536
- 12 层 Transformer：85,048,320
- 最终 RMSNorm：768
- 独立 LM head：0（与 embedding 共享）

**合计：97,632,000 个可训练参数。**

该数字是由本规格公式得到的设计核算值；实现后必须通过 `sum(p.numel() for p in model.parameters() if p.requires_grad)` 和权重共享存储检查复核。若实现细节变化，必须同步更新参数清单，不能沿用旧数字。

## 3. 架构对照，不预先宣布胜者

第一轮比较采用同一 tokenizer、同一数据切分、同一训练 token 预算和尽可能匹配的训练 FLOPs：

- A：12 × 768，12 heads，SwiGLU 2048（主基线）。
- B：16 层、Hidden 640、10 heads；FFN 宽度由参数核算脚本搜索，使总参数接近 A。
- C：8 层、Hidden 896、14 heads；FFN 宽度由参数核算脚本搜索，使总参数接近 A。

B/C 的最终 FFN 宽度不能凭估算写死；先由脚本枚举可整除的候选宽度并输出实际参数量。若同参数量导致 FLOPs 明显不同，分别报告参数匹配和计算匹配结果。

## 4. Tokenizer 研究

不直接认定 16K 最优。用相同语料、相同预处理规则训练 16K、24K、32K SentencePiece BPE 候选。

主要比较：
- 中文、英文、代码的 bytes/token 与字符/token；
- 代表性文本的序列长度分布；
- 特殊字符、数字、标点、代码缩进和罕见字覆盖；
- 词嵌入参数占总参数比例；
- 固定模型计算预算下的验证集 bits-per-byte 或等价字节级指标。

选择规则：同时考虑压缩效率、词表参数成本和下游验证结果；不以词表越大越好作为原则。Tokenizer 训练集与模型验证/测试集须按文档来源隔离，避免泄漏。

## 5. 数据工程

初始领域配比仅作实验起点，不是锁定真值：

| 领域 | 起始采样权重 |
|---|---:|
| 中文 | 35% |
| 英文 | 25% |
| 代码 | 15% |
| 数学 | 10% |
| 科学 | 10% |
| 其他 | 5% |

必须实现：
1. 来源登记与使用许可/条款记录；
2. 文档解析、编码统一、乱码和异常长度过滤；
3. 精确去重与近似去重；
4. 质量分层与领域标签；
5. Benchmark/测试集污染检查；
6. 按文档分组切分 train/validation/test，防止近重复跨集合；
7. 数据 manifest、样本数、Token 数、哈希和处理版本记录；
8. 代码语料语法检查、数学样本可验证性抽检。

当前实现进度（工程能力，不代表真实语料已完成审计）：
- `scripts/filter_split_corpus.py` 可接收 `--source-metadata` JSON，按输入路径、文件名或 `*` 关联 source_id、source_url、license、license_url、terms_url、attribution、collected_at、license_review_status、reviewed_by 和 notes；每个样本保留来源记录，manifest 汇总登记/声明审核状态。
- 未提供来源元数据时显式记为 `unregistered`、`unknown`、`unverified`；`verified` 只是元数据提供方声明，工具不会自行访问或核实许可证、条款或采集权利。
- 每条样本写入语言与领域标签，当前使用 Unicode 字符比例和关键词/代码标记启发式，标签包括 zh/en/mixed/und 与 code/math/science/general；manifest 汇总标签分布。
- 这些启发式标签只用于初步分层，不能当作可靠语言识别或领域分类器；正式训练前需抽样人工审计并用独立验证集校准分类器。

数据配比通过至少三组预注册实验比较；根据验证集字节级建模指标和独立下游任务共同决定，不根据训练 Loss 单独调配。

## 6. 预训练目标与训练配置

目标：causal language modeling / next-token prediction。

初始优化配置（均为待实验验证的起点）：
- Optimizer：AdamW
- Peak learning rate：3e-4（对照搜索，不视为最优）
- Betas：0.9 / 0.95
- Epsilon：1e-8
- Weight decay：0.1
- Warmup：总训练步数的 2%–3%
- Scheduler：cosine decay
- Gradient clipping：1.0
- Precision：硬件支持时 BF16，否则 FP16/FP32 对照
- Dropout：0 与 0.1 对照
- Sequence packing：开启，并记录 padding/token 利用率
- Gradient accumulation：按实测显存和目标 global batch tokens 确定

训练系统必须保存模型、优化器、学习率调度器、AMP scaler（适用时）、随机数状态、数据游标、配置、代码提交和数据 manifest。恢复训练后须验证 step、数据顺序和学习率连续。

## 7. Token 预算与实验门槛

预算点是累计训练进度/检查点，不表示必须把每一档都作为完整独立训练重复执行：

| 累计 Token | 用途 | 晋级条件 |
|---:|---|---|
| 10M | 前向/反向、数据、checkpoint 冒烟 | 无 NaN；可恢复；验证 Loss 可计算 |
| 100M | 学习率、batch、稳定性筛选 | 多配置比较；无明显过拟合 |
| 300M | 数据配比与架构初筛 | 固定验证集上有稳定差异 |
| 1B | 中期规模曲线 | 验证 Loss 和下游指标持续跟踪 |
| 2B | 第一版正式训练候选 | 边际收益、算力成本和能力指标均记录 |
| 3B | 延长训练对照 | 只有 2B 后仍有明确收益才继续 |

2B Token 是初始预算，不是已证明的计算最优点。最终停止点由验证曲线、下游能力、过拟合、数据质量和实际 GPU 小时共同决定。

理论训练计算量粗估使用 6ND；必须同时记录真实 token throughput、GPU 型号、GPU 小时、峰值显存和实际训练 FLOPs（若可测）。

## 8. 后训练隔离

先保存不可变的 Base checkpoint，再分支进行后训练对照：

- A：Base only；
- B：Base + SFT；
- C：Base + 蒸馏数据 SFT；
- D：Base + SFT + DPO（仅在有可靠偏好对和稳定参考模型时执行）。

所有后训练结果必须与同一 Base revision 对照。教师模型只提供训练样本或软目标，不向学生拷贝权重。分别报告预训练能力、指令能力和蒸馏带来的增益/退化。

## 9. 评测协议

至少报告：
- 预训练：validation loss、perplexity（注明 tokenizer）、bits-per-byte；
- 中文/英文：独立语言建模与任务测试；
- 数学：GSM8K 等公开基准的版本、提示模板和 exact-match；
- 代码：HumanEval 等基准的执行环境、pass@1 和采样设置；
- 推理：BBH 等任务的逐任务成绩；
- 指令：IFEval 或自建约束遵循集；
- 泛化：OOD、未见组合、长尾文本；
- 资源：参数量、训练 token、FLOPs、GPU 小时、显存、吞吐、推理延迟。

公开 benchmark 只作外部参照；建立私有保留测试集，记录哈希并禁止用于数据筛选和训练。报告多随机种子、均值、离散程度和逐种子结果。小样本时不使用不恰当的正态近似区间。

## 10. 必须交付的工程组件

- `configs/agi100m_base.yaml`：模型和训练配置；
- `src/agi_ai/lm100m/model.py`：模型实现；
- `src/agi_ai/lm100m/parameter_count.py`：精确参数审计；
- `scripts/train_tokenizer.py`：Tokenizer 训练；
- `scripts/prepare_corpus.py`：语料清洗、去重、打包；
- `scripts/pretrain_lm.py`：预训练入口；
- `scripts/evaluate_lm.py`：验证集和下游评测；
- `tests/test_lm100m.py`：形状、因果掩码、权重共享、参数量、梯度、保存恢复测试；
- `docs/research/AGI-100M-EXPERIMENT-LOG.md`：实验记录；
- 每个 checkpoint 的配置、数据 manifest、代码 SHA 和训练日志。

实现时优先复用仓库既有数据/训练/评测组件；不得另建重复训练框架。

## 11. 验收门槛

### 工程验收
- 参数统计与规格一致；
- 因果掩码通过未来 token 不影响过去 logits 的测试；
- embedding 与 LM head 确认共享同一存储；
- 随机初始化检查通过；
- 单批次 loss/gradient 有限且非零；
- checkpoint 保存/恢复后输出一致；
- tokenizer 和数据 manifest 可复现；
- CPU smoke 和可用 GPU smoke 通过。

### 能力验收
- 验证 Loss 在保留集上持续改善；
- 多 seed 结果稳定；
- 下游任务相对随机/简单基线有明确增益；
- OOD 和保留测试结果独立报告；
- 任何能力结论限定到实际测试任务，不外推为 AGI。

### 资源验收
在决定正式训练前，必须实测目标 GPU 上的：
- tokens/second；
- 峰值显存；
- 单步时间；
- 最大可用 micro-batch；
- 训练中断恢复耗时。

没有硬件实测时，不填写训练完成时间预测。

## 12. 当前状态与下一步

当前状态：E1 核心工程原型已实现。仓库已有约 97.6M 参数随机初始化 Decoder-only Transformer、精确参数核算、模型测试、SentencePiece 16K/24K/32K 训练入口、语料过滤/切分/来源元数据、启发式语言领域标签、可恢复预训练入口、CPU smoke 与 checkpoint 恢复测试。新增人工审计抽样、人工标签指标计算和同语料 Tokenizer 对照工具。

尚未完成：固定且许可审阅的真实语料集、人工标注结果、分类器真实 precision/recall/F1、16K/24K/32K 真实 Tokenizer 对照数据、架构对照训练、GPU throughput/显存实测、10M Token GPU pilot、正式训练 checkpoint 与下游能力评测。JSONL读取、Tokenizer正文提取、逐文档token span和split隔离的工程接口已补齐，仍需真实数据验收。工程 CI 通过不等于上述实验完成。

执行顺序（沿用 UAGI-Ω 主线门槛）：
1. 完成 P0 仓库审计与 P1 统一评测基线，确认现有组件复用边界；
2. 当前分支全量 CI 通过，保持 PR 为 Draft，修复失败项后再推进；
3. 固定真实语料版本与来源/许可元数据，生成 manifest 和 SHA-256；
4. 按语言/领域分层抽样，完成独立人工标签，计算混淆矩阵、逐类 precision/recall/F1 与覆盖率；
5. 在同一语料、相同预处理下训练并比较 16K/24K/32K Tokenizer；
6. 使用同一 tokenizer、数据切分、token 预算与尽可能匹配的 FLOPs 比较 A/B/C 架构；
7. 在目标 GPU 上测量 tokens/s、峰值显存、step time、micro-batch 和恢复耗时；
8. 通过上述门槛后执行 10M Token pilot，再依据验证指标决定 100M/300M/1B/2B 预算晋级。

任何阶段未通过验收，先修复再晋级；不把设计文档、CI、CPU smoke 或合成样例写成真实语料效果或模型能力证据。

## 13. Progress snapshot (2026-12-10)

The percentages below are project-management estimates against the deliverables in this specification, not model-quality scores.

| Workstream | Progress | Evidence / remaining gate |
|---|---:|---|
| Specification and reference architecture | 100% | E1 design, parameter formula, token-budget gates and evaluation protocol documented |
| Core model engineering | 85% | Model/config/tests and CPU train-resume smoke exist; runtime parameter/storage audit and production training hardening remain |
| Corpus pipeline tooling | 75% | Filtering, deterministic splits, provenance fields, deduplication, contamination flags and manifests exist; no approved production corpus |
| Data governance and human audit | 25% | Source shortlist, registry/release validators and audit/scoring tools exist; no completed human-reviewed production sample or verified source registry |
| Tokenizer engineering | 55% | 16K/24K/32K training and comparison tools exist; no project-corpus tokenizer models or comparative measurements |
| Training-system readiness | 45% | Pretraining entry, scheduler/checkpoint/resume and CPU smoke exist; no target-GPU throughput/memory test or 10M-token GPU pilot |
| Learned-model capability evaluation | 20% | Synthetic oracle and A/B diagnostics exist; current A/B exact retrieval remains 0%, and real language/downstream evaluation is absent |
| Completed 97.6M base-model training | 0% | No production corpus run, trained base checkpoint, or benchmark report |

Overall completion toward the stated outcome — a genuinely pretrained and evaluated 0.1B base model — is estimated at **about 30%**. The E1 engineering prototype is substantially further along (about **70–75%**), but engineering infrastructure is not a trained model.

### Immediate ordered work

1. Close the current Foundation validation run on the latest documentation commit.
2. Add a deterministic copy/lookup trainer sanity test and parameter-matched GRU/MLP baselines; add explicit external-memory ablations.
3. Select and register one real dataset only after source/license review; generate immutable train/validation/test manifests and hashes.
4. Complete a human audit sample and report classifier precision/recall/F1; train and compare 16K/24K/32K tokenizers on that fixed corpus.
5. Run the architecture comparison on identical data/tokenizer/token budget.
6. Measure the target GPU, then execute the 10M-token pilot and evaluate validation loss, bits-per-byte and downstream baselines.
7. Only after the pilot gates pass, progress through 100M/300M/1B/2B tokens and publish the trained checkpoint with full provenance.

The synthetic retrieval experiments do not block the separate base-language-model track; they remain a cognitive-architecture research lane. Do not substitute more synthetic retrieval runs for corpus preparation and the GPU pretraining pilot.

### Dataset source review
- Added [AGI-100M dataset candidate review](AGI-100M-DATASET-SOURCE-REVIEW.md), with pinned Hub revisions and access/license/provenance checks for FineWeb-Edu, Dolma, CulturaX and Wikimedia.
- No candidate is promoted to production. ODC-BY database licensing does not by itself clear all independent source contents; Dolma explicitly retains original-source terms; CulturaX is auto-gated for this connection.
- FineWeb-Edu's 10BT sample is 14 Parquet shards totaling 28,518,193,415 bytes at the inspected revision, so do not treat it as a small local pilot download.

## 14. Compute-budget audit (2026-12-10)

Reference model parameters: N = 97,632,000. For a dense decoder-only Transformer, use the rough training-compute estimate C ≈ 6ND, where D is the number of supervised training tokens. This is a planning approximation, not measured FLOPs.

| Cumulative tokens D | Tokens / parameter | Approx. training FLOPs |
|---:|---:|---:|
| 10M | 0.102 | 5.85792e15 |
| 100M | 1.024 | 5.85792e16 |
| 300M | 3.072 | 1.757376e17 |
| 1B | 10.242 | 5.85792e17 |
| 2B | 20.485 | 1.171584e18 |
| 3B | 30.727 | 1.757376e18 |

The 2B-token budget is approximately 20.5 tokens per parameter. This is consistent with the commonly used Chinchilla-era planning heuristic that model parameters and training tokens should scale roughly together under a fixed compute budget. Hoffmann et al. studied models from 70M to over 16B parameters and found roughly equal scaling of model size and data under their experimental setting (https://arxiv.org/abs/2203.15556). The ratio is not a universal optimum: data quality, tokenizer, architecture, context length, training recipe and target capability can change the best allocation.

Interpretation:
- 10M tokens is a systems/optimization pilot only (~0.10 token/parameter), not a capability-training milestone.
- 100M and 300M are useful for detecting loss instability and comparing controlled configurations, but remain undertrained by the rough 20-token/parameter reference.
- 2B is the first planned base-model candidate budget, not a guaranteed convergence point.
- 3B is an extension only if validation bits-per-byte, downstream results and marginal compute efficiency justify it.
- Do not publish wall-clock estimates from these FLOPs alone. Measure accelerator throughput, memory, step time and recovery on the actual target hardware.
