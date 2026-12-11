# AGI-100M 数据源候选清单（预审版）

日期：2026-12-10；来源卡片复核：2026-12-11

## 结论

当前不登记任何候选为 `verified`。先按数据集版本建立来源记录，再完成条款核对、样本检查和人工审核。候选列表用于决定审查顺序，不代表训练许可已经确认。

## 候选比较

| 数据集 | 语言覆盖 | 数据集页声明 | 关键约束/未决项 | 本项目处理 |
|---|---|---|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 英文 | ODC-By v1.0 | 数据卡明确说明同时受 Common Crawl Terms of Use 约束；ODC-By 对数据库权利的许可不能替代对每条网页内容及其他权利的核验 | 英文候选；先检查具体配置、采样版本和 Common Crawl 条款 |
| [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | 多语言，含 zh/en | Hub 数据卡标注 CC BY-SA 3.0 与 GFDL；数据卡指向 Wikimedia dumps 法律说明 | Hub 卡片的 3.0 标识与当前 Wikimedia 法律页的 4.0 表述存在版本差异；须锁定 dump 日期、适用条款、署名与相同方式共享义务 | 中文候选；按具体 dump 和页面历史核验，不能只复制 Hub license 标签 |
| [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX) | 167 种语言，含 zh/en | 数据卡明确沿用 mC4 与 OSCAR 的许可条款 | 下载需接受 HF 门控条件并提供联系信息；底层数据许可分别适用，不能将其简化成单一宽松许可证 | 暂缓；逐一完成 mC4/OSCAR 来源和条款审查后再评估 |
| [Dolma](https://huggingface.co/datasets/allenai/dolma) | 英文 | ODC-By | 数据库许可与原始来源条款并存；必须保留原始来源限制及归属信息 | 可作为英文候选研究，不进入首批登记，直到来源级审查完成 |

## 2026-12-11：已采集语料来源卡片复核

本节依据当前候选包的 `source-metadata.json`、`token-counts.json`，以及对应 Hugging Face 数据集卡片。它是来源追踪和预审记录，不构成法律结论或许可批准。

### 当前候选包的来源构成

| 来源仓库 | 实际 Token | 占总量 | 元数据声明 |
|---|---:|---:|---|
| `allenai/dolma3.5_pool` | 1,039,457,219 | 66.55% | ODC-By |
| `wikimedia/wikipedia` | 440,518,559 | 28.20% | CC-BY-SA-3.0 + GFDL |
| `CShorten/ML-ArXiv-Papers` | 34,786,161 | 2.23% | AFL-3.0 |
| `microsoft/orca-math-word-problems-200k` | 29,607,356 | 1.90% | MIT |
| `RimshaAIWizard/armanc_scientific_papers_arxiv_dataset` | 17,591,704 | 1.13% | unknown |

前两项合计 94.75% Token，来源集中度较高。当前包登记 24 个 shard 配置条目，但这不等于 24 个独立来源。全部 24 条的 `license_review_status` 仍为 `pending`；来源清单没有形成逐来源许可批准。

### 按实际使用配置拆分

- Wikimedia：使用 `20231101.en` 与 `20231101.zh`。Hub 卡片声明 CC-BY-SA-3.0 与 GFDL，数据来自 Wikimedia dumps。必须进一步固定对应 dump 快照、适用的内容许可版本、署名方式和相同方式共享义务。
- Dolma 3.5 Pool：使用 `swallow-code`、`common_pile_textbook`、`cc_all_dressed`、`finemath`、`proofpile2`、`swallow-math`、`hplt`。总仓库卡片声明 ODC-By；其 README 还描述了不同子池的上游来源和处理方式。例如 Swallow Code v2 被描述为从 The Stack v2 派生并以 Apache 2.0 发布；Common Pile 子集另有各自来源说明。不能把仓库级 ODC-By 字段当成每条底层内容权利的完整证明，必须把本项目实际用到的 config 与上游来源映射起来。
- Orca-Math：Hub 卡片声明 MIT；卡片说明种子问题来自 Lila 与 DMath，问题扩展和答案由 Azure GPT-4 Turbo 生成。应保留生成数据属性，并核验上游材料及模型生成内容的使用条件。
- ML-ArXiv-Papers：Hub 卡片声明 AFL-3.0，说明数据由 arXiv 论文数据筛选而来，当前版本仅含标题与摘要。需要追踪原始 arXiv 数据来源及适用条款；不能仅凭数据集仓库标签完成审核。
- armanc scientific papers：当前 Hub 仓库没有声明 license 字段，候选包元数据也为 `unknown`。该来源保持隔离，不计入可批准训练来源，直到取得可核验的许可与上游来源记录。

### 必须补齐的来源字段

对每一个实际 shard/config，补齐：仓库 ID、固定 revision、config、文件清单与 SHA-256、数据卡快照、许可文本快照、上游来源、适用条款 URL、署名要求、再分发限制、隐私处理说明、审核人、审核日期和结论。没有证据的字段保持 `unknown` 或 `pending`，不得自动升级为 `verified`。

## 来源依据

- FineWeb-Edu 数据卡声明其数据集以 ODC-By v1.0 发布，并说明使用还受 Common Crawl Terms of Use 约束：[数据卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)。
- Wikipedia Hub 数据卡说明数据来自 Wikimedia dumps，并列出 CC BY-SA/GFDL；Wikimedia 当前 Terms of Use 要求复用文本遵守底层许可和署名规则：[Hub 数据卡](https://huggingface.co/datasets/wikimedia/wikipedia)、[Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Terms_of_Use)。
- Dolma 3.5 Pool 数据卡说明其聚合池和各 config 的上游来源，并声明 ODC-By：[数据卡](https://huggingface.co/datasets/allenai/dolma3.5_pool)。
- Orca-Math 数据卡声明 MIT，并描述 Lila/DMath 种子集与 GPT-4 Turbo 生成过程：[数据卡](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k)。
- ML-ArXiv-Papers 数据卡声明 AFL-3.0，并说明其 arXiv 数据来源与仅含标题、摘要的范围：[数据卡](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers)。
- armanc scientific papers 数据卡目前没有可见 license 声明：[数据卡](https://huggingface.co/datasets/RimshaAIWizard/armanc_scientific_papers_arxiv_dataset)。

## 首批语料策略

1. 不把任何单一网页抓取大库直接当作可训练语料。
2. 先分别选取小规模、可追溯的英文与中文样本，按来源隔离保存。
3. 每个来源记录固定版本/快照日期、具体配置、下载文件清单、SHA-256、许可文本快照、条款 URL、归属要求及审核结论。
4. 仅当来源级审核完成后才把状态从 `pending` 更新为 `verified`；预检通过不等于许可审核通过。
5. 通过语料过滤、人工标签审计、去重和污染检查后，冻结一个可复现小语料版本，再开展 tokenizer 对照和 10M-token GPU pilot。

## 不纳入登记的内容

- 不把 HF 的 `license` tag 单独视为完整权利证明。
- 不把数据库许可证视为自动覆盖网页、书籍、代码或文章的全部内容权利。
- 不把 gated 访问授权视为版权许可。
- 不把数据集总 token 数或下载量视为可用训练 token 数。
- 不将候选数据集的公开可见性等同于可自由再分发。

**状态：预审清单；没有生产来源被批准，未生成真实语料。**
