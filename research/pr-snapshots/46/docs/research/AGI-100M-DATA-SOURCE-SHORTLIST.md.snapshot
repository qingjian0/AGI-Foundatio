# AGI-100M 数据源候选清单（预审版）

日期：2026-12-10

## 结论

当前不登记任何候选为 `verified`。先按数据集版本建立来源记录，再完成条款核对、样本检查和人工审核。候选列表用于决定审查顺序，不代表训练许可已经确认。

## 候选比较

| 数据集 | 语言覆盖 | 数据集页声明 | 关键约束/未决项 | 本项目处理 |
|---|---|---|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 英文 | ODC-By v1.0 | 数据卡明确说明同时受 Common Crawl Terms of Use 约束；ODC-By 对数据库权利的许可不能替代对每条网页内容及其他权利的核验 | 英文候选；先检查具体配置、采样版本和 Common Crawl 条款 |
| [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | 多语言，含 zh/en | Hub 数据卡标注 CC BY-SA 3.0 与 GFDL；数据卡指向 Wikimedia dumps 法律说明 | Hub 卡片的 3.0 标识与当前 Wikimedia 法律页的 4.0 表述存在版本差异；须锁定 dump 日期、适用条款、署名与相同方式共享义务 | 中文候选；按具体 dump 和页面历史核验，不能只复制 Hub license 标签 |
| [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX) | 167 种语言，含 zh/en | 数据卡明确沿用 mC4 与 OSCAR 的许可条款 | 下载需接受 HF 门控条件并提供联系信息；底层数据许可分别适用，不能将其简化成单一宽松许可证 | 暂缓；逐一完成 mC4/OSCAR 来源和条款审查后再评估 |
| [Dolma](https://huggingface.co/datasets/allenai/dolma) | 英文 | ODC-By | 数据库许可与原始来源条款并存；必须保留原始来源限制及归属信息 | 可作为英文候选研究，不进入首批登记，直到来源级审查完成 |

## 来源依据

- FineWeb-Edu 数据卡声明其数据集以 ODC-By v1.0 发布，并说明使用还受 Common Crawl Terms of Use 约束：[数据卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)。
- Wikipedia Hub 数据卡说明数据来自 Wikimedia dumps，并列出 CC BY-SA/GFDL；Wikimedia 当前 Terms of Use 要求复用文本遵守底层许可和署名规则：[Hub 数据卡](https://huggingface.co/datasets/wikimedia/wikipedia)、[Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Terms_of_Use)。
- CulturaX 数据卡说明其数据由 mC4 与 OSCAR 组成，并明确许可沿用两者条款；仓库当前需要接受访问条件：[数据卡](https://huggingface.co/datasets/uonlp/CulturaX)、[访问页面](https://huggingface.co/datasets/uonlp/CulturaX/tree/main)。
- Dolma 的 ODC-By 许可文本明确区分数据库权利和数据库内容可能存在的独立权利：[LICENSE.md](https://huggingface.co/datasets/allenai/dolma/blob/main/LICENSE.md)。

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
