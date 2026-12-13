# AGI-100M 中文语料候选研究与补采优先级（2026-12-13）

## 1. 当前缺口

八分类扩充快照中的 zh-general 为 79,813,135 tokens，目标为 640,000,000，预测缺口 560,186,865 tokens。该缺口来自预测类别标签，必须经过人工审计修正后才能作为实际补采量。

本报告中的候选数据集尚未进入当前快照，不得把它们的公开规模加到当前语料总量中。

## 2. 候选优先级

| 优先级 | 候选 | 主要价值 | 关键问题 | 处理结论 |
|---|---|---|---|---|
| A | OpenCSG Fineweb-Edu Chinese V2.1 | 中文教育预训练；按质量分层；公开报告声称4–5分约46亿Token | OpenCSG Community License；商业用途要求取得许可 | 优先联系授权并做4–5分样本试审 |
| B | WuDaoCorpora2.0 Refined Edition | 约60GB、约1200万长文本；声称做过广告清理和质量过滤 | 上游悟道2.0与Scidb权利链需核验 | 小规模抽样试审，逐批登记 |
| B | SkyPile-150B | 中文网页预训练规模大，约150B Token | Skywork Community License；仍可能残留邮箱、电话、IP | 先处理许可和隐私，再抽样 |
| C | MNBVC | 子集覆盖书籍、博客、代码、数学、政府、学术等 | 内容高度异质，单一MIT标签不能替代子集授权 | 只挑来源清楚的子集 |
| C | Plaintext Wikipedia Chinese | 新近的中文维基文本版本，卡片声明CC BY-SA 4.0 | 与现有Wikipedia重复；结构化版不保留原始page ID | 作为现有维基替换/刷新候选，不作为净新增 |
| SFT阶段 | BAAI COIG | 中文指令、考试、纠错对话和代码指令 | 子集许可不同；不是通用预训练语料 | 不计入2B预训练配额，留待SFT |

## 3. 关键研究发现

### OpenCSG Fineweb-Edu Chinese

必须区分 V2.1 和 V2.2：

- V2.1 才是预训练数据版本，分为 4–5、3–4、2–3 质量层。
- 数据卡声称 4–5 约 46B Token、3–4 约 530B、2–3 约 930B。
- V2.2 主要提供基于 DeepSeek V3.2 生成的约 143 万条 QA，以及对应上下文数据；其数据卡说明预训练文件仍在 V2.1 仓库。
- Hugging Face 元数据虽然标注 Apache-2.0，但 README 同时要求遵守 OpenCSG Community License，并要求商业用途取得许可。工程台账必须记录 README 的实际条件，不能只读 SPDX 标签。

建议的试审顺序：4–5 分层优先；3–4 分层第二；2–3 暂不进入首批高质量训练池。4–5 分层的公开规模已大于本项目全部中文缺口，但这只是数据卡声称规模，不代表能取得授权、无重复或全部可用。

数据卡：[Fineweb-Edu Chinese V2.1](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1)

### SkyPile-150B

数据卡声称约 2.33 亿个唯一网页、约 150B Token、约 620GB 纯文本，经过去重、低质量筛选和敏感信息筛查；但也明确承认仍可能残留邮箱、电话和 IP。

README 要求 Skywork Community License，并引用 Apache 2.0 条款；仓库元数据没有一个简单的 SPDX license 值。因此状态归入 custom-license pending。它适合成为大规模中文候选源，但隐私过滤必须在本项目重新执行，不能直接继承数据卡结论。

数据卡：[SkyPile-150B](https://huggingface.co/datasets/Skywork/SkyPile-150B)

### WuDaoCorpora2.0 Refined Edition

数据卡描述约 12M 条长文本、约60GB，声称进行了哈希去重、人工质量标注、广告清洗和长度/标点/ASCII统计过滤；HF 元数据声明 Apache-2.0。

上游来自悟道2.0开放语料，原始文件获取自Scidb。当前需要核验的是上游开放数据的具体授权是否覆盖该整理版本及其下游再使用。可先进行小样本质量试审，不把整理者的许可证声明直接当成完整上游权利链。

数据卡：[WuDao Refined Edition](https://huggingface.co/datasets/mdokl/WuDaoCorpora2.0-RefinedEdition60GTXT)

### MNBVC

MNBVC 的仓库元数据声明 MIT，但数据卡列出了大量来源差异明显的子集：学术论文、博客、书籍、代码、爬虫、论坛、游戏文本、政府资料、法律文书、数学、新闻、问答、维基百科等。

应以子集为最小审核单元。不得把一个 MIT 标签覆盖所有第三方内容。优先评估可明确识别来源的书籍、代码、数学、政府公开报告等子集；论坛、游戏、博客和抓取数据按来源逐项核验。

数据卡：[MNBVC](https://huggingface.co/datasets/liwu/MNBVC)

### 中文 Wikipedia 替代版本

新候选声明 CC BY-SA 4.0，并称中文Wikipedia dump的10/10根分片恢复完成。它与项目已有的 Wikimedia 20231101.zh 高度重叠，应该先做内容哈希与近似重复交叉核验，定位新增/更新文章；结构化Parquet不保留原始Wikipedia page ID，需要保留 source_file 与 source_ordinal。

数据卡：[Plaintext Wikipedia Chinese](https://huggingface.co/datasets/ffatty/plaintext-wikipedia-full-chinese)

### COIG

COIG 是中文指令数据，而不是2B基座预训练语料。数据卡指出 BAAI 自建内容采用 Apache-2.0，但还包括 MIT、CC BY-SA 4.0 和基于 fair-use 的网络内容。其 translated instructions、exam instructions、human-value alignment、counterfactual correction chat、LeetCode instructions 应按子集分别审核。

数据卡：[BAAI COIG](https://huggingface.co/datasets/BAAI/COIG)

## 4. 建议的中文补采执行顺序

1. 先完成现有600条人工抽审，修正中文类别误标和现有中文来源质量。
2. 联系 OpenCSG，确认 V2.1 具体质量层的适用许可与训练权利；获得明确结论后先试采4–5分层。
3. 同步核验 WuDao Refined Edition 上游权利，做 5,000–10,000 条小样本质量审查。
4. 对 SkyPile 先完成 Skywork Community License 条款登记，再运行本项目隐私筛查和网页噪声抽样。
5. MNBVC 仅以子集为单位审核，不整库导入。
6. Wikipedia 新版本只做差分更新，不重复计数。
7. COIG 留到后训练阶段，单独设计SFT数据预算。

## 5. 净新增 Token 的计算方式

候选源的公开规模不等于本项目净新增规模。对每个候选批次按以下顺序统计：

- 下载固定 revision 与明确配置/子集。
- 保存源文件清单、SHA256、下载时间和上游元数据。
- 先按文档内容做精确去重。
- 再与现有训练、验证、测试快照做跨源精确去重和近似去重。
- 完成语言、隐私、质量、主题和污染筛查。
- 仅对审核通过的 train 文档训练/使用 tokenizer 并重新计算真实 Token 数。
- 以净新增 Token 计入中文缺口，而不是用网页数量、GB或数据卡宣称Token规模代替。

## 6. 本轮工程交付

候选清单已结构化写入 `corpus/chinese-candidate-sources.v1.json`。每项包含固定 revision、数据用途、数据卡声明许可、许可疑点、建议使用切片和审核状态。

状态全部是 research candidate / pending；未被并入当前训练快照，未被计入当前 1.2119B Token 统计。
