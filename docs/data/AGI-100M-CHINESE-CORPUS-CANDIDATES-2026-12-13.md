# AGI-100M 中文语料候选研究与补采优先级（2026-12-13）

## 1. 当前缺口

八分类扩充快照中的 zh-general 为 79,813,135 tokens，目标为 640,000,000，预测缺口 560,186,865 tokens。该缺口来自预测类别标签，必须经过人工审计修正后才能作为实际补采量。

本报告中的候选数据集尚未进入当前快照，不得把它们的公开规模加到当前语料总量中。

## 2. 候选优先级

| 优先级 | 候选 | 主要价值 | 关键问题 | 处理结论 |
|---|---|---|---|---|
| A1 | epfml FineWeb2-HQ `cmn_Hani` | 54.2M条；FineWeb2按语言模型选取前10%；有quality_score与MinHash元数据 | ODC-BY+CommonCrawl；含768维embeddings导致841GB Parquet；仍需PII/来源抽审 | 质量筛选证据最强的中文试采候选；优先列投影读取 |
| A2 | Morton-Li ChineseWebText2.0-HQ | 155.5M条；质量分≥0.9、毒性分≤0.01；带领域/毒性元数据 | 由CASIA-LM数据派生；声明未去重；抽样仍见广告尾巴/跨主题拼接 | 并行试审候选 |
| A3 | OpenBMB Ultra-FineWeb `zh` | 131.0M条；数据卡称约120B tokens；带模型分数和8类source字段 | 8个上游来源；Apache2仅为仓库级，必须逐源核权；样本仍见营销和低信息文本 | 适合分来源质量/许可试审，避免与上游重复计数 |
| B | HuggingFaceFW FineWeb2 `cmn_Hani` | 636.1M训练文档；数据卡约543.5B words；全局语言内去重 | ODC-BY；无质量分字段；抽样见SEO/广告/低质拼接；words不是tokens | 作为规模补采源，不按高质量源计 |
| C（受限） | BAAI CCI3-HQ | 数据卡称约500GB中文高质量语料 | gated自动门控；当前账号无访问；需接受使用协议；未见SPDX许可元数据 | 协议与许可核验前不纳入采集 |
| 样本镜像 | agentlans FineWeb2 Chinese | 100万条区域分类样本，便于小规模测试 | 来自FineWeb2 `cmn_Hani`，不是独立新源 | 仅用作抽样镜像，不重复计数 |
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

## 7. 新增候选的实证核验（2026-12-13）

### Morton-Li ChineseWebText2.0-HighQuality：当前优先中文试审源

Hugging Face Dataset Viewer 当前显示一个 `train` split，共 **155,493,566 条**、Parquet约 **279.15GB**，字段为 `text`、`domain`、`toxicity`、`quality_score`。仓库固定revision为 `8007a3ed1f6b9351f82afb2643f8bb6ff094b029`。数据卡声明筛选条件为 `quality_score >= 0.9` 和 `toxicity.score <= 0.01`，并明确写明这个派生子集没有执行去重、改写或翻译；其许可声明继承上游 `CASIA-LM/ChineseWebText2.0` 的 Apache-2.0，仍需保留上游署名并核验派生分发链。

Dataset Viewer 的统计只覆盖 **2,800,000 条样本**，不是全量统计：质量分均值0.96372、中位数0.9751；文本字符数均值681.08、中位数506。Offset 0、1,000,000、10,000,000 的少量样本检查可见新闻、招聘公告、金融推广尾巴和跨主题拼接。它是当前值得优先试审的中文源，但不应把质量分阈值视为免审证明。

数据卡：[ChineseWebText2.0-HighQuality](https://huggingface.co/datasets/Morton-Li/ChineseWebText2.0-HighQuality)；上游：[CASIA-LM/ChineseWebText2.0](https://huggingface.co/datasets/CASIA-LM/ChineseWebText2.0)。

### HuggingFaceFW FineWeb2：超大规模中文补采源

固定revision：`af9c13333eb981300149d5ca60a8e9d659b276b9`；配置：`cmn_Hani`。Dataset Viewer 显示训练集 **636,058,984 条**，另有33,296条测试集；测试集不得进入训练。数据卡报告中文子集约 **543,543,038,750 words**、约2.42TB UTF-8文本、约1.48TB存储。数据卡特意说明不报告token数，因为结果高度依赖目标tokenizer；因此543.5B是词数，不是AGI-100M训练token数。

FineWeb2使用语言识别、按语言全局去重、为各语言调整过滤阈值，并记录 `minhash_cluster_size`；README称邮件和IP地址已匿名化。它没有项目可直接使用的 `quality_score` 字段。五条样本抽查中出现广告、SEO/博彩页面、低信息新闻和跨页拼接，说明它更适合作为规模补采源，必须再经过本项目的中文质量、主题、隐私和近重复筛查。

数据卡：[FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)。

### BAAI CCI3-HQ：受门控的高质量候选

数据卡称 CCI 3.0 HQ 约500GB、以中文可信来源网页为主，但仓库设置 `gated=auto`，当前访问账号未获授权，Dataset Viewer 无法查看配置和样本。仓库元数据也没有显示明确的 SPDX license。其门控提示要求接受“不用该数据集开展会伤害人类受试者的实验”的条件，并链接一份独立使用协议。协议全文尚未核验，所以暂时只保留候选，不纳入采集矩阵。

数据卡：[BAAI CCI3-HQ](https://huggingface.co/datasets/BAAI/CCI3-HQ)。

### agentlans FineWeb2 Chinese：只作为抽样镜像

该仓库有100万条区域分组记录，约3GB Parquet；卡片说明它直接来自 FineWeb2 的 `cmn_Hani`。抽样可快速测试区域分类和语言过滤，但它是父数据的派生镜像，不能作为FineWeb2之外的净新增数据重复计数。

数据卡：[FineWeb2 Chinese mirror](https://huggingface.co/datasets/agentlans/fineweb2-chinese)。

## 8. 本轮优先级调整

1. FineWeb2-HQ `cmn_Hani`：先验证列投影确实排除embeddings，再做固定revision样本审计、精确/近似去重和真实SentencePiece token计数。
2. Morton-Li ChineseWebText2.0-HQ：并行做固定revision分层审计、去重与真实SentencePiece token计数。
3. FineWeb2 `cmn_Hani`：用作第二阶段规模补采，先按语言分数、MinHash簇大小、主题和广告噪声分层；不要直接导入全量。
3. OpenCSG Fineweb-Edu Chinese V2.1：继续保留高质量教育向候选，但先解决OpenCSG Community License的许可问题。
4. CCI3-HQ：访问门控与使用协议核验完成之前保持排除。
5. SkyPile/WuDao/MNBVC：按既有权利和样本审计路线继续；agentlans镜像不重复计数。

所有新增候选都没有进入当前语料快照。公开行数、word数、Parquet体积不替代真实token计数；每个来源仍需通过项目级来源登记、人工审计和配额重算。

## 9. FineWeb2-HQ 中文高质量子集：新增优先候选

Hugging Face 固定revision为 `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e`。配置 `cmn_Hani` 在 Dataset Viewer 中显示 **54,211,986 条训练记录**，Parquet约 **841.3GB**，13列包括正文、来源、语言识别分数、MinHash簇大小、质量分，以及一个非常大的 `embeddings` 列。该子集是FineWeb2的派生数据，数据卡称按语言选择模型质量分数最高的10%，不能再与完整FineWeb2重复相加。

数据卡声明使用XLM-RoBERTa embeddings和模型分类器选择结构化、知识密集型网页；附带论文在中文CMMLU、C-Eval等任务上的对比显示，模型筛选后的FineWeb2-HQ相较于未筛选数据有提升。论文的实验使用约1B参数模型，属于筛选方法有效性的外部证据，不意味着本项目100M模型能获得相同增益。<https://arxiv.org/abs/2502.10361>

### 列投影与体积问题

`embeddings` 是每512个token文本块对应的768维向量数组。若直接按完整schema流式读取，项目会处理大量训练无关向量。本次新增 `collect_hf_corpus.py --columns`：显式限定 Parquet 读取字段，并对正文、语言、质量过滤字段做依赖校验；建议配置为：

```bash
python scripts/collect_hf_corpus.py \
  --dataset epfml/FineWeb2-HQ \
  --source-id epfml/FineWeb2-HQ \
  --config cmn_Hani \
  --split train \
  --revision c0c06e94fd3a44ae9e802b2b0fc533817601eb5e \
  --text-field text \
  --language zh \
  --language-field language \
  --min-language-score 0.90 \
  --columns text id date dump file_path language language_score language_script minhash_cluster_size top_langs url quality_score \
  --max-records 100000 \
  --max-bytes 536870912 \
  --output /tmp/fineweb2-hq-zh-pilot.jsonl
```

此命令是100k文档的试采配置，不是完整下载任务。实际工程验证应确认下载/读取链仅访问指定列、输出保留质量分和来源元数据，并记录真实字节数。本试采命令暂不设置 `--min-quality-score`：先保留原始质量分并按分位数抽样，再由项目级人工审计确定阈值。数据集原有的模型筛选方法是按语言选取前10%，不能把某个绝对分数直接当成人类质量门槛。

Dataset Viewer提供的395,421条统计为部分样本：quality_score均值0.08839、中位数0.01515；语言识别分数均值0.97944、中位数0.99053；文本字符数均值1311.28、中位数588。模型score的绝对值不能直接解释为质量概率，需保留原始分并按分位数审核。前5条样本含翻译网页模板、站点条款、旧活动内容和政府活动信息；这里只是小样本观察，不估算总体噪声率。

数据卡声明ODC-BY 1.0，并受CommonCrawl条款约束；也提醒FineWeb2可能存在残余PII并要求训练前进一步过滤。因此来源仍列为pending。若选用该子集，应将其视为FineWeb2的替代/精选子集，不再额外纳入相同父集的全量数据。

数据卡：[FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ)；论文：[Enhancing Multilingual LLM Pretraining with Model-Based Data Selection](https://arxiv.org/abs/2502.10361)。

## 10. Ultra-FineWeb 中文复合语料：大规模优先候选

固定revision：`02c85641e3d19a854be2e09139c25adaa9518063`，split为 `zh`。Dataset Viewer显示 **131,006,462条**、Parquet约 **324.3GB**，结构非常简单：`content`、`score`、`source`。数据卡声称中文部分约 **120B tokens**；这是发布方统计口径，不是本项目SentencePiece实测数。

该语料是多来源复合数据：Tele、CCI3、ChineseWebText、SkyPile、IndustryCorpus、WanJuan、WuDao、MiChao。Viewer的1,535,227条部分统计中，各来源出现次数分别为Tele724,363、CCI3 259,036、ChineseWebText194,501、SkyPile104,115、IndustryCorpus100,262、WanJuan87,270、WuDao49,314、MiChao16,366。样本统计不等于全量来源比例，正式清洗必须保留行级 `source`，按来源拆分质量、重复率和审核结果。

少量样本显示内容差异很大，既有行业和新闻类文本，也有商品营销、考公辅导推广、泛励志内容、医疗建议片段和小说文本；`score` 是模型筛选分数，不是人工质量标签。应先分数分位数抽样，再分八个来源独立审查，不预设一个全局分数阈值。

README声明项目仓库采用Apache-2.0，同时明确提醒该数据集由多个上游构建，使用者应分别查阅各源数据集许可证。故本项目把它记为复合候选：**不能凭仓库Apache-2.0直接把八个上游的语料统一标记为已许可**。它与已列出的SkyPile、ChineseWebText、CCI3、WuDao、MiChao等候选存在来源重合，不能直接相加。

本轮采集器新增保留 `source` 行级字段；中文来源试采矩阵新增该数据集，按 `content score source` 三列读取最多10,000条，并在汇总包记录每个组件来源的样本数。所有行仍按pending来源处理。

数据卡：[OpenBMB Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)；技术报告：[Ultra-FineWeb: Efficient Data Filtering and Verification for High-Quality LLM Training Data](https://arxiv.org/abs/2505.05427)。

## 11. HPLT 3.0：超大规模中文候选（独立外部采集通道）

固定HF数据卡revision：`3394d6ba8dae4da834e3b11771daf95028a960b1`。HPLT Monolingual Datasets 3.0于2025年7月发布，覆盖198种语言，来源为Internet Archive与Common Crawl（原始抓取跨度2012–2024）。项目采用Trafilatura 2.0提取正文、OpenLID 2.0做语言识别，并提供WDS文档质量分箱、文档与段落级PII标注及抓取来源信息。

| 配置 | 文档数 | 发布方token口径 | 数据体积 |
|---|---:|---:|---:|
| `cmn_Hans` 简体中文 | 2,213,650,000 | 2,972,080,000,000 | 约5.40TB |
| `cmn_Hant` 繁体中文 | 113,442,000 | 147,202,000,000 | 约245.6GB |

上表token数使用Gemma 3词表，不能作为AGI-100M的SentencePiece token统计。HPLT把每种语言按Web Docs Scorer（WDS）质量区间分箱，分数覆盖10至5，可先只取高分bin做小样本。README还说明中文、英文和俄文未进行全局去重；因此2.97T是数据卡口径总量，不等于新增可用token，必须与当前中文维基、ChineseWebText、FineWeb、Ultra-FineWeb、SkyPile等来源做项目级去重。

### 下载与审计入口

- 简体中文分片清单：[cmn_Hans.map](https://data.hplt-project.org/three/sorted/cmn_Hans.map)
- 繁体中文分片清单：[cmn_Hant.map](https://data.hplt-project.org/three/sorted/cmn_Hant.map)
- 全语言元数据：[manifest.json](https://data.hplt-project.org/three/sorted/manifest.json)
- 数据卡：[HPLT 3.0](https://huggingface.co/datasets/HPLT/HPLT3.0)
- 项目说明：[HPLT Monolingual Datasets 3.0](https://hplt-project.org/datasets/v3.0)

下载文件是Zstandard压缩JSONL，一行一份文档，包含正文及元数据。分片提供MD5校验文件；应同时保存WDS、来源URL、抓取时间、PII字段、语言和来源记录。HPLT数据不直接托管在Hugging Face，而由Sigma2 NIRD数据湖提供，所以当前HF采集器不能直接将它视为HF dataset读取。

### 许可边界

HPLT说明其**不拥有抓取到的正文文本**，CC0仅许可数据的打包/组织形式；使用者仍负责确保正文使用符合适用版权及数据保护规则。项目提供通知/删除流程。故HPLT虽有极大规模和细粒度元数据，仍须列入pending，不能把CC0标记成 underlying text 的统一授权。

### 本项目处理顺序

1. 单独试采 `cmn_Hans` 的WDS 10、9分箱；先不拉全量5.4TB。
2. 保存每个分片的MD5、下载清单、抓取来源、WDS、语言及PII标注。
3. 对PII注释命中的文档建立隔离/脱敏队列，再做人工抽审。
4. 用项目SentencePiece实际计数；与全部现有中文候选做精确和近似去重。
5. 简体和繁体分别报告质量、重复率、净新增token和来源分布，之后再决定配额。

目前HPLT已加入候选台账，但尚未下载、未计入语料snapshot、也未通过来源许可审核。外部数据卡证据：[HPLT HF card](https://huggingface.co/datasets/HPLT/HPLT3.0)、[HPLT官方发布页](https://hplt-project.org/datasets/v3.0)。

## 12. Ultra-FineWeb 八个上游来源的许可拆解

截至2026-12-13，已逐个查阅能访问到的上游数据卡和官方项目说明。结论是：Ultra-FineWeb 不能只记录一个仓库级Apache-2.0；它的每条记录带有来源组件标签，正式审核需要把标签映射到对应上游版本、许可和访问条件。

| 组件 | 上游来源 | 当前可核对的声明 | 状态 |
|---|---|---|---|
| Tele | Tele-AI/TeleChat-PTD | 数据集仓库声明Apache-2.0；仓库另有TeleChat模型社区许可PDF，需区分模型许可与数据许可 | pending：确认复合语料所用版本/子集 |
| CCI3 | BAAI/CCI3-Data | Apache-2.0元数据；gated auto，需接受CCI3使用协议并共享联系信息；门控提示附带特定实验条件 | pending：协议与访问条件 |
| ChineseWebText | CASIA-LM/ChineseWebText2.0 | Apache-2.0元数据 | pending：确认复合语料中的实际派生版本 |
| SkyPile | Skywork/SkyPile-150B | Skywork Community License + Apache-2.0；卡片提醒可能残留邮箱、电话、IP | pending：许可与敏感信息复核 |
| IndustryCorpus | BAAI/IndustryCorpus2 | Apache-2.0元数据；gated auto | pending：访问门槛与复合语料来源版本 |
| WanJuan | OpenDataLab/WanJuanCC | 整体CC-BY-4.0；官方说明个别子集可能受不同协议约束 | pending：定位具体子集协议 |
| WuDao | BAAI/WuDaoCorporaText | 可查到BAAI数据门户来源，但本轮无法获得权威可读许可文本 | pending：确认许可 |
| MiChao | OpenDataLab/MiChao | 可查到官方平台条目和历史网页语料介绍，但页面未显示可读取的明确许可 | pending：确认许可 |

参考：TeleChat-PTD数据卡（[HF](https://huggingface.co/datasets/Tele-AI/TeleChat-PTD)）；CCI3-Data数据卡（[HF](https://huggingface.co/datasets/BAAI/CCI3-Data)）；ChineseWebText2.0（[HF](https://huggingface.co/datasets/CASIA-LM/ChineseWebText2.0)）；SkyPile许可说明（[HF](https://huggingface.co/datasets/Skywork/SkyPile-150B)）；WanJuan-CC许可与子集说明（[官方GitHub](https://github.com/opendatalab/WanJuan2.0-WanJuan-CC)）；MiChao（[OpenDataLab](https://opendatalab.org.cn/OpenDataLab/MiChao)）；WuDao（[BAAI数据门户](https://data.baai.ac.cn/details/WuDaoCorporaText)）。

这张表只反映上游声明和访问条件，不代表Ultra-FineWeb中每个来源的确切混入版本已完成溯源。当前 composite 的来源状态保持pending；行级 `source` 字段必须原样保存，样本包报告各组件计数后再逐源审核。


## 13. 新增来源：CC-zh 与 Scientific Papers-3（2026-12-14）

### TiWu-Lab/CC-zh

固定revision `8c011f28d295f7acdea05b3364af5fdd10940fe2`，Viewer显示1,855,323条train记录、约3.40GB Parquet，字段为 `text` 和 `score`。数据卡元数据声明ODC-BY。README介绍其采用FastText中文识别、繁简统一、过滤高数字/大写比例、去除模板和广告、精确去重，并以Qwen2.5-32B-Instruct生成1–5质量标签训练XLM-RoBERTa分类器，低于4分剔除。

本轮样本取row 0–4和offset 500,000附近5条，观察到重复法规文本、U盘营销内容、旅游推广长文本和混合新闻。模型分数不等于人工质量标签；目前按探索性来源保留，不取代FineWeb2-HQ或ChineseWebText2-HQ的优先级。

数据卡：[TiWu-Lab/CC-zh](https://huggingface.co/datasets/TiWu-Lab/CC-zh)。

### scientifi-papers/scientific-papers（papers-3）

固定revision `2afbff4d28c3a8d5ebb30e881c75208e6c8c7cbc`，配置 `papers-3`，发布方称约2,740万篇、约198GB；全仓库约5,700万篇，另含papers-2、pes2o和corex。字段包括paper_id、题名、作者、年份、venue、DOI、摘要、全文和字符数。HF数据卡声明CC-BY-4.0，papers-3来源于Semantic Scholar Open Research Corpus并经GROBID解析。单条论文仍需保存DOI和来源元数据，逐篇许可与来源溯源不能由仓库许可证一概替代。

本轮2,000条试采中，按正文精确去重得到1,846条唯一文本（154条重复）。抽查文本为较长英文科研全文，主题包含生物医学。纳入science-tech候选，但需要对论文来源、重复和基准污染进行独立审核。

数据卡：[Scientific Papers - Raw Full Text](https://huggingface.co/datasets/scientifi-papers/scientific-papers)。
