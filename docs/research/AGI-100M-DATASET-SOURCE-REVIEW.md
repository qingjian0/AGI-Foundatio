# AGI-100M 数据集候选审查与首轮语料决策

审查日期：2026-12-10

本文件记录 Hugging Face Hub 固定 revision 的元数据核验。**公开可下载、数据集卡声明的数据库许可、原始内容许可和允许用于模型训练，是四个不同判断。** 当前没有候选被批准为生产训练语料；所有候选的项目状态保持 `pending`，不得写成 `verified`。

## 1. 候选比较

| 候选 | 固定 revision | 语言/规模 | 可访问性 | 声明许可 | 结论 |
|---|---|---|---|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | 英文；数据卡称约1.3T tokens | Hub公开、非gated | ODC-BY | 可列入英文教育文本候选；不能单独满足中文目标，内容层权利仍待逐源审查 |
| [Dolma](https://huggingface.co/datasets/allenai/dolma/tree/7f48140530a023e9ea4c5cfb141160922727d4d3) | `7f48140530a023e9ea4c5cfb141160922727d4d3` | 英文；v1.7数据卡约3T tokens | Hub公开；Dataset Viewer关闭 | ODC-BY | 来源丰富但源头许可链复杂；其数据卡明确要求同时遵守原始来源许可和条款，不作为首个本地pilot首选 |
| [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX/tree/6a8734bc69fefcbb7735f4f9250f43e4cd7a442e) | `6a8734bc69fefcbb7735f4f9250f43e4cd7a442e` | 167种语言，含zh/en/ja/ko | `gated=auto`；当前连接未获访问 | 遵循mC4与OSCAR来源许可 | 语言覆盖最贴近多语目标，但访问与来源许可双重门槛未过；暂不纳入 |
| [Wikimedia Terms](https://foundation.wikimedia.org/wiki/Terms_of_Use) | 页面审查日 2026-12-10 | 多语言百科文本 | 官方dump公开 | 用户贡献文本一般按CC BY-SA 4.0及GFDL许可 | 可作为zh/en高质量百科候选；需保留署名、许可证和ShareAlike链条，并审查页面级来源/例外 |

## 2. 核验到的关键事实

### FineWeb-Edu

- Hub元数据：license `odc-by`、languages `[en]`、gated=false；固定revision如上。
- 数据卡描述约1.3T tokens的教育网页语料。
- `sample/10BT` 当前revision由14个Parquet分片组成，合计 **28,518,193,415 bytes（约28.52 GB）**。它不是轻量的10M-token本地样本包。
- 数据列包括text、id、dump、url、date/file_path、language、language_score、token_count、score等，可支持来源回溯和初筛。
- ODC-BY是数据库许可。ODC-BY文本明确说明，它不自动覆盖数据库中每个独立内容作品的版权；必须逐来源评估网页内容、合同/条款、隐私和其他权利。
- 结论：可以做候选源，不可仅凭Hub的ODC-BY标签将所有网页内容登记为已审核可训练。

### Dolma

- Hub数据卡声明ODC-BY，描述为约3T tokens、混合网页、学术、代码、书籍和百科内容。
- 数据卡明确写明使用者同时受原始数据来源许可协议和条款约束。
- v1.7来源表包含Common Crawl、RefinedWeb、StarCoder、C4、Reddit、Semantic Scholar、arXiv、StackExchange、Flan、OpenWebMath、Project Gutenberg、Wikipedia/Wikibooks等。
- 因为源头许可、用途条款、内容权利和数据集数据库权利并不相同，不能将一个ODC-BY标签覆盖所有子来源。
- 结论：不作为当前第一轮10M-token pilot的单一数据源。

### CulturaX

- Hub元数据标注167种语言，包含中文、英文、日文、韩文等；固定revision如上。
- 数据卡说明其组合mC4 v3.1.0和OSCAR多个版本，许可遵循两者来源许可。
- Hub当前标注 `gated=auto`，本次账户连接查询未获授权，Dataset Viewer返回访问门禁。
- 结论：记录为多语候选；获得访问并完成mC4/OSCAR来源许可审查之前，不下载、不登记为生产数据。

### Wikimedia

- Wikimedia官方Terms说明贡献文本按CC BY-SA 4.0及GFDL许可。
- 该许可路径适合建立可追溯的百科子语料，但要保留作者/页面归属、版本/修订ID、许可链接，并按适用许可处理ShareAlike义务。
- 不能假设每个页面都没有第三方内容、例外或额外限制；页面级来源审查仍是发布门槛。

## 3. 当前决策

**暂不批准任何一个现成大语料作为AGI-100M正式训练集。**

首轮pilot的数据策略调整为：

1. 建立一个小型、可追溯、许可审阅完成的混合语料，而不是直接拉取数TB级数据集。
2. 中文和英文优先从可记录修订版本、页面ID、来源URL和许可的百科文本建立候选子集；代码、数学/科学文本分别寻找有明确来源许可的独立集合。
3. 每条记录保留source_id、source_url、source_revision、license、license_url、retrieved_at、attribution和review_status。
4. 按文档而非按窗口切分train/validation/test；先分文档，再tokenize/pack，防止同一文档窗口跨split。
5. 所有子源通过人工许可审查后才进入release manifest；未审核内容只保留在候选区，不得混入生产token流。
6. 10M-token pilot只从通过门禁的冻结manifest生成，记录每个split的SHA-256、文档数、token数、Tokenizer SHA和代码commit。

## 4. 对现有工程的影响

- 现有 `validate_source_registry.py` 和 `validate_corpus_release.py` 仍是发布门禁；Hub的license tag不能自动映射成 `license_review_status=verified`。
- 当前 `corpus/source-metadata.example.json` 继续作为占位模板，不代表已批准来源。
- `src/agi_ai/corpus_io.py` 现已统一读取过滤器输出的 JSONL（默认）与纯文本（显式 `--input-format text`），只抽取正文 `text` 字段，不把质量分数、来源元数据和split字段拼入训练文本。
- `train_tokenizer.py` 先提取文档正文到临时纯文本文件，再调用SentencePiece；JSONL带split时只接受train，拒绝validation/test和混合split；`encode_corpus.py` 输出EOS分隔Token流、逐文档token span索引和来源/split摘要。
- 编码入口拒绝混合split或缺少split标签的混合输入；train/validation/test应分开运行，文档边界和token偏移保留在index中。
- CI新增JSONL→Tokenizer→Token IDs→document index端到端smoke。该测试只证明格式/管线连通，不代表生产语料许可审核或真实预训练。
- 预训练窗口采样必须在各split内部独立进行，禁止跨split拼接；文档EOS可保留，文档边界必须进入manifest。
- FineWeb-Edu的10BT样本约28.52GB，当前本地小磁盘环境不应整包下载。先做小样本、流式schema检查与token计数，不把完整样本包当作10M pilot的前置下载目标。

## 5. 下一步验收

| Gate | 交付物 | 通过判据 |
|---|---|---|
| D0 来源选型 | source registry候选表 | 每个source有固定revision、URL、语言、来源许可和条款链接 |
| D1 权利审查 | 人工审核记录 | 每个子源由审核人给出明确状态；未决项隔离 |
| D2 数据抽样 | 分层样本和审计指标 | 语言/领域分类逐类precision、recall、F1与覆盖率可复现 |
| D3 冻结切分 | 三个split + manifest | 文档级无交叉、SHA和记录数全部通过 |
| D4 Tokenizer | 16K/24K/32K模型及对比 | 同一固定训练集、独立验证集，报告bytes/token、token长度和验证bits-per-byte |
| D5 10M pilot | checkpoint和训练日志 | next-token loss有限、恢复连续、验证Loss可计算、无数据泄漏 |

## 6. 参考来源

- FineWeb-Edu dataset card: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- ODC-By 1.0: https://opendatacommons.org/licenses/by/1-0/
- Dolma dataset card and source table: https://huggingface.co/datasets/allenai/dolma
- Dolma license text: https://huggingface.co/datasets/allenai/dolma/blob/main/LICENSE.md
- CulturaX dataset card: https://huggingface.co/datasets/uonlp/CulturaX
- Wikimedia Terms of Use: https://foundation.wikimedia.org/wiki/Terms_of_Use


## 7. 2026-12-11 acquired-corpus source review delta

The completed curation artifact (run [48737120045](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48737120045), training artifact 16510221721, audit pack 16509376802) contains five registered source repositories and 24 imported shard files. The pinned revisions and observed source mix are recorded in the artifact manifest. The token mix is highly concentrated: Dolma 3.5 Pool contributes 66.55%, Wikimedia Wikipedia 28.20%, and the remaining three sources together 5.25%. All five source entries remain `license_review_status=pending`; none is promoted to verified by this review.

| Source | Pinned revision in artifact | Declared Hub license | Current review disposition |
|---|---|---|---|
| `allenai/dolma3.5_pool` | `d2bf6ae7aeda502ff8c5eb5ad425b90ae2f10279` | ODC-By | Database license only; review each included config and underlying content/source terms. |
| `wikimedia/wikipedia` | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | CC-BY-SA-3.0 and GFDL | Preserve dump date, page/revision attribution and license notices; determine applicable version and page-level exceptions. |
| `CShorten/ML-ArXiv-Papers` | `c878972daa0a5ec5f0d684354b6c8018f27d1316` | AFL-3.0 | Dataset card says the subset contains arXiv cs.LG titles and abstracts; review underlying arXiv content terms separately. |
| `microsoft/orca-math-word-problems-200k` | `29255d1770cc4eac66e5e7fa378cba542c026350` | MIT | Card says answers were generated with Azure GPT-4 Turbo and seed questions were expanded; retain synthetic/generated provenance and review the paper/card conditions. |
| `RimshaAIWizard/armanc_scientific_papers_arxiv_dataset` | `77c09cb7d24d02ef959ce8065490568a95c4e966` | unknown | Keep isolated from any approved training subset until a license and upstream rights chain are documented. |

### Source-specific findings

- **Dolma 3.5 Pool:** its repository card declares ODC-By and lists multiple configurations. ODC-By governs database rights and explicitly does not automatically clear copyright or other rights in the individual contents. The actual import includes `swallow-code`, `common_pile_textbook`, `cc_all_dressed`, `finemath`, `proofpile2`, `swallow-math`, and `hplt`; each config needs a source-level mapping and attribution/terms review. Do not treat the single ODC-By tag as a blanket content license.
- **Wikimedia:** the pinned Hub card identifies CC BY-SA 3.0 and GFDL for the 20231101 dump and notes that some text may have different licensing or public-domain status. Current Wikimedia contributor terms describe CC BY-SA 4.0 plus GFDL for contributor text, so the current terms must not be retroactively substituted for the pinned dump's stated license without establishing which terms apply to the archived material. Preserve the dump date and page/revision metadata where available.
- **ML-ArXiv-Papers:** its card identifies AFL-3.0 and says the current iteration contains titles and abstracts filtered from arXiv cs.LG papers. A dataset-level tag does not itself establish the license of every paper abstract; keep the source-level declaration distinct from the underlying work and its metadata.
- **Orca Math:** the card identifies MIT, describes approximately 200K grade-school math problems, and states that answers were generated using Azure GPT-4 Turbo, with seed questions expanded from Lila and DMath. Preserve that generated-data provenance; do not relabel generated answers as human-authored source text.
- **Armanc scientific papers derivative:** the artifact's source ID is `RimshaAIWizard/armanc_scientific_papers_arxiv_dataset`, while the upstream `armanc/scientific_papers` dataset card also displays `unknown` license. The upstream card describes ArXiv and PubMed OpenAccess papers, but the present imported derivative is identified as ArXiv-only. The card's unknown license and incomplete source documentation are sufficient reason to keep this source quarantined pending a documented rights chain.

### Required next evidence per source

For each source/config, capture the exact repository revision, config name, imported file list and SHA-256, source card snapshot, license text snapshot, original upstream collection and terms, per-record source identifiers/URLs where available, attribution obligations, privacy review, reviewer, review date, and disposition. The release manifest must distinguish database license from individual-content license and must not infer a verified status from a Hub metadata tag.

### Review references

- Dolma 3.5 Pool card: https://huggingface.co/datasets/allenai/dolma3.5_pool
- ODC-By 1.0 full text: https://opendatacommons.org/licenses/by/1-0/
- Wikimedia 20231101 dataset card: https://huggingface.co/datasets/wikimedia/wikipedia
- ML-ArXiv-Papers card: https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers
- Orca Math card: https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k
- Armanc scientific papers card: https://huggingface.co/datasets/armanc/scientific_papers



## 8. Official dataset-card review refresh — 2026-12-11

The official Hugging Face dataset cards were read again for the exact five registered source IDs in the completed run 48737120045. This is a source-card review, not a grant of rights or a completed legal review.

### Dolma 3.5 Pool

The card identifies the repository as a nearly 10-trillion-token pool and declares ODC-By. It says the pool contains web content, academic publications, code and other material, and directs users to the prior Dolma 3 documentation. It describes several distinct components and upstreams, including:
- Swallow Code v2, described as LLM-rewritten Python derived from The Stack v2, released under Apache 2.0.
- Common Pile Code Text, including GitHub Archive, Stack Exchange and Ubuntu IRC, with the card stating these subsets were license-filtered, decontaminated and n-gram filtered.
- FinePDFs, academic PDF collections and other source families.

The artifact's imported configs include `swallow-code`, `common_pile_textbook`, `cc_all_dressed`, `finemath`, `proofpile2`, `swallow-math` and `hplt`. The workflow registry records only the umbrella repository and does not allocate the 1.039B tokens across those configs. Add config-level source accounting before any source is approved. The card also describes the pool as intended for research and educational use and points to Ai2 Responsible Use Guidelines.

### Wikimedia Wikipedia

The official 20231101 dataset card declares CC BY-SA 3.0 and GFDL for original textual content, and explicitly notes that some text may be CC-only, additionally licensed or public domain. Preserve the dump-specific license terms; do not replace them with a newer general contributor license without establishing applicability to this archived dump. Retain page/revision attribution and notices where available.

### Orca Math

The official card describes approximately 200K grade-school math questions. It states that answers were generated using Azure GPT-4 Turbo, and that seed questions were expanded using Lila and DMath. The repository declares MIT, but generated-answer provenance and upstream seed-question provenance must remain separate in the manifest. The card also marks educational systems or organizations as out-of-scope use.

### ML-ArXiv-Papers

The official card declares AFL-3.0 for the dataset repository, describes the subset as arXiv cs.LG titles and abstracts, and says its current iteration contains only those fields. It does not include the underlying paper license field in this iteration. Retain the AFL-3.0 dataset declaration as metadata, but do not infer that it licenses each paper's abstract.

### Armanc scientific papers derivative

The exact imported repository card has no license declaration in its README. The upstream `armanc/scientific_papers` card also displays unknown license metadata. This source remains excluded from any approved training subset until an auditable license and upstream rights chain are documented.

### Source decisions

| Source | Card-level evidence | Decision |
|---|---|---|
| Dolma 3.5 Pool | ODC-By; research/education intent; multiple upstream components | Keep provisional; require config-level mapping and upstream review |
| Wikimedia 20231101 | CC BY-SA 3.0 and GFDL, with exceptions noted | Keep provisional; preserve attribution and dump-specific notices |
| Orca Math | MIT dataset; Azure GPT-4 Turbo generated answers; Lila/DMath seed provenance | Keep provisional; retain generation lineage and use constraints |
| ML-ArXiv-Papers | AFL-3.0 dataset card; underlying arXiv license absent from current schema | Keep provisional; resolve paper-level content terms |
| Armanc derivative | No declared license; upstream unknown | Quarantine from training candidate pending evidence |

### Official card snapshots

- https://huggingface.co/datasets/allenai/dolma3.5_pool/blob/main/README.md
- https://huggingface.co/datasets/wikimedia/wikipedia/blob/main/README.md
- https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k/blob/main/README.md
- https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers/blob/main/README.md
- https://huggingface.co/datasets/RimshaAIWizard/armanc_scientific_papers_arxiv_dataset/blob/main/README.md

All five entries remain `license_review_status=pending`. No card-level license label is automatically promoted to a verified source status.


## 9. 2026-12-13 数据源扩充候选：中文与科学技术

本轮通过 Hugging Face Dataset Viewer、仓库数据卡和实际小样本行结构核验了四个候选源。它们仍是候选来源；以下声明许可与底层网页/论文作品的权利是不同层次，均不得自动设置为 verified。

| 数据集 | 固定 revision | Viewer / 数据卡规模 | 字段 | 声明许可 | 当前判断 |
|---|---|---:|---|---|---|
| HuggingFaceFW/fineweb-2 / cmn_Hani | af9c13333eb981300149d5ca60a8e9d659b276b9 | 636,058,984 train rows；33,296 test rows；train Parquet 约1.622 TB | text/id/dump/url/date/file_path/language/language_score/language_script/minhash_cluster_size/top_langs | ODC-BY | 中文候选首选；只用 train，过滤语言分低样本，保留 URL/ID/hash/cluster 元数据 |
| TiWu-Lab/CC-zh | 8c011f28d295f7acdea05b3364af5fdd10940fe2 | README 称 623,807,180 samples、约1.1 TB、2,120 Parquet；Viewer 当前处理为 partial | text/score | ODC-BY | 上游已做 exact dedup 和 quality classifier，但没有逐文档 URL/ID 列，使用文本 hash 作为身份 |
| Morton-Li/ChineseWebText2.0-HighQuality | 8007a3ed1f6b9351f82afb2643f8bb6ff094b029 | 155,493,566 train rows；约279 GB | text/domain/toxicity/quality_score | Apache-2.0（卡片称继承 CASIA-LM/ChineseWebText2.0） | 质量/毒性字段好；卡片称未做 dedup，须项目内去重；抽样仍见广告和商业营销残留 |
| scientifi-papers/scientific-papers / papers-3 | 2afbff4d28c3a8d5ebb30e881c75208e6c8c7cbc | 27,356,583 papers-3 rows；所有配置合计约54.6M | paper_id/title/authors/year/venue/doi/abstract/raw_fulltext/text_length | CC-BY-4.0（数据卡声明） | 科学技术候选；保留 paper_id/DOI/作者/年份，PDF解析存在字体小型大写映射噪声；仍缺逐论文许可列 |

### 样本观察

- FineWeb2 cmn_Hani 的实际样本包含传统字形/简体字、广告导航、新闻片段和重复簇。样本 language_score 大约在 0.94–0.997；minhash_cluster_size 曾达到 185,059，必须保留该字段并审计大重复簇。
- FineWeb2 数据卡声明其处理包括 GlotLID 语言/脚本识别、按语言全局 MinHash 去重、按语言过滤、PII anonymization（邮件和 IP）及编码修复。它警告不按官方 rehydration 权重使用数据时，复现的模型表现可能下降；本项目当前先不做 rehydration，避免把重复文档权重直接当作新独立文档。
- CC-zh 数据卡描述其流程包括语言识别、简繁转换、启发式广告/boilerplate过滤、exact dedup 和 Qwen2.5-32B-Instruct 人工分布采样标签训练出的质量分类器（分数低于4的文档被剔除）。但目前 Viewer 仅是 partial，结构页展示的 1,855,323 不是全量数据卡总数；pilot 必须从固定 revision 的 streaming dataset 读取，并以运行 sidecar 计数为准。
- ChineseWebText2.0-HQ 规定 quality_score >= 0.9、toxicity.score <= 0.01，但 sample 仍含广告、商业推广和噪声；数据卡明确它没有对该派生子集做去重、改写或翻译。
- Scientific-papers 的 paper_id 可作为稳定 document_id；papers-3 sample 的作者姓名可出现 Unicode 小型大写字母等 PDF 抽取伪影。其数据卡覆盖多个上游来源，虽然 repo 声明 CC-BY-4.0，但当前 schema 没有每篇论文的许可字段，必须继续按来源/作品层次审查。

### 采集器接口变更

collect_hf_corpus.py 增加 ISO 639-3 映射（cmn/zho 对应中文、eng 对应英文），修复 FineWeb2 的 language=cmn 被 language zh 全部过滤的问题。记录增加 source_record_metadata，保留上游 language_score、language_script、minhash_cluster_size、质量/毒性、domain、score、paper_id/DOI 等字段。新增可选阈值：--min-language-score、--min-quality-score、--min-score、--max-toxicity-score；启用阈值时缺失/非法字段按未通过处理，sidecar 记录每类跳过数。

新增 workflow chinese-source-candidates-pilot.yml：每个来源最多10,000篇/100MB（scientific papers最多2,000篇/100MB），固定上述 revision，只处理 train；生成每层30条的去重人工样本。它只产出小规模 candidate artifact，不会将来源加入生产 mixture 或改变源许可状态。

### 不纳入当前采集的候选

- open-web-math/open-web-math：6,315,233 train rows、数据卡称14.7B tokens，ODC-BY 1.0 且要求遵守 Common Crawl ToU；但当前数学类别预测库存已超过目标334.7M Token，不追加数学来源。实际样本仍含非数学页面，metadata 内 found_math / math_score 需阈值过滤。
- bigcode/the-stack-v2：gated=auto；数据卡要求 bulk download 与 Software Heritage/INRIA 签署协议，并要求遵守每个原始代码仓库许可证和后续撤回/删除更新，当前账号没有访问授权；不纳入本次 pilot。
