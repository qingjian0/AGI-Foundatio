# AGI-100M 来源权利与数据谱系复核（2026-12-13）

## 结论

本轮直接读取了五个 Hugging Face 数据集的当前仓库元数据和 README，并与本项目实际采集样本中的 source_id、revision、config、split 对照。结论不是“五个来源都可用”：五个来源的仓库声明信息可追溯程度不同，数据集仓库许可证不能自动替代底层内容逐篇/逐来源授权证明。

本文件是研究记录，不是法律意见，也不把任何 pending 状态改为 verified。

## 来源逐项结论

### 1. Wikimedia Wikipedia

- 本项目固定 revision：`b04c8d1ceb2f5cd4588862100d08de323dccfbaa`。
- 实际样本涉及配置：`20231101.en`、`20231101.zh`。
- Hugging Face 数据卡声明许可证：CC-BY-SA-3.0、GFDL。
- 数据卡描述数据来自 Wikipedia dumps，按语言拆分，每条为清洗后的完整文章。
- 审核重点：确认指定日期 dump 的许可文本、文章贡献者归属/署名方式、share-alike 对语料再分发的影响，并区分训练权重发布与原始/衍生语料再分发。

证据：[Wikimedia Wikipedia 数据卡](https://huggingface.co/datasets/wikimedia/wikipedia)

### 2. AllenAI Dolma 3.5 Pool

- 本项目固定 revision：`d2bf6ae7aeda502ff8c5eb5ad425b90ae2f10279`。
- 实际采集配置：`swallow-code`、`common_pile_textbook`、`cc_all_dressed`、`finemath`、`proofpile2`、`swallow-math`、`hplt`。
- 数据卡声明 ODC-BY-1.0，注明用于 research and educational use，并指向 Ai2 Responsible Use Guidelines。
- 数据卡描述 `swallow-code` 是基于 The Stack v2 的 Python 子集，经 Qwen3-235B-A22B-Instruct 重写，卡片称该子集采用 Apache-2.0。
- 数据卡描述 Common Pile Code Text 的 GitHub Archive、Stack Exchange、Ubuntu IRC 子集经过许可兼容筛选、去污染和 n-gram 筛选；本项目选用的是 `common_pile_textbook`，不可把前述 code-text 子集的说明套用到 textbook。
- ODC-BY 数据库许可与数据库内每项内容的版权/许可是不同层级。需要配置到上游来源的映射，不可只保留聚合许可证标签。

审核重点：逐配置导出来源说明、许可证据和排除项；对七个配置分别建立来源批次清单；明确 ODC-BY 数据库署名要求和内容层面的独立权利。

证据：[Dolma 3.5 Pool 数据卡](https://huggingface.co/datasets/allenai/dolma3.5_pool)、[ODC-BY 许可说明](https://opendatacommons.org/licenses/by/1-0/)

### 3. Microsoft Orca Math Word Problems 200K

- 本项目固定 revision：`29255d1770cc4eac66e5e7fa378cba542c026350`。
- 数据卡声明 MIT，包含 200,035 条英文小学数学文字题，字段为 question、answer。
- 数据卡明确说明答案由 Azure GPT-4 Turbo 生成。
- 数据卡列出的种子来源包括 Lila 与 DMath（arXiv:2106.15772）。
- 因此必须区分原始种子问题和模型生成答案的来源谱系；不能因为答案是生成的，就省略种子问题来源核验。

审核重点：保留题目与生成答案的字段级来源标记，核验 Lila/DMath 的种子材料来源与适用条款，并保留固定 revision 的数据卡快照。

证据：[Orca Math 数据卡](https://huggingface.co/datasets/microsoft/orca-math-word-problems-200k)、[Orca-Math 论文](https://arxiv.org/abs/2402.14830)

### 4. CShorten ML-ArXiv-Papers

- 本项目固定 revision：`c878972daa0a5ec5f0d684354b6c8018f27d1316`。
- 仓库数据卡声明 AFL-3.0。
- 数据卡说明该数据集是 Cornell arXiv Kaggle 数据的 cs.LG 子集；当前版本只包含 title 和 abstract。
- 数据卡将 `license` 列列为未来可能加入的字段之一，说明当前这一版不能依赖本地样本直接取得逐篇 arXiv 许可信息。

审核重点：以论文 ID/DOI/arXiv ID 回查逐篇许可元数据；将无法回查或许可不清的记录单独隔离。AFL-3.0 仓库标签不能直接视为每篇论文内容的逐篇授权证明。

证据：[ML-ArXiv-Papers 数据卡](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers)

### 5. RimshaAIWizard ArXiv Scientific Papers

- 本项目固定 revision：`77c09cb7d24d02ef959ce8065490568a95c4e966`。
- 数据卡列出 train 8,790、validation 412、test 415 条；字段 article、abstract、section_names。
- 当前数据卡元数据未声明 license 字段。
- 因缺少数据集级许可证和逐篇许可信息，当前登记为 unknown/pending，并隔离于训练选择之外。

证据：[Scientific Papers ArXiv 数据卡](https://huggingface.co/datasets/RimshaAIWizard/armanc_scientific_papers_arxiv_dataset)

## 数据工程决策

1. 所有来源状态继续保持 pending，直到证据审阅完成并由具名审核人登记。
2. RimshaAIWizard 来源整体隔离，不参与任何候选训练清单。
3. CShorten 来源需要逐篇 arXiv license 回查；未匹配记录隔离。
4. Dolma 按七个实际使用配置建立子来源清单，不能以一个 ODC-BY 标签替代上游追踪。
5. Orca Math 保留生成答案与种子题目的来源差异。
6. Wikimedia 固定 dump 日期与配置，保留文章级来源标识，并单独核验署名/share-alike 义务。
7. 仅当来源许可状态、隐私筛查、人工质量、污染筛查均有可验证证据时，才允许进入 Corpus V1 的 release manifest。

## 下一步自动化要求

- 新增 source-config 维度的登记字段：`source_id`、`dataset_revision`、`config`、`upstream_source`、`upstream_license`、`evidence_url`、`review_status`。
- 对 arXiv 来源增加论文 ID 提取和逐篇许可元数据回填。
- 对 Dolma 建立配置到上游来源的映射文件。
- 在语料选择器前加入来源 allowlist：仅接受已审核配置；pending/unknown/rejected 全部拒绝。
- release manifest 继续要求每个来源 `license_review_status=verified`，且必须有 `reviewed_by`。

## 当前判据

五个来源已完成仓库级元数据复核和谱系问题标记；五个来源仍未完成许可审核。该结果可用于制定下一轮筛查规则，不可用于宣布语料发布就绪。
