# AGI-100M 中文/科学候选源五分片部分试验结果 — 2026-12-15

## 结论

候选源工作流 run `49501683240` 中，六个采集 job 有五个成功并上传，`cc-zh` 在采集步骤取消，未生成 JSONL shard。五个成功 artifact 已下载，逐个核验 sidecar 的记录数、文件字节数和 SHA-256，全数一致。

本次只形成五源部分样本，不是完整六源试验，不进入正式 2B quota snapshot，不并入已批准训练数据，也不形成数据集级质量或许可结论。

## 分片清单

| 分片 | 数据集 / revision | 类别 | 记录数 | JSONL 字节 | 声明许可 | 许可状态 |
|---|---|---|---:|---:|---|---|
| fineweb2-cmn | `HuggingFaceFW/fineweb-2` / `af9c13333eb981300149d5ca60a8e9d659b276b9` | zh-general | 10,000 | 52,798,607 | ODC-BY | pending |
| fineweb2-hq-cmn | `epfml/FineWeb2-HQ` / `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e` | zh-general | 10,000 | 51,588,513 | ODC-BY | pending |
| ultrafineweb-zh | `openbmb/Ultra-FineWeb` / `02c85641e3d19a854be2e09139c25adaa9518063` | zh-general | 10,000 | 47,620,432 | Apache-2.0 | pending |
| chineseweb2-highquality | `Morton-Li/ChineseWebText2.0-HighQuality` / `8007a3ed1f6b9351f82afb2643f8bb6ff094b029` | zh-general | 10,000 | 36,264,161 | Apache-2.0 | pending |
| scientific-papers-3 | `scientifi-papers/scientific-papers` / `2afbff4d28c3a8d5ebb30e881c75208e6c8c7cbc` | science-tech | 2,000 | 37,178,134 | CC-BY-4.0 | pending |
| cc-zh | `TiWu-Lab/CC-zh` / `8c011f28d295f7acdea05b3364af5fdd10940fe2` | zh-general | 0 | 0 | ODC-BY | cancelled before upload |

成功的五个 shard 合计 **42,000 篇、225,449,847 字节**。它们仍是每源最多 10,000 篇、科学论文最多 2,000 篇的限量候选样本，不代表上游数据集规模，也不是项目 SentencePiece tokens。

## 完整性和重复分析

五个 JSONL 的字节数、记录数及 SHA-256 均与各自 metadata sidecar 一致。

对这五个已下载 shard 的正文执行 NFKC 规范化和连续 Unicode 空白折叠，再按规范化正文 SHA-256 聚合，观察到：

- 原始记录：42,000
- 唯一规范化正文哈希：41,837
- 精确重复组：159
- 以每组保留一条计，重复额外记录：163
- 跨来源重复组：1
- 跨来源重复额外记录：1

唯一跨来源重复组出现在 `Morton-Li/ChineseWebText2.0-HighQuality` 与 `openbmb/Ultra-FineWeb`，规范化正文哈希为 `eb07baab2d1bbced657af7ab0a289978a4c25f8b9e5d6bcb35d61f38b51b2569`。其余 158 个重复组发生在同一来源样本内部。

该分析仅针对当前五份 shard，未与先前 846,685 篇候选库存做全局精确去重，也未执行全局近似/MinHash 去重。

## 内容与元数据检查

- FineWeb2-CMN、FineWeb2-HQ-CMN 两个 shard 均筛选 `language=zh` 且 `language_score >= 0.90`；采集器分别报告 366 和 304 条因语言分数被跳过。
- ChineseWebText2.0-HighQuality 设置 `quality_score >= 0.90` 与 `toxicity_score <= 0.01`；当前 sidecar 未报告过滤跳过数。
- Ultra-FineWeb 没有额外语言/质量分数过滤，10,000 条样本的子来源字段分布为 Tele 6,276、CCI3 1,611、ChineseWebText 688、SkyPile 646、WanJuan 468、IndustryCorpus 246、WuDao 64、MiChao 1。
- Scientific-Papers-3 收集 2,000 篇英文论文记录，保留 `paper_id`、作者、年份、venue、DOI 等原始 metadata 字段。
- 四个 shard 的 `source_record_metadata.source` 组件来源字段为空/缺失；Ultra-FineWeb 保留了子来源字段。顶层 dataset/source/revision/config provenance 仍存在，但这不替代底层作品权利核查。

## 下一步

1. 单独重试 `cc-zh` 采集 job，确认取消不是持续性数据集访问/下载问题。
2. 六个 shard 都完成后，合并完整候选集，再按项目统一规范执行精确与近似去重。
3. 使用固定 AGI-100M SentencePiece tokenizer 编码并统计实际类别 tokens，不能用记录数、字节数或上游 token 口径代替。
4. 对新增样本执行与旧库存的全局重复分析、隐私/PII 检查和基准污染筛查。
5. 对每个 source/config/revision 进行底层作品许可和来源记录审核；当前五源全部是 `pending`。

## 验收边界

本文件记录小样本采集与完整性观察，不表示候选源通过训练发布门禁，不改变 `corpus/source-review-register.v1.json` 中任何来源审核状态，也不更新 2B token quota snapshot。
