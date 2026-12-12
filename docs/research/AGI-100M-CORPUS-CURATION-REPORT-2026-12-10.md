# AGI-100M 候选语料首轮清洗报告（2026-12-10）

## 1. 运行与产物

- Workflow run: [48573618787](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48573618787)
- 代码提交: `981f8c57ce614b5e4864aee3386d146dda93f8a0`
- Artifact: `agi-100m-curated-candidate-v1`
- Artifact ID: `16436140865`
- Artifact size: 7,466,981,272 bytes
- Artifact SHA-256: `7921dff42d3031671db14c949364a85d3c365d30ad25ed4d04b829a23f4210b7`
- Run status: success; all 12 main steps completed.

## 2. 清洗计数

| 指标 | 数量 |
|---|---:|
| 隐私规则初筛输入文档 | 1,886,760 |
| 正则命中并隔离 | 34,156 |
| 进入文本清洗/去重文档 | 1,852,604 |
| 精确重复 | 174,612 |
| 近似重复 | 96,582 |
| 长度过滤 | 42,374 |
| 编码过滤 | 776 |
| 最终保留文档 | 1,538,260 |
| Train 文档 | 1,507,332 |
| Validation 文档 | 15,480 |
| Test 文档 | 15,448 |

计数守恒：1,852,604 = 174,612 + 96,582 + 42,374 + 776 + 1,538,260。

## 3. 实际 SentencePiece Token 数

使用 tokenizer SHA-256 `f3634fe460d204d679d5d5365df94c7e99137d5a6b90a05b0bf30ba20dc9668f`；计数规则为 SentencePiece pieces 加上每文档一个 EOS（当 EOS 存在时）。

| Split | Tokens |
|---|---:|
| Train | 1,530,582,625 |
| Validation | 15,457,773 |
| Test | 15,920,601 |
| **Total** | **1,561,960,999** |

相对 2B 总 Token 目标完成 78.10%；Train split 为 1.531B tokens。该候选语料仍少于目标预算。

## 4. 八类实际 Token 分布

| 类别 | 实际 Tokens | 实际占比 | 原始目标占比 |
|---|---:|---:|---:|
| zh-general | 326,943,454 | 20.93% | 32% |
| en-general | 281,899,822 | 18.05% | 18% |
| math-logic | 422,235,710 | 27.03% | 10% |
| code | 228,059,864 | 14.60% | 12% |
| science-tech | 52,377,865 | 3.35% | 10% |
| books-encyclopedia | 113,575,105 | 7.27% | 8% |
| education-tutorials | 71,161,482 | 4.56% | 5% |
| other-languages | 65,707,697 | 4.21% | 5% |

实际分类与目标配比偏差明显：数学占比过高，中文和科学技术不足。该统计来自样本的 `primary_category` 元数据；不能直接视为经人工验证的语义分类分布，需结合人工审计确认分类是否正确。

## 5. 语言与来源集中度

语言启发式标签的 Token 分布：
- English: 1,231,546,446 (78.85%)
- Chinese: 251,424,407 (16.10%)
- Mixed zh/en: 77,283,619 (4.95%)
- Other: 1,313,184 (0.08%)
- Mixed: 393,343 (0.03%)

按来源聚合的 Token 数：
- `allenai/dolma3.5_pool`: 1,039,457,219 (66.55%)
- `wikimedia/wikipedia`: 440,518,559 (28.20%)
- `microsoft/orca-math-word-problems-200k`: 29,607,356
- `CShorten/ML-ArXiv-Papers`: 34,786,161
- `RimshaAIWizard/armanc_scientific_papers_arxiv_dataset`: 17,591,704

当前语料来源集中于 Dolma 与 Wikimedia；需进一步审查各来源内部的内容构成、许可条款及类别映射。

## 6. 初步质量与审计

规则质量分数分布（仅启发式筛选信号，不是语义质量评价）：
- 70+: 1,453,166
- 40–69: 85,082
- below 40: 12

人工审计抽样：
- Population: 1,538,260
- Sample: 716
- Strata: 17
- Seed: 17
- 每层最多抽取 50 条

样本尚未完成人工标注；当前没有语言/领域分类器的人工 precision、recall 或 F1 结果。

隐私扫描仅覆盖 email、private IP、credential 正则。34,156 条记录进入隔离清单；命中不等于确认个人信息。姓名、电话号码和邮寄地址未得到全面检测。

## 7. 发布门禁

本次报告明确为 provisional candidate，`release_ready=false`。未完成事项：
1. 24 个来源均未标记为许可已核验（verified），需逐来源核查数据集版本、许可、条款和底层内容权利。
2. 716 条分层样本尚未完成人工标注。
3. Benchmark contamination scan 尚未运行。
4. 隐私审查仍是部分正则扫描，隔离记录待复核。
5. 语言/领域与 primary_category 标签及比例尚未人工验证。

**决策：本轮完成了候选语料生成和 Token 统计，但没有批准正式训练语料，也没有启动正式预训练。** 后续先完成来源审查、人工抽检、污染筛查和配比纠偏，再冻结语料版本并开展训练试验。
