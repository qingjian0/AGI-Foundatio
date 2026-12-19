# AGI-Foundatio 研究与整合地图 · 2026-12-19

## 审计范围

起始快照为 main [b55d16d4f](https://github.com/qingjian0/AGI-Foundatio/commit/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727)、51 个分支和 40 个开放 PR。读取了 main 的 30 个文件路径、40 棵 PR HEAD 文件树和 857 条相对各自 base 的变更路径。按文件内容去重后，索引覆盖 202 份 docs/research 下的 Markdown 版本及 106 份工作流。正文重点核对数据、测量、记忆、融合和分支治理，未对每份源码逐行审查。下表把本轮新增的两个草稿单独记录，避免把它们计入起始快照。

[总纲](https://github.com/qingjian0/AGI-Foundatio/blob/c143431f1f97d806eddb66f8110ab66c7d0df54e/docs/research/UAGI-OMEGA-EXECUTION-CHARTER.md) 和 [早期整合计划](https://github.com/qingjian0/AGI-Foundatio/blob/c143431f1f97d806eddb66f8110ab66c7d0df54e/docs/research/UAGI-OMEGA-PR-INTEGRATION-PLAN.md) 仍在 #29。证据等级沿用该提案。E1 为已实现，E2 为单元验证，E3 为流程验证，E4 为受控实验，E5 为独立复现。

## 主线与优先级

| 方向 | 已有证据 | 当前决定与下一步 |
|---|---|---|
| A 核心 | main 有 129,600 参数候选，#3 包含 129,600,000 参数扩展，#7 记录规模策略 | 分开核算总参数与激活参数，先核对 #3、#7、#9 共用文件 |
| B 基座 | #30 是 97,632,000 参数 SentencePiece 基线，#47 提供四种约 100M 字节模型 | 两线均为候选。#48 的 tiny 演示只调用 #30 的训练器 |
| C 架构 | #47 的 1,000 份规格中有四个可执行家族。#46 的 Top-30 来自另一批 200 个 G3 候选 | 不把这两份注册表拼成一次淘汰流程。待对照同 GPU、同文本、至少三种子 |
| D 数据 | #47 字节配额计划通过结构检查，0/14 获批。#30 历史 1,207,648,609 pieces 含 EOS | 先审核来源和抽样，去重并按文档冻结切分。在相同保留文本上比较 BPB、吞吐、序列长度和词表成本，再定方案 |
| E 世界模型 | #12、#13、#14 提供评测前置链，#19 分出 #22 和 #23 两路 | 对齐观测与潜变量接口。#17、#20 为独立组合机制线 |
| F 记忆 | Candidate C v5.2.1 的 20 个新种子组合只有 17 个通过。#46 有三种子融合实验 | 保留 64 事实失败样本。补 F0 同样本生成评测，单列 Key Prefix 错拒 |
| G 自动化 | #32 批量工具和 #43 并发实验的 HEAD 有失败记录 | 排查现有 CI，暂不依赖其自动合并。每批次核对父提交、变更路径和产物 |

## 两个 P0 交付

- [#49](https://github.com/qingjian0/AGI-Foundatio/pull/49) 以 #30 为 base，[43e89615d](https://github.com/qingjian0/AGI-Foundatio/commit/43e89615d9996a8cc522d27ce3182ccc98bebcee) 修正审核采样工作流第 115 行附近的跨行 printf。修复前 [50479818712](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50479818712) 与 [50480920305](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50480920305) 均失败且没有 job。修复后已本地解析 YAML、检查每段 Bash，并确认两条 JSONL 路径排序及计数。研究分支上的子 PR 未触发采样。合入父分支后核对新产物和来源绑定，再同步 #48。
- [#50](https://github.com/qingjian0/AGI-Foundatio/pull/50) 以 #47 为 base。[5e62598e2](https://github.com/qingjian0/AGI-Foundatio/commit/5e62598e22cecd536a428c77b84bb38b07940065) 扩展现有审批清单和 AdamW 测量，[4fdb12e04](https://github.com/qingjian0/AGI-Foundatio/commit/4fdb12e04e508c721271818e44442e19e80188c9) 增加 [手机 GPU 入口](https://github.com/qingjian0/AGI-Foundatio/blob/4fdb12e04e508c721271818e44442e19e80188c9/notebooks/byte_family_gpu.ipynb) 及 [CPU 预检](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50482219857)。五项审批测试与 16 项回归测试通过。CPU 预检成功，已核对 [产物 17307387094](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50482219857/artifacts/17307387094) 的 ZIP 哈希，JSON 与本地报告一致。GPU 端仍为 E1，待实机运行。Notebook 固定测量代码版本，在独立子进程依次执行四个合成单步。记录首次更新计时、每秒目标字节和显存分配、预留峰值。没有持续吞吐、断点恢复或正式训练结论。

## 当前实验记录

### #47 四家族 CPU 单步 · E3

在 [a57444f20](https://github.com/qingjian0/AGI-Foundatio/commit/a57444f2065013ba2b2f058123ce04cb86eac0d9) 上下载 [50474197481](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474197481) 的四个 ZIP，逐一核对 GitHub SHA-256 与 JSON。四份均报告长度 2048、batch 1、梯度和 AdamW 状态有限且采样参数改变。这一轮独立于 V8 文档中的先前硬件计时。

| 候选 | 参数 | 前向 s | 反向 s | AdamW s | 进程峰值 GB | Artifact |
|---|---:|---:|---:|---:|---:|---|
| A100-TRF-001 | 100024704 | 10.216 | 16.640 | 0.254 | 5.919 | [17305561550](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474197481/artifacts/17305561550) |
| A100-RWKV-001 | 99999672 | 10.749 | 24.014 | 0.190 | 4.351 | [17305398305](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474197481/artifacts/17305398305) |
| A100-LIN-001 | 99971370 | 47.597 | 143.531 | 0.828 | 3.044 | [17305294861](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474197481/artifacts/17305294861) |
| A100-SSM-001 | 99999240 | 11.586 | 26.009 | 0.205 | 4.050 | [17304964506](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474197481/artifacts/17304964506) |

这三个分段耗时未覆盖完整过程，不能直接相加用作端到端吞吐。未选出获胜架构，正式 100M 训练仍无可核验记录。

### #30 采样与记忆

- [50474044715](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044715) 的产物 17306612543 已核对哈希与汇总。6/6 分片、44,000 条原始记录、43,837 份去重文档、180 个抽样。单独的 600 条综合样本见[发布状态](https://github.com/qingjian0/AGI-Foundatio/blob/b734caeb0397b88b4895c748f249f8cc986a99c1/docs/research/AGI-100M-CORPUS-RELEASE-READINESS-2026-12-19.md)。两批均需人工审阅。
- [50455263165](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50455263165) 的产物 17302867425 已核对哈希与汇总。44 个单元，整体门槛失败。未通过的新组合为 127/20261224、173/20261224、197/20261225。最新 HEAD 重跑状态另列，保留历史负结果。
- #46 的[三种子报告](https://github.com/qingjian0/AGI-Foundatio/blob/9c04841ec03a56a1d4f7919ddf5f085bf7145485/docs/research/F0-F1-F2-THREE-SEED-RESULTS-2026-12-18.md) 补充了旧状态页。已核对 [49967398696](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49967398696)、[49967398681](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49967398681) 两份 ZIP 哈希和训练摘要，各 400 步/种子。F0/F1 已配对训练，F2 为门控评测，仍缺完整 F0 生成对照。早期 G3 的延迟检索 0% 与这些新任务不能直接比较。

## 字节路线的审核顺序

由 #47 固定清单和 #50 校验器产生。严格模式返回 1，审批缺失。按配额降序排列，前三项合计 11 亿字节，占计划的 55%。许可提示来自注册表，须核对上游和逐条许可，审核人记录依据后才能批准。此表仅列待审配额。

| 来源与固定版本 | 类别 | 计划字节 | 审核提示 |
|---|---|---:|---|
| [fineweb2_mandarin](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9) | chinese | 550000000 | dataset_level_odc_by_upstream_review_required |
| [commonpile_stackv2_open_code](https://huggingface.co/datasets/common-pile/stackv2/tree/d0e3266fce12d25de28f2576ffb7272c18b0148f) | code | 300000000 | per_record_license_required |
| [fineweb_edu_en](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) | english | 250000000 | dataset_level_odc_by_upstream_review_required |
| [commonpile_arxiv_math_cc](https://huggingface.co/datasets/common-pile/arxiv_papers/tree/963fe980c55b353980653f1a27c1dc0c8a2d7058) | math_logic | 160000000 | per_record_license_required |
| [fineweb2_cantonese](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9) | chinese | 150000000 | dataset_level_odc_by_upstream_review_required |
| [fineweb_en](https://huggingface.co/datasets/HuggingFaceFW/fineweb/tree/9bb295ddab0e05d785b879661af7260fed5140fc) | english | 150000000 | dataset_level_odc_by_upstream_review_required |
| [commonpile_pubmed_scitech](https://huggingface.co/datasets/common-pile/pubmed/tree/648b8cfc93953ca0663a9c96a8d842a91b98fb64) | science_technology | 120000000 | per_record_license_required |
| [commonpile_news_cc](https://huggingface.co/datasets/common-pile/news/tree/13e76bdc8d49ed14d710fac7e3b61186cf74c8d3) | general_web | 100000000 | per_record_license_required |
| [commonpile_libretexts_math](https://huggingface.co/datasets/common-pile/libretexts_filtered/tree/70388bca52b4a93515e14b1d56618fd7944988fd) | math_logic | 40000000 | per_record_license_required |
| [commonpile_arxiv_abstracts_scitech](https://huggingface.co/datasets/common-pile/arxiv_abstracts/tree/828e35d1000f94579da8850f5f640c138279bdb5) | science_technology | 40000000 | dataset_metadata_cc0_abstracts_only |
| [commonpile_usgpo_scitech](https://huggingface.co/datasets/common-pile/usgpo/tree/0b314ed37117654d04c563b7d21b6ae3445a45df) | science_technology | 40000000 | record_provenance_review_required |
| [commonpile_library_of_congress_books](https://huggingface.co/datasets/common-pile/library_of_congress/tree/efa378ea3f6feab6f64f407e7555457f0034a985) | books_encyclopedia | 40000000 | dataset_license_cc_by4_per_record_review_required |
| [fineweb2_multilingual_other](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9) | other | 40000000 | dataset_level_odc_by_upstream_review_required |
| [commonpile_project_gutenberg_books](https://huggingface.co/datasets/common-pile/project_gutenberg/tree/01dc90a5002f8977c7fb03a372c14bca29c65cf1) | books_encyclopedia | 20000000 | per_record_public_domain_required |

## 整合顺序

箭头从 base 指向子 PR。18 个 PR 直接以 main 为目标，22 个建立在其他 PR 上。先解决父分支差异，更新各子分支后再判断是否合并。

- #30 → #48 和 #49。另有 #30 → #38 → #40 → #41 → #42 → #44。GitHub 对 #38 返回 dirty。先核对下表的三个重叠文件及其调用者，保留实验记录，逐个重放仍需要的变化。
- #47 → #50。#30、#47 的 corpus/README.md 和 tests/test_corpus_pipeline.py 内容不同，整合时保留两种单位的独立测试。scripts/diagnose_training_path.py 在这两支内容一致。
- #33 → #34 → #35 → #36 → #37。#39、#45、#46 分别基于 #34。先对齐注册表与协议，再处理融合。
- #12 → #13 → #14 → #18 → #19 → #23 → #24 → #25。#22 从 #19 分出。#17 → #20。#11、#16 需独立核对。
- #3、#4、#5、#7、#9 与 #29 先处理共用文档和训练诊断。#15 与 #31 核对比较集，#6 独立审阅。

## 开放 PR 快照

每个 CI 栏记录本次取得的 HEAD 上 pull_request 和 push 事件。空白表示两类事件均未返回记录。历史失败与运行中状态按查询时刻列出。PR 的 base 名称表示目标分支，合并前需重新读取最新提交。

| PR | 目标 | HEAD | 变更文件 | 工作流状态和运行编号 |
|---|---|---|---:|---|
| [#48](https://github.com/qingjian0/AGI-Foundatio/pull/48) 草稿 feat/mobile-cloud-training-notebook | [#30](https://github.com/qingjian0/AGI-Foundatio/pull/30) | [730b81981](https://github.com/qingjian0/AGI-Foundatio/commit/730b81981c6b930ef07a5698807582178d59ba07) | 1 | push [failure 50480920305](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50480920305) |
| [#47](https://github.com/qingjian0/AGI-Foundatio/pull/47) 草稿 research/agi-10m-1000-architecture-v2 | main | [a57444f20](https://github.com/qingjian0/AGI-Foundatio/commit/a57444f2065013ba2b2f058123ce04cb86eac0d9) | 108 | [success 50474197481](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474197481) · [success 50474197452](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474197452) · [success 50474197482](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474197482) · [success 50474197453](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474197453) |
| [#46](https://github.com/qingjian0/AGI-Foundatio/pull/46) 草稿 research/top30-unified-research-v01 | [#34](https://github.com/qingjian0/AGI-Foundatio/pull/34) | [9c04841ec](https://github.com/qingjian0/AGI-Foundatio/commit/9c04841ec03a56a1d4f7919ddf5f085bf7145485) | 43 | [success 50271167980](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50271167980) · [success 50271167894](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50271167894) · [success 50271168139](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50271168139) · push [success 50271159641](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50271159641) |
| [#45](https://github.com/qingjian0/AGI-Foundatio/pull/45) 草稿 research/architecture-g4-retrieval-stress-v03 | [#34](https://github.com/qingjian0/AGI-Foundatio/pull/34) | [40f1c201d](https://github.com/qingjian0/AGI-Foundatio/commit/40f1c201d1995c343d2b7a522772587e6900998e) | 24 | [success 49056596419](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49056596419) · [success 49056596381](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49056596381) · [success 49056596408](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49056596408) · [success 49056596395](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49056596395) · [success 49056596391](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49056596391) · [success 49056596443](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49056596443) · [success 49056596411](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49056596411) · push [success 49056591791](https://github.com/qingjian0/AGI-Foundatio/actions/runs/49056591791) |
| [#44](https://github.com/qingjian0/AGI-Foundatio/pull/44) 草稿 research/candidate-c-v5-3-oracle-decomposition | [#42](https://github.com/qingjian0/AGI-Foundatio/pull/42) | [c59a54b4c](https://github.com/qingjian0/AGI-Foundatio/commit/c59a54b4c37715633e8c3de2e6bf6d98c7e7b27a) | 3 | [success 48837616945](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48837616945) · push [success 48837600882](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48837600882) |
| [#43](https://github.com/qingjian0/AGI-Foundatio/pull/43) 草稿 research/concurrency-benchmark-harness | main | [ac6d1d7ba](https://github.com/qingjian0/AGI-Foundatio/commit/ac6d1d7ba2ca4e67c836b678e5c62669b9163048) | 9 | [failure 48835388472](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48835388472) |
| [#42](https://github.com/qingjian0/AGI-Foundatio/pull/42) 草稿 research/candidate-c-v5-3-generalization-diagnostics | [#41](https://github.com/qingjian0/AGI-Foundatio/pull/41) | [2f9dd1608](https://github.com/qingjian0/AGI-Foundatio/commit/2f9dd1608680f87ad8ccc5d854814d35bebd697e) | 4 |  |
| [#41](https://github.com/qingjian0/AGI-Foundatio/pull/41) 草稿 research/candidate-c-v5-3-exposure-pilot | [#40](https://github.com/qingjian0/AGI-Foundatio/pull/40) | [fe85ddaa3](https://github.com/qingjian0/AGI-Foundatio/commit/fe85ddaa3de3de3742d494eb1a10d0027af39005) | 4 |  |
| [#40](https://github.com/qingjian0/AGI-Foundatio/pull/40) 草稿 research/candidate-c-v5-2-multibyte | [#38](https://github.com/qingjian0/AGI-Foundatio/pull/38) | [7c220b644](https://github.com/qingjian0/AGI-Foundatio/commit/7c220b644d99e892c86106c6c3aacbf9eb7d1cbf) | 6 |  |
| [#39](https://github.com/qingjian0/AGI-Foundatio/pull/39) 草稿 research/b3-route-weight-results | [#34](https://github.com/qingjian0/AGI-Foundatio/pull/34) | [177f8a27a](https://github.com/qingjian0/AGI-Foundatio/commit/177f8a27a7a8b5307e401291d7baaa44be569413) | 1 |  |
| [#38](https://github.com/qingjian0/AGI-Foundatio/pull/38) 草稿 research/candidate-c-v5-1-implementation | [#30](https://github.com/qingjian0/AGI-Foundatio/pull/30) | [2e1eda74b](https://github.com/qingjian0/AGI-Foundatio/commit/2e1eda74bac338e45282200306ee3a0c65926acb) | 7 |  |
| [#37](https://github.com/qingjian0/AGI-Foundatio/pull/37) 草稿 research/fact-segmented-retrieval-b4-pilot | [#36](https://github.com/qingjian0/AGI-Foundatio/pull/36) | [6890d701f](https://github.com/qingjian0/AGI-Foundatio/commit/6890d701fe9cc75fccbfb33a8527215064aa5691) | 2 | [success 48792274839](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48792274839) |
| [#36](https://github.com/qingjian0/AGI-Foundatio/pull/36) 草稿 research/fact-segmented-retrieval-b4 | [#35](https://github.com/qingjian0/AGI-Foundatio/pull/35) | [4c103d826](https://github.com/qingjian0/AGI-Foundatio/commit/4c103d8267bb00552d012601796ff23381154bd0) | 4 | [success 48806134065](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48806134065) |
| [#35](https://github.com/qingjian0/AGI-Foundatio/pull/35) 草稿 research/fact-segmented-retrieval-v1 | [#34](https://github.com/qingjian0/AGI-Foundatio/pull/34) | [95d4f45fe](https://github.com/qingjian0/AGI-Foundatio/commit/95d4f45fe1d8c6ad76389c529cc7c5285b0e4b62) | 5 |  |
| [#34](https://github.com/qingjian0/AGI-Foundatio/pull/34) 草稿 research/architecture-search-v2-100 | [#33](https://github.com/qingjian0/AGI-Foundatio/pull/33) | [603bb6ed0](https://github.com/qingjian0/AGI-Foundatio/commit/603bb6ed008e6cb44b3cda30822355d737641875) | 37 | push [success 48786089813](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48786089813) |
| [#33](https://github.com/qingjian0/AGI-Foundatio/pull/33) 草稿 research/architecture-search-100 | main | [bf6d284b8](https://github.com/qingjian0/AGI-Foundatio/commit/bf6d284b8423edca7c1d7e3fb40e44e89b6236b9) | 88 | [success 48607849983](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48607849983) · [success 48607849994](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48607849994) · [success 48607850314](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48607850314) · push [success 48607839870](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48607839870) |
| [#32](https://github.com/qingjian0/AGI-Foundatio/pull/32) 草稿 feat/github-batch-executor | main | [af7725665](https://github.com/qingjian0/AGI-Foundatio/commit/af772566580327175f488109459f5c468b95e14a) | 3 | [failure 48464786139](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48464786139) |
| [#31](https://github.com/qingjian0/AGI-Foundatio/pull/31) research/uagi025-parity-audit-v1 | main | [a9371ddd7](https://github.com/qingjian0/AGI-Foundatio/commit/a9371ddd7e2fac63c621a22696aa7bf37605fdab) | 3 | [success 48338679291](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48338679291) |
| [#30](https://github.com/qingjian0/AGI-Foundatio/pull/30) 草稿 research/agi-100m-from-scratch-v1 | main | [b734caeb0](https://github.com/qingjian0/AGI-Foundatio/commit/b734caeb0397b88b4895c748f249f8cc986a99c1) | 280 | [in_progress 50474044697](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044697) · [success 50474044719](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044719) · [success 50474044730](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044730) · [success 50474044676](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044676) · [pending 50474044673](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044673) · [success 50474044735](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044735) · [success 50474044715](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044715) · [queued 50474044698](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474044698) · push [failure 50479818712](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50479818712) · push [failure 50474040619](https://github.com/qingjian0/AGI-Foundatio/actions/runs/50474040619) |
| [#29](https://github.com/qingjian0/AGI-Foundatio/pull/29) docs/uagi-omega-execution-charter | main | [c143431f1](https://github.com/qingjian0/AGI-Foundatio/commit/c143431f1f97d806eddb66f8110ab66c7d0df54e) | 4 | [success 48311012597](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48311012597) |
| [#25](https://github.com/qingjian0/AGI-Foundatio/pull/25) 草稿 research/uagi-029-joint-state-model-belief | [#24](https://github.com/qingjian0/AGI-Foundatio/pull/24) | [027845cb5](https://github.com/qingjian0/AGI-Foundatio/commit/027845cb59d307af58bdd3f21c22aa74afd78c7d) | 5 | push [success 48272640959](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48272640959) |
| [#24](https://github.com/qingjian0/AGI-Foundatio/pull/24) 草稿 research/uagi-028a-observable-quotient | [#23](https://github.com/qingjian0/AGI-Foundatio/pull/23) | [7f92a3806](https://github.com/qingjian0/AGI-Foundatio/commit/7f92a3806d32e52391fa4fc12a2ba216014adf6f) | 5 | push [success 48271611806](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48271611806) · push [success 48270972322](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48270972322) |
| [#23](https://github.com/qingjian0/AGI-Foundatio/pull/23) 草稿 research/uagi-028-explicit-belief-filter | [#19](https://github.com/qingjian0/AGI-Foundatio/pull/19) | [42a534461](https://github.com/qingjian0/AGI-Foundatio/commit/42a534461919f0bc31b65fea09b6a0c84a67598d) | 5 | push [success 48270543213](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48270543213) · push [success 48270299359](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48270299359) |
| [#22](https://github.com/qingjian0/AGI-Foundatio/pull/22) 草稿 research/uagi-028-modular-causal-world-model-v2 | [#19](https://github.com/qingjian0/AGI-Foundatio/pull/19) | [d69d9c2d3](https://github.com/qingjian0/AGI-Foundatio/commit/d69d9c2d3ac7f4713ba44c394de4891e61b6a741) | 1 | push [success 48268834766](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48268834766) |
| [#20](https://github.com/qingjian0/AGI-Foundatio/pull/20) 草稿 research/uagi-027-compositional-mechanism-learner | [#17](https://github.com/qingjian0/AGI-Foundatio/pull/17) | [195f6dfbb](https://github.com/qingjian0/AGI-Foundatio/commit/195f6dfbb9dd14120f37832486a90f5dd8067669) | 2 | [success 48266863334](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48266863334) |
| [#19](https://github.com/qingjian0/AGI-Foundatio/pull/19) 草稿 research/uagi-027-observation-belief-state | [#18](https://github.com/qingjian0/AGI-Foundatio/pull/18) | [43decc106](https://github.com/qingjian0/AGI-Foundatio/commit/43decc1068fdcbede29cd41a7b43acb2bb584e3f) | 8 | push [success 48269063774](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48269063774) · push [success 48268824459](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48268824459) · push [success 48267147952](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48267147952) |
| [#18](https://github.com/qingjian0/AGI-Foundatio/pull/18) 草稿 research/uagi-026-world-model-prototype | [#14](https://github.com/qingjian0/AGI-Foundatio/pull/14) | [ec8f75b56](https://github.com/qingjian0/AGI-Foundatio/commit/ec8f75b56cb0aca24be5f262d16ea5792455d26c) | 3 | push [success 48258596269](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48258596269) |
| [#17](https://github.com/qingjian0/AGI-Foundatio/pull/17) 草稿 research/uagi-020-compositional-world-model | main | [75a8228b9](https://github.com/qingjian0/AGI-Foundatio/commit/75a8228b970425d5110023963ce9857554320bed) | 9 | [success 48273248081](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48273248081) |
| [#16](https://github.com/qingjian0/AGI-Foundatio/pull/16) 草稿 research/uagi-019-continual-world-model | main | [007fb48f1](https://github.com/qingjian0/AGI-Foundatio/commit/007fb48f1c2f5b19a1ac8666143b41a9029f9858) | 4 | [success 48257752885](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48257752885) |
| [#15](https://github.com/qingjian0/AGI-Foundatio/pull/15) research/hf-backbone-benchmark-v1 | main | [5ef075931](https://github.com/qingjian0/AGI-Foundatio/commit/5ef075931edcf4a38e14b06b6f35ffdf948682d9) | 36 | [failure 48463808009](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48463808009) · push [success 48463802732](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48463802732) |
| [#14](https://github.com/qingjian0/AGI-Foundatio/pull/14) 草稿 research/uagi-025-cognitive-evaluation | [#13](https://github.com/qingjian0/AGI-Foundatio/pull/13) | [c6363448c](https://github.com/qingjian0/AGI-Foundatio/commit/c6363448ca5c79838fab3a8b95679b6ef4125c05) | 16 | push [success 48258682063](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48258682063) |
| [#13](https://github.com/qingjian0/AGI-Foundatio/pull/13) 草稿 research/uagi-024-dense-sparse-comparison | [#12](https://github.com/qingjian0/AGI-Foundatio/pull/12) | [f42aed1c6](https://github.com/qingjian0/AGI-Foundatio/commit/f42aed1c6decd120191cc1177915d0e948daab0f) | 5 | push [success 48245416095](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48245416095) · push [success 48245379432](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48245379432) |
| [#12](https://github.com/qingjian0/AGI-Foundatio/pull/12) 草稿 research/uagi-023-sparse-expert-prototype | main | [be8715538](https://github.com/qingjian0/AGI-Foundatio/commit/be87155384ac9a730cabc4df06e92b1c715ce191) | 4 | [success 48236496118](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48236496118) |
| [#11](https://github.com/qingjian0/AGI-Foundatio/pull/11) 草稿 research/uagi-022-scaled-recurrent-mainline | main | [11e6fc1a7](https://github.com/qingjian0/AGI-Foundatio/commit/11e6fc1a771f1c5a12c46a9a2aa86a6767e862f6) | 4 | [success 48230002332](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48230002332) |
| [#9](https://github.com/qingjian0/AGI-Foundatio/pull/9) research/uagi-006-mainline | main | [af2b82d06](https://github.com/qingjian0/AGI-Foundatio/commit/af2b82d06bb8a88c2c26140a87a34ae978769b02) | 74 | [success 48249297817](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48249297817) · push [success 48249291250](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48249291250) |
| [#7](https://github.com/qingjian0/AGI-Foundatio/pull/7) 草稿 research/model-scale-ladder-0.1b-1b | main | [2400890a0](https://github.com/qingjian0/AGI-Foundatio/commit/2400890a01ce4ced17c65e6c62e760f88838c54c) | 3 | [failure 48056679821](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48056679821) |
| [#6](https://github.com/qingjian0/AGI-Foundatio/pull/6) docs/chat-context-2026-12-08 | main | [a6db9a385](https://github.com/qingjian0/AGI-Foundatio/commit/a6db9a385c44f95a74038b7ca5ddedafc1788181) | 1 | [failure 48030312098](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48030312098) |
| [#5](https://github.com/qingjian0/AGI-Foundatio/pull/5) research/unified-agi-program-map | main | [fcfa3ceaf](https://github.com/qingjian0/AGI-Foundatio/commit/fcfa3ceaf718c9f858b14564de74cdb1b364ee68) | 2 | [failure 48026719938](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48026719938) |
| [#4](https://github.com/qingjian0/AGI-Foundatio/pull/4) research/uagi-active-identifiability | main | [e84f9a06d](https://github.com/qingjian0/AGI-Foundatio/commit/e84f9a06d8501c8aaf294654420847059fdec903) | 12 | [success 48067791729](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48067791729) |
| [#3](https://github.com/qingjian0/AGI-Foundatio/pull/3) research/task-experiments-v0 | main | [47a1b0011](https://github.com/qingjian0/AGI-Foundatio/commit/47a1b0011ec577949c6ef4c9ccceb5ab30282683) | 22 | [success 48336398634](https://github.com/qingjian0/AGI-Foundatio/actions/runs/48336398634) |

另有这些分支未作为上述 40 个 PR 的 head 出现。

- `docs/v1-registry-and-version-contract`
- `main`
- `research/agi-10m-1000-architecture-v1`
- `research/cognitive-benchmark-v0`
- `research/corpus-token-budget-planner-v1`
- `research/uagi-003-sensor-calibration`
- `research/uagi-006-sequential-exploration`
- `research/uagi-020-objective-redesign`
- `research/uagi-020-overfit-generalization-gate`
- `research/uagi-022-scaled-recurrent-prototype`
- `research/uagi-028-modular-causal-world-model`

## 路径重叠

共 77 条路径由多个 PR 改动，56 条在各 HEAD 上存在不同版本或删除。路径不同版本也包含正常的父子迭代，仅 #38 在本轮 GitHub 合并状态检查中明确存在冲突。

| 文件 | PR | HEAD 版本数 |
|---|---|---:|
| `corpus/README.md` | #47、#33、#30 | 3 |
| `scripts/diagnose_training_path.py` | #47、#43、#33、#31、#30、#29、#17、#16、#15、#12、#11、#9、#4、#3 | 3 |
| `tests/test_corpus_pipeline.py` | #47、#33、#30 | 3 |
| `src/agi_ai/architecture_modules.py` | #46、#33 | 2 |
| `scripts/run_explicit_kv_memory_v5_2.py` | #41、#40 | 2 |
| `scripts/run_explicit_kv_overwrite_v5_1.py` | #38、#30 | 2 |
| `src/agi_ai/explicit_kv_memory.py` | #38、#30 | 2 |
| `src/agi_ai/explicit_kv_overwrite_v5_1_retrieval.py` | #38、#30 | 2 |
| `.github/workflows/fact-segmented-retrieval-b4.yml` | #36、#35 | 2 |
| `docs/research/FACT-SEGMENTED-RETRIEVAL-V1.md` | #36、#35 | 2 |
| `scripts/audit_architecture_instantiation.py` | #34、#33 | 2 |
| `scripts/generate_architecture_candidates.py` | #34、#33、#30 | 3 |
| `scripts/run_g1_candidate.py` | #34、#33 | 2 |
| `src/agi_ai/benchmark.py` | #34、#33、#15、#14、#9、#3 | 5 |
| `tests/test_benchmark.py` | #34、#33、#30、#15、#14、#9、#3 | 5 |
| `.github/workflows/ci.yml` | #33、#30、#25、#24、#23、#19、#17、#15、#14、#13、#9、#3 | 12 |
| `.github/workflows/task-experiments.yml` | #33、#30、#3 | 3 |
| `README.md` | #33、#30、#9、#7、#5 | 5 |
| `configs/agi100m_base.yaml` | #33、#30 | 2 |
| `corpus/source-metadata.example.json` | #33、#30 | 1 |
| `docs/cognitive-benchmark-v0.md` | #33、#30、#9 | 3 |
| `docs/foundation-candidate-a.md` | #33、#30 | 2 |
| `docs/foundation-candidate-b.md` | #33、#30 | 2 |
| `docs/research/AGI-100M-CORPUS-AUDIT.md` | #33、#30 | 1 |
| `docs/research/AGI-100M-DATA-SOURCE-SHORTLIST.md` | #33、#30 | 2 |
| `docs/research/AGI-100M-DATASET-SOURCE-REVIEW.md` | #33、#30 | 2 |
| `docs/research/AGI-100M-FROM-SCRATCH-SPEC.md` | #33、#30 | 2 |
| `docs/research/AGI-FOUNDATION-EXPERIMENT-LOG.md` | #33、#30 | 2 |
| `pyproject.toml` | #33、#30 | 2 |
| `scripts/audit_architecture_candidates.py` | #33、#30 | 2 |
| `scripts/audit_corpus.py` | #33、#30 | 2 |
| `scripts/audit_lm100m.py` | #33、#30 | 1 |
| `scripts/check_benchmark_contamination.py` | #33、#30 | 2 |
| `scripts/compare_tokenizers.py` | #33、#30 | 1 |
| `scripts/encode_corpus.py` | #33、#30 | 2 |
| `scripts/evaluate_corpus_labels.py` | #33、#30 | 2 |
| `scripts/evaluate_symbolic_oracle.py` | #33、#30 | 1 |
| `scripts/filter_split_corpus.py` | #33、#30 | 2 |
| `scripts/pretrain_lm100m.py` | #33、#30 | 2 |
| `scripts/run_memorization_curve.py` | #33、#30 | 1 |
| `scripts/run_retrieval_curriculum.py` | #33、#30 | 1 |
| `scripts/run_task_experiments.py` | #33、#30、#3 | 2 |
| `scripts/train_task_model.py` | #33、#30、#9、#3 | 4 |
| `scripts/train_tokenizer.py` | #33、#30 | 2 |
| `scripts/validate_corpus_release.py` | #33、#30 | 1 |
| `scripts/validate_source_registry.py` | #33、#30 | 1 |
| `src/agi_ai/control_models.py` | #33、#30 | 2 |
| `src/agi_ai/corpus_io.py` | #33、#30 | 2 |
| `src/agi_ai/foundation_memory.py` | #33、#30、#3 | 3 |
| `src/agi_ai/lm100m/__init__.py` | #33、#30 | 1 |
| `src/agi_ai/lm100m/model.py` | #33、#30 | 1 |
| `src/agi_ai/retrieval_curriculum.py` | #33、#30 | 1 |
| `src/agi_ai/symbolic_oracle.py` | #33、#30 | 2 |
| `tests/test_benchmark_contamination.py` | #33、#30 | 2 |
| `tests/test_compare_tokenizers.py` | #33、#30 | 1 |
| `tests/test_control_models.py` | #33、#30 | 2 |
| `tests/test_corpus_audit.py` | #33、#30 | 2 |
| `tests/test_corpus_io.py` | #33、#30 | 2 |
| `tests/test_evaluate_corpus_labels.py` | #33、#30 | 2 |
| `tests/test_foundation_memory.py` | #33、#30 | 2 |
| `tests/test_lm100m.py` | #33、#30 | 1 |
| `tests/test_memorization_curve.py` | #33、#30 | 1 |
| `tests/test_retrieval_curriculum.py` | #33、#30 | 1 |
| `tests/test_source_registry.py` | #33、#30 | 2 |
| `tests/test_symbolic_oracle.py` | #33、#30 | 1 |
| `tests/test_task_experiments.py` | #33、#30 | 1 |
| `tests/test_task_training.py` | #33、#30、#3 | 3 |
| `tests/test_validate_corpus_release.py` | #33、#30 | 1 |
| `scripts/audit_uagi025_candidate_parity.py` | #31、#15 | 2 |
| `tests/test_audit_uagi025_candidate_parity.py` | #31、#15 | 2 |
| `src/agi_ai/__init__.py` | #30、#3 | 2 |
| `src/agi_ai/belief_state.py` | #24、#23 | 2 |
| `tests/test_belief_state.py` | #24、#23 | 2 |
| `scripts/materialize_cognitive_dataset.py` | #15、#14 | 1 |
| `tests/test_materialize_cognitive_dataset.py` | #15、#14 | 1 |
| `src/agi_ai/scaled_foundation.py` | #13、#11 | 2 |
| `docs/task-training-harness.md` | #9、#3 | 2 |

## main 文件清单

- [.github/workflows/ci.yml](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/.github/workflows/ci.yml)
- [.github/workflows/mixture-acquisition-parallel.yml](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/.github/workflows/mixture-acquisition-parallel.yml)
- [.github/workflows/task-experiments.yml](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/.github/workflows/task-experiments.yml)
- [README.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/README.md)
- [corpus/README.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/corpus/README.md)
- [docs/cognitive-benchmark-v0.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/docs/cognitive-benchmark-v0.md)
- [docs/foundation-129600.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/docs/foundation-129600.md)
- [docs/foundation-candidate-a.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/docs/foundation-candidate-a.md)
- [docs/foundation-candidate-b.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/docs/foundation-candidate-b.md)
- [docs/research/CONTEXT-TRANSFER-2026-12-08.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/docs/research/CONTEXT-TRANSFER-2026-12-08.md)
- [docs/task-training-harness.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/docs/task-training-harness.md)
- [docs/training-harness.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/docs/training-harness.md)
- [experiments/foundation_candidate_a.json](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/experiments/foundation_candidate_a.json)
- [parameters/v1.0-basic-129600/registry.json](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/parameters/v1.0-basic-129600/registry.json)
- [pyproject.toml](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/pyproject.toml)
- [scripts/diagnose_training_path.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/scripts/diagnose_training_path.py)
- [scripts/run_task_experiments.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/scripts/run_task_experiments.py)
- [scripts/train_byte_lm.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/scripts/train_byte_lm.py)
- [scripts/train_task_model.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/scripts/train_task_model.py)
- [src/agi_ai/__init__.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/src/agi_ai/__init__.py)
- [src/agi_ai/benchmark.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/src/agi_ai/benchmark.py)
- [src/agi_ai/foundation.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/src/agi_ai/foundation.py)
- [src/agi_ai/foundation_memory.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/src/agi_ai/foundation_memory.py)
- [tests/test_benchmark.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/tests/test_benchmark.py)
- [tests/test_foundation_memory.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/tests/test_foundation_memory.py)
- [tests/test_foundation_model.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/tests/test_foundation_model.py)
- [tests/test_parameter_registry.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/tests/test_parameter_registry.py)
- [tests/test_task_experiments.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/tests/test_task_experiments.py)
- [tests/test_task_training.py](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/tests/test_task_training.py)
- [versions/README.md](https://github.com/qingjian0/AGI-Foundatio/blob/b55d16d4f8f45c53ba0d953b8d9af8ce1cd1a727/versions/README.md)
