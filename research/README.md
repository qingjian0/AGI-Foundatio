# 研究路线整合

[主线外分支与逐文件清单](branch-audit.md) · 包括新增 Genesis PR #123。

## 可选的扫描实验与训练检查

本轮接入 5 个此前仅有快照的脚本。#8 的 3 个文件已与主线一致，本轮同时纳入该提交的历史。下列命令从仓库根目录执行。

|命令|检查内容|
|---|---|
|`python scripts/anc_projective_scan.py`|使用 NumPy 比较串行递推和前缀扫描，覆盖 5 个种子、5 种长度和两种精度|
|`python scripts/anc_mobius_probe.py`|共用前缀乘积，检查含负系数的 15 组 Möbius 递推|
|`python scripts/anc_projective_autograd.py`|使用 PyTorch 比较状态、矩阵梯度和初始状态梯度|
|`python scripts/native_dmo_objective.py`|检查逐词元的计算深度混合目标、概率归一化与梯度|
|`python scripts/anc_training_gate.py report.json`|核对 autograd 和 serial_adjoint 的逐步误差、计时和吞吐量。要求至少 5 步，首步预热，报告中的加速比按后续步骤耗时中位数计算|

扫描实验使用合成输入。分式变换要求分母非零。误差和耗时检查不能用于推断模型在真实语料上的能力。

## 2026-12-27 第二轮整合

本轮开始时开放的 32 个 PR 的固定提交已全部进入 main。GitHub 查询剩余开放 PR 为 0。原目标为实验分支的 PR 在核实祖先关系后关闭。未删除远程分支。旧版工作流保留快照，未全部启用。

[逐提交盘点](https://github.com/qingjian0/AGI-Foundatio/actions/runs/52073591937)覆盖 154 个不同提交头，97 个已在主线历史中，未匹配文件版本 0，无法读取的提交头 0。其余历史版本含已归档内容。文件覆盖不等于训练或评测通过。

|入口|用途|
|---|---|
|[任务训练](../scripts/train_task_model.py)|保留 ANC、A/B、A-Expanded，支持因果任务、记忆消融和 UTF-8 逐字节诊断|
|[架构搜索](../scripts/generate_architecture_candidates.py)|默认保留参数匹配清单。传入 `--output portfolio.json` 生成 100 个设计，另有 V2、B4 和 Top-30 测试|
|[Candidate C](../scripts/run_profiled_kv_overwrite_v5_1.py)|按写入类型分组的随机实验，与[原有签名切分](../scripts/run_explicit_kv_overwrite_v5_1.py)分开复现|
|[云端检查](../notebooks/byte_family_gpu.ipynb)|合成字节的单步测量。正式数据仍须审批和来源校验|

## 2026-12-27 第一轮主线合并

本轮逐个比对提交和文件，并用 Git 试合并区分无变化、会产生变化和冲突。开放 PR 从 57 个降至 32 个。其中 14 个由 GitHub 标为已合并，11 个原目标为旧分支，在确认对应提交已进入 main 后关闭。未删除远程分支。索引中的 `merged` 表示 GitHub 对原目标分支的记录，`in_main_history` 则表示固定的提交已进入 main 的历史。旧快照仍可用于复现。

|提交|主线变更|
|---|---|
|[079981d](https://github.com/qingjian0/AGI-Foundatio/commit/079981d1828933d0ae3e1ee4e606f01ff9ff2281)|恢复可识别性、持续世界、稀疏专家和稠密对照测试，合并内容已一致的提交头|
|[90ab58b](https://github.com/qingjian0/AGI-Foundatio/commit/90ab58b851c12c6899d409518ca54159e2bdf007)|共享模型工厂，稠密和稀疏核心可加入联合学习，同一步的两个损失共用可微记忆|
|[1fb9023](https://github.com/qingjian0/AGI-Foundatio/commit/1fb9023838448a8b9a7249934cd349f7a505a5ca)|修复六类认知任务数据生成，保留五类任务接口，接入信念更新和组合世界测试|
|[3dea275](https://github.com/qingjian0/AGI-Foundatio/commit/3dea2759ae6c8e0dd6b7da461e4e2ce4b8f68970)|可选计算量统计、简单规则偏好、终点吸收状态、Newton 迭代预算对照|
|[81f8bd5](https://github.com/qingjian0/AGI-Foundatio/commit/81f8bd53204c55473073b36044664ae45424dab6)|修复 ANC 本地训练的稳定记忆参数，恢复写入保留与随机采样续训检查|

[联合回归](https://github.com/qingjian0/AGI-Foundatio/actions/runs/52042854898)的 14 组实验共 42 条迁移汇总与[合并前](https://github.com/qingjian0/AGI-Foundatio/actions/runs/52041973277)一致。11 核附加检查仅使用种子 17 和每轮两步训练，不能用于判断哪种架构更优。新增归档包含 #90 的两个历史版本和旧 CI 配置，快照目录共 450 个文件版本。

## 前次盘点

#123 已合入，索引共 116 个 PR。旧表状态保留作历史记录。新增[逐提交快照目录](branch-index.json)，收录 [f7841a6 盘点](https://github.com/qingjian0/AGI-Foundatio/actions/runs/52037487042) 的 446 个不同文件版本，覆盖 60 个提交头的 932 条来源记录。合并重复段落后另存了 #73 的旧版文档，共 447 个版本。快照保留原始内容，旧工作流不自动执行。#72 的分支已不在普通抓取范围，单独核对后保留原有训练脚本、工作流和报告，将重复的学习率小结合并为一份。

```bash
python scripts/research_routes.py --snapshots tbptt --files
python scripts/research_routes.py --snapshots native_algebra_study --files
python scripts/research_routes.py 123 --files
PYTHONPATH=src python scripts/anc_tbptt_compete.py README.md --steps 3 --output carry.json
```

[分块训练对照](../scripts/anc_tbptt_compete.py) 比较跨块保留与重置状态。独立的[分词实验](../scripts/experiment_reversible_sentencepiece.py) 需安装 sentencepiece，使用 `--data` 指定含 train、validation、test 三个 JSONL 文件的目录，每行包含 text 和 split。仅在训练集拟合，支持 `--export-candidate` 导出模型与配置。主训练仍使用字节。

[覆盖脚本](../scripts/route_coverage.py) 需要完整 Git 历史，按本地 origin 引用及索引中的固定提交计算。已进入祖先的历史不逐文件比较。其余版本按内容比对，删除单列，快照不代表已经在训练时启用。

## 原始盘点

本次对照基准为 9e922ba246be45dc767be9908f75f50f222fae77。[只读盘点](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51714853244)对齐了 115 个 PR 的 head。25 个合入 main，17 个合入其他分支，57 个开放，16 个关闭未合并。状态按盘点时记录。

从仓库根目录执行 `python scripts/research_routes.py 117 --files` 或 `python scripts/research_routes.py belief --files`。不带参数列出全部。索引列的是各 head 相对 main 共同祖先的变化中，与当前主线内容不同且仍存在的文件。已合入内容查原 PR。删除操作不回放。

- UAGI 机制发现、干预、持续学习、组合世界、观测与贝叶斯信念更新见 #3–25。
- 架构搜索、稀疏专家、B4 与 Candidate C、语料混合、性能和评测见 #11–15、#29–57。
- ANC-Omega、证据库、指针、伴随与检索见 #61–100。ScalableANC、稳定记忆、自适应遗忘与状态合同见 #101–117。
- 新源码和脚本按原路径加入。若新增路径有多版，暂选包含该版本的最大 PR 编号，仅用作集成起点。原有 main 文件优先。其余版本及历史 CI、测试、配置、报告以 .snapshot 保存。pr-paths 分片每项为原路径、快照目录号（0 表示原路径）、含该版本的 PR 编号。
- 需完整原环境时从索引取对应 SHA，在独立目录用 git worktree add --detach 加载该提交。若本地缺少对象，先获取对应 refs/pull/编号/head 并核对 SHA。

## 运行或还原

- `python scripts/research_routes.py 117 --run scripts/train_anc_local.py --record run.json --args --help` 使用当前检出版本，入口限于索引中该 PR 贡献的活动脚本。记录提交、工作区状态、退出码与时间。参数及训练结果由各脚本自行保存。
- `python scripts/research_routes.py 117 --checkout ../pr117` 取固定版本的完整源树。它与当前工作区隔离，仍需按该提交安装依赖。适用于旧接口、已合并和已关闭路线。
- 19 个原先仅留快照的配置、注册表及配套文件已恢复至原路径。索引仍指向原始快照以便核对。来源审查资料不赋予训练许可。

## 四核心联合运行

[统一入口](../scripts/anc_world_loop.py) · [权重](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51716561862) · [运行与逐步记录](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51810512411)

将四个 anc-* 权重包分别解压到 weights 的子目录，运行 `PYTHONPATH=src python scripts/anc_world_loop.py weights --require-all --out grid.jsonl`。严格加载 4 族 × 3 种子，单独运行以及同种子四模型联合运行。移除 --require-all 可选部分权重。只有同种子集齐四族时才运行联合模式。Actions 依赖历史权重包，过期后需提供本地权重或重新训练。

探索优先访问次数最少的动作。平局时各模型在四个动作首字节上取 softmax，联合模式等权平均。回放模式将各核心的逐字节输出均值拼接为检索地址，首末输出差用于写入优先级。各次探索有独立证据库。贝叶斯过滤器使用已知环境规则，表格模型从实际转移学习，规划后回到起点重走。

|核心|固定顺序|直接排序|回放后排序|
|---|---:|---:|---:|
|omega|525|456|410|
|ridge|525|508|498|
|scalable|525|465|466|
|stable|525|344|427|
|ensemble|525|401|396|

每格为三种子五地图合计探索步数，均成功 15/15。共重复使用五张地图。Stable 直接排序步数最低。联合回放较联合直接少 5 步，尚无独立地图复验，且四模型需要额外推理。权重来自规则选择任务，未联合训练。

## 历史 Omega 原生回放实验

以下记录对应[旧入口](https://github.com/qingjian0/AGI-Foundatio/blob/04d5948d49ea30bf3bed84d84b2e13b7f4f47443/scripts/anc_world_loop.py)。

[入口](../scripts/anc_world_loop.py) · [运行与逐步轨迹](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51809943284)

将 anc-rule-3000 解压至 weights 后运行 `PYTHONPATH=src python scripts/anc_world_loop.py weights --out grid.jsonl`。使用 3×3 网格，固定起终点，五种单墙位置。已知动力学的贝叶斯过滤器估计位置。优先尝试访问次数最少的动作，同次数时按固定顺序、ANC 字节分数或回放一条历史转移后的 ANC 分数选择。表格模型根据实际转移规划，从起点重新走到目标才算通过。

|种子|固定顺序探索步数|ANC|ANC 加回放|
|---|---:|---:|---:|
|17|175|88|73|
|29|175|236|236|
|43|175|129|113|

三种方法均完成 15/15 次路线复走。回放比直接排序少 31/453 步。固定顺序在三个种子下重复同五张地图。权重来自首尾选择训练，未接受导航训练。排序偏好和地图方向可能影响结果，尚无通用记忆增益结论。该版入口使用 Omega 的原生快慢状态。

## 统一规则实验

`PYTHONPATH=src python scripts/anc_rule_probe.py --family stable`。可选 omega、scalable、stable、ridge。共享题目、种子和训练步骤，分别输出参数量，权重文件名分开。stable 使用 ScalableANC 的记忆通路。参数量和算力未匹配。[四配置 CPU 实验和权重](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51716561862)基于 66927aac，早于后续静态检查修订。每个配置训练 3000 步，下表为种子 17、29、43 在首尾不同题上的正确数。不同模型初始化消耗的随机数不同，批次顺序没有锁定到逐样本一致。

|配置|参数|同长度，每种子32题|长输入，每种子512题|
|---|---:|---|---|
|Omega|21504|32 / 32 / 32|512 / 502 / 312|
|Scalable|21312|16 / 20 / 16|256 / 320 / 256|
|Stable|24530|32 / 32 / 32|512 / 512 / 512|
|Ridge|24530|32 / 32 / 32|512 / 512 / 512|

遮住示例答案后四组各种子都是 16/32。两种记忆模型在此任务已触顶，无法区分优劣。实验只覆盖两种已知规则之间的选择。其他路线仍需分别验证。

旧脚本可能还需要对应分支的配置、依赖或接口。历史 PR 成绩不能代表此组合。

## PR 索引

- [#1](https://github.com/qingjian0/AGI-Foundatio/pull/1) Add deterministic cognitive benchmark scaffold · merged → main
- [#2](https://github.com/qingjian0/AGI-Foundatio/pull/2) Add V1.0 parameter registry and AGI version contracts · merged → main
- [#3](https://github.com/qingjian0/AGI-Foundatio/pull/3) Add cognitive experiments and exact-budget A-Expanded V0 · open → main
- [#4](https://github.com/qingjian0/AGI-Foundatio/pull/4) Add UAGI identifiability and active experiment research · open → main
- [#5](https://github.com/qingjian0/AGI-Foundatio/pull/5) Consolidate the general AGI research program and evidence map · open → main
- [#6](https://github.com/qingjian0/AGI-Foundatio/pull/6) docs: preserve AGI-Foundatio conversation context · open → main
- [#7](https://github.com/qingjian0/AGI-Foundatio/pull/7) Preserve 129.6K A Core and derive 129.6M A-Expanded model · open → main
- [#8](https://github.com/qingjian0/AGI-Foundatio/pull/8) Add UAGI-006 sequential exploration and counterexample primitives · closed → research/uagi-active-identifiability
- [#9](https://github.com/qingjian0/AGI-Foundatio/pull/9) Add UAGI-006–023 exploration, causal research, and capability evaluation · open → main
- [#10](https://github.com/qingjian0/AGI-Foundatio/pull/10) Add UAGI-020 small-sample fit and OOD-transfer gate · closed → research/uagi-006-mainline
- [#11](https://github.com/qingjian0/AGI-Foundatio/pull/11) UAGI-022: add exact-budget 1.296M recurrent prototype · open → main
- [#12](https://github.com/qingjian0/AGI-Foundatio/pull/12) UAGI-023: add exact-budget sparse expert recurrent prototype · open → main
- [#13](https://github.com/qingjian0/AGI-Foundatio/pull/13) UAGI-024: add matched dense-sparse systems comparison · open → research/uagi-023-sparse-expert-prototype
- [#14](https://github.com/qingjian0/AGI-Foundatio/pull/14) UAGI-025: define unified cognitive evaluation protocol · open → research/uagi-024-dense-sparse-comparison
- [#15](https://github.com/qingjian0/AGI-Foundatio/pull/15) Research: Hugging Face backbone benchmark v1 · open → main
- [#16](https://github.com/qingjian0/AGI-Foundatio/pull/16) Research: UAGI-019 continual world-model learning prototype · open → main
- [#17](https://github.com/qingjian0/AGI-Foundatio/pull/17) Research: UAGI-020 compositional continual world models · open → main
- [#18](https://github.com/qingjian0/AGI-Foundatio/pull/18) UAGI-026: executable world-model prototype · open → research/uagi-025-cognitive-evaluation
- [#19](https://github.com/qingjian0/AGI-Foundatio/pull/19) Research: UAGI-027 observation-only belief-state world model · open → research/uagi-026-world-model-prototype
- [#20](https://github.com/qingjian0/AGI-Foundatio/pull/20) UAGI-028: validate compositional mechanism reuse · open → research/uagi-020-compositional-world-model
- [#21](https://github.com/qingjian0/AGI-Foundatio/pull/21) Research: UAGI-028 modular causal world model and compositional continual learning · closed → research/uagi-027-observation-belief-state
- [#22](https://github.com/qingjian0/AGI-Foundatio/pull/22) Research: UAGI-028 modular causal world model and compositional continual learning · open → research/uagi-027-observation-belief-state
- [#23](https://github.com/qingjian0/AGI-Foundatio/pull/23) UAGI-028: Exact finite-state Bayesian belief filter · open → research/uagi-027-observation-belief-state
- [#24](https://github.com/qingjian0/AGI-Foundatio/pull/24) UAGI-028A: Observable quotient belief states · open → research/uagi-028-explicit-belief-filter
- [#25](https://github.com/qingjian0/AGI-Foundatio/pull/25) UAGI-029: joint hidden-state and dynamics-model belief · open → research/uagi-028a-observable-quotient
- [#29](https://github.com/qingjian0/AGI-Foundatio/pull/29) Lock UAGI-Ω research charter and execution gates · open → main
- [#30](https://github.com/qingjian0/AGI-Foundatio/pull/30) Research: AGI-100M from-scratch language model v1 · open → main
- [#31](https://github.com/qingjian0/AGI-Foundatio/pull/31) Add cross-model UAGI-025 dataset parity audit · open → main
- [#32](https://github.com/qingjian0/AGI-Foundatio/pull/32) feat: add bounded-concurrency GitHub batch executor · open → main
- [#33](https://github.com/qingjian0/AGI-Foundatio/pull/33) Research: 100-candidate architecture search framework · open → main
- [#34](https://github.com/qingjian0/AGI-Foundatio/pull/34) Research: add 100 additional V2 architecture candidates · open → research/architecture-search-100
- [#35](https://github.com/qingjian0/AGI-Foundatio/pull/35) research: add fact-segmented retrieval v1 contract · open → research/architecture-search-v2-100
- [#36](https://github.com/qingjian0/AGI-Foundatio/pull/36) Implement B4 fact-segmented retrieval matcher · open → research/fact-segmented-retrieval-v1
- [#37](https://github.com/qingjian0/AGI-Foundatio/pull/37) Research: run seed-matched B4 retrieval capability pilot · open → research/fact-segmented-retrieval-b4
- [#38](https://github.com/qingjian0/AGI-Foundatio/pull/38) Research: Candidate C v5.1 randomized write-schedule validation · open → research/agi-100m-from-scratch-v1
- [#39](https://github.com/qingjian0/AGI-Foundatio/pull/39) Research: record B3 route-weight sweep results · open → research/architecture-search-v2-100
- [#40](https://github.com/qingjian0/AGI-Foundatio/pull/40) Research: Candidate C v5.2 autoregressive multi-byte decoder · open → research/candidate-c-v5-1-implementation
- [#41](https://github.com/qingjian0/AGI-Foundatio/pull/41) Research: Candidate C v5.3 exposure-matched diagnostic pilot · open → research/candidate-c-v5-2-multibyte
- [#42](https://github.com/qingjian0/AGI-Foundatio/pull/42) Research: Candidate C v5.3 controlled generalization diagnostics · open → research/candidate-c-v5-3-exposure-pilot
- [#43](https://github.com/qingjian0/AGI-Foundatio/pull/43) Research: reproducible concurrency benchmark harness · open → main
- [#44](https://github.com/qingjian0/AGI-Foundatio/pull/44) Research: Candidate C v5.3 oracle retrieval/decoder decomposition · open → research/candidate-c-v5-3-generalization-diagnostics
- [#45](https://github.com/qingjian0/AGI-Foundatio/pull/45) Research: G4 retrieval stress benchmark v0.3 · open → research/architecture-search-v2-100
- [#46](https://github.com/qingjian0/AGI-Foundatio/pull/46) Research: unify Top-30 architecture registry and fusion plan · open → research/architecture-search-v2-100
- [#47](https://github.com/qingjian0/AGI-Foundatio/pull/47) Research: add exact 10M architecture prototypes and 1,000-candidate validation · merged → main
- [#48](https://github.com/qingjian0/AGI-Foundatio/pull/48) Add mobile-friendly cloud GPU smoke-training notebook · open → research/agi-100m-from-scratch-v1
- [#49](https://github.com/qingjian0/AGI-Foundatio/pull/49) Restore mixture audit sampling YAML and round-trip the 600-document review pack · open → research/agi-100m-from-scratch-v1
- [#50](https://github.com/qingjian0/AGI-Foundatio/pull/50) Measure four 100M families on CUDA and report missing corpus approvals · open → research/agi-10m-1000-architecture-v2
- [#51](https://github.com/qingjian0/AGI-Foundatio/pull/51) Document the research branch dependencies and verified 100M evidence · open → main
- [#52](https://github.com/qingjian0/AGI-Foundatio/pull/52) Add resumable checkpoints to the native 100M trainer · closed → research/agi-10m-1000-architecture-v2
- [#53](https://github.com/qingjian0/AGI-Foundatio/pull/53) Define single native model capability gates · open → research/agi-10m-1000-architecture-v2
- [#54](https://github.com/qingjian0/AGI-Foundatio/pull/54) docs: add unbounded AGI-native research plan · open → main
- [#55](https://github.com/qingjian0/AGI-Foundatio/pull/55) Add shared native model capability evaluator · open → research/single-native-model-capability-contract-v1
- [#56](https://github.com/qingjian0/AGI-Foundatio/pull/56) Add phone-first cloud entry for resumable AGI-100M training · open → feat/agi100m-evidence-bound-release-v1
- [#57](https://github.com/qingjian0/AGI-Foundatio/pull/57) Add source-by-source corpus approval review packet · open → research/agi-10m-1000-architecture-v2
- [#58](https://github.com/qingjian0/AGI-Foundatio/pull/58) Add machine-checkable AGI corpus source review evidence · closed → research/agi-10m-1000-architecture-v2
- [#59](https://github.com/qingjian0/AGI-Foundatio/pull/59) Bind corpus release and 100M training to source review evidence · closed → feat/agi100m-resumable-training-v1
- [#60](https://github.com/qingjian0/AGI-Foundatio/pull/60) Measure native Linear Attention retrieval under paired query changes · closed → feat/agi100m-resumable-training-v1
- [#61](https://github.com/qingjian0/AGI-Foundatio/pull/61) Integrate explicit multi-timescale memory into ANC-Omega core · merged → integration/anc-omega-byte-eval-v1
- [#62](https://github.com/qingjian0/AGI-Foundatio/pull/62) Prototype ANC residual-gated evidence replay memory · merged → integration/anc-omega-byte-eval-v1
- [#63](https://github.com/qingjian0/AGI-Foundatio/pull/63) Train ANC-native evidence addresses with compositional retrieval controls · merged → integration/anc-omega-byte-eval-v1
- [#64](https://github.com/qingjian0/AGI-Foundatio/pull/64) Set ANC evidence replay default to semantic-first retrieval · merged → integration/anc-omega-byte-eval-v1
- [#65](https://github.com/qingjian0/AGI-Foundatio/pull/65) Add packed ANC evidence index with certified adaptive retrieval · merged → integration/anc-omega-byte-eval-v1
- [#67](https://github.com/qingjian0/AGI-Foundatio/pull/67) Prototype persistent local traversal for ANC evidence retrieval · merged → integration/anc-omega-byte-eval-v1
- [#68](https://github.com/qingjian0/AGI-Foundatio/pull/68) Add packed and certified IVF retrieval for ANC evidence · merged → integration/anc-omega-byte-eval-v1
- [#69](https://github.com/qingjian0/AGI-Foundatio/pull/69) Add full-model ANC tree-adjoint gradient parity gate · merged → integration/anc-omega-byte-eval-v1
- [#70](https://github.com/qingjian0/AGI-Foundatio/pull/70) Verify tree/Newton gradient parity at the full ANC-100M scale · merged → main
- [#71](https://github.com/qingjian0/AGI-Foundatio/pull/71) [ANC] Implement value-indexed persistent traversal over packed IVF · closed → integration/anc-omega-byte-eval-v1
- [#72](https://github.com/qingjian0/AGI-Foundatio/pull/72) Integrate ANC external learning-rate pilot and update mainline evidence · closed → main
- [#73](https://github.com/qingjian0/AGI-Foundatio/pull/73) Add ANC external learning-rate pilot to canonical main · merged → main
- [#74](https://github.com/qingjian0/AGI-Foundatio/pull/74) [ANC] Extend full 100M Tree/Newton gradient parity to 16–128 tokens · merged → main
- [#76](https://github.com/qingjian0/AGI-Foundatio/pull/76) [ANC] Add pinned AMA-Bench held-out trajectory evaluation · merged → main
- [#77](https://github.com/qingjian0/AGI-Foundatio/pull/77) [ANC] Verify the full-size production trainer checkpoint path · merged → main
- [#78](https://github.com/qingjian0/AGI-Foundatio/pull/78) [ANC] Integrate ANC-Omega into the native capability evaluator · merged → main
- [#79](https://github.com/qingjian0/AGI-Foundatio/pull/79) [Corpus] Add a read-only AGI-100M source review dashboard · merged → main
- [#80](https://github.com/qingjian0/AGI-Foundatio/pull/80) [ANC] Benchmark grouped recurrent Newton forward throughput · merged → main
- [#81](https://github.com/qingjian0/AGI-Foundatio/pull/81) [ANC] Sweep Newton iteration budgets and count affine scans · open → main
- [#82](https://github.com/qingjian0/AGI-Foundatio/pull/82) Evaluate residual-checked overlap for ANC grouped recurrence · open → main
- [#83](https://github.com/qingjian0/AGI-Foundatio/pull/83) Add low-storage serial adjoint to ANC training · merged → main
- [#84](https://github.com/qingjian0/AGI-Foundatio/pull/84) Restore repository-wide Foundation lint · merged → main
- [#85](https://github.com/qingjian0/AGI-Foundatio/pull/85) Measure matched ANC end-to-end adjoint training · merged → main
- [#86](https://github.com/qingjian0/AGI-Foundatio/pull/86) Harden ANC training checkpoint runtime and replay state contract · merged → main
- [#87](https://github.com/qingjian0/AGI-Foundatio/pull/87) ANC: commit-bound regression evidence and fail-closed stage gate · open → main
- [#88](https://github.com/qingjian0/AGI-Foundatio/pull/88) ANC: resident packed INT4 IVF and matched million-key CPU benchmark · open → main
- [#89](https://github.com/qingjian0/AGI-Foundatio/pull/89) ANC: repair empty/streaming state contracts and CUDA test device handling · open → research/anc-torch-adjoint-contract-v1
- [#90](https://github.com/qingjian0/AGI-Foundatio/pull/90) ANC Ω-MAX: converge validated training, evidence and retrieval components · open → main
- [#91](https://github.com/qingjian0/AGI-Foundatio/pull/91) ANC unified integration: trainer, evidence, packed memory and adjoint · merged → main
- [#92](https://github.com/qingjian0/AGI-Foundatio/pull/92) CI: validate ANC state contract on unified main · merged → main
- [#93](https://github.com/qingjian0/AGI-Foundatio/pull/93) ANC: remove retrieval shortcuts and enforce serial CUDA selection · merged → main
- [#94](https://github.com/qingjian0/AGI-Foundatio/pull/94) ANC paired pilot: fitted structured pointer and binding ablation · merged → main
- [#95](https://github.com/qingjian0/AGI-Foundatio/pull/95) ANC: raw byte alignment, learned stop and batched frozen-model fusion · merged → main
- [#96](https://github.com/qingjian0/AGI-Foundatio/pull/96) Add counterfactual retrieval benchmark · merged → main
- [#97](https://github.com/qingjian0/AGI-Foundatio/pull/97) Train structured pointer on counterfactual retrieval · merged → main
- [#98](https://github.com/qingjian0/AGI-Foundatio/pull/98) ANC next-byte training and checkpoint replay smoke · merged → main
- [#99](https://github.com/qingjian0/AGI-Foundatio/pull/99) ANC local corpus training with deterministic batch replay · open → main
- [#100](https://github.com/qingjian0/AGI-Foundatio/pull/100) ANC: full slot-retention and stochastic checkpoint replay contracts · open → main
- [#101](https://github.com/qingjian0/AGI-Foundatio/pull/101) Fix transpose contraction in ANC gradient error bounds · closed → research/anc-omega-retention-replay-contract-v1
- [#102](https://github.com/qingjian0/AGI-Foundatio/pull/102) Fix transpose contraction in ANC gradient error bounds · merged → main
- [#103](https://github.com/qingjian0/AGI-Foundatio/pull/103) ANC: stable symmetric memory reference and gradient contracts · closed → research/anc-omega-retention-replay-contract-v1
- [#104](https://github.com/qingjian0/AGI-Foundatio/pull/104) ANC: eliminate redundant vocabulary projections · closed → research/anc-stable-memory-reference-v1
- [#105](https://github.com/qingjian0/AGI-Foundatio/pull/105) ANC: integrate mixed-norm adjoint certificates into unified regression · closed → research/anc-feature-readout-dedup-v1
- [#106](https://github.com/qingjian0/AGI-Foundatio/pull/106) Clarify ANC corpus evidence metrics · closed → research/anc-unified-adjoint-v1
- [#107](https://github.com/qingjian0/AGI-Foundatio/pull/107) ANC: integrate exact chunked native memory backend · closed → research/anc-unified-adjoint-v1
- [#108](https://github.com/qingjian0/AGI-Foundatio/pull/108) Certify ANC memory contraction and streaming retention · merged → research/anc-adaptive-ridge-gate-20261223
- [#109](https://github.com/qingjian0/AGI-Foundatio/pull/109) ANC: certify streaming memory state adjoint across backends · merged → research/anc-memory-stability-contract-20261223
- [#110](https://github.com/qingjian0/AGI-Foundatio/pull/110) CI: trigger ANC experiments and run RLS regression tests · merged → integration/anc-unified-20261222
- [#111](https://github.com/qingjian0/AGI-Foundatio/pull/111) ANC: add opt-in adaptive discounted-ridge memory candidate · merged → integration/anc-unified-20261222
- [#112](https://github.com/qingjian0/AGI-Foundatio/pull/112) ANC: clarify byte-budget and per-run validation metrics · merged → integration/anc-unified-20261222
- [#113](https://github.com/qingjian0/AGI-Foundatio/pull/113) ANC: add memory stability and state-adjoint contracts · merged → integration/anc-unified-20261222
- [#114](https://github.com/qingjian0/AGI-Foundatio/pull/114) CI: run AGI-100M and ANC-Omega trainer gates on integration · merged → integration/anc-unified-20261222
- [#115](https://github.com/qingjian0/AGI-Foundatio/pull/115) docs: add pinned AGI-100M source schema review · merged → integration/anc-unified-20261222
- [#116](https://github.com/qingjian0/AGI-Foundatio/pull/116) Corpus: enforce source-specific URL provenance · merged → integration/anc-unified-20261222
- [#117](https://github.com/qingjian0/AGI-Foundatio/pull/117) ANC: matched real-text retention initialization competition · open → integration/anc-unified-20261222
- [#118](https://github.com/qingjian0/AGI-Foundatio/pull/118) superseded: repository map based on prior project framing · closed → main
- [#119](https://github.com/qingjian0/AGI-Foundatio/pull/119) docs: reset project framing and add repository navigation · open → main
- [#120](https://github.com/qingjian0/AGI-Foundatio/pull/120) docs: unify AGI project overview · merged → main
