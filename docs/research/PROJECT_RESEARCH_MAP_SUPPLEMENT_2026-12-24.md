# 仓库全量导航补遗（2026-12-24）

> 历史整理稿。请先读[统一总览](../PROJECT_OVERVIEW_ZH.md)。主线评估器已支持 ANC-Omega，旧版云端入口的限制仅适用于其固定版本。日志审计的 false 可能源于缺少记录，不能单独据此判定记忆或指针能力退化。

本补遗接续 `PROJECT_RESEARCH_MAP_2026-12-24.md`，专门记录前一版遗漏的目录清单、最新 ANC 接受门状态以及需要继续逐项审计的 workflow/script 集合。依据当前 main 可读取的 tree 与文件；结果文件中的 SHA/run 是原报告引用值，不等于此文执行了对应 workflow。

## 1. 源码文件职责图

| 文件 | 职责/边界 |
|---|---|
| `foundation.py` | 129,600 参数低秩循环 Candidate A |
| `foundation_memory.py` | 129,600 参数循环 + FIFO associative state Candidate B |
| `benchmark.py` | V0 合成任务生成器，不是模型结果 |
| `scale10m.py` | 10M recurrent 与 episodic-memory 参考原型 |
| `transformer_family.py` | 100M/家族 Transformer 参考实现 |
| `ssm_family.py` | 对角状态空间参考实现 |
| `rwkv_family.py` | RWKV-inspired 参考实现 |
| `linear_attention_family.py` | 线性注意力参考实现 |
| `anc_omega.py` | ANC-Omega 配置、参数核算、状态和精确 grouped-tanh 递推；serial Torch 是参考路径 |
| `anc_error_bounds.py` | ANC 数值/误差界工具；不能自动推出硬件或任务质量保证 |
| `anc_evidence_bank.py` | 原始 bytes + ANC-derived semantic/dynamic address 的证据 archive；查询分支检索后回放 raw evidence |
| `anc_evidence_ivf.py` | spherical IVF、INT4 packed key、bounded block scan、packed-code exactness certificate |
| `anc_persistent_traversal.py` | per-stream cursor、邻簇搜索和 drift/confidence re-anchor |
| `ama_bench.py` | AMA-Bench 结构化轨迹解析/任务和证据引用适配，不是答题模型 |
| `jot_resident_ivf.py` | resident IVF 索引实验；需结合对应 JOT 脚本/报告理解 |

## 2. 结构化配置/产物清单

### Architecture search

- `experiments/architecture-search/agi-10m-1000-registry-v1.json`：旧注册表版本。
- `agi-10m-1000-family-native-registry-v2.json`：更新后的 1000 项 registry。
- `agi-10m-family-factor-schema-v1.json`、`agi-10m-family-contracts-v1.json`：factor 和 family 合同。
- `agi-10m-family-native-search-space-v2.json`：native search-space 描述。
- `agi-100m-matched-family-reference-v1.json`：匹配家族参考信息。
- `agi-100m-linear-attention-reference-v1.json`、`agi-100m-anc-omega-reference-v1.json`：锁定的候选 manifest。
- `agi-100m-four-family-full-context-optimizer-results-2026-12-19.json`：一次 CPU full-context AdamW profile 结果。
- `experiments/foundation_candidate_a.json`：Foundation A 早期实验配置。

Registry 中 1,000 specs/25 families 不等于 1,000 compilable/instantiated/trained architectures。`reports/agi-10m-stage1-coverage-v1.json` 和 `agi-10m-family-readiness-v1.json` 分别记录规格覆盖与 readiness，readiness 文件对若干字段仍明确是 0 编译/0 实例/0 runtime validated。

### Reports

`reports/` 当前含 10M factor applicability/grid/readiness/coverage，100M runtime comparison，ANC matched adjoint performance、128 parity、Newton throughput、stage acceptance，以及 JOT resident IVF 等。读取每个报告必须带着其中的 `scope`、SHA、run ID 和 `evidence` 字段；报告名里的 benchmark/perf 不自动等于 AGI capability。

### Corpus

- `corpus/mixture-v1.json`：2B UTF-8 byte 配额计划，状态 `proposed_not_collected`。
- `source-registry-v1.json`：来源与 revision/schema 元数据。
- `source-review-decisions-v1.json`：逐来源 review decision/证据字段。
- `approvals-v1.json`：当前 `approved_sources: []`。
- `corpus/README.md`：数据流程入口。

README 与 research report 提到 active source 数 14、approved 0；获取计划不等于已下载 shard，更不等于 release-ready corpus。

## 3. 最新 ANC 接受门状态：有明确未晋级结论

`reports/anc-stage-acceptance.json` 是前面遗漏的关键汇总。它标注 scope 为 CPU synthetic log evidence，不是 GPU 或自然语言模型认证。当前 ANC-CIM 候选决策是 **do not promote**：

- 配对 retrieval pilot 三个 seed 中 CIM 与 control 均为 0/8 exact-match hit；
- 三个 seed 的 synthetic byte-LM loss 均更差；
- 最新 paired byte-LM audit 中 `memory_12x256=false`、`pointer_chains_12x256=false`，且 `cpu_synthetic_counts_pass=false`；
- 虽然 workflow conclusion 字段为 success（流程运行成功），stage acceptance 仍为 incomplete；
- GPU execution pending，final-logit numeric evidence pending，真实 release/pretraining pending。

这说明“workflow green”与“candidate accepted/promoted”是不同状态。历史 memory run 有更多 CPU synthetic checks 为 true，但同一文件仍判 acceptance incomplete；不能只挑通过项宣传。

## 4. 177 个 workflow 的分组导航

Workflow 文件大致按文件名分成如下族群。精确触发器/权限/concurrency/inputs 仍应以 YAML 本体核验：

1. **持续 CI/基础门**：`ci.yml`、`agi-10m-architecture.yml`、Foundation 相关 validation。
2. **100M 家族与训练入口**：`agi-100m-family-*`、`agi100m-resumable-training.yml`、source review dashboard、mixture acquisition。
3. **ANC 核心正确性/训练/评测**：`anc-100m-*`、`anc-omega-*`、`anc-tree-*`、`anc-gradient-parity.yml`、`anc-newton-forward-throughput.yml`、`anc-byte-lr-*`。
4. **证据检索/记忆**：`anc-evidence-*`、`anc-certified-scan.yml`、`anc-memory.yml`、`anc-persistent-traversal.yml`、`anc-trained-evidence-address.yml`、`anc-ama-bench-evaluation.yml`。
5. **JOT resident memory/index 实验**：`jot-*`，覆盖 accept/address/banks/churn/compressed/growth/IVF/joint-gate/online/overwrite/refine/region/split/step/stream。
6. **Native mechanism probes/tournaments**：约百个 `native-*` workflow，包含 adaptive depth/noise、binding、memory、retrieval、routing、state、streaming、optimizer、uncertainty、long-length 等命名实验。
7. **合成任务训练**：`task-experiments.yml`。

按名称分组只是导航，不视作 workflow 真实状态审计。下一阶段逐 workflow 需要提取 `on:`、`workflow_dispatch` inputs、调用脚本、runs-on、artifact upload、schedule，以及报告中是否有真实结果/候选晋级。

## 5. 222 个 scripts 如何整理，避免错误理解

脚本按功能词头可分为：

- `train_*`：模型/字节语言模型/任务模型训练；检查输入 corpus gate 与默认 token budget。
- `compile_*` / `generate_*` / `audit_*`：候选规格转实现、注册表适用性和预算合同，不代表训练。
- `evaluate_*` / `benchmark_*` / `bench_*`：离线指标、检索、性能或 parity；要逐个确定“oracle/target/packed exact”含义。
- `anc_*`：ANC recurrence、tree VJP、Newton、memory/evidence/replay/scan。
- `jot_*`：resident IVF/memory 子线。
- `native_*`：高频单假设机制 probe，通常是候选筛选而非整机模型。
- `prepare_*` / `export_*` / `enrich_*` / `validate_*` / `corpus_*` / `domain_*`：语料 staging、来源元数据、分类和 release 审计。
- `profile_*` / `study_*` / `diagnose_*` / `smoke_test_*` / `verify_*`：工程测量、边界研究和协议检查。

建议创建 script→workflow→artifact/report→decision 的四列索引；不按 222 项逐行重复脚本文档，而是从 workflow 调用和研究报告构成证据图。

## 6. notebook 和版本对象

`notebooks/agi100m_phone_cloud_training.ipynb` 是固定 commit 的 Kaggle/云端训练说明入口。文档写明当前来源未批准、没有正式 release；FP16/云 GPU 尚未实测；静态 notebook 编译检查不算实际 notebook 运行。跨会话 checkpoint 需要用户显式保存并重新挂载。

`parameters/v1.0-basic-129600/registry.json` 与 `versions/README.md` 定义 Foundation 的模型参数 registry 和四级 promotion contract。候选 A/B 参数数不能相加，配置/训练数据/optimizer states 不能混算为模型参数。版本升级须靠匹配实验与能力证据，不能因规模扩大自动晋级。

## 7. “完整”仍需继续推进的清点任务

本补遗扩大了地图，但还不能声称完成逐文件审计。为真正完成仓库级理解，仍需：

- workflow YAML 批量读取并按触发类型/调用脚本/artifact 归组；
- 将所有 `docs/research/*RESULT*`、`reports/*.json`、`experiments/*results*` 做日期、HEAD、scope、指标和 promotion 决策矩阵；
- 对 `anc_omega.py` 按 forward/state/checkpoint/memory/parameter formula 拆出数学注释；
- 对 ANC evidence path 建立写入→地址→索引→查询→回放→回答的调用图，并核对分支/主线版本；
- 对 14-source mixture 做 source-by-source allocation/approval/license risk 状态表；
- 核对最新 main commit 与 reports 引用的 main_sha/research_sha 关系，避免把旧分支证据当当前 main 结果；
- 把 README 更新候选和“可晋级证据”整理成单独决策记录，避免旧 Foundation status 淹没当前实际主线。

本文补遗是 2026-12-24 的导航快照；各证据结果以报告里锁定的 source commit 和 artifact 为准。
