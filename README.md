# AGI-Foundatio

[仓库导航](docs/REPOSITORY-INDEX.md) · [模型规模与训练计划](docs/dual-scale-training-plan.md) · [研究路线图](docs/research/AGI-RESEARCH-MAP.md) · [证据矩阵](docs/research/UAGI-OMEGA-EVIDENCE-MATRIX.md) · [合并记录](research/README.md)

这些历史资料保留各阶段的设计和测量结果。主线继续允许替换架构、模型和评估方法。

## 项目现状与实验选择

当前主线研究一个可检验的问题：在相同示范、探索规则和计算预算下，联合训练能否让系统在新地图上用更少的动作到达目标？现有结果覆盖 3×3 单墙地图。训练用 3 个布局，迁移用另外 4 个布局。评估时权重冻结，回合内仍可收集环境信息。

|要查的内容|代码与产物|如何解读|
|---|---|---|
|默认联合训练|[训练循环](scripts/unified_learning.py) · [核心注册表](src/agi_ai/joint_cores.py) · `joint.pt`|七个核心的输出按可学习权重融合。主损失预测动作，启用 C 时额外加入权重为 0.1 的动作与结束符序列损失。|
|环境交互与记忆|每次运行的 `episodes.jsonl`|用 `phase=transfer` 筛选迁移回合，分别统计 plain、direct、replay 的验证成功数与步数。回放同时改变检索和遇阻控制，单独的记忆收益尚未确定。|
|可选核心与续训|[批量实验](scripts/joint_matrix.py) · `matrix.json`|默认、加 Mixer、加 Genesis、两者都加，各跑 3 个种子。另有种子 17 的续训和关闭信息增益两组，共 14 组。后两组不能当作新增独立种子。|
|独立能力研究|[ANC 规则选择](reports/anc-rule-probe-2026-12-25.md) · [冻结模型纠错](scripts/feedback_pilot.py)|分别评估从头训练的模型和已训练的外部模型。开发集纠错成绩单列，不计入网格迁移成绩。|
|历史成果追踪|[研究索引](research/README.md) · [分支审计](research/branch-audit.md)|查找旧实现时先确认文件是可执行源码还是历史快照，再沿训练入口核对实际调用。|

### 固定示范对照实验

在仓库根目录使用新输出目录运行[单核与联合对照](scripts/joint_controls.py)：

```bash
PYTHONPATH=src python scripts/joint_controls.py runs/controls-01
```

此实验独立于原有 14 组矩阵。先用 plain 固定动作顺序在三张训练地图上采集并复走路线。每个种子（17、29、43）初始化一次七核，再复制出七个对应单核。所有组从第一步起使用完整示范集，默认各做 60 次全批量 AdamW 更新。训练前后均用 direct 在四张迁移地图上评估，每回合最多 96 步，关闭顾问、信息增益与回放。训练前也提供同一份示范，C 可以读取记忆，因此前后差异衡量的是参数更新的贡献。

- `episodes.jsonl` 保留每个种子、配置、阶段和地图的轨迹，完整运行有 192 行。
- `summary.json` 记录训练路线、参数量、训练耗时及按种子分组的统计。verified 和 total_steps 按训练前、训练后排列，步数总计包含失败回合。
- before_vs_after 的正值表示训练后省步，trained_vs_joint 的正值表示七核比该单核省步。任一方失败时 steps_saved 为空。先比较成功数，再看配对步数。

这里对齐的是更新次数与环境步数上限。各组参数量、实际计算量和可用的记忆机制仍有差异。四张迁移地图已用于调试，结果只用于回归与归因。

### 下一轮优先验证

1. **分离训练与探索的贡献。** 先运行固定示范对照，逐种子检查失败地图和步数变化，再按实际计算预算复核表现靠前的单核。
2. **检验迁移。** 在调参前另行锁定新布局与种子，按地图配对比较。旧的四张地图继续用于回归检查。扩展地图尺寸前先调整坐标编码、动作边界和信息增益策略。
3. **分别验证记忆与纠错。** [真实文本记忆 #66](https://github.com/qingjian0/AGI-Foundatio/issues/66) 分开报告检索质量和回答质量。[纠错 #122](https://github.com/qingjian0/AGI-Foundatio/issues/122) 保留初答、自行复查和验证反馈三组。两条路线均需独立留出数据才能判断收益。

## 主线运行

在 `main` 开发。模型和机制由同一个训练入口组合，无需切换研究分支。使用 Python 3.11，安装适合设备的 PyTorch 和 NumPy，在仓库根目录执行以下命令。输出路径必须是新路径。

```bash
python scripts/research_routes.py --joint --record run.json --args --seed 17 --packed --out runs/17
```

默认一起训练四个 ANC 核心、Foundation A/B、Candidate C。共同使用可学习的融合权重、验证过的示范、表格世界模型和回放记忆。Candidate C 额外学习动作和结束符。UAGI 信息增益按历史移动排除不可能的单墙位置，在同访问次数动作中优先获取信息。规则和搜索器不参与反向传播。

用 `--add-cores mixer genesis dense sparse` 在默认组合上增加四个核心，也可用 `--cores dense sparse` 单独训练稠密与稀疏模型。两种参数都放在 `--args` 后。模型构建逻辑见[统一注册表](src/agi_ai/joint_cores.py)。KV 记忆在单次反向传播的两个损失之间共享，评估时每个回合独立重建。

[认知任务数据生成器](scripts/materialize_cognitive_dataset.py) 使用六类任务的训练、开发、测试和分布外四个分区。旧版 `build_suite` 保持五类任务和原有划分。四种认知训练适配器共用模型工厂。使用 `--profile` 可选记录矩阵运算量。在[组合世界实验](scripts/run_compositional_world_experiment.py)中，默认要求所有候选规则一致，添加 `--prefer-simple` 可比较偏向简单规则的版本。

继续训练时用新的记录和输出路径，在 --args 后追加 `--resume runs/17/joint.pt`。恢复模型、经验、优化器和随机状态，再学习一轮同样的训练地图。用 --passive 关闭信息增益，--advisor 可选本地聊天权重。

[统一运行及产物](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51812932945) · [代码](scripts/unified_learning.py) · [历史 PR 与设计来源](research/README.md)

三种子各四张地图，三组均复走成功 12/12。固定顺序共 384 步，联合决策 92 步，增加回放和遇阻控制后 93 步。种子 17 关闭信息增益的直接决策只用 21 步，开启后 27 步。该机制尚无稳定改善证据。任务仅覆盖小型单墙环境。开源顾问未参与本轮。

`python scripts/research_routes.py --inventory coverage.json` 可导出 116 个 PR 的路径、快照和缺项。路径齐全不代表每个分支都参与了训练。仓库中的历史脚本、对照和说明保留供复现。

新选项见[分支审计](research/branch-audit.md)。Genesis 独立实验可用 `python scripts/research_routes.py 123 --run scripts/genesis_pilot.py --record pilot.json --args --steps 2` 做快速检查。完整克隆中执行 `python scripts/route_coverage.py coverage.json` 可比对本地 origin 分支与固定 PR 提交，分别记录祖先、同路径一致、其他位置、快照、缺项及删除。

批量复现实验用 `python scripts/joint_matrix.py runs/matrix --workers 2`，使用空输出目录。14 组实验使用独立进程和日志，种子 17 完成后才启动续训。结果写入 `matrix.json`。内存紧张时可用 `--workers 1`。检索[历史文件版本](research/README.md)用 `python scripts/research_routes.py --snapshots tbptt --files`。

<details>
<summary>历史实验、旧命令与设计记录</summary>

## 何时停用旧经验

运行 [在线排序实验](scripts/feedback_online_order.py) 的命令为 `python scripts/feedback_online_order.py`。沿用下节数学偏移题，s=0 表示熟悉题，s=1、2、3 表示偏移题。固定复用六个旧答案，不计建库成本。每题按所选顺序一直查到命中，全部解出。表内为种子 0–99 下每条题流的平均公开查询次数，越小越好。种子只改变顺序。

|题流|原顺序|旧答案优先|看上一题|看最近四题|按公开 s 分组|
|---|---:|---:|---:|---:|---:|
|熟悉→偏移→恢复，各18题|3006|1197|1207.27|1213.97|1159.65|
|同一批54题打乱|3006|1197|1797.47|1236.20|1159.43|
|熟悉和偏移交替，共36题|2016|1134|2007.63|1134|1096.65|
|仅偏移18题|1026|1071|1028.89|1028.89|1033.65|

三种自适应策略没有历史时先用旧库。每题唯一解命中后，从它在两张候选表中的位置计算节省次数。过去收益之和为正才用旧库。分组策略只累加同一 s 的历史收益。分段场景中按 s 分组每段分别查 63、1033.65、63 次。只看上一题时，恢复段平均要查 115.38 次。

分组方案利用手选的公开参数，在看过时间窗口结果后追加。它保留了熟悉题的经验，但纯偏移流仍多花 7.65 次。样本重复且答案唯一，这些结果只支持在该题型中试用分组策略。多解任务不能从一次命中推断其他顺序的首次命中成本。未更换通用默认策略。

## 候选排序与迁移

运行 `python scripts/feedback_search_replay.py` 可复现[排序实验](scripts/feedback_search_replay.py)。脚本内置[上轮运行](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51625929025)的两组初答，核对题面顺序后重放。每次只将初答移到首位，其余候选保留原顺序。查询次数不含模型推理。

|排序|36 题全部解出时的公开查询数|每题最多查 6 次时解出|
|---|---:|---:|
|原顺序|1053|18|
|0.6B 初答优先|1053|18|
|1.7B 初答优先|975|20|
|数学先试相等数对|162|30|
|同领域其他题族的公开成功答案按频次优先|126|36|

频次策略需先建库，本次全套建库另耗 1053 次。回放按题族排除本族，每个数学模板仍共享相同的六个有效数对。此处统计复用已有库的查询量，不能作为冷启动收益。

另构造 18 道偏移反例题，要求反驳「若 x+y ≥ 2k+s，则 max(x,y−s) ≥ k+1」，k 取 2 至 7，s 取 1 至 3。唯一解为 (k,k+s)。原顺序、相等优先、旧库频次优先分别耗费 1026、1125、1071 次。该组是针对已知捷径的诊断，未让模型生成新答案。保留原搜索默认值，排序策略仅作可选实验。

## 联合训练与探索

[运行入口](scripts/unified_learning.py) · [三种子日志、轨迹与权重](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51811612863) · [历史路线与兼容入口](research/README.md)

```bash
PYTHONPATH=src python scripts/unified_learning.py --packed --seed 17 --out runs/17
```

默认从随机初始化联合训练 Omega、Scalable、Stable、Ridge、Foundation A/B 和 Candidate C v5.2 的单字节读写通路。用 `--cores omega stable a c` 等子集切换。七路字节分数由可训练混合权重合并。每张训练地图先探索、更新表格世界模型、规划并复走，只从走通的路径提取位置和动作。训练时累计使用已验证示范，Candidate C 以位置为键存储动作，同位置采用最新记录。每张地图更新 20 步。动态控制与规划本身不参与梯度更新。

三张训练地图后冻结权重和示范库。每张评估地图从空的转移表与证据库开始。贝叶斯过滤器知道环境规则，实际动作优先选择较少尝试的方向。联合分数用于打破平局。回放组额外使用 EvidenceBank、达到八条记录时的 IVF 检索和 CUSUM 遇阻暂停机制。可选 `--advisor 本地模型目录` 通过聊天模型优先排列动作，本轮未启用。

|四张留出地图的探索步数|17|29|43|合计|
|---|---:|---:|---:|---:|
|固定顺序|128|128|128|384|
|联合决策|22|17|23|62|
|联合决策加回放与遇阻控制|22|20|23|65|

三组均复走成功 12/12。只改变 3×3 网格中的单墙位置，起终点固定。固定顺序重复相同地图，不能视为独立样本。回放组同时改变多项机制，无法单独归因。缺少同初始化未训练对照和单模型消融，不能据此断言联合训练优于单个核心。检查点包含模型、混合权重与经验，未保存优化器。其他历史路线见索引。

## 均衡开发集与方案选择

[运行记录与逐题文件](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51625929025) · [题集与搜索器](scripts/feedback_balanced.py)

36 题中代码按三种程序骨架各覆盖六种比较符，用空位替换原有的固定大于号。数学沿用三类命题，每类取 k 从 2 到 7。与旧开发集存在重叠，只用于调试。两模型均使用受限贪心生成，表中列出反馈组成绩。两模型的初答和自行复查得分也分别与表中相同，改对、改错均为零。每个模型 108 次生成，耗时为各次生成调用之和，来自不同 CPU 运行器。

|模型|代码|数学|合计|生成耗时|
|---|---|---|---|---|
|Qwen3-0.6B|3/18|0/18|3/36|88.7 秒|
|Qwen3-1.7B|1/18|2/18|3/36|245.8 秒|

0.6B 在反馈组代码题总选小于号，1.7B 只选择小于或小于等于。两个模型逐题的自行复查和反馈修订输出相同。保留 0.6B 作低成本对照。暂不默认增加第二次生成。1.7B 的修订为 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`，0.6B 沿用下文版本。

**允许多次公开检查时**，优先使用有限搜索。它依次尝试合法提交，公开检查通过即停止，预算用尽则弃答。最终评分只在提交后进行。此轮 36/36，共 1,053 次公开查询，单题最多实际使用 85 次。数学诊断可直接确认反例，三种公开单元素输入足以区分六个比较符。这解释了满分，也限制了适用范围。此结果不能归给模型或与一次反馈等预算比较。

```bash
python scripts/feedback_balanced.py --budget 121 --out search.jsonl
python scripts/feedback_pilot.py --adapter feedback_balanced --constrained --model /path/to/weights --out paired.jsonl
```

工作流手动运行可选 balanced、calibration 或 original。更新工作流文件触发双模型对照，手动运行只加载指定模型。1.7B 自动运行解析当时的 main，精确复现请手动填入上面的版本号。

## 运行纠错开发集

[实验脚本](scripts/feedback_pilot.py) 包含 12 道比较符修复题和 12 道整数反例题，每类 3 个模板。Python 3.11+ 可直接运行前两条命令。前两次使用预设正误答案（fixture），只检查流程，不能用于推断模型能力。

```bash
python scripts/feedback_pilot.py --smoke --out smoke.jsonl
python scripts/feedback_pilot.py --out dev.jsonl
# 已安装 PyTorch 和支持 Qwen3 的 Transformers 且有本地权重时
python scripts/feedback_pilot.py --model /path/to/Qwen3-0.6B --smoke --out model-smoke.jsonl
```

模型模式先检查两条记录的格式、耗时和资源占用，再去掉 `--smoke` 并更换输出文件名跑全开发集。脚本不会覆盖旧记录。只加载本地权重，贪心生成，每次最多 256 个输出 token。A 为初答，B 自行复查，C 加公开反馈。逐题保存原文、反馈、修订指令和评分。代码只接受六种比较符，另查 120 组输入。数学独立检查反例。汇总中的 delta_pp 为 C 减 B 的通过率差（百分点）。开发题模板重复且较简单，正式留出评测须另建新题族。

## 调整实验配置

[GitHub Actions](https://github.com/qingjian0/AGI-Foundatio/actions/workflows/qwen-feedback-dev.yml) 手动运行时可以选择模型仓库、对应版本、解码方式和题集。替换权重时同时修改 model 和 revision，使用对应模型的提交号。默认 CPU 工作流面向支持聊天模板的 Transformers 因果语言模型。工作流文件自身更新也会触发默认组合。

本地原命令继续使用自由生成和 24 题。下面的命令对应 calibration 组合。

```bash
python scripts/feedback_pilot.py --model /path/to/Qwen3-0.6B --constrained --calibration --out constrained.jsonl
```

- `--constrained` 在每次生成时只允许比较符或 0 到 10 的整数对。三组使用相同候选空间，所有正确和错误的合法选项都保留。自由生成与受限生成分别报告，不能把两次分数的差归给反馈。
- `--calibration` 在原题之后追加四道较宽松的求和反例，单列 easy。四题共用一个模板，只用于诊断。原题数学反例均要求两个数恰好相同。
- `--adapter my_adapter` 导入受信任的 Python 模块，例如放在 scripts/my_adapter.py。只实现需要替换的函数，其余沿用默认逻辑。自定义题集和校准扩展互斥。

| 可覆盖函数 | 约定 |
|---|---|
| `local_model(path)` | 返回生成函数。接收 messages，启用约束时第二个位置参数为允许的字符串列表。返回原文、输入 token 数、输出 token 数。使用 --model 启用 |
| `tasks()` 和 `prompt(task)` | 逐条提供 (领域, 题族, 参数) 和可见题面。自定义题型须配套相应评分与反馈。预设答案模式只适用于内置题型 |
| `choices(task)` | 根据公开输出规格给出全部合法选项，不能按正确性筛选 |
| `feedback(task, answer)` | 返回公开诊断文本，仅 C 组看到 |
| `grade(task, answer)` | 三组全部作答后评分，正确返回 pass，其余返回失败类别 |

例如只替换反馈时，模块里定义 `def feedback(task, answer): return "请检查边界条件"` 即可。对照时保持其他配置固定，记录模块版本和权重版本。

## 受限输出开发记录

[运行 51625130763](https://github.com/qingjian0/AGI-Foundatio/actions/runs/51625130763) 使用 Qwen3-0.6B 的 c1899de289a04d12100db370d81485cdf75e47ca 版本，CPU 耗时 92.35 秒。与[自由生成记录](reports/qwen3-feedback-dev-2026-12-25.md)分开报告。

|开发题|初答 A|自行复查 B|反馈修订 C|
|---|---|---|---|
|代码|0/12|0/12|0/12|
|原数学|0/12|0/12|0/12|
|追加数学|1/4|1/4|1/4|

84 次输出格式均合法，逐题 A、B、C 完全相同。代码初答 8 次选 `<`、4 次选 `>`，原题目标只覆盖其余四个符号。新增题均答 `0 10`，恰好一题通过。当前数据无法区分反馈策略。上方均衡开发集已覆盖六种符号。

## 近期目标

同一模型拿到一次公开检查反馈后，能否比自行重答解决更多新题？计划保留同一份初答，分别让模型自行复查和根据反馈修订，再用模型看不到的评分规则比较结果。已有开发集记录，独立留出评测尚待开展。

| 研究方向 | 先做什么 | 如何决定后续投入 |
|---|---|---|
| 系统与任务 | 固定一份开源模型权重，独立检查代码补丁与数学反例 | 先测纠错，再单独测检索，记录额外成本和把正确答案改错的次数 |
| 原生架构 | 保留 Foundation 和 ANC-Omega，复用 10M 字节训练协议 | 同预算比较学习效率和资源，优势可复现后再评估扩大规模 |

| 要了解的问题 | 入口 |
|---|---|
| 哪些机制有证据，哪些仍需验证 | [实验结果与判断](docs/PROJECT_OVERVIEW_ZH.md#已有结果如何影响决策) |
| 状态、检索和回答怎样衔接 | [接口落地顺序](docs/AGI_UNIFIED_RESEARCH_ARCHITECTURE_ZH.md#接口落地顺序) |
| 正式训练需要哪些数据 | [语料发布流程](corpus/README.md) |
| 如何检查模型能力 | [评测协议](docs/research/ANC-NATIVE-CAPABILITY-EVALUATOR-V1.md) |

## Foundation 设计

Foundation 预算是 **129,600 个唯一可训练标量**，不是已训练权重或能力声明。候选 A 使用 360 维状态与 rank-52 更新；候选 B 使用 240 维状态、完整循环矩阵和内容寻址状态记忆。两者是替代候选，均未被证明具备通用智能。

- [参数与 promotion 合同](docs/foundation-129600.md)
- [Candidate A](docs/foundation-candidate-a.md)
- [Candidate B](docs/foundation-candidate-b.md)
- [合成认知基准 V0](docs/cognitive-benchmark-v0.md)

## 状态口径

- CI 通过表示对应 workflow 的断言通过；须分辨静态检查、fixture smoke、数值 parity、数据审计和能力评估。
- ANC Newton/tree parity 是数值正确性证据；CPU throughput 报告显示当前 recursive scan 慢于 serial，尚未晋升为生产后端。
- 10M registry 的规格数不等于实现数；100M optimizer 单步不等于训练收敛。
- 语料审批、实际 release、formal training、全尺寸 checkpoint 能力评估需分别报告。
- 每条结果都应保留代码 commit、数据/哈希、seed、硬件、指标、基线和结论范围。

## 安装与基础入口

项目要求 Python 3.11+；开发工具为 pytest、ruff、numpy，训练使用 PyTorch。根据平台安装合适的 PyTorch wheel 后：

```bash
python -m pip install -e ".[dev]"
```

Foundation byte-LM 和合成任务训练入口见 [training harness](docs/training-harness.md) 与 [task-training harness](docs/task-training-harness.md)。这些脚本不是正式 ANC-Omega 预训练入口。

## 主要工程目录

- `src/agi_ai/`：Foundation、10M/100M 家族、ANC-Omega 与证据记忆/检索实现。
- `experiments/architecture-search/`：候选 registry 与锁定 manifest。
- `scripts/`：训练、评估、编译、审计、benchmark 和 mechanism probes。
- `tests/`：实现与流程合同测试。
- `corpus/`：source registry、mixture、review 与 approval manifests。
- `reports/`、`docs/research/`：局部实验记录、结果和边界。
- `.github/workflows/`：CI 与按需实验入口。

完整阅读顺序与结果索引见 [中文项目总览](docs/PROJECT_OVERVIEW_ZH.md)。


</details>
