# CLEAR

CLEAR 用一次随机抽查决定哪些答案可以自动发布、哪些转交人工，以及哪些题还需要调用末级模型。仓库包含已复核的模型回答、逐轮记录和论文表格。**所有正式实验都从 [run.py](run.py) 运行，使用 CPU，不需要 API 密钥。**

[总体与分任务结果](results/paper/summary.csv) · [逐设置结果](results/paper/by_setting.csv) · [复核回答索引](artifacts/reviewed/index.csv)

## 快速复算

以下命令在本仓库根目录执行，即能看到 `run.py` 的目录。本地项目从 `clear/` 进入时先执行 `cd code`。已在 Python 3.11 下验证，[requirements.txt](requirements.txt) 固定了复算用的三个依赖版本。

新环境先安装依赖。已有 `.venv` 时可直接使用环境中的 Python。

```bash
python -m pip install -r requirements.txt
```

| 想做什么 | 命令 | 读写范围 |
| --- | --- | --- |
| 从已保存的逐轮数据重新出表 | `python run.py summarize` | 读取 `results/paper/draws/`，更新 6 张 CSV |
| 快速检查运行环境 | `python run.py smoke` | 81 个任务各跑前 2 轮，退出时清理临时结果 |
| 从复核回答完整复算 | `python run.py replay --workers 6` | 每组 500 轮，更新逐轮数据和 6 张 CSV |
| 从原始调用恢复复核回答 | `python run.py rebuild` | 读取 `artifacts/qa/` 和 `artifacts/grading/`，更新 `artifacts/reviewed/`，不重复请求模型 |

**更新论文实验 MD** 时，在 `summarize` 或 `replay` 后加 `--md`。项目中的 `paper/` 和 `code/` 并列，Windows 下可直接运行以下命令。

```powershell
.\.venv\Scripts\python.exe -X utf8 run.py summarize --md ../paper/EXPERIMENT_RESULTS.md
```

独立克隆代码仓库时，可用 `--md EXPERIMENT_RESULTS.md` 写入当前目录。`--md` 会覆盖指定的 Markdown 文件。变更复核规则后依次运行 `rebuild` 和 `replay`，只改变汇总或文字时运行 `summarize`。

## 重建论文图表

在 `code/` 下运行 `python run.py replay --workers 9` 后执行以下命令。RouteLLM-BERT 复用 `results/baseline_rows/03/scores.csv`，1D-Vote 从原始采样记录提取获选答案的计算过程。计时使用 Windows 峰值工作集，绘图使用 matplotlib。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/diagnostics.py
.\.venv\Scripts\python.exe -B -X utf8 scripts/diagnostics.py time
.\.venv\Scripts\python.exe -B -X utf8 ../paper/scripts/render_replay.py
.\.venv\Scripts\python.exe -B -X utf8 ../paper/scripts/appendix_replay.py
.\.venv\Scripts\python.exe -B -X utf8 ../paper/scripts/plot_replay.py
```

CSV 的 `Rev` 对应 RS，`Tok` 对应 TS。`Task masks only` 对应旧版基础 CLEAR。`src/controls.py` 实现新增的四个适配对照和主表使用的 RouteLLM-BERT、二项检验。旧目录 `results/clear_main/` 仅用于逐轮复核。

主表和单行复跑都使用 `src/replay.py` 的评分及抽查规则。`python scripts/replay_main.py --summarize-only` 从已完成的回放导出 `results/paper/rows/01` 至 `09`，去掉 `--summarize-only` 可重跑主表。`python scripts/run_baseline_row.py 08` 单跑 Conformal Abstention。替换行编号为 `01` 1D-Vote、`02` Sampling Repetition、`07` Global-CRC、`08` Conformal Abstention。旧 `results/baseline_rows/` 下的表格不参与汇总，仅使用其中的 `03/scores.csv` 作为路由分数。无放行时 Acc 和 F1 在 CSV 记 `NA`，论文记 `--`，RS 和 TS 仍按实际记录计算。

## 结果怎么看

| 方法 | 发布准确率 | F1 | 人工复核节省 | 末级 token 节省 | 美元 / 千题 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CLEAR | 89.25% | 89.51% | 64.41% | 36.95% | 19.234 |
| CLEAR-Balance | 90.59% | 90.82% | 67.89% | 36.42% | 18.840 |
| CLEAR-Pro | 89.77% | 89.80% | 60.81% | 60.24% | 11.920 |

上表取自 `summary.csv` 的 `Overall` 行。准确率和 F1 仅统计已发布答案。Rev. 以整批题为分母，Tok. 以每题都调用末级模型的主答 token 为分母。美元费用包含末级主答和 5 次辅助采样，按[冻结单价](artifacts/grading/prices.json)计算。未发布任何答案时，质量记 `NA`。

| 论文位置 | 文件 | 内容 |
| --- | --- | --- |
| RQ1 表 2、图 3 | [summary.csv](results/paper/summary.csv) 和 [by_setting.csv](results/paper/by_setting.csv) | 质量、节省、费用、三项剩余风险和单轮超标率 |
| RQ2 图 4 | [paired.csv](results/paper/paired.csv) | 完整方法减去对照的百分点差和配对 95% 区间 |
| RQ3 图 5 | [pruning.csv](results/paper/pruning.csv) 和 [tradeoff.csv](results/paper/tradeoff.csv) | 剪枝动作核对、调用数、τ 与队列实际保留率 |
| RQ4 图 6 | [sweep.csv](results/paper/sweep.csv) 和 [sensitivity.csv](results/paper/sensitivity.csv) | 抽查规模、风险目标、邻居数、长度偏好和金融判分 |

E、A、B 的分母为全部未抽查题，人工处理计零损失。目标分别为 10%、3%、3%。`Any` 统计至少一项超标的轮次占比。HotpotQA 有两组 500 轮的 B 均值略高于目标，分别为 S2 的 CLEAR-Pro 3.006% 和 P1 的 CLEAR-Balance 3.014%。

## 实验设置和复核数据

五个任务共 4,169 题。FinQA、FinanceBench、HotpotQA、SST-2、AG News 的抽查量依次为 114、38、100、87、100。每个组合重置种子 2027，生成 500 个排列，所有方法复用同一抽查。排序破同分用种子 2026。配对区间按轮次联合重采样 2,000 次，种子 2027999。

| 设置 | 模型和提示 |
| --- | --- |
| P0 | Qwen3.5-4B → Qwen3.5-27B → gpt-6.1-terra（xhigh），原提示 |
| S1 | P0 的末级换为 DeepSeek-V4.1-Flash |
| S2 | P0 去掉中间级 |
| P1 | 与 P0 相同的模型，改写提示 |
| P2 | 与 P0 相同的模型，增加两个训练示例，缺 FinanceBench |

24 个任务与设置组合共享 [47 份复核缓存](artifacts/reviewed/)。文件名为 `{提示}__{任务}__{角色}.jsonl`。`qwen`、`qwen27`、`terra`、`swap` 分别指 4B、27B、Terra 和 DeepSeek。41,240 个主答位置中，32,128 个判对，4 个缺失位置按错误、零置信度和零记录 token 保留。

- `pred` 和 `samples` 分别是解析后的主答和五个辅助回答。`votes` 为同意主答的票数，`margin` 为前两名辅助票的份额差。
- `reference`、`correct`、`E/A/B` 保存复核参考、正确标记和三项损失。`mask_A/mask_B` 来自输入，`missing` 标注缺失。主答用量为 `tok_in`、`tok_out`，采样合计为 `sampling_in`、`sampling_out`。
- [原始调用](artifacts/qa/) 按 `(id, part)` 取末次响应。主答和辅助回答共用[解析器](src/answer_parser.py)。[复核规则](artifacts/grading/) 源于查看 P0 回答后的核对，统一用于五种设置。HotpotQA 别名仅用于判分。`original`、`numeric`、`extended` 只用于金融判分敏感性分析。
- `artifacts/qa/inputs.tar.gz` 保存题目和参考答案。`P0.tar.gz`、`P1.tar.gz`、`P2.tar.gz` 保存原始调用分片和失败记录。`judges.tar.gz` 保存 950 对回答的独立双评与仲裁记录。`rebuild` 使用冻结的逐题规则，无需重新调用评审模型。

## 代码结构

| 文件 | 职责 |
| --- | --- |
| [src/answers.py](src/answers.py) | 重建复核缓存，按任务和设置装配回答、票差和费用 |
| [src/core.py](src/core.py) | CLEAR 的阈值网格、窗口、预算、恢复扫描和按需调用 |
| [src/local.py](src/local.py) | Local-first 的 L0、M1、L1、Mr 四道门。Balance 仅改变 L0 的准入要求 |
| [src/scheduler.py](src/scheduler.py) | Pro 在 Local-first 队列上按预测收益与成本之比排序，默认 τ 为 0.90 |
| [src/baselines.py](src/baselines.py) | 论文的 12 个基线 |
| [src/replay.py](src/replay.py) | 生成配对抽查，执行主实验、消融、对照和敏感性分析 |
| [src/report.py](src/report.py) | 计算加权结果和配对区间，输出 CSV 和 Markdown |

`tools/` 提供缓存读写、提示词和模型调用。`scripts/` 与 `hpc/` 用于准备题集、采集原始回答和标注，不参与离线复算。重新采集会用到额外的 `datasets`、`rank-bm25`、`openai` 或 `vllm`，具体取决于任务和后端。

## 对照和统计口径

表中名称对应仓库的单次抽查对照。部分对照改用了共同的回答和分数，比较范围限于下列实现。

| 表内名称 | [baselines.py](src/baselines.py) 中的规则 |
| --- | --- |
| Small model only / Final model only | 在所有未抽查题发布首级或末级答案。S2 的末级为第 2 路。Small 不调用末级。 |
| Confidence cascade | FrugalGPT 对照，在 16 × 16 个首尾阈值中按抽查错误约束选择覆盖最多的策略。 |
| Self-verification | AutoMix 对照，14 × 14 阈值，允许首尾一致，通过三项抽查约束后按覆盖选择。 |
| Learned routing | RouteLLM 对照，用抽查题拟合首尾正确率的两个逻辑回归，依次采用概率至少 0.9 的答案。 |
| Cost-aware routing | Empirical grid，在按估计代价排序的完整阈值网格中，选满足三项经验风险上限的首个策略。 |
| Worst-case loss | Envelope CRC，逐题取策略后缀最大损失，再按抽查合计加一检查预算。 |
| Learn then Test / Pareto test | Exact LTT 按轨道定序检验。Pareto Split 使用前半抽查排序，后半抽查检验。 |
| Grid penalty | Aldirawi-Grid，有限网格惩罚为 `sqrt(log(3K)/(2n))`。 |
| Equal risk split / Budget-transfer cascade | CompCRC 对照首尾各分配一半额度。Budget-transfer cascade 首级上限为总整数额度的一半，末级可使用首级未花完的额度。 |

每个任务与设置重新使用种子 2027 的 500 个随机排列，抽查量为默认值时取前 n 题，改变抽查量时复用排列。联合重采样轮次索引 2,000 次，种子 2027999。P2 缺 FinanceBench，每个设置先在其可用任务中等权平均。无发布的质量值记 `NA`，`quality_cells` 给出参与质量平均的组合数。风险、节省和费用始终使用所有可用组合。

`draws/` 下的 NPZ 按实验、设置、任务命名。`main` 和 `controls` 中各方法列顺序为 `Rev Tok USD releases errors E A B Any queue_hits queue_calls F1_sum`。`classes__` 存各类别的预测数、真值数、正确数，分类 F1 由这些合并计数计算。`pruning` 的前三列为逐题比较数、动作变化数、跳过调用数。`grading` 和 `sensitivity` 各列为 `Rev Tok Any`。`tradeoff.csv` 的实际保留率按队列发布总数计算。

消融中的 Exact answer match 比较解析后的字符串，保留金融计算状态。Fixed question order 各门共用种子 2026 的固定次序。No budget reservation 放开首轮上限。Fixed stopping point 按固定预测累计量停止。Random 和 Cheapest 使用与 Pro 相同的未抽查调用数。抽查量和邻居数的倍数向下取整。长度偏好系数取 0、1、2，τ 取 0.50、0.60、0.70、0.80、0.90、0.95、1.00。
