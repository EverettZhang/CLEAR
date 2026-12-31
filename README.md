# CLEAR 离线复算

**论文主实验统一用抽查种子 2029。** 在 `code/` 下运行 `run.py`。复算使用 CPU 和已有模型回答，无需 API 密钥。四组实验共用 [results/rq1_2029/](results/rq1_2029/) 目录。目录名沿用早期命名，包含 RQ1–RQ4。

[总体与分任务结果](results/rq1_2029/summary.csv) · [逐设置结果](results/rq1_2029/by_setting.csv) · [配对区间](results/rq1_2029/paired.csv) · [复核回答索引](artifacts/reviewed/index.csv)

## 运行

使用 Python 3.11。新环境执行 `python -m pip install -r requirements.txt`。Windows 已有虚拟环境时可用 `.\.venv\Scripts\python.exe` 代替 `python`。

| 目的 | 命令 | 输出 |
|---|---|---|
| 用保存的 500 轮结果重新汇总 | `python run.py summarize` | 刷新 15 份 CSV，保留逐轮文件和计时 |
| 同时导出中文结果 | `python -X utf8 run.py summarize --md results/rq1_2029/results.md` | Markdown 中的链接相对输出位置生成 |
| 快速检查 | `python run.py smoke` | 81 个任务各跑前 2 轮，写临时目录 |
| 全量回放 | `python run.py replay --workers 9` | 覆盖 81 份逐轮 NPZ，重新汇总和计算诊断指标 |
| 单独回放部分实验 | `python run.py replay --suites main controls` | 只更新指定组的 NPZ。四组齐备后执行 `summarize` |
| 重新计时 | `python run.py time` | Windows 下对 P0 每个任务单独计时并逐题比对动作，写 `timing.csv` |
| 重建图表 | `python run.py render` | 输出到 `results/rq1_2029/rendered/`，保留论文原文件 |
| 从原始响应恢复复核缓存 | `python run.py rebuild` | 读取 `artifacts/qa/` 和 `artifacts/grading/`，更新 `artifacts/reviewed/` |

**只查看已有结果时运行 `summarize` 即可。** 完整复算依次执行 `smoke`、`replay`。若改变评分规则，先执行 `rebuild`。计时与绘图单独运行。绘图另需 `python -m pip install matplotlib==3.11.2` 和带有 `standalone`、TikZ、Times 的 `pdflatex`。本地使用 TeX Live 2025。

## 正式配置

[抽查定义](src/replay.py)中 `AUDIT_SEED=2029`，`DRAWS=500`，`WORKERS=9`。每个任务与设置组合重置 `numpy.random.default_rng(2029)`。每轮生成全排列，前 n 项作为抽查，所有方法共享排列。敏感性实验改变 n 时取同一排列的不同前缀。每个进程的数值计算线程数为 1。

| 任务 | 总题数 | 抽查量 n | E、A、B 整数预算 |
|---|---:|---:|---|
| FinQA | 1,147 | 114 | 11, 3, 3 |
| FinanceBench | 150 | 38 | 3, 1, 1 |
| HotpotQA | 1,000 | 100 | 10, 3, 3 |
| SST-2 | 872 | 87 | 8, 2, 2 |
| AG News | 1,000 | 100 | 10, 3, 3 |

P0 使用 Qwen3.5-4B、Qwen3.5-27B 和 GPT-6.1-Terra（xhigh）。S1 将末级换成 DeepSeek-V4.1-Flash。S2 去掉中间级。P1 改写提示，P2 增加两个训练示例并省略 FinanceBench。共 24 个任务与设置组合，每路 1 次主答和 5 次辅助采样。

| 随机性来源 | 种子与用途 |
|---|---|
| 正式抽查 | **2029**，用于四组回放、基线单行和 P0 计时 |
| 路由排序 | 2026，固定同分项的顺序 |
| 随机对照 | 2027，Pro 的同调用量随机顺序。补充的排序消融使用独立的 20270 |
| RouteLLM-BERT | 可选离线评分脚本固定 PyTorch 种子 2027，回放读取保存的分数 |
| 配对区间 | 2027999，联合重采样 500 个轮次索引 2,000 次，取 2.5% 和 97.5% 分位 |
| 五种子稳定性 | 2027–2031，每个种子 500 轮，单列为补充结果 |

E、A、B 的目标为 10%、3%、3%。以全部未抽查题为分母，转人工计零损失。预算为 `floor((n+1)u)`。Pro 默认 τ=0.90，邻居数为 `ceil(sqrt(n))`。τ 取 0.50、0.60、0.70、0.80、0.90、0.95、1.00。抽查量和单项风险限值分别乘 0.5、0.75、1、1.25、1.5，抽查量向下取整。

## 结果与数据

| 方法 | 发布准确率 | F1 | 复核节省 RS | 末级 token 节省 TS | 美元 / 千题 |
|---|---:|---:|---:|---:|---:|
| CLEAR | 89.19% | 89.45% | 64.23% | 37.04% | 19.15 |
| CLEAR-Bal | 90.61% | 90.83% | 67.72% | 36.46% | 18.82 |
| CLEAR-Pro | 89.80% | 89.78% | 60.50% | 60.44% | 11.87 |

上表来自 `summary.csv` 的 `Overall` 行。CSV 的 `CLEAR-Balance` 对应论文中的 CLEAR-Bal。准确率和 F1 只统计已发布答案，无发布时记 `NA`，`quality_cells` 记录有效组合数。`Rev` 对应 RS，以全批题为分母。`Tok` 对应 TS，计末级主答输入和输出。美元成本还计入五次辅助采样，采用[冻结单价](artifacts/grading/prices.json)。先在每个设置中等权平均任务，再等权平均五个设置。

`main`、`controls`、`sensitivity` 各有 24 份逐轮文件，金融判分 `grading` 有 9 份。`draws/` 文件名为 `{suite}__{setting}__{task}.npz`。四组覆盖同一批 12,000 次抽查。三种方法的 216 项组合风险均值中，只有 S2 HotpotQA 上 CLEAR-Pro 的 B 超过目标，均值 3.002%，95% 区间 [2.841%, 3.162%]。

| 文件 | 内容 |
|---|---|
| `summary.csv`、`by_setting.csv`、`paired.csv` | 分任务、分设置和配对对照 |
| `pruning.csv`、`tradeoff.csv`、`forecast.csv` | 剪枝动作、调用量、实际保留率和预测误差 |
| `sensitivity.csv`、`sweep.csv`、`caps.csv` | 单因素变化、金融判分和预算分配 |
| `calls.csv`、`settings.csv`、`risk_intervals.csv` | 费用、分组差值和逐项风险区间 |
| `reversals.csv`、`subgroups.csv`、`tail.csv` | 非单调变化、子组和尾部风险 |
| `timing.csv` | P0 路由的 500 轮中位毫秒数和峰值内存，排除加载、网格构建和生成 |

[复核缓存](artifacts/reviewed/)有 47 份文件，覆盖 41,240 个主答位置。4 个缺失位置保留，记错误、零置信度和零记录 token。`rebuild` 按 `(id, part)` 取末次响应，使用[复核规则](artifacts/grading/)重建。金融参考和 HotpotQA 别名在查看 P0 后制定，跨设置统一使用。`original`、`numeric`、`extended` 仅用于判分敏感性分析。

## 代码与绘图输入

- `src/answers.py`、`src/scoring.py` 负责复核缓存和判分。`src/core.py`、`src/local.py`、`src/scheduler.py` 分别实现基础方法、四道门与 Bal、Pro 的调用调度。
- `src/baselines.py`、`src/controls.py` 实现对照。RouteLLM-BERT 读取 [4,169 条固定分数](artifacts/route_bert/scores.csv)。1D-Vote 从原始采样记录中取获选答案的计算过程。
- `src/replay.py` 负责统一抽查和四组回放。`src/report.py` 汇总指标并写 Markdown。`scripts/diagnostics.py` 负责诊断和 Windows 计时。
- `scripts/tables.py`、`scripts/plot_main.py`、`scripts/plot_appendix.py` 重建 7 张表、4 张主图和 7 张附录图。`render` 直接读取当前 CSV 和 [独立补充实验](artifacts/supplement/)。补充输入包括五种子汇总、三项排序消融、可观测上界对照及其区间、单风险对照。四组主回放不重算这些独立实验。`time` 单独更新计时图的数据。
- `scripts/replay_rq1.py` 保留旧命令兼容。`python scripts/replay_main.py --summarize-only` 可导出主表对照行。`python scripts/run_baseline_row.py 08` 只复算 Conformal Abstention，输出到 `rows/08/`。行号 01–09 依次为 1D-Vote、Sampling Repetition、RouteLLM-BERT、Empirical grid、CRC (envelope)、Learn then Test、Global-CRC、Conformal Abstention、Budget transfer。
- `results/paper/`、`results/clear_main/`、`results/baseline_rows/` 保留历史记录。当前回放、汇总和绘图均从正式目录及 `artifacts/` 读取。
