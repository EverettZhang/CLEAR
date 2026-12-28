# CLEAR 的 CRC 评分修复与阈值实验

**论文主算法已切换为 Rank-Balance。** 三阶段 `route(x, S)` 与 `run_experiments.py --suites main` 已接入。两阶段默认 CLEAR。原筛选和新增对照分开保存。原始参考和模型输出未变。

### 同排序比较

`Balance scan` 保留 Rank-Balance 的两路本地输出、满分优先级、金融回退、费用规则和审计抽样，仅把本地策略集限制为全送审。200 轮五任务等权的结果如下。

| 规则 | 免审率 | 末级调用率 | 末级主回答 token 节省率 | 末级美元/千题 |
|---|---:|---:|---:|---:|
| Balance scan | 57.26% | 78.00% | 22.61% | 24.59 |
| Rank-Balance | 56.69% | 37.52% | 62.98% | 12.90 |

保留窗口后，免审率下降 0.57 个百分点，配对 95% 区间为 [−0.86, −0.29]。末级费用每千题下降 11.70 美元，区间为 [11.56, 11.84]。差值用未舍入的逐轮数据计算。与 CLEAR-Rank 比较时还改变了候选资格和扫描顺序，不能把 1.62 个百分点的提升全归于窗口。

从工作区根目录执行以下命令可复跑主结果。`--resume` 仅供同一输入和方法配置使用。另需复现六组敏感性分析时，先执行第 6 节第一段命令生成 `comparisons.csv`。最后两条命令更新相邻 `paper/` 仓库内的排名表格数据和四幅实验图。

```powershell
$py = 'code/.venv/Scripts/python.exe'
$o = 'code/results/crc_fixed'
& $py -B code/scripts/rebuild_crc.py
& $py -B code/scripts/thresholds.py --paper --verify Rank-Balance 'Balance scan' CLEAR-Rank Gate-Balance CLEAR-Recover
& $py -B code/scripts/run_experiments.py --data-dir "$o/original/data/cascades" --out "$o/paper_full" --suites main diagnostics ablation backbone frontier finance fraction batch order noise nonmono trip prompt synthetic --draws 200 --numeric-gold "$o/normalized_delta.json" --workers 8 --resume
& $py -B code/scripts/generate_tables.py --runs "$o/paper_full" --out "$o/paper_tables"
& $py -B code/scripts/paper_tables.py
& $py -B code/scripts/plot_rank.py
```

[主表 23 行](results/crc_fixed/paper_tables/tables/main_exp.csv) · [同排序比较](results/crc_fixed/original/paper_P0_200/summary.csv) · [配对区间](results/crc_fixed/original/paper_P0_200/paired.csv) · [逐题检查日志](results/crc_fixed/paper_verify.log) · [论文 PDF](../paper/main.pdf)

下面保留原筛选的 18 种方法及其各自的对照范围。

**保留原 CRC 窗口时选 `Rank-Balance`。** 在本批 4,169 题上，每轮平均少送人工 86.5 题，末级 API 估算从 49.00 美元降至 45.89 美元。愿意改用固定优先级扫描时，`Gate-Balance` 平均少送人工 88.5 题，末级估算降至 44.67 美元。原 `CLEAR` 和 `CLEAR-Rank` 入口都保留。数值来自同一批已生成回答的离线重放。

**收益来源不同。** 省人工主要靠 AGNews，省 API 主要靠 FinanceBench。去掉 AGNews，Rank-Balance 的等权免审率反而低 0.34 个百分点。仅处理金融问答时，两个新规则都需单独核算人工和单轮超限代价。

## 1. 原算法和代码哪里出了问题

最明确的错误发生在冻结评分。历史 L1 文件中的置信度、E 和 B 与当前等价关系来自不同版本。同一道题的等价回答可能扣不同的预算，破坏了 CRC 用一条路线替代另一条路线的前提。例如 FinQA 的 `ETR/2016/page_23.pdf-2`，4B 的 94 与 DeepSeek 的 “$94 million increase (1.64% increase)” 都规范为 94，旧缓存却只把后者计错。这个问题集中在用 DeepSeek 做末级的 SwapS1。

- 用 47 组原始回答重评，37 条记录共 46 个字段变化，其中 31 个置信度、12 个 E、3 个 B。FinQA 的 DeepSeek 答对数从 597 增到 609，分母 1,147。
- SwapS1 的 FinQA 原有 10 题等价损失冲突，CLEAR、Tight、Joint 各有 12/206,600 个留一反例，都来自上述同一题。修复后均为 0。Primary 主级联未发现这一反例。原 CLEAR-Rank 的五任务平均免审率从 55.0717% 到 55.0721%，末级主回答 token 节省率从 57.2617% 到 57.1929%。
- 检查了原 CRC 的整数预算、排序、逐题插入、前缀扣款和二次放行。当前数据上没有找到额外的预算扣减错误。下面所有算法对比重新用**修复后的 CLEAR-Rank**作基准。

| 改动 | 处理方式 |
|---|---|
| [评分与冻结](tools/cache.py)、[按需调用](scripts/build_cache.py) | 每题每个 part 取最终响应，从原文一起计算预测、五次采样一致度、损失。记录有据可查的 4 个 HotpotQA 安全拒答，保留题目并按空预测、零置信度、错误计。检查掩码、同题等价损失、Joint 可行性。按需路由屏蔽未审计标签。 |
| [数据准备](scripts/prepare_data.py)、[归档重建](scripts/rebuild_crc.py) | 修复 yes/no 被列入不可解析清单、重复 ID 未单独排除的问题。三套参考分目录保存，不覆盖旧档案。 |
| [实验入口](scripts/run_experiments.py)、[换模型检查](scripts/suites.py)、[同排序对照](scripts/check_rank.py) | 断点显式加 `--resume` 并核对输入路径与配置。换模型时启用逐题检查。FinanceBench 可读取含原标量和布尔值的完整归一化文件，数值对照只用新增标量。 |
| [路由](src/recovery.py)、[分派](src/core.py)、[独立检查](scripts/replay_recovery.py) | 使原方法、同优先级消融及新方法共用相同审计和计费条件。新增局部窗口及阈值扫描策略。 |
| [评审入口](hpc/hpc_judge_audit_fast.py) 与工作区 `../hpc/llm_judge_audit.py` | 后续评审传完整上下文、输出及实际掩码。金融附加标签有分歧且缺第三票时留空。没有重新调用评审或重写历史判断。 |

可追溯到[原审计报告](../ccfa-workfiles/integrity/clear/audit.md)、[逐题清单](../ccfa-workfiles/integrity/clear/cases.csv)、[修复后主表](results/crc_fixed/tables/tables/main_exp.csv)、[换模型表](results/crc_fixed/tables/tables/backbone_exp.csv)和[留一明细](results/crc_fixed/tables/tables/app_loo_check.csv)。

## 2. 阈值怎么改

用 s1、s2 表示两个本地模型各自五次采样与主答案的一致比例，只可能取 0、0.2、0.4、0.6、0.8、1。固定审计种子 2026，五任务审计数依次为 114、38、100、87、100。预算仍为 `floor((n+1) × (0.10, 0.03, 0.03))`。每轮先保留审计题。查询题不能读真实标签，金融推导标志 A 可从已生成文本判断。

**Rank-Balance** 保留 CLEAR-Rank 的 13×9 个本地前缀组合上限及原窗口。金融和 HotpotQA 的本地候选资格不变。分类第二出口放宽为 s2=1，允许 4B 和 27B 不一致。若同一类别在两个本地模型的预测中占比均超过 `1.1/K`，K 为类别数，27B 预测为该类的题先移出两个本地出口，交给后续扫描。末级扫描先排 s2=1 的候选，再按原排序。对金融题，保留末级拒绝后按剩余预算尝试 27B 的步骤。

**Gate-Balance** 改用固定顺序的本地扫描，先尝试 27B 的 s2=1 候选。分类沿用上述占比规则。金融同时要求两路一致、s1≥0.4、27B 输出可解析且 A=0。后续用同一份剩余预算做末级扫描和金融回退。按需请求前先问该题取得最好末级结果时是否还有额度。阈值决定候选资格，实际放行仍取决于对应前缀预算。

**为何有效。** P0 的 AGNews 四类阈值为 27.5%。4B 和 27B 预测 Business 的占比分别为 40.4% 和 30.9%。两者预测 Sports 分别为 32.0% 和 25.5%，只对 Business 触发规则。将 `Gate-Blend` 加上这一项得到 `Gate-Balance`，AGNews 免审率从 79.16% 升至 87.33%，末级费从 3.56 升至 10.70 美元/千题。按 P0、P1、P2 已观察的分类预测占比，系数在 1.05 至 1.20 之间时触发集合相同。该规则利用固定批次的预测分布，真实类别天然不均衡时需重新验证。

## 3. 18 种方法在原参考 P0 上的结果

下表按任务等权。免审率和调用率均以总题数为分母。E 以未审计题为分母。放行错误率按每任务所有轮的错误放行数除以该任务所有放行数，再取任务均值。超限率表示某任务某轮 E/A/B 任一超过 10%/3%/3% 的比例。末级费按存档未命中缓存的输入、输出单价计算，计一次主回答和五次采样。未计本地计算和人工费用。

| 方法 | 免审 % | 末级调用 % | 美元/千题 | E % | 放行错误 % | 超限 % |
|---|---:|---:|---:|---:|---:|---:|
| Late scan lazy | 53.52 | 74.99 | 24.19 | 6.61 | 14.31 | 23.00 |
| CLEAR-Recover | 51.35 | 48.27 | 17.16 | 7.87 | 18.69 | 29.40 |
| CLEAR-Rank | 55.07 | 43.14 | 15.61 | 7.79 | 16.06 | 32.50 |
| Ranked scan | 57.60 | 85.65 | 28.10 | 7.61 | 15.09 | 26.60 |
| Rank-Wide | 52.86 | 25.06 | 8.85 | 7.82 | 19.18 | 30.00 |
| Rank-Balance | 56.69 | 37.52 | 12.90 | 7.67 | 15.87 | 25.80 |
| Gate-Agree | 55.72 | 42.98 | 15.53 | 7.76 | 15.93 | 33.20 |
| Gate-1 | 52.34 | 15.98 | 5.67 | 7.78 | 19.96 | 30.30 |
| Gate-0.8 | 52.28 | 14.36 | 5.14 | 7.80 | 20.12 | 31.30 |
| Gate-Band | 52.35 | 16.70 | 5.91 | 7.75 | 19.91 | 30.80 |
| Gate-Mask | 50.70 | 16.68 | 5.91 | 7.73 | 21.02 | 29.50 |
| Gate-Strict | 56.22 | 51.42 | 18.30 | 7.63 | 15.49 | 34.50 |
| Gate-Prior | 55.93 | 44.22 | 14.98 | 7.65 | 15.68 | 35.10 |
| Gate-Selective | 55.30 | 41.31 | 14.58 | 7.68 | 16.30 | 32.50 |
| Gate-Local | 55.09 | 35.53 | 11.93 | 7.68 | 16.44 | 33.40 |
| Gate-Blend | 55.35 | 31.47 | 11.28 | 7.74 | 15.85 | 35.00 |
| Gate-Balance | 56.99 | 36.70 | 12.70 | 7.64 | 15.55 | 26.90 |
| CLEAR | 48.45 | 69.09 | 25.03 | 6.81 | 17.33 | 25.90 |

5 个对照中，Ranked scan 的免审率最高，代价是 85.65% 的题都要请求末级。13 个新策略中，Rank-Wide 放宽第二出口，Gate 系列分别试了满置信、0.8、一致性、置信带、风险掩码、严格阈值、任务差异与扫描优先级。**单纯放宽到 0.8 虽然最便宜，FinanceBench 的放行错误率达到 41.79%。** 因此没有直接采用最低价策略。

| 相对 CLEAR-Rank | Rank-Balance | Gate-Balance |
|---|---:|---:|
| 等权免审率变化，百分点 | +1.62 [1.24, 2.00] | +1.92 [1.52, 2.32] |
| 等权末级费变化，美元/千题 | −2.71 [−2.91, −2.50] | −2.90 [−3.11, −2.68] |
| 等权末级费相对降幅 | 17.35% | 18.60% |
| 末级主回答 token 节省率，基线 57.19% | 62.98% | 63.68% |
| A / B 平均风险，基线 0.76% / 1.38% | 0.90% / 1.28% | 0.98% / 1.32% |
| 实际题量免审率变化，百分点 | +2.08 [1.64, 2.52] | +2.12 [1.68, 2.58] |
| 实际题量末级费变化，美元/千题 | −0.75 [−0.88, −0.62] | −1.04 [−1.18, −0.89] |
| 实际题量末级费相对降幅 | 6.35% | 8.83% |
| 去掉 AGNews 后等权免审率变化，百分点 | −0.34 [−0.50, −0.18] | +0.06 [−0.19, 0.32] |

区间为固定回答下 200 轮配对审计、10,000 次 bootstrap 的 95% 区间。每次重采样在各任务复用同一轮号。表中区间没有为筛选算法作校正。CSV 的 Holm 值只在同一场景、同一参照、同一指标的对照组内校正。候选设计参考了本批观测，特别是 AGNews 的类别集中情况。区间刻画审计抽样的变动，无法消除同批选规则的偏差，也不覆盖新题、重新生成和费率变化。

## 4. 哪些任务受益

三列均按“免审率 % / 末级美元每千题 / 单轮超限率 %”排列。

| 原参考 P0 | CLEAR-Rank | Rank-Balance | Gate-Balance |
|---|---:|---:|---:|
| FinQA | 55.79 / 20.02 / 47.5 | 55.20 / 18.22 / 48.5 | 55.43 / 19.98 / 47.5 |
| FinanceBench | 25.25 / 36.90 / 35.5 | 24.49 / 24.52 / 40.0 | 26.05 / 25.09 / 46.5 |
| HotpotQA | 26.56 / 7.85 / 40.5 | 26.53 / 7.79 / 40.5 | 26.45 / 4.18 / 40.5 |
| SST-2 | 89.75 / 4.72 / 0.0 | 89.78 / 3.47 / 0.0 | 89.67 / 3.57 / 0.0 |
| AGNews | 78.01 / 8.54 / 39.0 | 87.45 / 10.49 / 0.0 | 87.33 / 10.70 / 0.0 |

三个方法的逐任务平均风险都在上限内，单轮仍可能超限。FinanceBench 只有 150 题，38 题审计后剩 112 题。放行 4 次 A 类损失就会超过 3%。Gate-Balance 的平均 A 风险在该任务从 1.11% 升至 2.08%。如果业务要求每一轮都满足上限，这三个方法均不满足。金融单独使用时优先保留现有基线作对照，避免直接按五任务平均替换。

## 5. 换提示、参考和末级后的结果

每格为等权免审率 % / 末级美元每千题。每组都用相同的 18 种方法和 200 轮审计。

| 场景 | CLEAR-Rank | Rank-Balance | Gate-Balance |
|---|---:|---:|---:|
| P0 原参考 | 55.07 / 15.61 | 56.69 / 12.90 | 56.99 / 12.70 |
| P1 原参考 | 54.58 / 15.28 | 55.85 / 12.94 | 56.15 / 12.49 |
| P2 原参考，缺 FinanceBench | 63.00 / 14.34 | 65.14 / 14.22 | 64.89 / 13.20 |
| P0 数值归一化 | 56.28 / 16.00 | 57.88 / 13.02 | 57.96 / 12.80 |
| P0 扩展归一化 | 56.90 / 16.32 | 58.82 / 13.88 | 58.72 / 13.67 |
| P0 SwapS1，DeepSeek 末级 | 55.16 / 2.39 | 56.16 / 1.33 | 56.15 / 1.35 |

P1 的单轮超限率从 23.1% 增至 25.2% 和 25.5%。P2 的 Rank-Balance 费用只降 0.81%。换 DeepSeek 后两者费用降幅分别为 44.19% 和 43.42%，放行错误率由 15.35% 升至 15.53% 和 15.73%。P2 只能在本行比较。SwapS2 跳过 27B，直接从 4B 到 Terra，已对原算法做诊断，未纳入这 18 种策略的横向比较。

**评分协议。** 主结果保留原始参考。数值对照只改 19 个文本百分数与执行值能对应的 FinQA 参考，以及双评一致的 11 个 FinanceBench 数值。扩展对照再加 36 个 FinanceBench 是非答案。[19 条来源](artifacts/qa/finqa_percent.json)从本地原始数据提取，运行时也可用 `--finqa code/data/raw/finqa.json`。FinanceBench 原有 97/150 条无法由当前标量或是非评分器处理，扩展后仍有 50 条。这些题放行时一律记 E=1。它们会影响阈值和免审率，不能将金融 E 直接解释为真实准确率。其余 82 条 FinQA 文本与执行值冲突保留待核。原始 9 对重复输入按不同 ID 计入，AGNews 的 5 个同类示例保持原状。

## 6. 复现和核验

下列 PowerShell 命令从工作区根目录执行，使用现有 CPU 环境和归档。所有新输出位于 `code/results/crc_fixed/`。同名对照会重新写出 CSV，另存可用 `--out`。

```powershell
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$py = 'code/.venv/Scripts/python.exe'
$o = 'code/results/crc_fixed'
& $py -B code/scripts/rebuild_crc.py
& $py -B code/scripts/thresholds.py
& $py -B code/scripts/thresholds.py --prompt P1
& $py -B code/scripts/thresholds.py --prompt P2
& $py -B code/scripts/thresholds.py --protocol numeric
& $py -B code/scripts/thresholds.py --protocol extended
& $py -B code/scripts/thresholds.py --pair SwapS1
& $py -B code/scripts/summarize_thresholds.py
```

单独核验两种候选和基准。执行时保留 Python 断言。每种均检查 746,000 个未审计题次。先只暴露审计题的末级回答来规划请求，再仅揭示计划内末级回答。完整重放与屏蔽重放的请求和动作相同。独立构造每个增广审计集并重放，未发现预算超支、相对参考损失变大或先前放行被推翻。Gate 还要求动作本身与参考一致。上述完整逐题核验范围为 Primary/P0 原参考。

```powershell
& $py -B code/scripts/thresholds.py --methods Gate-Balance CLEAR-Rank --verify Gate-Balance CLEAR-Rank --out "$o/verified"
& $py -B code/scripts/thresholds.py --methods Rank-Balance --verify Rank-Balance --out "$o/grid_verify"
```

原主实验和换模型诊断用下列命令。第一次运行使用新目录，已有同配置检查点时用 `--resume`。本次已从两轮续到 200 轮。Primary、SwapS1 和 SwapS2 的 CLEAR 各检查 746,000 个题次，逐题违反和预算透支均为零。常规 freeze 和归档重建的 15 个 P0 文件一致，两候选五任务首轮按需调用结果一致。从归档重新生成的 3×24 个级联文件也与实验输入一致。

```powershell
& $py -B code/scripts/run_experiments.py --data-dir "$o/original/data/cascades" --out "$o/original/full" --suites main backbone finance diagnostics --draws 200 --resume --l0 code/data/l0_datasets --numeric-gold "$o/normalized_delta.json" --workers 8
& $py -B code/scripts/generate_tables.py --runs "$o/original/full" --out "$o/tables"
```

[六组结果和实际批次成本](results/crc_fixed/comparisons.csv) · [按题量和去掉 AGNews 的区间](results/crc_fixed/weighted.csv) · [P0 分任务表](results/crc_fixed/original/thresholds_P0_200/summary.csv) · [P0 配对区间](results/crc_fixed/original/thresholds_P0_200/paired.csv) · [P0 逐轮数据](results/crc_fixed/original/thresholds_P0_200/draws.csv) · [主路径核验](results/crc_fixed/paths_final.log) · [综合检查](results/crc_fixed/compare_final.log)

结果目录为本机生成文件，按原仓库设置忽略。其他工作区可从归档运行上述命令生成实验表。
