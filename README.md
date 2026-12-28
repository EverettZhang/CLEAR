# CLEAR

多风险级联路由。默认用 Qwen3.5-4B → Qwen3.5-27B → GPT-6.1-Terra（xhigh）。五个任务共 4,169 条。主实验固定种子 2026，每个任务做 200 轮无放回审计，E/A/B 风险上限分别为 10%、3%、3%。

**三阶段默认使用 Rank-Balance。** `src.core.route(x, S)` 在两阶段仍用 CLEAR。显式传 `method="CLEAR-Rank"` 可复现原排名规则，`method="Gate-Balance"` 使用备选扫描。`Balance scan` 只去掉 Rank-Balance 的局部窗口，`Ranked scan` 对应 CLEAR-Rank。

从本仓库的归档回答复跑论文对照，无需 API 或 GPU。

```bash
python scripts/rebuild_crc.py
python scripts/thresholds.py --paper
```

结果在 `results/crc_fixed/original/paper_P0_200/`。`--paper` 单独保存同排序比较，省略该参数可复跑原 18 个方法的筛选。完整主表、消融、逐题核验和论文生成命令见 [CRC_RESULTS.md](CRC_RESULTS.md)。`artifacts/` 和 `RECOVERY.md` 中的旧评分结果只供追溯。

- `src/` 放路由算法、14 个比较方法和评分规则。
- `tools/` 放 vLLM、OpenAI 兼容 API、提示词和 JSONL 缓存。
- `scripts/` 放数据准备、推理、实验、出表、绘图和人工复核脚本。
- [实验结果与复现说明](artifacts/README.md) 包含 P0、P1、P2 的原始问答、逐次采样、运行日志和离线结果。[提示词对比表](artifacts/results/prompt_sensitivity.csv) 汇总各任务 200 轮审核节省率。
- [缓存回放](RECOVERY.md) 记录 Late scan lazy、CLEAR-Recover 和 CLEAR-Rank 的分任务结果与配对比较。

## 先跑 CPU 示例

在仓库根目录执行，推荐 Python 3.11。合成实验不需要下载模型或设置密钥。

```bash
python -m pip install -r requirements.txt
python scripts/generate_tables.py --power
python scripts/run_experiments.py --suites synthetic --draws 2 --out results/overlap
python scripts/generate_tables.py --runs results/overlap
```

预算和功效见 `results/budgets.csv`、`results/power.csv`。重叠扫描、留一对照和逐任务明细分别见 `results/overlap/results/tables/` 下的 `app_kappa.csv`、`headroom.csv` 和 `per_task.csv`。

## 主实验

在 GPU 环境另装 `python -m pip install vllm`。API 使用 Chat Completions，从环境变量 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL` 读取配置。分类只要求返回指定 JSON 标签，无需 `logprobs`。

```bash
python scripts/prepare_data.py
python scripts/build_cache.py qwen
python scripts/build_cache.py qwen27
python scripts/build_cache.py terra
python scripts/build_cache.py freeze
python scripts/run_experiments.py --suites main diagnostics ablation finance --workers 4 --out results/main
python scripts/generate_tables.py --runs results/main --out results/summary
```

在 `results/summary/index.csv` 查表。`tables/main_exp.csv` 包含原有 19 行和 Rank-Balance、CLEAR-Rank、Balance scan、Gate-Balance。正文主表选取其中 21 行，其余两行见按需调用比较。单任务可给准备、推理、合并和实验都加 `--tasks AGNews`，结果看 `tables/per_task.csv`。跨版本修改路由或统计后请用新的 `--out` 目录，避免续用旧轮次。

- 本地权重用 `--qwen /path/to/weights` 或 `--qwen27 /path/to/weights`，服务端模型名用 `--terra MODEL`。合并时传相同参数。已部署的 Qwen 可用 `--backend api`。
- vLLM 的 `--tp` 默认 1，上下文默认由模型配置决定，`--context` 可覆盖（HPC 用 `8192`）。关闭思考模式，金融、HotpotQA 和分类的生成上限依次为 1024、256 和 32 个 token。API 默认 `--workers 8 --max-tokens 16384`。
- 五项任务每题每个模型均生成 1 个温度 0 的主回答和 5 个温度 0.7 的样本。置信度为与主回答一致的样本数除以 5。分类比较解析后的类别，HotpotQA 比较规范化文本，金融问答沿用数值容差。无法解析或截断的主回答保留为空预测，置信度为 0，按错计。分类缓存及分片文件带 `__agree5` 后缀。
- 推理可重跑原命令续传。保留 `data/l1_cache/*.parts.jsonl`，冻结和按需路由均从原始分片重算预测、置信度和损失。每个 ID 和 part 取最后一次响应。合并按原始行序写入 `data/cascades/`。
- CPU 每轮写入 `<out>/checkpoints/`。同一数据、规则和配置可先跑 `--draws 2`，再改为 `--draws 200 --resume`。换数据或规则时使用新目录，同一路径下的数据修改不会被自动识别。
- 更换数据、同名权重、端点或解码设置时，给准备和推理脚本指定新 `--root`，实验用 `--data-dir <root>/data/cascades` 和新 `--out`。每个缓存文件同时只用一个写入进程。

## 按需调用末段

备好 qwen、qwen27 后，下面这条命令只跑首轮审计，按需请求末段。输出在 `results/`，包含逐条审计标记、末段调用、动作和答案。

```bash
python scripts/build_cache.py terra --tasks AGNews --route Rank-Balance
```

`--route` 也支持 CLEAR-Rank、Rank-Balance、Gate-Balance 等三阶段策略，均需备好 qwen 和 qwen27。原有 CLEAR-1、Tight、CLEAR+Joint、CLEAR-Phased、CLEAR-CB、CLEAR-Q 仍可用。Tight 和 CLEAR+Joint 支持 FinQA、FinanceBench、SST-2、AGNews。HotpotQA 在汇总时沿用 CLEAR。后三种分阶段方法只需预先缓存 qwen。CLEAR 可加 `--drop-middle` 跑两阶段对照。去掉 `--route` 可补齐多轮实验需要的全量回答。

## 金融任务

`finance` 使用原始缓存和 `data/l0_datasets/` 的问题文本。单独运行时可指定 `--l0`。Matched scan 固定末段提案、0.05 一致性奖励和随机同分顺序。Envelope CRC 先对每道审计题取策略后缀中的逐维最大损失，再求和并加一。对照还包括同分顺序相同的信用检查和保留整数余量的预算分配。

```bash
python scripts/run_experiments.py --suites finance --tasks FinQA FinanceBench --out results/finance
python scripts/generate_tables.py --runs results/finance
```

`results/finance/results/tables/` 下的 `finance-controls.csv`、`matched-ablation.csv`、`finance-reversals.csv` 和 `format.csv` 分别对应金融对照、匹配消融、阈值反转和参考格式。反转表同时给出原掩码和附加整词 `percentage`、`percentages` 的结果。固定覆盖率要求同一条路径的连续无新增释放区间同时出现正负变化。

如已有两名读者在看模型答案前确认的 FinanceBench 标量，给上述离线实验命令加 `--numeric-gold normalized.json` 并换新输出目录。文件形如 `{"FinanceBench":{"样本ID":"2.73%"}}`，只列可从文字转为单个数值的参考答案。保持原始缓存、审计序列和 A 不变，重新计算 E、B。没有该文件时归一化行保留 TBD。

## 其他实验

```bash
python scripts/build_cache.py swap
python scripts/build_cache.py freeze --pairs Primary SwapS1 SwapS2
python scripts/run_experiments.py --suites all --workers 4 --out results/full
python scripts/generate_tables.py --runs results/full --out results/summary_full
python scripts/plot.py results/summary_full/figures
```

- SwapS1 将末段换为 `deepseek-v4.1-flash`，使用 `DEEPSEEK_API_KEY` 和可选的 `DEEPSEEK_BASE_URL`。SwapS2 去掉 27B。缺少可选模型或提示词缓存时，`all` 会打印跳过项。绘图脚本将完整的图组保存为 PDF 和 PNG。
- P1、P2 分别给 qwen、qwen27、terra、freeze 加 `--prompt P1` 或 `--prompt P2`。P2 先运行 `python scripts/prepare_data.py --p2 --examples demos`。FinanceBench 的 150 条全部用于评估，需另备 `demos/FinanceBench.jsonl`，每行含 `id, split, input, output_1, output_2`，其中 `split` 为 `train`。
- 合并时用 `--prices prices.json` 指定每百万 token 费用，格式示例为 `{"terra":{"in":1,"out":2}}`。没有提供价格时，费用列显示 TBD。
- 人工复核用 `python scripts/human_audit.py export --out results/blind`。两人独立填写各自 CSV 中的 E1、E2、A1、A2、B1、B2、e。金融题另记录分子、分母、单位和期间错误，分开标记是否展示运算及运算是否正确。用 `python scripts/human_audit.py score --key results/blind/private_key.json --a A.csv --b B.csv --out results/blind` 计算七项判断的加权 κ 和 AC1。可加 `--adjudicated final.csv` 估计自动评分误差。

## 实验口径

- FinanceBench 审计 38 条，其余四组取 10% 向下取整。Rank-Balance 和 CLEAR-Rank 最多取 13×9 个本地前缀组合，末段只参与剩余预算扫描。原 CLEAR 早、中段各取 12、8 个经验分位数，末段取 8 个均匀阈值。各轴加无穷并去重，网格上限为 13×9×9。压力实验取 7×5×5 和 17×13×13。两阶段对照和合成实验沿用 16×22。
- 每个任务用 `default_rng(2026)` 连续生成 200 次排列，取前 n 个索引并保留顺序。27B 和 API 共用完整上下文与后段评分。奖励、双路基线、人工盲审和 Phased 比较早、末两路。Reserve 只保留 A/B 预算。分阶段方法默认置信度下限 0.80，分位数 0.70，目标错误率 0.15，CB 和 Q 初始信用分别为 1.00 和 1.70。
- Tight 只在 CLEAR 未释放的题上收紧第一轮停止条件。Joint 仅再处理剩余题。金融任务按同一参考值枚举闭区间端点与区间之间的损失组合，包含全部错误的情形。分类任务枚举所有标签。`equiv` 只表示早末段排序奖励，第一轮等价关系由预测和可见的计算过程状态另算。
- Equal-split CRC 用前半审计选择首个经验可行策略，按所选路线置信度降序排列，用后半审计和加一预算校准固定前缀。排序方式为实现选择。
- 金融问答按数值评分。无法解析的参考答案列在 `data/l0_datasets/*.non_scalar.json`，保留原行并计 E=1。主实验使用原始参考。
- Saved、E/A/B、Released_EAB 的分母依次为全批次、未审计数、已释放数。Over 为单轮超限率，Ov. 为平均风险超限的任务数。Saved20、Over20 使用 20% 审计。Skip2、SkipLate 分别统计跳过第二阶段和末段的比例。主推断按审计轮次做 10,000 次配对 bootstrap，跨任务复用轮次索引。主比较、换模型、消融、金融对照分别按 6、4、10、4 项做 Holm 校正。`ItemCI` 只用于描述题间差异。
