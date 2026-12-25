# CLEAR

多风险级联路由。默认用 Qwen3.5-4B → Qwen3.5-27B → GPT-6.1-Terra（xhigh）。五个任务共 4,169 条。主实验固定种子 2026，每个任务做 200 轮无放回审计，E/A/B 风险上限分别为 10%、3%、3%。

- `src/` 放路由算法、14 个比较方法和评分规则。
- `tools/` 放 vLLM、OpenAI 兼容 API、提示词和 JSONL 缓存。
- `scripts/` 放数据准备、推理、实验、出表、绘图和人工复核脚本。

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

在 GPU 环境另装 `python -m pip install vllm`。API 使用 Chat Completions，从环境变量 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL` 读取配置。分类要求返回类别 token 的 logprob，建议先给推理命令加 `--tasks SST-2 --limit 1` 确认端点支持。

```bash
python scripts/prepare_data.py
python scripts/build_cache.py qwen
python scripts/build_cache.py qwen27
python scripts/build_cache.py terra
python scripts/build_cache.py freeze
python scripts/run_experiments.py --suites main diagnostics ablation --workers 4 --out results/main
python scripts/generate_tables.py --runs results/main --out results/summary
```

在 `results/summary/index.csv` 查表，主结果见 `tables/main_exp.csv`，同名 `.tex` 可用于论文。单任务可给准备、推理、合并和实验都加 `--tasks AGNews`，结果看 `tables/per_task.csv`。

- 本地权重用 `--qwen /path/to/weights` 或 `--qwen27 /path/to/weights`，服务端模型名用 `--terra MODEL`。合并时传相同参数。已部署的 Qwen 可用 `--backend api`。
- vLLM 用 `--tp` 和 `--context` 设置并行度和上下文长度，API 用 `--workers` 控制并发。问答每条取温度 0 的主回答和 5 个温度 0.7 的样本。分类从 JSON 类别码的 token logprob 计算概率。
- **断点续跑直接重跑原命令。** 推理把已返回的请求和完整样本分别写入 `data/l1_cache/*.parts.jsonl` 和同目录的模型 JSONL。合并只读缓存，按原始行序写入 `data/cascades/`。CPU 每轮写入 `<out>/checkpoints/`，可以先用 `--draws 2`，再去掉该参数续到 200 轮。
- 更换数据、同名权重、端点或解码设置时，给准备和推理脚本指定新 `--root`，实验用 `--data-dir <root>/data/cascades` 和新 `--out`。每个缓存文件同时只用一个写入进程。

## 按需调用末段

备好 qwen、qwen27 后，下面这条命令只跑首轮审计，按需请求末段。输出在 `results/`，包含逐条审计标记、末段调用、动作和答案。

```bash
python scripts/build_cache.py terra --tasks AGNews --route CLEAR
```

`--route` 也支持 CLEAR-1、Tight、CLEAR+Joint、CLEAR-Phased、CLEAR-CB、CLEAR-Q。Tight 和 CLEAR+Joint 用于分类。后三种只需预先缓存 qwen。加 `--drop-middle` 跑两阶段对照。去掉 `--route` 可补齐多轮实验需要的全量回答。

## 其他实验

```bash
python scripts/build_cache.py swap
python scripts/build_cache.py freeze --pairs Primary SwapS1 SwapS2
python scripts/run_experiments.py --suites all --workers 4 --out results/full
python scripts/generate_tables.py --runs results/full --out results/summary_full
python scripts/plot.py results/summary_full/figures
```

- SwapS1 将末段换为 `deepseek-v4.1-pro`，使用 `DEEPSEEK_API_KEY` 和可选的 `DEEPSEEK_BASE_URL`。SwapS2 去掉 27B。缺少可选模型或提示词缓存时，`all` 会打印跳过项。绘图脚本将完整的图组保存为 PDF 和 PNG。
- P1、P2 分别给 qwen、qwen27、terra、freeze 加 `--prompt P1` 或 `--prompt P2`。P2 先运行 `python scripts/prepare_data.py --p2 --examples demos`。FinanceBench 的 150 条全部用于评估，需另备 `demos/FinanceBench.jsonl`，每行含 `id, split, input, output_1, output_2`，其中 `split` 为 `train`。
- 合并时用 `--prices prices.json` 指定每百万 token 费用，格式示例为 `{"terra":{"in":1,"out":2}}`。没有实测耗时或价格时显示 TBD。
- 人工复核用 `python scripts/human_audit.py export --out results/blind`。两人独立填写各自 CSV 中的 E1、E2、A1、A2、B1、B2、e。用 `python scripts/human_audit.py score --key results/blind/private_key.json --a A.csv --b B.csv --out results/blind` 计算加权 κ 和 AC1。可加 `--adjudicated final.csv` 估计自动评分误差。

## 实验口径

- FinanceBench 审计 38 条，其余四组取 10% 向下取整。早、中段各取 12、8 个经验分位数，末段取 8 个均匀阈值。各轴加无穷并去重，网格上限为 13×9×9，共预留 117 条检验路径。压力实验取 7×5×5 和 17×13×13。两阶段对照和合成实验沿用 16×22。
- 论文给出两套提示词和评分规则。27B 和 API 共用完整上下文与后段评分。奖励、双路基线、人工盲审和 Phased 比较早、末两路。Reserve 只保留 A/B 预算。Joint 按全部预测所属的类别组归因。
- Equal-split CRC 用前半审计选择首个经验可行策略，按所选路线置信度降序排列，用后半审计和加一预算校准固定前缀。排序方式为实现选择。
- 金融问答按数值评分。无法解析的参考答案列在 `data/l0_datasets/*.non_scalar.json`，保留原行并计 E=1。已有标量参考可传 `--numeric-gold`，文件格式为 `{"FinQA":{"样本ID":"数值"}}`。
- Saved、E/A/B、Released_EAB 的分母依次为全批次、未审计数、已释放数。Over 为单轮超限率，Ov. 为平均风险超限的任务数。Saved20、Over20 使用 20% 审计。Skip2、SkipLate 分别统计跳过中段和末段的比例。主比较做 10,000 次任务分层配对 bootstrap，按 6、4、10 项分别做 Holm 校正。
