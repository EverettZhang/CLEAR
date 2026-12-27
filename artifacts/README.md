# CLEAR 实验数据与运行记录

三组结果按提示词整理。P0 使用原始指令，P1 改写指令，P2 增加两个独立训练示例。每项审核使用种子 2026 和 200 轮抽样。下表列出 CLEAR 节省人工审核的比例，分母为该任务的全部评估题。

| 结果包 | SST-2 | AG News | HotpotQA | FinQA | FinanceBench |
|---|---:|---:|---:|---:|---:|
| [P0](results/P0.tar.gz) | 88.9% | 84.6% | 27.8% | 34.9% | 6.1% |
| [P1](results/P1.tar.gz) | 88.2% | 86.1% | 26.1% | 33.6% | 3.6% |
| [P2](results/P2.tar.gz) | 89.2% | 85.6% | 27.8% | 42.3% | — |

FinanceBench 的 150 题全部用于评估，没有独立的 P2 示例。完整数值见[提示词对比](results/prompt_sensitivity.csv)、[主实验](results/main_exp.csv)、[逐级结果](results/stage_acc.csv)和[盲审一致性](results/app_human.csv)。

## 文件

- [results/](results/) 存放冻结的级联预测、运行结果和审核记录。P0 包含原始提示词下的主实验、换模型实验和其他对照，P1 和 P2 分别含五项和四项提示词实验。
- [qa/inputs.tar.gz](qa/inputs.tar.gz) 含问题、上下文、参考答案、示例、计价和数值参考记录。用任务名和 `id` 关联模型输出。一个输入中的邮箱已替换为 `[email]`。
- [qa/P0.tar.gz](qa/P0.tar.gz)、[qa/P1.tar.gz](qa/P1.tar.gz)、[qa/P2.tar.gz](qa/P2.tar.gz) 含模型原始输出、采样分片和失败记录。`part=0` 为主回答，`part=1` 至 `5` 为五次采样。修复过程中同一分片可能追加多次，按 `(id, part)` 取最后一条。失败日志保留历史事件。
- [qa/index.csv](qa/index.csv) 列出模型、题数、唯一分片数和答对数。`evaluation` 表示进入实验的 47 组，`supplemental` 标记 DeepSeek P1 的四份阶段缓存。HotpotQA 有一道题触发安全拦截，Terra 和 DeepSeek 的相应缓存只有 999 份返回。离线评估仍保留全部 1,000 道题，将该题计为错误、置信度为零。
- [qa/judges.tar.gz](qa/judges.tar.gz) 含 950 对回答的两组评分、186 对分歧的仲裁结果和一致性指标。DeepSeek 与 Terra medium 独立评分，Terra xhigh 仲裁。
- [logs/](logs/) 按 HPC、离线回放和对照实验分目录保存日志。公开副本隐去账号、主机标识、网络地址、个人路径和服务端错误正文。HTTP 状态码保留。
- [回放对照](../results/crc_recovery/) 含逐轮结果、任务汇总和配对区间。方法说明见 [RECOVERY.md](../RECOVERY.md)。

## 用已有结果复算

在仓库根目录安装 `requirements.txt` 中的依赖。从以下命令开始可以离线回放，无需调用模型。`replay` 使用一个新目录。

```bash
mkdir -p replay
tar -xzf artifacts/results/P0.tar.gz -C replay
tar -xzf artifacts/results/P1.tar.gz -C replay
tar -xzf artifacts/results/P2.tar.gz -C replay
python scripts/replay_recovery.py --root replay --draws 2 --out replay/verify
python scripts/run_experiments.py --data-dir replay/data/cascades --suites prompt --tasks SST-2 AGNews HotpotQA FinQA --draws 200 --workers 4 --out replay/prompt
```

`replay_recovery.py` 去掉 `--draws 2` 后会运行全部 200 轮并导出三张 CSV。要查看原始问答，可将 `qa/` 下的压缩包解到同一目录，在 `data/l0_datasets/` 与 `data/l1_cache/` 中按题对照。

`hpc/` 保留采集、重评分、盲审和六路调度脚本。采集任务从仓库根目录执行。使用自己的服务端点和环境变量设置密钥。盲审使用 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`。
