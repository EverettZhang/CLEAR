"""Aggregate the paper replay. All intervals resample paired draw indices jointly."""

import csv
from os.path import relpath
from pathlib import Path

import numpy as np

from .answers import SETTINGS
from .controls import PUBLISHED, EXTRA
from .replay import AUDIT_SEED, DRAWS, JOBS, MET, METHODS, PAPER, TAUS
from .scoring import FIN, TASKS

GROUPS = {
    "CLEAR": ["Task masks only", "Single policy only", "Exact answer match", "No recovery",
              "No agreement bonus", "No base pruning", "Documented first", "Reserve one unit"],
    "Local-first": [
        "No first pass",
        "No budget reservation",
        "No early local answer",
        "No unanimous late step",
        "No local retry",
        "No late fallback",
        "Fixed question order",
        "No call pruning",
    ],
    "CLEAR-Balance": [
        "Local-first",
        "Equal exposure",
        "No length preference",
        "No vote smoothing",
        "Ignore dissent",
    ],
    "CLEAR-Pro": [
        "Call the full queue",
        "Fixed stopping point",
        "Neighbor success rate",
        "Rank by yield alone",
        "Random, same calls",
        "Cheapest, same calls",
    ],
}
PANELS = [
    ("(a) Audit size", METHODS, [("0.5 n₀", "audit_half"), ("n₀", ""), ("1.5 n₀", "audit_high")]),
    ("(b) Error target", METHODS, [("5%", "E_half"), ("10%", ""), ("15%", "E_high")]),
    ("(c) Ratio error target", METHODS, [("1.5%", "B_half"), ("3%", ""), ("4.5%", "B_high")]),
    ("(d) Pro neighbors", ["CLEAR-Pro"], [("0.5 k₀", "k_half"), ("k₀", ""), ("2 k₀", "k_double")]),
    (
        "(e) Length preference",
        ["CLEAR-Balance"],
        [("Off", "No length preference"), ("Default", ""), ("Strong", "Strong")],
    ),
    (
        "(f) Financial grading",
        METHODS,
        [("Orig.", "original"), ("Num.", "numeric"), ("Ext.", "extended"), ("Reviewed", "")],
    ),
]
BASELINES = (*PUBLISHED, *EXTRA)
REPORT = [*BASELINES, *METHODS, "Local-first", "Task masks only"]
BOOTSTRAP_SEED = 2027999


def bootstrap_indices():
    return np.random.default_rng(BOOTSTRAP_SEED).integers(0, DRAWS, (2000, DRAWS))


def write(name, rows):
    with (PAPER / name).open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        for row in rows:
            writer.writerow(["NA" if isinstance(v, float) and np.isnan(v) else v for v in row])


def read_draws(main_only=False):
    data = {}
    for s, t in JOBS:
        cell = data[s, t] = {}
        suites = ["main", "controls"]
        if not main_only:
            suites += ["sensitivity"] + (["grading"] if t in FIN else [])
        for suite in suites:
            with np.load(PAPER / "draws" / f"{suite}__{s}__{t}.npz") as ar:
                for name, v in ar.items():
                    assert name not in cell and np.isfinite(v).all()
                    if not name.startswith("classes__"):
                        assert len(v) == DRAWS
                    cell[name] = v
        for m in REPORT:
            r = cell[m]
            total = r[:, 3].sum()
            acc = 100 * (1 - r[:, 4].sum() / total) if total else np.nan
            f1 = 100 * r[:, 11].sum() / total if total else np.nan
            if total and "classes__" + m in cell:
                p, g, tp = cell["classes__" + m].T
                assert g.sum() == p.sum() == total and tp.sum() == total - r[:, 4].sum()
                f1 = 100 * (2 * tp / np.maximum(p + g, 1)).mean()
            cell["quality__" + m] = np.array([acc, f1])
    return data


def pool(data, name, tasks=TASKS):
    # Average questions within each replay first, then tasks within setting, then settings.
    settings = []
    for s in SETTINGS:
        vals = [data[s, t][name] for t in tasks if (s, t) in data]
        if name.startswith("quality__"):
            vals = [q for q in vals if np.isfinite(q).all()]
        if vals:
            settings.append(np.mean(vals, axis=0))
    return np.mean(settings, axis=0) if settings else np.full(2, np.nan)


def aggregate(data, main_only=False):
    header = ["task", "method", "Acc", "F1", *MET[:9], "quality_cells"]
    detail = [["setting", *header]]
    for (s, t), cell in data.items():
        for m in REPORT:
            q = cell["quality__" + m]
            detail.append([s, t, m, *q, *cell[m][:, :9].mean(0), int(np.isfinite(q[0]))])
    write("by_setting.csv", detail)
    summary = [header]
    values = {}
    for task in [*TASKS, "Overall"]:
        tasks = [task] if task != "Overall" else TASKS
        for m in REPORT:
            q = pool(data, "quality__" + m, tasks)
            n = sum(
                int(np.isfinite(cell["quality__" + m][0]))
                for (s, t), cell in data.items()
                if t in tasks
            )
            vals = [*q, *pool(data, m, tasks)[:, :9].mean(0), n]
            summary.append([task, m, *vals])
            values[task, m] = dict(zip(header[2:], vals))
    write("summary.csv", summary)
    if main_only:
        return values
    draws = bootstrap_indices()
    paired = [["method", "control", "dRev", "Rev_low", "Rev_high", "dTok", "Tok_low", "Tok_high"]]
    pairs = {}
    for method, controls in GROUPS.items():
        for label in controls + ([*PUBLISHED[4:], "Equal risk split", "Budget-transfer cascade"]
                                 if method in METHODS else []):
            ctrl = "Local-first" if label == "Call the full queue" else label
            diff = pool(data, method)[:, :2] - pool(data, ctrl)[:, :2]
            lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5], axis=0)
            v = np.column_stack((diff.mean(0), lo, hi)).ravel()
            pairs[method, label] = v
            paired.append([method, label, *v])
    write("paired.csv", paired)
    checks = [["setting", "task", "comparisons", "different", "skipped"]]
    for (s, t), cell in data.items():
        checks.append([s, t, *cell["pruning"][:, :3].sum(0).astype(int)])
    pruning = np.sum([r[2:] for r in checks[1:]], axis=0)
    assert pruning[0] == DRAWS * sum(TASKS[t][0] - TASKS[t][1] for s, t in JOBS) and pruning[1] == 0
    write("pruning.csv", checks + [["All", "All", *pruning]])
    trade = [["method", "tau", "Tok", "Rev", "retained", "queue_releases", "retention_pct"]]

    def hits(m):
        return int(sum(cell[m][:, 9].sum() for cell in data.values()))

    denominator = hits("Local-first")
    for method in ["CLEAR", "Local-first", "CLEAR-Balance"]:
        v = values["Overall", method]
        trade.append([method, "NA", v["Tok"], v["Rev"], "NA", "NA", "NA"])
    for tau in TAUS:
        key = "CLEAR-Pro" if tau == 0.90 else f"tau_{tau:.2f}"
        rev, tok = pool(data, key)[:, :2].mean(0)
        kept = hits(key)
        trade.append(["CLEAR-Pro", tau, tok, rev, kept, denominator, 100 * kept / denominator])
    write("tradeoff.csv", trade)
    sens = [["panel", "level", "method", "tasks", "Rev", "Tok", "dRev", "dTok"]]
    for panel, methods, levels in PANELS:
        finance = panel.startswith("(f)")
        tasks = FIN if finance else TASKS
        for method in methods:
            baseline = "original__" + method if finance else method
            ref = pool(data, baseline, tasks)[:, :2].mean(0)
            for label, change in levels:
                key = method
                if change:
                    key = change if panel[1] in "de" else change + "__" + method
                val = pool(data, key, tasks)[:, :2].mean(0)
                sens.append(
                    [
                        panel,
                        label,
                        method,
                        "FinQA + FinanceBench" if finance else "全部",
                        *val,
                        *(val - ref),
                    ]
                )
    write("sensitivity.csv", sens)
    return values, pairs, pruning, trade, sens


def markdown(data, values, pairs, pruning, trade, sens):
    lines = []

    def para(s):
        lines.extend((s, ""))

    def table(header, rows, text_cols=1):
        def line(row):
            lines.append("| " + " | ".join(map(str, row)) + " |")

        line(header)
        line(["---"] * text_cols + ["---:"] * (len(header) - text_cols))
        for row in rows:
            assert len(row) == len(header)
            line(row)
        lines.append("")

    def fmt(v, nd=2):
        return "—" if np.isnan(v) else f"{v:.{nd}f}"

    def label(t):
        return "AG News" if t == "AGNews" else t

    def interval(pair):
        return f"{pair[0]:+.2f} pp（95% CI [{pair[1]:+.2f}, {pair[2]:+.2f}]）"

    c, bal, pro, lf = [values["Overall", m] for m in [*METHODS, "Local-first"]]
    para("# CLEAR 正文实验结果记录")
    para(
        f"在复核判分下，CLEAR、CLEAR-Balance 和 CLEAR-Pro 分别节省 {c['Rev']:.2f}%、{bal['Rev']:.2f}% 和 {pro['Rev']:.2f}% 的人工复核。CLEAR-Pro 节省 {pro['Tok']:.2f}% 的末级主调用 token。各任务和设置的风险超标情况见表 2。"
    )
    para("## 本次实验")
    table(
        ["记录项", "内容"],
        [
            [
                "结果目录或文件",
                "[汇总](results/summary.csv) · [逐设置](results/by_setting.csv) · [逐轮数据](results/draws/) · [复核缓存](code/artifacts/reviewed/index.csv)",
            ],
            [
                "模型与提示词设置",
                "P0 为 Qwen3.5-4B → Qwen3.5-27B → gpt-6.1-terra（xhigh）。S1 末级换为 DeepSeek-V4.1-Flash，S2 去掉中间级。P1 改写提示，P2 增加两个训练示例，缺 FinanceBench。每路主答 1 次，辅助采样 5 次。",
            ],
            [
                "判分版本",
                "主表使用 reviewed。金融题按复核参考和文本规则判分，HotpotQA 接受复核别名，分类沿用原标签。复核参考利用过 P0 回答，属于事后判分。别名只用于判分，投票和路由仅看模型输出。",
            ],
            [
                "缓存范围",
                "47 组，41,240 个主答位置，41,236 次有效返回，206,180 次辅助返回。4 个缺失位置保留在分母中，按错误、零置信度和零记录 token 计。",
            ],
            [
                "抽样量、重复次数与随机种子",
                f"FinQA 114/1,147，FinanceBench 38/150，HotpotQA 100/1,000，SST-2 87/872，AG News 100/1,000。24 个组合各 {DRAWS} 次无放回抽查，每组重置种子 {AUDIT_SEED}，排序破同分种子 2026。",
            ],
            [
                "配对区间",
                f"同轮各方法共用抽查。对 {DRAWS} 个轮次索引联合有放回重采样 2,000 次，种子 {BOOTSTRAP_SEED}，取 2.5% 和 97.5% 分位。区间仅反映本批数据的抽查波动。",
            ],
            [
                "E / A / B 风险目标",
                "10% / 3% / 3%。逐项预算为 floor((n+1)u)。E 为答错，A、B 为任务专项损失，金融题分别对应计算缺失和比率题答错。",
            ],
            [
                "F1 定义",
                "FinQA、FinanceBench 每题按一个答案单元计，判对为 1，否则为 0。HotpotQA 取规范化词元多重集 F1，复核认可的等价答案计 1，判断词须匹配。SST-2 和 AG News 对固定标签集取宏 F1，类分母为零计 0。",
            ],
            [
                "平均与空发布",
                "每个组合先合并 500 轮已发布答案统计质量。无发布时 Acc. 和 F1 记为 —，仅在质量平均中略过该组合。Rev.、Tok.、风险与费用保留全部组合。逐任务对可用设置等权，Overall 先在各设置内平均任务，再对五个设置等权。",
            ],
            [
                "计费口径与单价",
                "仅计末级 API。Tok. 按主答输入加输出计算，含已调用的抽查题。USD / 1k 还计五次采样。按冻结单价每百万输入和输出 token 分别为 Terra $1.00 和 $5.00，DeepSeek $0.15 和 $0.60。",
            ],
        ],
        2,
    )
    para("## RQ1 · 只抽查一次，在三项期望风险都受控的条件下，CLEAR 能节省多少人工复核？")
    para(
        f"主表的风险对照中，Budget-transfer cascade 节省的人工复核最多。CLEAR 相对它的人工复核节省率差为 {interval(pairs['CLEAR', 'Budget-transfer cascade'])}，末级 token 节省率差为 {interval(pairs['CLEAR', 'Budget-transfer cascade'][3:])}。从 CLEAR 换到 Balance，复核节省率提高 {bal['Rev'] - c['Rev']:.2f} pp，末级 token 节省率下降 {c['Tok'] - bal['Tok']:.2f} pp。FinanceBench 上，CLEAR 和 Balance 的复核节省率分别为 {values['FinanceBench', 'CLEAR']['Rev']:.2f}% 和 {values['FinanceBench', 'CLEAR-Balance']['Rev']:.2f}%。"
    )
    para("### Table 1 · 答案质量与节省量")
    para(
        "Acc. 和 F1 只统计发布的答案。Rev. 的分母为全批题目，Tok. 的分母为每题都调用末级模型的主答 token 总数。各路由对照采用本仓库的单次抽查实现，具体对应关系见[复算说明](code/README.md)。"
    )
    for task in [*TASKS, "Overall"]:
        para("#### " + label(task))
        overall = task == "Overall"
        header = ["方法", "Acc. (%)", "F1 (%)", "Rev. (%)", "Tok. (%)"] + (
            ["USD / 1k"] if overall else []
        )
        rows = []
        for method in [*BASELINES, *METHODS]:
            v = values[task, method]
            rows.append(
                [method, *[fmt(v[col]) for col in ["Acc", "F1", "Rev", "Tok"]]]
                + ([fmt(v["USD"], 3)] if overall else [])
            )
        table(header, rows)
    sparse = [
        f"{m} {values['Overall', m]['quality_cells']}/24"
        for m in BASELINES
        if values["Overall", m]["quality_cells"] < 24
    ]
    para(
        "有发布答案的组合数低于 24 的方法为 "
        + "、".join(sparse)
        + "。质量指标随覆盖范围变化，应和 Rev. 一起读。"
    )
    para("### Table 2 · 三项风险与单次超标频率")
    para(
        "剩余风险以所有未抽查题为分母，转人工的题计零损失。Any 为至少一项风险严格超过目标的抽查比例。"
    )
    table(
        ["任务", "方法", "E (%)", "A (%)", "B (%)", "Any (%)"],
        [
            [label(t), m, *[fmt(values[t, m][col], 3) for col in ("E", "A", "B", "Any")]]
            for t in [*TASKS, "Overall"]
            for m in METHODS
        ],
        2,
    )
    maxima = np.max([cell[m][:, 5:8].mean(0) for cell in data.values() for m in METHODS], axis=0)
    para(
        f"在 24 个组合和 3 种方法中，逐组合平均 E、A、B 的最大值分别为 {maxima[0]:.3f}%、{maxima[1]:.3f}% 和 {maxima[2]:.3f}%。单轮仍可能超标，CLEAR 的 Any 为 {c['Any']:.2f}%，Balance 为 {bal['Any']:.2f}%，Pro 为 {pro['Any']:.2f}%。"
    )
    boot = bootstrap_indices()
    exceptions = []
    for (s, t), cell in data.items():
        for m in METHODS:
            for col, target in zip(("E", "A", "B"), (10, 3, 3)):
                rates = cell[m][:, MET.index(col)]
                if rates.mean() > target:
                    lo, hi = np.percentile(rates[boot].mean(1), [2.5, 97.5])
                    exceptions.append(
                        f"{t} {s} 的 {m}，{col} 为 {rates.mean():.3f}%（95% CI [{lo:.3f}%, {hi:.3f}%]）"
                    )
    if exceptions:
        para(
            "以下组合的 500 轮均值高于目标。定理约束固定批次上对所有可能抽查的期望，有限轮次估计受抽样波动影响。"
        )
        para("\n".join("- " + e for e in exceptions))
    para("## RQ2 · 当抽查结果不足以选定策略时，利用策略之间的逐题一致性还能省下多少复核？")
    para(
        f"CLEAR 相对 Single policy only 的 ΔRev. 为 {interval(pairs['CLEAR', 'Single policy only'])}。要求答案文本完全一致仅减少 {pairs['CLEAR', 'Exact answer match'][0]:.3f} pp 的复核节省率。完整方法相对关闭恢复的 ΔRev. 为 {interval(pairs['CLEAR', 'No recovery'])}。两项消融涉及的题目可以重叠，差值不能相加。"
    )
    para(
        "**Figure 4 · 配对消融**　各组完整方法减该行对照。正值表示完整方法多节省，单位为百分点（pp）。区间取自[配对结果](results/paired.csv)。"
    )
    for m, labels in GROUPS.items():
        para("### " + m)
        table(
            ["对照", "ΔRev.", "Rev. 下界", "Rev. 上界", "ΔTok.", "Tok. 下界", "Tok. 上界"],
            [
                [
                    lbl,
                    *[
                        f"{v:+.4f}" if 0 < abs(v) < 0.0005 else f"{v:+.3f}" if v else "0.000"
                        for v in pairs[m, lbl]
                    ],
                ]
                for lbl in labels
            ],
        )
    early = pairs["Local-first", "No early local answer"]
    retry = pairs["Local-first", "No local retry"]
    para(
        f"L0 提前接受本地回答，使 token 节省率提高 {early[3]:.2f} pp，复核节省率降低 {-early[0]:.2f} pp。L1 在末级调用后重试本地回答，复核节省率提高 {retry[0]:.2f} pp，调用量不变。"
    )
    para("### 跳过调用的核对")
    table(
        ["比较", "逐题比较数", "最终动作不同数", "跳过的调用数"],
        [["Local-first 与 No call pruning", *[f"{v:,}" for v in pruning]]],
    )
    para("## RQ3 · 什么情况下可以减少模型用量，同时不增加人工复核？")
    row = next(r for r in trade if r[1] == 0.9)
    para(
        f"在 {pruning[0]:,} 次未抽查题决策中，剪枝省去 {pruning[2]:,} 次末级调用，最终动作改变 {pruning[1]:,} 次。相对处理完整队列的 Local-first，Pro 在 τ = 0.90 时多省 {pro['Tok'] - lf['Tok']:.2f} pp 的末级 token，人工复核节省率降低 {lf['Rev'] - pro['Rev']:.2f} pp。"
    )
    para(
        "**Figure 5 · 人工复核与 token 成本的权衡**　所有 τ 共用相同的抽查和排序。实际保留率合并全部轮次和组合的队列发布计数，包含调用后由 L1 放行的本地答案，排除首轮和 L0 的发布。固定对照不设 τ。"
    )
    table(
        ["方法", "τ", "Tok. (%)", "Rev. (%)", "实际保留率 (%)"],
        [
            [
                r[0],
                "—" if r[1] == "NA" else fmt(r[1]),
                fmt(r[2]),
                fmt(r[3]),
                "—" if r[6] == "NA" else fmt(r[6]),
            ]
            for r in trade[1:]
        ],
    )
    para(
        f"默认点实际保留 {row[4]:,} / {row[5]:,} = {row[6]:.2f}%。τ 针对预测收益。剩余预测收益为零时，τ = 1 也会停止。"
    )
    para("## RQ4 · 可用的人工标注减少，或判错标准改变后，原有的节省还能保持吗？")
    half = [r for r in sens[1:] if r[1] == "0.5 n₀"]
    para(
        f"抽查量减半后，三种方法的复核节省率下降 {min(-r[6] for r in half):.2f} 至 {max(-r[6] for r in half):.2f} pp，末级 token 节省率提高 {min(r[7] for r in half):.2f} 至 {max(r[7] for r in half):.2f} pp。抽查题本身也需要人工，所以扩大抽查会缩小可自动发布的题目范围。"
    )
    para(
        "**Figure 6 · 敏感性分析**　每次只改变一个因素。抽查规模使用同一排列的前缀，n₀ 和 k₀ 的倍数向下取整，k₀ = ceil(√n₀)。长度因子为 1 + λℓ/平均长度，Off、Default、Strong 对应 λ = 0、1、2。Δ 为当前值减相同任务范围的参考值。"
    )
    for panel, _, levels in PANELS:
        para("### " + panel)
        rows = [r[1:] for r in sens[1:] if r[0] == panel]
        if panel[1] == "f":
            para(
                "金融任务固定所有模型回答、票数和抽查。Orig. 使用原参考，Num. 换算 19 个 FinQA 百分数并补入 11 个 FinanceBench 数值，Ext. 再补入 36 个判断参考。Reviewed 使用主表的复核规则。"
            )
            effect = next(r for r in rows if r[:2] == ["Reviewed", "CLEAR-Balance"])
            para(
                f"从原参考换到复核判分，Balance 的复核节省率提高 {effect[5]:.2f} pp，token 节省率降低 {-effect[6]:.2f} pp。抽查题上的判分会改变可用预算，进而改变后续调用和发布。"
            )
        ref = levels[0 if panel[1] == "f" else 1][0]
        table(
            ["设置", "方法", "任务范围", "Rev. (%)", "Tok. (%)", "ΔRev. (pp)", "ΔTok. (pp)"],
            [
                [
                    r[0] + ("（参考）" if r[0] == ref else ""),
                    r[1],
                    r[2],
                    *[fmt(v, 3) for v in r[3:]],
                ]
                for r in rows
            ],
            3,
        )
    return "\n".join(lines)


def summarize(md=None, data=None):
    if data is None:
        data = read_draws()
    results = aggregate(data)
    if md:
        text = markdown(data, *results)
        for key, target in (("results", PAPER), ("code", PAPER.parents[1])):
            base = Path(relpath(target, md.parent)).as_posix()
            text = text.replace(f"]({key}/", f"]({base}/")
        md.write_text(text, encoding="utf8", newline="\n")
        print("Markdown", md)
    print("Method          Acc.     F1     Rev.    Tok.   USD/1k")
    for method in METHODS:
        v = results[0]["Overall", method]
        print(f"{method:14s}", *(f"{v[k]:6.2f}" for k in ("Acc", "F1", "Rev", "Tok", "USD")))
    checks, different, skipped = results[2]
    print(f"Pruning  {checks:,} decisions, {different:,} changed, {skipped:,} calls saved")
    print("CSV", PAPER)
